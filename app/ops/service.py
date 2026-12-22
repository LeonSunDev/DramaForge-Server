from __future__ import annotations

import json
import os
import signal
import socket
import subprocess
import sys
import tempfile
import threading
import time
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import asdict, dataclass, replace
from http.client import HTTPConnection, HTTPException
from pathlib import Path
from uuid import uuid4

import uvicorn

from app.config.settings import Settings
from app.database.revisions import expected_heads
from app.ops import OpsError
from app.ops.database import current_revision, database_path, make_storage, upgrade_database
from app.storage.maintenance import StorageLock


@dataclass(frozen=True)
class Instance:
    pid: int
    token: str
    phase: str
    host: str
    port: int
    background: bool

    @property
    def probe_host(self) -> str:
        return {"0.0.0.0": "127.0.0.1", "::": "::1"}.get(self.host, self.host)

    @property
    def address(self) -> str:
        host = self.probe_host
        return f"http://{f'[{host}]' if ':' in host else host}:{self.port}"


class Runtime:
    def __init__(self, config: Settings) -> None:
        self.root = config.storage_root.resolve()
        self.directory = self.root / "runtime"
        self.log = self.root / "logs" / "server.log"
        self.record = self.directory / "server.json"
        self.instance_lock = StorageLock(self.directory / "instance")
        self.operations_lock = StorageLock(self.directory / "operations")

    def write(self, path: Path, value: object) -> None:
        fd, name = tempfile.mkstemp(dir=self.directory, prefix=".server-")
        draft = Path(name)
        try:
            with os.fdopen(fd, "w") as stream:
                json.dump(value, stream)
            draft.replace(path)
        finally:
            draft.unlink(missing_ok=True)

    def read(self) -> Instance | None:
        try:
            state = Instance(**json.loads(self.record.read_text()))
            if (
                type(state.pid) is not int or state.pid <= 0
                or len(state.token) != 32 or any(c not in "0123456789abcdef" for c in state.token)
                or state.phase not in {"starting", "ready", "stopped", "failed", "forced"}
                or type(state.port) is not int or not 1 <= state.port <= 65535
                or not isinstance(state.host, str) or not isinstance(state.background, bool)
            ):
                raise ValueError("Invalid process record")
            return state
        except FileNotFoundError:
            return None
        except (TypeError, ValueError) as exc:
            raise OpsError("Invalid service process record") from exc

    def running(self) -> bool:
        # A PID can be reused. Only the live child holds this operating-system
        # lock, and only its private control file can request self-shutdown.
        if not self.directory.is_dir():
            return False
        if not self.instance_lock.acquire():
            return True
        self.instance_lock.release()
        return False

    def control(self, state: Instance) -> Path:
        return self.directory / f"control-{state.token}.json"

    @contextmanager
    def operation(self) -> Iterator[None]:
        self.directory.mkdir(mode=0o700, parents=True, exist_ok=True)
        if self.directory.is_symlink() or self.directory.stat().st_mode & 0o022:
            raise OpsError("The service control directory must be owned and writable only by its operator")
        if not self.operations_lock.acquire():
            raise OpsError("Another service operation is in progress")
        try:
            yield
        finally:
            self.operations_lock.release()


def healthy(instance: Instance, path: str) -> bool:
    connection = HTTPConnection(instance.probe_host, instance.port, timeout=1)
    try:
        connection.request("GET", path)
        with connection.getresponse() as response:
            return response.status == 200 and response.getheader("X-DramaForge-Instance") == instance.token
    except (OSError, ValueError, HTTPException):
        return False
    finally:
        connection.close()


def check_port(host: str, port: int) -> None:
    try:
        family, kind, protocol, _, address = socket.getaddrinfo(host, port, type=socket.SOCK_STREAM)[0]
        with socket.socket(family, kind, protocol) as probe:
            probe.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            probe.bind(address)
    except OSError:
        raise OpsError("Configured listen address or port is unavailable") from None


def serve(config: Settings, token: str, background: bool) -> int:
    if len(token) != 32 or any(char not in "0123456789abcdef" for char in token):
        raise OpsError("Invalid managed instance identifier")
    runtime = Runtime(config)
    if not runtime.instance_lock.acquire():
        raise OpsError("A managed server already holds the instance lock")
    state = Instance(os.getpid(), token, "starting", config.host, config.port, background)
    watcher_done = threading.Event()
    watcher: threading.Thread | None = None
    control = runtime.control(state)
    try:
        runtime.write(runtime.record, asdict(state))
        server = uvicorn.Server(uvicorn.Config(
            "app.main:app", host=config.host, port=config.port, workers=1,
            loop="asyncio", lifespan="on", log_level=config.log_level,
            proxy_headers=False, headers=[("X-DramaForge-Instance", token)],
            access_log=False,
        ))

        def watch() -> None:
            registered = False
            while not watcher_done.wait(0.05):
                if server.started and not registered:
                    runtime.write(runtime.record, asdict(replace(state, phase="ready")))
                    registered = True
                try:
                    action = json.loads(control.read_text())
                except FileNotFoundError:
                    continue
                if action == "terminate":
                    server.should_exit = True
                elif action == "force":
                    os.kill(os.getpid(), signal.SIGKILL)

        watcher = threading.Thread(target=watch, name="local-service-control", daemon=True)
        watcher.start()
        server.run()
        return 0 if server.started else 1
    finally:
        try:
            watcher_done.set()
            if watcher is not None:
                watcher.join()
            current = runtime.read()
            phase = "stopped" if current is not None and current.phase == "ready" else "failed"
            runtime.write(runtime.record, asdict(replace(state, phase=phase)))
            control.unlink(missing_ok=True)
        finally:
            runtime.instance_lock.release()


def start(config: Settings, runtime: Runtime, *, background: bool, migrate: bool, timeout: float) -> subprocess.Popen[bytes]:
    if runtime.running():
        raise OpsError("The service is already running")
    config.validate_service_key()
    make_storage(config)
    check_port(config.host, config.port)
    if migrate:
        upgrade_database(config)
    if current_revision(database_path(config)).revisions != expected_heads():
        raise OpsError("Database is missing or not at head. Run scripts/migrate.sh upgrade")
    token = uuid4().hex
    args = [sys.executable, "-m", "app.ops", "_serve", token]
    if background:
        args.append("--background")
        fd = os.open(runtime.log, os.O_WRONLY | os.O_APPEND | os.O_CREAT | os.O_NOFOLLOW, 0o600)
        with os.fdopen(fd, "ab") as log:
            process = subprocess.Popen(
                args, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                start_new_session=True,
            )
    else:
        process = subprocess.Popen(args)
    state = Instance(process.pid, token, "starting", config.host, config.port, background)
    deadline = time.monotonic() + timeout
    try:
        while process.poll() is None and time.monotonic() < deadline:
            if healthy(state, "/ready"):
                print(f"Ready {state.address} PID={state.pid} log={runtime.log if background else 'terminal'}", flush=True)
                return process
            time.sleep(0.1)
    except KeyboardInterrupt:
        if process.poll() is None:
            runtime.write(runtime.control(state), "terminate")
        raise
    finally:
        if process.poll() is not None:
            process.wait()
    if process.poll() is None:
        runtime.write(runtime.control(state), "terminate")
    raise OpsError(f"Service did not reach ready state. Check {runtime.log if background else 'terminal logs'}")


def stop(runtime: Runtime, *, timeout: float, force: bool) -> None:
    if not runtime.running():
        print("Service is not running")
        return
    state = runtime.read()
    if state is None or state.phase not in {"starting", "ready"}:
        raise OpsError("Managed instance lock is held without valid process metadata")
    runtime.write(runtime.control(state), "terminate")

    def wait(seconds: float) -> bool:
        deadline = time.monotonic() + seconds
        while runtime.running() and time.monotonic() < deadline:
            time.sleep(0.1)
        return not runtime.running()

    if wait(timeout):
        print(f"Stopped PID={state.pid}")
        return
    if not force:
        raise OpsError("Graceful stop timed out. Instance is still running")
    current = runtime.read()
    if current is None or current.token != state.token:
        raise OpsError("Managed instance changed while waiting for shutdown")
    print("Forced shutdown requested. Task termination and GPU state may be unconfirmed", flush=True)
    runtime.write(runtime.control(state), "force")
    if not wait(5):
        raise OpsError("Instance did not respond to the force request")
    runtime.write(runtime.record, asdict(replace(state, phase="forced")))
    runtime.control(state).unlink(missing_ok=True)
    print(f"Stopped PID={state.pid}; verify interrupted tasks and GPU leases before reuse")


def status(runtime: Runtime) -> int:
    state = runtime.read()
    if not runtime.running():
        if state is not None and state.phase in {"starting", "ready", "failed", "forced"}:
            print(f"Previous instance exited without confirmed clean shutdown PID={state.pid} log={runtime.log if state.background else 'terminal'}")
            return 1
        print("Service is not running")
        return 3
    if state is None:
        print("Service instance lock is held, but process metadata is unavailable")
        return 1
    ok = healthy(state, "/health") and healthy(state, "/ready")
    port = "reachable"
    if not ok:
        try:
            with socket.create_connection((state.probe_host, state.port), timeout=1):
                pass
        except OSError:
            port = "unreachable"
    print(f"{'Running' if ok else 'Health check failed'} PID={state.pid} address={state.address} port={port} log={runtime.log if state.background else 'terminal'}")
    return 0 if ok else 1
