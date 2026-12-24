from __future__ import annotations

import asyncio
import json
import os
import sys
import time
from collections.abc import Awaitable, Callable, Iterable
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from app.engines.base import EngineExecutionError
from app.engines.tela.command_builder import CliCommand
from app.engines.tela.progress import BoundedLog

SUPERVISOR = Path(__file__).with_name("_supervisor.py").resolve()
ProcessCallback = Callable[[int, int], Awaitable[None]]
LineCallback = Callable[[str], None]


@dataclass(frozen=True)
class CliResult:
    exit_code: int | None
    process_id: int | None
    process_group_id: int | None
    started_at: datetime
    finished_at: datetime
    duration_seconds: float
    timed_out: bool
    cancel_requested: bool
    termination_confirmed: bool
    output_files: tuple[Path, ...]
    error_code: str | None
    error_message: str | None
    captured_log: str
    log_truncated: bool
    startup_seconds: float | None = None


@dataclass
class CliExecution:
    task: asyncio.Task[CliResult]
    cancellation: asyncio.Event

    async def wait(self) -> CliResult:
        try:
            return await asyncio.shield(self.task)
        except asyncio.CancelledError:
            self.cancellation.set()
            raise

    def stop(self) -> None:
        self.cancellation.set()


def read_process_record(path: Path) -> dict[str, Any]:
    try:
        info = json.loads(path.read_text(encoding="utf-8"))
        return info if isinstance(info, dict) else {}
    except (FileNotFoundError, ValueError, OSError):
        return {}


async def group_quiescent(group: int) -> bool:
    # This is a presence check, never a signal to a historical PID or group.
    try:
        os.killpg(group, 0)
    except ProcessLookupError:
        return True
    except PermissionError:
        return False
    try:
        ps = await asyncio.create_subprocess_exec(
            "/bin/ps", "-axo", "pgid=,stat=", stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.DEVNULL,
        )
    except OSError:
        return False
    try:
        output, _ = await asyncio.wait_for(ps.communicate(), timeout=1)
    except TimeoutError:
        if ps.returncode is None:
            ps.kill()
        await ps.wait()
        return False
    if ps.returncode:
        return False
    return not any(
        line.split()[0] == str(group).encode() and not line.split()[1].startswith(b"Z")
        for line in output.splitlines() if len(line.split()) == 2
    )


class CliExecutor:
    def __init__(self, *, timeout: float, grace: float, log_limit: int) -> None:
        self.timeout = timeout
        self.grace = grace
        self.log_limit = log_limit

    def start(
        self, command: CliCommand, logs: Path, *,
        cancellation: asyncio.Event | None = None, secrets: Iterable[str] = (),
        on_start: ProcessCallback | None = None,
        on_line: LineCallback | None = None,
    ) -> CliExecution:
        stop = cancellation if cancellation is not None else asyncio.Event()
        task = asyncio.create_task(self._run(command, logs, stop, secrets, on_start, on_line))
        return CliExecution(task, stop)

    async def _notice_pid(
        self, record: Path, group: int, callback: ProcessCallback, proc: asyncio.subprocess.Process,
    ) -> None:
        while True:
            state = await asyncio.to_thread(read_process_record, record)
            if isinstance(pid := state.get("pid"), int):
                await callback(pid, group)
                return
            if proc.returncode is not None or state.get("start_failed"):
                return
            await asyncio.sleep(0.02)

    async def _run(
        self, command: CliCommand, logs: Path, cancellation: asyncio.Event,
        secrets: Iterable[str], on_start: ProcessCallback | None, on_line: LineCallback | None,
    ) -> CliResult:
        started_at = datetime.now(UTC)
        clock = time.monotonic()
        if cancellation.is_set():
            return CliResult(
                None, None, None, started_at, datetime.now(UTC), 0, False, True, True, (),
                None, None, "", False,
            )

        # Only the supervisor retains the stdin control pipe. Loss of the
        # service process closes it and initiates termination in the owned group.
        record = logs / "tela-process.json"
        log = BoundedLog(logs / "tela.log", self.log_limit, secrets, on_line=on_line)
        try:
            await asyncio.to_thread(log.initialize)
            proc = await asyncio.create_subprocess_exec(
                sys.executable, "-I", str(SUPERVISOR), str(record), str(self.grace), *command.argv,
                cwd=command.cwd, env=dict(command.env), start_new_session=True,
                stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
            )
        except (OSError, ValueError) as exc:
            raise EngineExecutionError("TELA_PROCESS_START_FAILED", "Could not start Tela process supervisor") from exc
        assert proc.stdout is not None and proc.stderr is not None and proc.stdin is not None
        drains = [
            asyncio.create_task(log.drain(proc.stdout, "stdout")),
            asyncio.create_task(log.drain(proc.stderr, "stderr")),
        ]
        if on_start is not None:
            drains.append(asyncio.create_task(self._notice_pid(record, proc.pid, on_start, proc)))
        process_wait = asyncio.create_task(proc.wait())
        cancel_wait = asyncio.create_task(cancellation.wait())
        timed_out = False
        canceled = False
        drained = False
        try:
            done, _ = await asyncio.wait(
                (process_wait, cancel_wait), timeout=self.timeout,
                return_when=asyncio.FIRST_COMPLETED,
            )
            timed_out = not done
            canceled = cancel_wait in done and cancellation.is_set()
            if process_wait not in done:
                # Closing the control pipe is the only stop operation issued by the parent.
                proc.stdin.close()
                await asyncio.wait({process_wait}, timeout=self.grace + 3)
            if process_wait.done():
                _, pending = await asyncio.wait(drains, timeout=2)
                drained = not pending
        finally:
            proc.stdin.close()
            for task in (*drains, process_wait, cancel_wait):
                if not task.done():
                    task.cancel()
            outcomes = await asyncio.gather(*drains, process_wait, cancel_wait, return_exceptions=True)

        state = await asyncio.to_thread(read_process_record, record)
        confirmed = (
            drained and proc.returncode is not None
            and (
                state.get("confirmed") is True or state.get("forced") is True
                or (proc.returncode == 0 and state.get("scan_unavailable") is True)
            )
            and await group_quiescent(proc.pid)
        )
        process_id = state.get("pid")
        exit_code = state.get("exit_code")
        code: str | None = None
        message: str | None = None
        if not confirmed:
            code, message = "TELA_TERMINATION_UNCONFIRMED", "Could not confirm termination of the Tela process group"
        elif state.get("start_failed"):
            code, message = "TELA_PROCESS_START_FAILED", "Could not start the configured Tela executable"
        elif timed_out:
            code, message = "TELA_EXECUTION_TIMEOUT", "Tela execution exceeded its time limit"
        elif canceled:
            pass
        elif exit_code != 0 or state.get("residual_workers"):
            code, message = "TELA_EXECUTION_FAILED", "Tela exited unsuccessfully or left child workers running"
        elif log.write_failed or any(isinstance(value, BaseException) for value in outcomes[:len(drains)]):
            code, message = "TELA_EXECUTION_FAILED", "Could not finish Tela execution diagnostics"
        return CliResult(
            exit_code if isinstance(exit_code, int) else None,
            process_id if isinstance(process_id, int) else None, proc.pid,
            datetime.fromtimestamp(state.get("started_at", started_at.timestamp()), UTC),
            datetime.now(UTC), time.monotonic() - clock, timed_out, canceled, confirmed,
            command.output_files if code is None and not canceled else (), code, message,
            log.head.decode("utf-8", "replace"), log.truncated,
            state["started_at"] - started_at.timestamp()
            if isinstance(state.get("started_at"), (int, float)) and state["started_at"] >= started_at.timestamp()
            else None,
        )
