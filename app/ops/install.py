"""Bootstrap the project virtual environment without third-party imports."""

from __future__ import annotations

import argparse
import importlib.util
import os
import platform
import shutil
import subprocess
import sys
from pathlib import Path

from app.ops import OpsError

VENV = Path(".venv")
PYTHON = VENV / "bin" / "python"


def port_number(value: str) -> int:
    port = int(value)
    if not 1 <= port <= 65535:
        raise argparse.ArgumentTypeError("port must be between 1 and 65535")
    return port


def arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="scripts/install.sh",
        description="Install DramaForge-Server and initialize its local configuration and database.",
        epilog="Configuration flags initialize a new checkout. Existing values must match, or be edited explicitly.",
    )
    parser.add_argument("--gpu", action="store_true", help="Install NVML dependencies (Linux defaults to production)")
    parser.add_argument("--dev", action="store_true", help="Install development and test dependencies")
    parser.add_argument("--check", action="store_true", help="Run read-only diagnostics in the existing virtual environment")
    parser.add_argument("--start", action="store_true", help="Start in the background and verify health and readiness")
    parser.add_argument("--storage-root", type=Path, metavar="PATH", help="Set the media and runtime data root")
    parser.add_argument("--model-root", type=Path, metavar="PATH", help="Set the root of existing local model weights")
    parser.add_argument("--tela-bin", metavar="PATH", help="Set a local Tela executable or PATH command")
    parser.add_argument("--host", metavar="HOST", help="Set the listener (default 127.0.0.1)")
    parser.add_argument("--port", type=port_number, metavar="PORT", help="Set the port (default 8766)")
    parser.add_argument("--environment", choices=("development", "test", "production"), help="Set the service environment")
    parser.add_argument("--show-key", action="store_true", help="Explicitly print the effective API key after success")
    parser.add_argument("--non-interactive", action="store_true", help="Suppress automatic display of a newly generated key")
    args = parser.parse_args()
    if args.check and (
        args.start or args.show_key or any(value is not None for value in config_flags(args))
    ):
        parser.error("--check cannot start the server, show a key, or set configuration")
    return args


def config_flags(args: argparse.Namespace) -> tuple[object, ...]:
    return (args.storage_root, args.model_root, args.tela_bin, args.host, args.port, args.environment)


def stage(message: str) -> None:
    print(f"==> {message}", flush=True)


def run_command(command: list[str], failure: str) -> None:
    # Installers do not need the service's bearer credential.
    environment = {name: value for name, value in os.environ.items() if name.upper() != "DF_API_KEY"}
    if subprocess.run(command, env=environment, stdin=subprocess.DEVNULL, check=False).returncode:
        raise OpsError(failure)


def prepare_environment(args: argparse.Namespace) -> None:
    uv = shutil.which("uv")
    if uv and subprocess.run(
        [uv, "--version"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=False,
    ).returncode:
        uv = None
    if not PYTHON.is_file():
        stage("Creating .venv")
        without_pip = ["--without-pip"] if uv and importlib.util.find_spec("ensurepip") is None else []
        run_command(
            [sys.executable, "-m", "venv", *without_pip, str(VENV)],
            "Could not create .venv. Install the Python venv/ensurepip package for your interpreter.",
        )
    extras = [name for name in ("gpu", "dev") if getattr(args, name)]
    package = f".[{','.join(extras)}]" if extras else "."
    if uv:
        command = [uv, "pip", "install", "--python", str(PYTHON)]
    else:
        run_command([str(PYTHON), "-m", "pip", "--version"], "Restore pip in .venv or install uv.")
        command = [str(PYTHON), "-m", "pip", "install", "--no-input", "--disable-pip-version-check"]
    stage(f"Installing Python dependencies with {'uv' if uv else 'pip'}")
    run_command(
        [*command, "-e", package],
        "Dependency installation failed. Check the package index, network, and virtual environment.",
    )


def run() -> int:
    args = arguments()
    try:
        try:
            import sqlite3
        except ImportError:
            raise OpsError("Install Python with SQLite support or set DF_INSTALL_PYTHON.") from None
        system = platform.system()
        if system not in {"Linux", "Darwin"}:
            raise OpsError("This installer supports Linux and macOS.")
        if sys.version_info < (3, 11) or sqlite3.sqlite_version_info < (3, 35):
            raise OpsError("Install Python 3.11+ with venv and SQLite 3.35+, or set DF_INSTALL_PYTHON.")
        if os.path.lexists(VENV) and not os.access(PYTHON, os.X_OK):
            raise OpsError("The existing .venv is unusable. Repair it or move it aside explicitly.")
        import tomllib

        version = tomllib.loads(Path("pyproject.toml").read_text(encoding="utf-8"))["project"]["version"]
        stage(
            f"DramaForge-Server {version} on {system} {platform.machine()} "
            f"(Python {platform.python_version()}, SQLite {sqlite3.sqlite_version})"
        )
        if args.check:
            if not PYTHON.is_file():
                raise OpsError("The project virtual environment has not been created. Run scripts/install.sh first.")
            return subprocess.call([str(PYTHON), "-B", "-m", "app.ops", "doctor"])
        if not Path("app/engines/tela/models/catalog.py").is_file():
            raise OpsError("The checkout is missing the Tela model adapters. Use the complete server source tree.")

        from app.storage.maintenance import StorageLock

        lock = StorageLock(Path("runtime/installer"))
        if not lock.acquire():
            raise OpsError("Another DramaForge-Server installation is in progress.")
        try:
            prepare_environment(args)
            return subprocess.call([str(PYTHON), "-m", "app.ops.install_runtime", *sys.argv[1:]])
        finally:
            lock.release()
    except OpsError as exc:
        print(f"FAIL {exc}", file=sys.stderr)
    except (KeyError, OSError, ValueError) as exc:
        print(f"FAIL Installer setup could not complete ({type(exc).__name__}). Check Python and permissions.", file=sys.stderr)
    except KeyboardInterrupt:
        return 130
    return 1


if __name__ == "__main__":
    raise SystemExit(run())
