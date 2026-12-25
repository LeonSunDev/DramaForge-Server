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
DEFAULT_TELA_VERSION = "latest"


def port_number(value: str) -> int:
    port = int(value)
    if not 1 <= port <= 65535:
        raise argparse.ArgumentTypeError("port must be between 1 and 65535")
    return port


def arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="scripts/install.sh",
        description="Install DramaForge-Server and initialize its local configuration and database.",
        epilog="Existing server settings are preserved and conflicts must be edited explicitly. Tela paths are confirmed with version and help checks.",
    )
    parser.add_argument("--gpu", action="store_true", help="Install NVML dependencies (Linux defaults to production)")
    parser.add_argument("--face", action="store_true", help="Install CPU face detection and mask dependencies")
    parser.add_argument("--dev", action="store_true", help="Install development and test dependencies")
    parser.add_argument("--check", action="store_true", help="Run read-only diagnostics in the existing virtual environment")
    parser.add_argument("--start", action="store_true", help="Start in the background and verify health and readiness")
    parser.add_argument("--storage-root", type=Path, metavar="PATH", help="Set the media and runtime data root")
    parser.add_argument("--model-root", type=Path, metavar="PATH", help=argparse.SUPPRESS)
    parser.add_argument(
        "--model-mount", type=Path, metavar="PATH",
        help="Search this optional mounted directory and link configured weights into the model root",
    )
    parser.add_argument(
        "--download-models", choices=("required", "all"),
        help="Download missing configured weights, including optional weights with 'all'",
    )
    parser.add_argument(
        "--model-source", choices=("huggingface", "modelscope"),
        help="Model download hub (default huggingface)",
    )
    parser.add_argument("--tela-bin", metavar="PATH", help="Set a local Tela executable or PATH command")
    tela = parser.add_mutually_exclusive_group()
    tela.add_argument("--install-tela", action="store_true", help="Install Tela or add a separate version if the existing CLI is incompatible")
    tela.add_argument("--skip-tela", action="store_true", help="Skip automatic Tela downloads")
    parser.add_argument("--tela-version", metavar="VERSION", help="Use a specific Tela release (default: latest)")
    parser.add_argument("--tela-install-dir", type=Path, metavar="PATH", help="Set the separate Tela prefix (default tools/tela)")
    parser.add_argument("--host", metavar="HOST", help="Set the listener (default 127.0.0.1)")
    parser.add_argument("--port", type=port_number, metavar="PORT", help="Set the port (default 8766)")
    parser.add_argument("--environment", choices=("development", "test", "production"), help="Set the service environment")
    parser.add_argument("--show-key", action="store_true", help="Explicitly print the effective API key after success")
    parser.add_argument(
        "--non-interactive", action="store_true", help="Skip prompts and suppress automatic display of a new key",
    )
    args = parser.parse_args()
    project_model_root = Path(__file__).resolve().parents[2] / "model"
    if args.model_root is not None and args.model_root.expanduser().resolve() != project_model_root.resolve():
        parser.error("model root is fixed to the project model/ directory; use --model-mount for external weights")
    tela_options = args.tela_version is not None or args.tela_install_dir is not None
    if (args.skip_tela and tela_options) or (tela_options and not (args.gpu or args.install_tela)):
        parser.error("--tela-version and --tela-install-dir require automatic installation (--gpu or --install-tela)")
    if args.tela_bin is not None and (tela_options or args.install_tela):
        parser.error("--tela-bin selects an existing executable and cannot be combined with explicit installation options")
    if args.tela_version is not None:
        import re

        if not re.fullmatch(r"v?\d{1,4}\.\d{1,4}\.\d{1,4}", args.tela_version):
            parser.error("--tela-version must be a numeric release, for example v0.5.24")
        args.tela_version = args.tela_version.removeprefix("v")
    if args.check and (
        args.start or args.show_key or args.install_tela or tela_options
        or args.download_models is not None or args.model_source is not None
        or any(value is not None for value in config_flags(args))
    ):
        parser.error("--check cannot start the server, show a key, or set configuration")
    return args


def config_flags(args: argparse.Namespace) -> tuple[object, ...]:
    return (args.storage_root, args.model_root, args.model_mount, args.tela_bin, args.host, args.port, args.environment)


def stage(message: str) -> None:
    print(f"==> {message}", flush=True)


def choose_model_download(args: argparse.Namespace) -> list[str]:
    """Resolve interactive choices before installing the selected hub SDK."""
    if args.check:
        return []
    scope = args.download_models
    if scope is None and not args.non_interactive and sys.stdin.isatty() and sys.stdout.isatty():
        try:
            choice = input("Download missing model weights? [required/all/skip] (skip): ").strip().lower()
        except EOFError:
            choice = ""
        if choice not in {"", "skip", "required", "all"}:
            raise OpsError("Choose required, all, or skip.")
        scope = choice if choice in {"required", "all"} else None
    if scope is None:
        return []
    source = args.model_source
    if source is None and not args.non_interactive and sys.stdin.isatty() and sys.stdout.isatty():
        try:
            choice = input("Model hub [huggingface/modelscope] (huggingface): ").strip().lower()
        except EOFError:
            choice = ""
        if choice not in {"", "huggingface", "modelscope"}:
            raise OpsError("Choose huggingface or modelscope.")
        source = choice or None
    source = source or "huggingface"
    args.download_models, args.model_source = scope, source
    return ["--download-models", scope, "--model-source", source]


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
    extras = [name for name in ("gpu", "face", "dev") if getattr(args, name)]
    if args.download_models:
        extras.append(args.model_source or "huggingface")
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
            return subprocess.call([str(PYTHON), "-B", "-m", "app.ops.install_runtime", *sys.argv[1:]])
        if not Path("app/engines/tela/models/catalog.py").is_file():
            raise OpsError("The checkout is missing the Tela model adapters. Use the complete server source tree.")

        from app.storage.maintenance import StorageLock

        lock = StorageLock(Path("runtime/installer"))
        if not lock.acquire():
            raise OpsError("Another DramaForge-Server installation is in progress.")
        try:
            download_args = choose_model_download(args)
            prepare_environment(args)
            return subprocess.call([
                str(PYTHON), "-m", "app.ops.install_runtime", *sys.argv[1:], *download_args,
            ])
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
