import argparse
import os
import sqlite3
import sys
from dataclasses import asdict
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from shutil import disk_usage
from typing import TYPE_CHECKING

from app.ops import OpsError

if TYPE_CHECKING:
    from app.config.settings import Settings

RUNTIME_PACKAGES = (
    "fastapi", "uvicorn", "pydantic", "pydantic-settings", "sqlalchemy", "aiosqlite",
    "httpx", "python-multipart", "PyYAML", "alembic", "Pillow",
)

def check_timeout(value: str) -> float:
    seconds = float(value)
    if not 0 < seconds <= 3600:
        raise argparse.ArgumentTypeError("Timeout must be greater than zero and at most 3600 seconds")
    return seconds


def arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="DramaForge-Server local deployment")
    actions = parser.add_subparsers(dest="action", required=True)
    for name in ("start", "restart"):
        action = actions.add_parser(name)
        mode = action.add_mutually_exclusive_group()
        mode.add_argument("--foreground", action="store_true")
        mode.add_argument("--background", action="store_true")
        action.add_argument("--migrate", action="store_true", help="Upgrade under the storage lock with backup")
        action.add_argument("--ready-timeout", type=check_timeout, default=30)
        if name == "restart":
            action.add_argument("--stop-timeout", type=check_timeout, default=30)
    stop = actions.add_parser("stop")
    stop.add_argument("--timeout", type=check_timeout, default=30)
    stop.add_argument("--force", action="store_true", help="Allow forced self-termination after timeout")
    for name in ("init", "status", "doctor"):
        actions.add_parser(name)
    migrate = actions.add_parser("migrate")
    migrate.add_argument("command", choices=["current", "head", "upgrade"], nargs="?", default="current")
    backup = actions.add_parser("backup")
    backup.add_argument("--directory", type=Path)
    child = actions.add_parser("_serve", help=argparse.SUPPRESS)
    child.add_argument("token")
    child.add_argument("--background", action="store_true")
    return parser.parse_args()


def doctor(config: "Settings") -> int:
    from app.gpu.monitor import devices
    from app.ops.database import current_revision, database_path, expected_heads

    failures = 0

    def check(level: str, subject: str, detail: str) -> None:
        nonlocal failures
        if level == "FAIL":
            failures += 1
        print(f"{level:12} {subject}: {detail}")

    check("PASS" if sys.version_info >= (3, 11) else "FAIL", "Python", sys.version.split()[0])
    check("PASS" if sys.prefix != sys.base_prefix else "WARN", "Virtual environment", sys.prefix)
    check("PASS" if sqlite3.sqlite_version_info >= (3, 35) else "FAIL", "SQLite", sqlite3.sqlite_version)
    for package in RUNTIME_PACKAGES:
        try:
            check("PASS", package, version(package))
        except PackageNotFoundError:
            check("FAIL", package, "not installed")
    try:
        config.validate_service_key()
        check("PASS", "Configuration", f"{config.environment}; listen {config.host}:{config.port}")
    except ValueError:
        check("FAIL", "Configuration", "Invalid or placeholder API key")
    from app.ops.ffmpeg_install import probe_tool

    for label, binary in (("FFmpeg", config.ffmpeg_binary), ("ffprobe", config.ffprobe_binary)):
        result = probe_tool(binary)
        detail = f"{result[0]} ({result[1]})" if result else f"{binary}: missing or failed -version check"
        check("PASS" if result else "FAIL", label, detail)
    heads = expected_heads()
    try:
        revision = current_revision(database_path(config))
        level = "PASS" if revision.revisions == heads else "FAIL" if revision.has_schema else "WARN"
        check(level, "SQLite / Alembic", f"{revision.describe()} (head {', '.join(sorted(heads))})")
    except (sqlite3.Error, ValueError, RuntimeError):
        check("FAIL", "SQLite / Alembic", "Could not read configured database or revisions")

    root = config.storage_root.resolve()
    for path in (root / "assets", root / "temp", root / "jobs",
                 config.gpu.lock_directory or (root / "runtime" / "gpu-locks")):
        if path.is_symlink() or (path.exists() and (not path.is_dir() or not os.access(path, os.W_OK | os.X_OK))):
            check("FAIL", "Storage directory", f"{path} is invalid or not writable")
        else:
            check("PASS" if path.exists() else "WARN", "Storage directory", str(path))
    probe = next(path for path in (root, *root.parents) if path.exists())
    usage = disk_usage(probe)
    check(
        "WARN" if usage.free < config.min_free_bytes else "PASS",
        "Storage capacity", f"{usage.free} bytes free / {usage.total} bytes total",
    )
    sample = devices()
    if sample.nvml_available and sample.devices:
        check("PASS", "NVML", f"{len(sample.devices)} device(s) at {sample.collected_at.isoformat()}")
        for device in sample.devices:
            print(asdict(device))
        check("NOT VERIFIED", "GPU inference", "No deployed inference engine exercised")
    else:
        check("WARN", "NVML", f"{sample.reason or 'No devices'}; GPU inference unavailable")
    from app.engines.tela.capabilities import installation_status
    tela = installation_status(config.tela)
    check("NOT VERIFIED", "Tela CLI", f"{tela['reason']}; run scripts/tela-doctor.sh for help/version")
    return 1 if failures else 0


def main(args: argparse.Namespace) -> int:
    from app.config.settings import settings
    from app.ops.database import (
        backup_database,
        current_revision,
        database_path,
        expected_heads,
        make_storage,
        upgrade_database,
    )
    from app.ops.service import Runtime, serve, start, status, stop

    if args.action == "init":
        settings.validate_service_key()
        make_storage(settings)
    elif args.action == "doctor":
        return doctor(settings)
    elif args.action == "migrate":
        if args.command == "head":
            print("Alembic head", ", ".join(sorted(expected_heads())))
        elif args.command == "current":
            print("Database revision", current_revision(database_path(settings)).describe())
        else:
            upgrade_database(settings)
    elif args.action == "backup":
        print(f"Verified SQLite backup {backup_database(settings, args.directory)}")
    elif args.action == "_serve":
        return serve(settings, args.token, args.background)
    else:
        runtime = Runtime(settings)
        if args.action == "status":
            return status(runtime)
        if args.action == "stop" and not runtime.directory.exists():
            print("Service is not running")
            return 0
        with runtime.operation():
            if args.action == "stop":
                stop(runtime, timeout=args.timeout, force=args.force)
                return 0
            if args.action == "restart":
                stop(runtime, timeout=args.stop_timeout, force=False)
            child = start(
                settings, runtime, background=args.background, migrate=args.migrate,
                timeout=args.ready_timeout,
            )
        if not args.background:
            try:
                return child.wait()
            except KeyboardInterrupt:
                with runtime.operation():
                    stop(runtime, timeout=30, force=False)
                return 0
    return 0


def run() -> int:
    try:
        args = arguments()
        if args.action == "doctor":
            missing = []
            for package in RUNTIME_PACKAGES:
                try:
                    version(package)
                except PackageNotFoundError:
                    missing.append(package)
            if missing:
                print(f"FAIL Missing runtime packages: {', '.join(missing)}", file=sys.stderr)
                return 1
        return main(args)
    except OpsError as exc:
        print(f"FAIL {exc}", file=sys.stderr)
    except (TypeError, ValueError):
        print("FAIL Invalid configuration or API key. Check YAML and DF_* settings", file=sys.stderr)
    except KeyboardInterrupt:
        return 130
    except (ImportError, OSError, RuntimeError, sqlite3.Error) as exc:
        print(f"FAIL Operation could not complete ({type(exc).__name__}). Check configuration and permissions", file=sys.stderr)
    return 1


if __name__ == "__main__":
    raise SystemExit(run())
