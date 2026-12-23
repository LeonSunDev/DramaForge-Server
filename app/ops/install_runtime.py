"""Finish installation with the project dependencies available."""

from __future__ import annotations

import argparse
import asyncio
import sqlite3
import sys
import tempfile
from pathlib import Path
from typing import TYPE_CHECKING, Any

import yaml
from sqlalchemy.exc import SQLAlchemyError

from app.engines.base import EngineExecutionError
from app.gpu.monitor import NvmlMonitor
from app.ops import OpsError
from app.ops.__main__ import doctor
from app.ops.install import arguments, stage

if TYPE_CHECKING:
    from app.config.settings import Settings
    from app.ops.service import Instance, Runtime


def save_diagnostics(config: Settings, runtime: Runtime, report: dict[str, Any]) -> Path:
    from app.ops.tela_diagnostics import write_report

    directory = runtime.directory / "diagnostics"
    directory.mkdir(mode=0o700, exist_ok=True)
    if directory.is_symlink() or directory.stat().st_mode & 0o022:
        raise OpsError("Use an operator-controlled runtime/diagnostics directory.")
    run_directory = Path(tempfile.mkdtemp(prefix="install-", dir=directory))
    path = run_directory / "tela-capabilities.json"
    write_report(path, report, api_key=config.api_key)
    return path


def ensure_ready(config: Settings, runtime: Runtime) -> Instance:
    from app.ops.service import start, status

    with runtime.operation():
        already_running = runtime.running()
        if not already_running:
            start(config, runtime, background=True, migrate=False, timeout=30)
        if status(runtime) != 0:
            raise OpsError("Service health or readiness check failed. Review scripts/status.sh and service logs.")
        state = runtime.read()
        if state is None:
            raise OpsError("Service process metadata is unavailable after the readiness check.")
        if already_running:
            print("PASS Existing service is healthy and ready; reusing it.")
        return state


def capacity(value: int | None) -> str:
    return "Not Available" if value is None else f"{value / 1024**3:.2f} GiB"


def summary(
    config: Settings,
    runtime: Runtime,
    args: argparse.Namespace,
    created_key: bool,
    report: dict[str, Any],
    report_path: Path,
    revision: str,
    state: Instance | None,
) -> None:
    from app.engines.tela.command_builder import find_executable
    from app.ops.install_config import configuration_file
    from app.ops.service import Instance

    host = report["host"]
    configured = Instance(0, "", "stopped", config.host, config.port, False)
    address = state.address if state else configured.address
    storage_device = runtime.root.stat().st_dev
    system_volume = storage_device == Path("/").stat().st_dev
    try:
        executable = str(find_executable(config.tela.executable))
    except EngineExecutionError:
        executable = "Not Available"
    gpu_lines = {
        f"GPU {device['id']}": (
            f"{device['name'] or 'Not Available'} / {device['uuid'] or 'Not Available'} / "
            f"VRAM {capacity(device['free_bytes'])} free of {capacity(device['total_bytes'])} / "
            f"driver {device['driver_version'] or 'Not Available'}"
        )
        for device in report["gpu"]["devices"]
    } or {"GPU / driver": "Not Available"}
    lines = {
        "Installation status": "SUCCESS",
        "Project directory": str(Path.cwd()),
        "Environment": config.environment,
        "Platform": f"{host['os']} {host['arch']}",
        "Python / SQLite": f"{host['python']} / {host['sqlite']}",
        "FFmpeg": report["tools"]["ffmpeg"] or "Not Available",
        "ffprobe": report["tools"]["ffprobe"] or "Not Available",
        **gpu_lines,
        "System RAM": capacity(host["memory_total_bytes"]),
        "Disk available": f"{capacity(host['storage_free_bytes'])} of {capacity(host['storage_total_bytes'])}",
        "Storage filesystem": f"device {storage_device}" + (" (shared with /)" if system_volume else ""),
        "Tela executable": executable,
        "Tela version": report["version"] or "Not Verified",
        "Inference status": "Not Verified by installer" if config.tela.enabled else "Disabled",
        "Database revision": revision,
        "Storage directory": str(runtime.root),
        "Model directory": str(config.tela.model_root),
        "Configuration file": str(configuration_file().resolve()),
        "Models file": str(config.tela.models_file.resolve()) if config.tela.models_file else "Not Configured",
        "Log directory": str(runtime.log.parent),
        "Diagnostics report": str(report_path),
        "API address (ready)" if state else "API address (configured)": address,
        "Swagger UI": f"{address}/docs",
        "Health check": f"{address}/health",
    }
    print("\nDramaForge-Server Installation Summary")
    for name, value in lines.items():
        print(f"{name:25} {str(value).replace(config.api_key, '[redacted]')}")
    interactive = sys.stdin.isatty() and sys.stdout.isatty() and not args.non_interactive
    if args.show_key or (interactive and created_key):
        print(f"{'API key':25} {config.api_key}")
        print("Store this key securely.")
    else:
        print(f"{'API key':25} [hidden] (use --show-key to display)")
    print(
        "\nStart:   bash scripts/start.sh --background"
        "\nStatus:  bash scripts/status.sh"
        "\nStop:    bash scripts/stop.sh"
        "\nRestart: bash scripts/restart.sh --background",
        flush=True,
    )


def install(args: argparse.Namespace) -> None:
    from app.ops.database import (
        current_revision,
        database_path,
        expected_heads,
        make_storage,
        upgrade_database,
    )
    from app.ops.install_config import initialize
    from app.ops.service import Runtime
    from app.ops.tela_diagnostics import diagnostic_report

    stage("Initializing configuration and checking media tools")
    config, created_key = initialize(args)
    if not config.tela.model_root.is_dir():
        print("WARN Model root does not exist. Configure an existing directory before GPU inference.")
    if config.tela.models_file is None:
        print("WARN Set tela.models_file or DF_TELA__MODELS_FILE to ./models.yaml to use the local profiles.")

    stage("Preparing storage")
    make_storage(config)
    runtime = Runtime(config)

    stage("Checking the database and applying migrations")
    with runtime.operation():
        current = current_revision(database_path(config))
        target = expected_heads()
        print(f"Database revision {current.describe()}; Alembic head {', '.join(sorted(target))}", flush=True)
        if current.revisions != target and runtime.running():
            raise OpsError("An active service needs to be stopped before migration. Run scripts/stop.sh and retry.")
        revision = upgrade_database(config)

    stage("Running environment and Tela diagnostics")
    if doctor(config) != 0:
        raise OpsError("Environment diagnostics found required checks that failed.")
    report = asyncio.run(diagnostic_report(config, NvmlMonitor(config.gpu.monitor_interval_seconds)))
    report_path = save_diagnostics(config, runtime, report)
    if report["version"] is None:
        print(f"WARN Tela version unavailable ({report['reason']}). Base service installation can continue.")
    print(f"PASS Diagnostics report written to {report_path}", flush=True)

    state = None
    if args.start:
        stage("Checking background service health and readiness")
        state = ensure_ready(config, runtime)
    summary(config, runtime, args, created_key, report, report_path, revision.describe(), state)


def run() -> int:
    try:
        install(arguments())
        return 0
    except OpsError as exc:
        print(f"FAIL {exc}", file=sys.stderr)
    except KeyboardInterrupt:
        return 130
    except (TypeError, ValueError, SQLAlchemyError, yaml.YAMLError):
        print("FAIL Invalid configuration. Check the YAML files, DF_* settings, and model profiles.", file=sys.stderr)
    except (OSError, RuntimeError, sqlite3.Error) as exc:
        print(f"FAIL Installation could not complete ({type(exc).__name__}). Check storage paths and permissions.",
              file=sys.stderr)
    return 1


if __name__ == "__main__":
    raise SystemExit(run())
