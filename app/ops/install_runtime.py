"""Finish installation with the project dependencies available."""

from __future__ import annotations

import argparse
import asyncio
import os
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


def persist_tela_executable(config: Settings, executable: Path) -> Settings:
    """Store a confirmed path in .env while retaining unrelated operator values."""
    from dotenv.parser import parse_stream

    from app.config.settings import load_settings
    from app.engines.tela.command_builder import find_executable

    path = str(executable.absolute())
    if any(character in path for character in ("\n", "\r", "\x00")) or "${" in path:
        raise OpsError("Tela executable path cannot be represented safely in .env.")
    try:
        configured = find_executable(config.tela.executable)
    except EngineExecutionError:
        configured = None
    if config.tela.enabled and config.tela.executable != "tela" and configured is not None:
        if configured == executable:
            return config
        print("INFO Tela is enabled; preserving its configured executable.")
        return config
    for name in ("DF_TELA__EXECUTABLE", "DF_TELA"):
        if name in os.environ and name.upper() == "DF_TELA__EXECUTABLE":
            try:
                effective = find_executable(os.environ[name])
            except EngineExecutionError:
                effective = None
            if effective != executable:
                raise OpsError(
                    f"Exported {name} overrides the selected Tela path. Unset it or point it to {path}, then retry."
                )
        elif name in os.environ and configured != executable:
            raise OpsError(f"Exported {name} overrides the selected Tela path. Update or unset it, then retry.")

    env_path = Path(".env")
    if env_path.is_symlink() or (env_path.exists() and not env_path.is_file()):
        raise OpsError(".env must remain a regular file to store the confirmed Tela executable path.")
    current = env_path.read_text(encoding="utf-8") if env_path.exists() else ""
    from io import StringIO

    from dotenv import dotenv_values

    bindings = list(parse_stream(StringIO(current)))
    existing = dotenv_values(env_path).get("DF_TELA__EXECUTABLE") if env_path.exists() else None
    if existing and existing == path:
        return config
    assignment = f"DF_TELA__EXECUTABLE='{path.replace(chr(92), chr(92) * 2).replace(chr(39), chr(92) + chr(39))}'\n"
    matches = [binding for binding in bindings if (binding.key or "").upper() == "DF_TELA__EXECUTABLE"]
    if matches:
        content = "".join(
            assignment if (binding.key or "").upper() == "DF_TELA__EXECUTABLE" else binding.original.string
            for binding in bindings
        )
    else:
        content = current + ("" if not current or current.endswith("\n") else "\n") + assignment
    draft: Path | None = None
    try:
        fd, raw = tempfile.mkstemp(prefix=".env.tela-", dir=Path.cwd())
        draft = Path(raw)
        with os.fdopen(fd, "w", encoding="utf-8") as stream:
            stream.write(content)
        draft.chmod(0o600)
        if env_path.exists():
            os.replace(draft, env_path)
        else:
            os.link(draft, env_path)
            draft.unlink()
    except OSError as exc:
        if draft is not None:
            draft.unlink(missing_ok=True)
        raise OpsError(f"Could not save the confirmed Tela executable path ({type(exc).__name__}).") from None
    return load_settings()


def allow_model_mount(config: Settings, mount: Path, model_root: Path) -> Settings:
    """Persist the project model root and the trusted external mount."""
    import json
    from io import StringIO

    from dotenv.parser import parse_stream

    mount = mount.resolve(strict=True)
    if mount == Path("/") or any(ord(char) < 32 for char in str(mount)) or "${" in str(mount):
        raise OpsError("Choose a dedicated model directory with a path safe for .env.")
    extra = () if mount == model_root.resolve() else (mount,)
    roots = tuple(dict.fromkeys((*config.tela.model_allowed_roots, *extra)))
    env_path = Path(".env")
    if env_path.is_symlink() or not env_path.is_file():
        raise OpsError(".env must be a regular file to register a model mount.")
    current = env_path.read_text(encoding="utf-8")
    bindings = list(parse_stream(StringIO(current)))
    value = json.dumps([str(root) for root in roots], ensure_ascii=False)
    values = {"DF_TELA__MODEL_ROOT": "model", "DF_TELA__MODEL_ALLOWED_ROOTS": value}
    assignments = {
        key: f"{key}='{entry.replace(chr(92), chr(92) * 2).replace(chr(39), chr(92) + chr(39))}'\n"
        for key, entry in values.items()
    }
    seen = {((binding.key or "").upper()) for binding in bindings}
    content = "".join(assignments.get((binding.key or "").upper(), binding.original.string) for binding in bindings)
    for key, assignment in assignments.items():
        if key not in seen:
            content += ("" if not content or content.endswith("\n") else "\n") + assignment
    fd, raw = tempfile.mkstemp(prefix=".env.models-", dir=Path.cwd())
    temporary = Path(raw)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as stream:
            stream.write(content)
            stream.flush()
            os.fsync(stream.fileno())
        temporary.chmod(0o600)
        os.replace(temporary, env_path)
    except OSError:
        temporary.unlink(missing_ok=True)
        raise
    # The installer and a service started by --start must see the same roots.
    os.environ.update(values)
    return config.model_copy(update={"tela": config.tela.model_copy(update={
        "model_root": model_root, "model_allowed_roots": roots,
    })})


def configure_model_mount(config: Settings, args: argparse.Namespace) -> Settings:
    from app.ops.model_mount import (
        link_mounted_models,
        normalize_legacy_model_paths,
        prepare_model_directory,
    )

    mount = args.model_mount
    if mount is None and not args.non_interactive and sys.stdin.isatty() and sys.stdout.isatty():
        try:
            entered = input("Existing model mount path (press Enter to skip): ").strip()
        except EOFError:
            entered = ""
        if entered:
            mount = Path(entered)
    if mount is None:
        print("INFO No model mount provided; skipping model links.", flush=True)
        return config
    try:
        mount = mount.expanduser().resolve(strict=True)
        if not mount.is_dir():
            raise NotADirectoryError(mount)
        model_root = Path(__file__).resolve().parents[2] / "model"
        # Changing the root alone leaves relative profile paths and their
        # fingerprints unchanged. Path migrations are checked separately.
        backup = normalize_legacy_model_paths(config.tela.models_file)
        if backup:
            print(f"INFO Normalized model paths; original config backed up to {backup}.", flush=True)
        link_backup = prepare_model_directory(model_root)
        if link_backup:
            print(f"INFO Previous model symlink preserved at {link_backup}.", flush=True)
        config = allow_model_mount(config, mount, model_root)
        result = link_mounted_models(mount, model_root, config.tela.models_file)
    except (OSError, RuntimeError, OpsError) as exc:
        detail = str(exc) if isinstance(exc, OpsError) else type(exc).__name__
        print(f"WARN Could not link model mount ({detail}); continuing installation.", flush=True)
        return config
    print(f"PASS Project model root: {config.tela.model_root} (source: {mount})", flush=True)
    for label in result.linked:
        print(f"PASS Linked model/{label}", flush=True)
    for label in result.already_present:
        print(f"PASS Model already present: {label}", flush=True)
    for label in result.discovered_loras:
        print(f"INFO H3 LoRA catalog: {label}", flush=True)
    for label in result.missing:
        print(f"WARN Model not found in mount: {label}", flush=True)
    for detail in (*result.conflicts, *result.ambiguous, *result.scan_errors):
        print(f"WARN Model mount: {detail}", flush=True)
    return config


def summary(
    config: Settings,
    runtime: Runtime,
    args: argparse.Namespace,
    created_key: bool,
    report: dict[str, Any],
    report_path: Path,
    revision: str,
    state: Instance | None,
    tela: Any,
) -> None:
    from app.engines.tela.command_builder import find_executable
    from app.gpu.budgets import format_suggestion, suggest_vram_budget
    from app.ops.install_config import configuration_file
    from app.ops.service import Instance

    host = report["host"]
    configured = Instance(0, "", "stopped", config.host, config.port, False)
    address = state.address if state else configured.address
    storage_device = runtime.root.stat().st_dev
    system_volume = storage_device == Path("/").stat().st_dev
    try:
        active_executable = str(find_executable(config.tela.executable))
    except EngineExecutionError:
        active_executable = "Not Available"
    executable = str(tela.executable) if tela.executable is not None else active_executable
    gpu_name = tela.gpu or (report["gpu"]["devices"][0]["name"] if report["gpu"]["devices"] else "Not Available")
    driver = tela.driver or (report["gpu"]["devices"][0]["driver_version"] if report["gpu"]["devices"] else None)
    gpu_lines = {
        f"GPU {device['id']}": (
            f"{device['name'] or 'Not Available'} / {device['uuid'] or 'Not Available'} / "
            f"{device.get('architecture') or 'architecture unavailable'} / "
            f"compute {device.get('compute_capability') or 'unavailable'} / "
            f"VRAM {capacity(device['free_bytes'])} free of {capacity(device['total_bytes'])} / "
            f"driver {device['driver_version'] or 'Not Available'}"
        )
        for device in report["gpu"]["devices"]
    } or {"GPU / driver": "Not Available"}
    def budget_line(device: dict[str, Any]) -> str:
        suggestion = suggest_vram_budget(
            device.get("total_bytes"), device.get("free_bytes"),
            minimum_reserve_mb=config.gpu.min_free_vram_mb,
        )
        return (
            f"{format_suggestion(suggestion)} (reserve {suggestion.reserve_mb} MiB; initial suggestion; "
            "free VRAM is rechecked before each task)"
        )

    budget_lines = {f"GPU {device['id']} VRAM budget": budget_line(device) for device in report["gpu"]["devices"]}
    lines = {
        "Installation status": "SUCCESS",
        "Project directory": str(Path.cwd()),
        "Environment": config.environment,
        "Platform": f"{host['os']} {host['arch']}",
        "Python / SQLite": f"{host['python']} / {host['sqlite']}",
        "FFmpeg": report["tools"]["ffmpeg"] or "Not Available",
        "ffprobe": report["tools"]["ffprobe"] or "Not Available",
        **gpu_lines,
        **budget_lines,
        "System RAM": f"{capacity(host['memory_available_bytes'])} available of {capacity(host['memory_total_bytes'])}",
        "Low-VRAM setup": "Set a profile budget; INT4 needs matching local weights; no weights are downloaded.",
        "Disk available": f"{capacity(host['storage_free_bytes'])} of {capacity(host['storage_total_bytes'])}",
        "Storage filesystem": f"device {storage_device}" + (" (shared with /)" if system_volume else ""),
        "Tela Installation": tela.installation,
        "Tela Version": tela.version or report["version"] or "Not Verified",
        "Tela Executable": executable,
        "Configured Tela executable": active_executable,
        "Tela Compatibility": tela.compatibility,
        "GPU": gpu_name,
        "NVIDIA Driver": driver or "Not Available",
        "Model Root": str(config.tela.model_root),
        "Tela Engine Enabled": config.tela.enabled,
        "Inference Status": "Not tracked",
        "Database revision": revision,
        "Storage directory": str(runtime.root),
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
    from app.config.settings import load_settings
    from app.ops.database import (
        current_revision,
        database_path,
        expected_heads,
        make_storage,
        upgrade_database,
    )
    from app.ops.ffmpeg_install import ensure_ffmpeg
    from app.ops.install_config import initialize
    from app.ops.service import Runtime
    from app.ops.tela_diagnostics import diagnostic_report
    from app.ops.tela_install import select as select_tela

    if args.tela_bin is not None:
        # An explicit path must fail before creating any configuration if it is
        # missing, incompatible, or unable to answer the required CLI probes.
        try:
            select_tela(load_settings(), args)
        except OpsError:
            print(f"{'Tela Installation':25} Failed", file=sys.stderr)
            raise
    stage("Checking FFmpeg and ffprobe")
    ensure_ffmpeg(load_settings(), stage)
    stage("Initializing configuration and checking media tools")
    config, created_key = initialize(args)
    stage("Checking optional model mount")
    config = configure_model_mount(config, args)
    if args.download_models:
        from app.ops.model_download import download_missing

        stage("Downloading missing model weights")
        download_missing(
            Path(__file__).resolve().parents[2] / "model",
            config.tela.models_file, args.download_models, args.model_source or "huggingface",
        )
    stage("Detecting and validating Tela CLI")
    try:
        tela = select_tela(config, args)
        if tela.executable is not None:
            config = persist_tela_executable(config, tela.executable)
    except OpsError:
        print(f"{'Tela Installation':25} Failed", file=sys.stderr)
        raise
    if tela.executable is not None:
        print(f"PASS Tela {tela.version} {tela.installation.lower()} at {tela.executable}", flush=True)
    elif tela.reason:
        print(f"NOT VERIFIED Tela: {tela.reason}", flush=True)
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
    report["tela_installation"] = {
        "status": tela.installation, "version": tela.version,
        "executable": str(tela.executable) if tela.executable is not None else None,
        "compatibility": tela.compatibility, "source": tela.source,
        "reason": tela.reason, "nvidia_driver": tela.driver, "gpu": tela.gpu,
    }
    report_path = save_diagnostics(config, runtime, report)
    if report["version"] is None:
        print(f"WARN Tela version unavailable ({report['reason']}). Base service installation can continue.")
    print(f"PASS Diagnostics report written to {report_path}", flush=True)

    state = None
    if args.start:
        stage("Checking background service health and readiness")
        state = ensure_ready(config, runtime)
    summary(config, runtime, args, created_key, report, report_path, revision.describe(), state, tela)


def check(args: argparse.Namespace) -> int:
    from app.config.settings import load_settings
    from app.ops.__main__ import doctor
    from app.ops.tela_install import select as select_tela

    config = load_settings()
    tela = select_tela(config, args, read_only=True)
    print("==> Read-only environment diagnostics", flush=True)
    result = doctor(config)
    print(f"Tela Installation       {tela.installation}")
    print(f"Tela Version            {tela.version or 'Not Verified'}")
    print(f"Tela Executable         {tela.executable or 'Not Available'}")
    print(f"Tela Compatibility      {tela.compatibility}")
    if tela.reason:
        print(f"Tela Diagnostic         {tela.reason}")
    return result


def run() -> int:
    try:
        args = arguments()
        if args.check:
            return check(args)
        install(args)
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
