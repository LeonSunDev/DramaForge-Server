from __future__ import annotations

import asyncio
import json
import os
import platform
import shutil
import sqlite3
import subprocess
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from app.config.settings import Settings
from app.engines.base import EngineExecutionError
from app.engines.tela.capabilities import doctor
from app.engines.tela.command_builder import find_executable
from app.engines.tela.models.catalog import load_model_profiles, model_dependencies
from app.engines.tela.models.h3_image import H3_FLAGS, H3ImageModel
from app.engines.tela.models.h3_video import KEYFRAMES, VIDEO_FLAGS, VideoCase
from app.gpu.monitor import GpuMonitor


def hide_api_key(value: Any, key: str) -> Any:
    if not key:
        return value
    if isinstance(value, str):
        return value.replace(key, "[redacted]")
    if isinstance(value, dict):
        return {hide_api_key(name, key): hide_api_key(item, key) for name, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [hide_api_key(item, key) for item in value]
    return value


def write_report(path: Path, report: dict[str, Any], *, api_key: str = "") -> None:
    report = hide_api_key(report, api_key)
    payload = json.dumps(report, ensure_ascii=False, indent=2, default=str, allow_nan=False) + "\n"
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8") as stream:
        stream.write(payload)


def host_info(root: Path) -> dict[str, Any]:
    system = platform.system()
    distribution = None
    memory: dict[str, int] = {}
    if system == "Linux":
        try:
            release = platform.freedesktop_os_release()
            distribution = {key: release.get(key) for key in ("ID", "VERSION_ID", "PRETTY_NAME")}
        except OSError:
            pass
        try:
            for line in Path("/proc/meminfo").read_text().splitlines():
                key, _, data = line.partition(":")
                if key in {"MemTotal", "MemAvailable"}:
                    memory[key] = int(data.split()[0]) * 1024
        except (OSError, ValueError, IndexError):
            pass
    elif system == "Darwin":
        try:
            result = subprocess.run(
                ["/usr/sbin/sysctl", "-n", "hw.memsize"], timeout=2, capture_output=True, check=True,
            )
            memory["MemTotal"] = int(result.stdout)
        except (OSError, subprocess.SubprocessError, ValueError):
            pass
    disk = shutil.disk_usage(next(path for path in (root.absolute(), *root.absolute().parents) if path.exists()))
    return {
        "os": system, "distribution": distribution, "kernel": platform.release(), "arch": platform.machine(),
        "python": platform.python_version(), "sqlite": sqlite3.sqlite_version,
        "memory_total_bytes": memory.get("MemTotal"), "memory_available_bytes": memory.get("MemAvailable"),
        "storage_free_bytes": disk.free, "storage_total_bytes": disk.total,
    }


def tool_details(binary: str) -> tuple[str, str] | None:
    found = shutil.which(binary)
    if found is None:
        return None
    try:
        result = subprocess.run([found, "-version"], capture_output=True, text=True, check=False, timeout=3)
    except (OSError, UnicodeError, subprocess.SubprocessError):
        return None
    if result.returncode != 0:
        return None
    output = result.stdout or result.stderr
    version_line = next((line.strip() for line in output.splitlines() if line.strip()), "version output unavailable")
    return found, version_line


def tool_version(binary: str) -> str | None:
    details = tool_details(binary)
    if details is None:
        return None
    words = details[1].split(maxsplit=3)
    return " ".join(words[:3]) if len(words) >= 3 and words[1] == "version" else None


def flag_matrix(observed: set[str]) -> dict[str, dict[str, bool]]:
    flags = H3_FLAGS | VIDEO_FLAGS | {
        "--device", "--ref", "--first-frame", "--last-frame", "--steps", "--knots", "--prompt-neg",
        "--shots", "--guides", "--ram-budget", "--spill-dir",
    }
    return {
        flag: {"observed": flag in observed,
               "required_by_some_adapter": flag not in {"--device", "--shots", "--guides", "--ram-budget", "--spill-dir"}}
        for flag in sorted(flags)
    }


async def diagnostic_report(config: Settings, monitor: GpuMonitor) -> dict[str, Any]:
    from app.ops.database import current_revision, database_path, expected_heads

    report = await doctor(config.tela, monitor, secrets=(
        config.api_key, config.database_url, config.tela_url, str(config.storage_root.resolve()),
        str(Path.home()), *(str(path) for path in config.tela.model_allowed_roots),
    ))
    info, ffmpeg, ffprobe = await asyncio.gather(
        asyncio.to_thread(host_info, config.storage_root),
        asyncio.to_thread(tool_version, config.ffmpeg_binary), asyncio.to_thread(tool_version, config.ffprobe_binary),
    )
    try:
        executable = find_executable(config.tela.executable).resolve().name
    except EngineExecutionError:
        executable = None
    # Preserve the compatibility result and diagnostic buckets, omitting raw help
    # text. The operator can read unsanitized help locally in the terminal.
    for row in report.get("probes", {}).values():
        row.pop("text", None)
    observed = set(report["render_flags_observed"])
    models = await asyncio.to_thread(load_model_profiles, config.tela.models_file)
    model_rows = []
    for model in models.values():
        files = await asyncio.to_thread(model_dependencies, config.tela, model)
        if isinstance(model, H3ImageModel):
            optional_flags = ({"--ram-budget"} if model.settings.ram_budget != "auto" else set()) | (
                {"--spill-dir"} if model.settings.spill_dir is not None else set()
            )
            flags = {
                "text_to_image": sorted((H3_FLAGS | optional_flags) - observed),
                "image_to_image": sorted((H3_FLAGS | {"--ref"} | optional_flags) - observed),
                "multi_reference_image": sorted((H3_FLAGS | {"--ref"} | optional_flags) - observed),
            }
        else:
            optional_flags = ({"--ram-budget"} if model.ram_budget != "auto" else set()) | (
                {"--spill-dir"} if model.spill_dir is not None else set()
            )
            flags = {}
            for mode in model.modes:
                base_case = VideoCase(
                    mode=mode, audio_mode=model.defaults.audio_mode,
                    image_references=int(mode == "reference_to_video"),
                )
                flags[mode] = sorted((model.flags(base_case) | optional_flags) - observed)
                if any(KEYFRAMES[mode]) and (model.limits.max_image_references or model.limits.max_video_references):
                    mixed_case = VideoCase(
                        mode=mode, audio_mode=model.defaults.audio_mode,
                        image_references=int(model.limits.max_image_references > 0),
                        video_references=int(model.limits.max_image_references == 0),
                    )
                    flags[f"{mode}_with_references"] = sorted((model.flags(mixed_case) | optional_flags) - observed)
        model_rows.append({
            "model_id": model.id, "family": model.family, "enabled": model.enabled,
            "configured_quantization": (model.settings.quant if isinstance(model, H3ImageModel) else model.quant).model_dump(),
            "dependencies": {label: path is not None for label, path in files.items()},
            "missing_flags_by_mode": flags, "runtime_validation": "unverified_by_diagnostic",
        })
    try:
        revision = await asyncio.to_thread(current_revision, database_path(config))
        schema: dict[str, Any] = {"installed": sorted(revision.revisions), "expected": sorted(expected_heads())}
    except (OSError, ValueError, RuntimeError, sqlite3.Error):
        schema = {"status": "read_unavailable"}
    return {
        **report, "kind": "read_only_diagnostic", "observed_at": datetime.now(UTC),
        "host": info, "tools": {"ffmpeg": ffmpeg, "ffprobe": ffprobe}, "database": schema,
        "resolved_executable_name": executable, "cli_flags": flag_matrix(observed), "models": model_rows,
    }
