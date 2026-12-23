from __future__ import annotations

import asyncio
import re
import tempfile
from dataclasses import asdict
from pathlib import Path
from typing import Any

from app.config.settings import TelaSettings
from app.engines.base import EngineExecutionError
from app.engines.tela.command_builder import CliCommand, child_environment, find_executable
from app.engines.tela.executor import CliExecutor
from app.gpu.monitor import GpuMonitor

RENDER_FEATURES = (
    "image", "video", "reference_image", "multiple_references", "first_last_frames",
    "canvas", "mask", "facefix", "seedvr2", "checkpoint", "lora", "quantization",
    "vram_budget", "seed", "steps", "output_path", "progress", "batch", "model_reuse",
)


def installation_status(config: TelaSettings) -> dict[str, Any]:
    status: dict[str, Any] = {
        "mode": "cli", "enabled": config.enabled, "available": False,
        "model_root_present": config.model_root.is_dir(), "runtime_inference": "unverified",
        "operation_mapping": "not_adapted",
    }
    try:
        find_executable(config.executable)
    except EngineExecutionError as exc:
        status.update({"status": "unavailable", "reason": exc.code})
    else:
        status.update({
            "status": "unverified" if config.enabled else "disabled",
            "reason": "TELA_CAPABILITY_UNVERIFIED" if config.enabled else "TELA_NOT_CONFIGURED",
        })
    return status


def _mentions_command(help_text: str, command: str) -> bool:
    return bool(re.search(rf"(?m)^\[(?:stdout|stderr)\]\s*{command}(?:\s|$)", help_text))


async def probe_cli(
    config: TelaSettings, *, secrets: tuple[str, ...] = (),
) -> dict[str, Any]:
    status = installation_status(config)
    report: dict[str, Any] = {
        **status, "version": None, "probes": {}, "render_flags_observed": [],
        "capabilities": dict.fromkeys(RENDER_FEATURES, "unverified"),
    }
    if status["status"] == "unavailable":
        return report
    try:
        executable = find_executable(config.executable)
    except EngineExecutionError as exc:
        report.update({"status": "unavailable", "reason": exc.code})
        return report
    executor = CliExecutor(
        timeout=config.capability_probe_timeout_seconds, grace=min(config.termination_grace_seconds, 2),
        log_limit=min(config.log_buffer_bytes, 65536),
    )
    with tempfile.TemporaryDirectory(prefix="dramaforge-tela-probe-") as directory:
        root = Path(directory)
        cwd = config.working_directory or root
        if not cwd.is_dir():
            report["reason"] = "TELA_NOT_CONFIGURED"
            return report

        async def probe(name: str, args: tuple[str, ...]) -> str:
            logs = root / name
            logs.mkdir(mode=0o700)
            config_secrets = (*secrets, str(config.model_root), str(executable), str(cwd))
            child = executor.start(
                CliCommand((str(executable), *args), cwd, child_environment(executable)),
                logs, secrets=config_secrets,
            )
            result = await child.wait()
            ok = result.exit_code == 0 and result.error_code is None
            report["probes"][name] = {
                "ok": ok, "exit_code": result.exit_code, "error_code": result.error_code,
                "text": result.captured_log, "truncated": result.log_truncated,
            }
            return result.captured_log if ok else ""

        help_text = await probe("help", ("--help",))
        raw_version = await probe("version", ("--version",))
        match = re.search(
            r"(?im)^\[(?:stdout|stderr)\]\s*(?:(?:sfumato\s+)?tela\s+(?:version\s+)?)?v?(\d+\.\d+\.\d+)\b",
            raw_version,
        )
        if match is not None:
            report["version"] = match.group(1)
        for command in ("render", "doctor"):
            # `render --help` is a safe direct probe and does not require a
            # particular top-level help layout (which has changed upstream).
            if command == "render" or _mentions_command(help_text, command):
                detail = await probe(f"{command}_help", (command, "--help"))
                if command == "render":
                    report["render_flags_observed"] = sorted(set(re.findall(r"(?<![\w-])(?:--[a-z][a-z0-9-]*|-o)\b", detail)))
            else:
                report["probes"][f"{command}_help"] = {"ok": False, "status": "command_not_advertised"}
    return report


async def observe_legacy_server() -> bool | None:
    try:
        process = await asyncio.create_subprocess_exec(
            "/bin/ps", "-axo", "comm=,args=", stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.DEVNULL,
        )
    except OSError:
        return None
    try:
        output, _ = await asyncio.wait_for(process.communicate(), timeout=2)
    except TimeoutError:
        if process.returncode is None:
            process.kill()
        await process.wait()
        return None
    if process.returncode:
        return None
    return any(
        re.match(rb"\s*(?:\S*/)?tela\s+(?:\S*/)?tela\s+serve(?:\s|$)", line)
        for line in output.splitlines()
    )


async def doctor(config: TelaSettings, monitor: GpuMonitor, *, secrets: tuple[str, ...]) -> dict[str, Any]:
    report = await probe_cli(config, secrets=secrets)
    gpu = await monitor.snapshot()
    report["gpu"] = {
        "available": gpu.nvml_available and bool(gpu.devices),
        "nvml_available": gpu.nvml_available,
        "reason": gpu.reason,
        "devices": [asdict(device) for device in gpu.devices],
    }
    report["legacy_tela_serve_observed"] = await observe_legacy_server()
    return report
