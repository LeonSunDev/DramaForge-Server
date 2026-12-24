from __future__ import annotations

import asyncio
import json
import logging
import os
from collections.abc import Mapping
from datetime import UTC, datetime
from decimal import Decimal
from pathlib import Path
from typing import Any

from app.config.settings import GpuSettings, TelaSettings
from app.engines.base import (
    EngineExecutionError,
    EngineResult,
    ExecutionCancelled,
    ExecutionContext,
)
from app.engines.tela.command_builder import (
    CliCommand,
    CommandBuilder,
    VerifiedOperation,
    contained,
    find_executable,
)
from app.engines.tela.executor import CliExecution, CliExecutor, CliResult
from app.engines.tela.progress import sampling_progress
from app.gpu.budgets import parse_vram_budget_mb, suggest_vram_budget
from app.gpu.monitor import GpuDevice, GpuMonitor
from app.gpu.resources import ResourceRequest

# These tables only acquire entries after the target executable and model
# operation have been verified. They are intentionally empty in Phase 2.1.
VERIFIED_OPERATIONS: dict[str, VerifiedOperation] = {}
SERVER_CHECKPOINTS: dict[str, Path] = {}
logger = logging.getLogger(__name__)


def record_execution(
    context: ExecutionContext, result: CliResult, performance: dict[str, Any] | None = None,
) -> None:
    logs = contained(context.working_directory, context.working_directory / "logs")
    record = logs / "tela-execution.json"
    try:
        fd = os.open(record, os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW | os.O_WRONLY, 0o600)
    except FileExistsError:
        return
    with os.fdopen(fd, "w", encoding="utf-8") as stream:
        json.dump({
            "job_id": context.job_id, "attempt_id": context.attempt_id,
            "worker_id": context.worker_id, "lease_id": context.gpu_lease_id,
            "state": result.error_code or ("canceled" if result.cancel_requested else "exited"),
            "process_id": result.process_id, "process_group_id": result.process_group_id,
            "exit_code": result.exit_code, "started_at": result.started_at.isoformat(),
            "finished_at": result.finished_at.isoformat(), "duration_seconds": result.duration_seconds, "startup_seconds": result.startup_seconds,
            "timed_out": result.timed_out, "cancel_requested": result.cancel_requested,
            "termination_confirmed": result.termination_confirmed, "log_truncated": result.log_truncated,
            "performance": performance or {},
        }, stream)


class TelaCliEngine:
    name = "tela"
    supports_cancellation = True
    preserve_attempt_logs = True
    uses_tela_artifacts = True

    def __init__(
        self, config: TelaSettings, monitor: GpuMonitor,
        operations: Mapping[str, VerifiedOperation],
        models: Mapping[str, Path], *, secrets: tuple[str, ...] = (), gpu_settings: GpuSettings | None = None,
    ) -> None:
        self.config = config
        self.monitor = monitor
        self.builder = CommandBuilder(config, operations, models)
        self.executor = CliExecutor(
            timeout=config.execution_timeout_seconds, grace=config.termination_grace_seconds,
            log_limit=config.log_buffer_bytes,
        )
        self.runner_timeout_seconds = config.execution_timeout_seconds + config.termination_grace_seconds + 20
        self.release_timeout_seconds = config.termination_grace_seconds + 8
        self.secrets = secrets
        self.gpu_settings = gpu_settings or GpuSettings()
        self._attempts: dict[str, CliExecution] = {}

    async def _sample_during_execution(self, gpu_uuid: str, stop: asyncio.Event) -> list[dict[str, int | None]]:
        samples: list[dict[str, int | None]] = []
        while not stop.is_set() and len(samples) < 7200:
            snapshot = await self.monitor.snapshot(fresh=True)
            device = next((item for item in snapshot.devices if item.uuid == gpu_uuid), None)
            if device is not None:
                samples.append({
                    "used_bytes": device.used_bytes,
                    "free_bytes": device.free_bytes,
                    "utilization_percent": device.utilization_percent,
                })
            try:
                await asyncio.wait_for(stop.wait(), timeout=0.5)
            except TimeoutError:
                pass
        return samples

    def capabilities(self) -> dict[str, Any]:
        return {"mode": "cli", "requires_gpu": True, "supports_cancellation": True}

    def can_schedule(self) -> bool:
        if not self.config.enabled or not self.builder.operations or not self.builder.models:
            return False
        try:
            find_executable(self.config.executable)
        except EngineExecutionError:
            return False
        return True

    def resource_request(self, model_config: dict[str, Any]) -> ResourceRequest:
        return ResourceRequest(
            requires_gpu=True, exclusive_gpu=True, resource_type="tela_cli",
            required_vram_mb=model_config.get("required_vram_mb"),
        )

    async def validate(self, task_type: str, parameters: dict[str, Any]) -> None:
        if not self.config.enabled:
            raise EngineExecutionError("TELA_NOT_CONFIGURED", "Tela CLI is disabled")
        find_executable(self.config.executable)
        self.builder.validate(task_type, parameters)

    async def prepare(self, context: ExecutionContext) -> None:
        for directory in ("output", "logs"):
            (context.working_directory / directory).mkdir(mode=0o700, exist_ok=True)

    async def _device_idle(
        self, gpu_uuid: str, *, after: datetime | None = None, minimum_free_vram_mb: int = 0,
    ) -> bool:
        snapshot = await self.monitor.snapshot(fresh=True)
        if not snapshot.nvml_available:
            return False
        age = (datetime.now(UTC) - snapshot.collected_at).total_seconds()
        if not 0 <= age <= 5 or (after is not None and snapshot.collected_at < after):
            return False
        return any(
            device.uuid == gpu_uuid and device.processes == () and device.free_bytes is not None
            and device.free_bytes >= minimum_free_vram_mb * 1024 * 1024
            for device in snapshot.devices
        )

    def required_vram_mb(self, model_config: dict[str, Any], device: GpuDevice | None = None) -> int:
        configured = model_config.get("required_vram_mb")
        if isinstance(configured, int):
            return configured
        profile = model_config.get("settings")
        budget = profile.get("vram_budget", "auto") if isinstance(profile, dict) else model_config.get("vram_budget", "auto")
        if budget != "auto":
            return parse_vram_budget_mb(budget) or 0
        if device is None:
            return 0
        suggestion = suggest_vram_budget(
            device.total_bytes, device.free_bytes, minimum_reserve_mb=self.gpu_settings.min_free_vram_mb,
        )
        return suggestion.budget_mb or 0

    def executor_for(self, context: ExecutionContext) -> CliExecutor:
        return self.executor

    def verify_command(self, context: ExecutionContext, command: CliCommand) -> None:
        """Hook for local acceptance to check the actual built command."""

    async def execute(self, context: ExecutionContext) -> EngineResult:
        if not context.gpu_lease_id or not context.gpu_uuid or context.verify_execution is None:
            raise EngineExecutionError("TELA_GPU_LEASE_REQUIRED", "Tela process launch requires a live GPU lease")
        command = self.builder.build(context.job_type, context)
        self.verify_command(context, command)
        logs = contained(context.working_directory, context.working_directory / "logs")
        budget_sample = await self.monitor.snapshot(fresh=True)
        selected_device = next((device for device in budget_sample.devices if device.uuid == context.gpu_uuid), None)
        minimum_free_mb = self.gpu_settings.min_free_vram_mb + self.required_vram_mb(
            context.model_config, selected_device,
        )
        if not await self._device_idle(context.gpu_uuid, minimum_free_vram_mb=minimum_free_mb):
            raise EngineExecutionError(
                "TELA_GPU_BUSY",
                "The allocated GPU is occupied, its state is unknown, or free VRAM is below the configured budget",
            )
        await context.verify_execution()
        if context.cancel_event.is_set():
            raise ExecutionCancelled

        steps = context.parameters.get("steps")
        latest_progress: float | None = None
        progress_changed = asyncio.Event()

        def on_line(line: str) -> None:
            nonlocal latest_progress
            if type(steps) is not int:
                return
            value = sampling_progress(line, steps)
            if value is not None:
                # Reserve 1.0 for a completed and published job.
                value = min(value, 0.99)
                if latest_progress is None or value > latest_progress:
                    latest_progress = value
                    progress_changed.set()

        async def publish_progress() -> None:
            last = -1.0
            next_update = 0.0
            loop = asyncio.get_running_loop()
            try:
                while True:
                    await progress_changed.wait()
                    delay = next_update - loop.time()
                    if delay > 0:
                        await asyncio.sleep(delay)
                    progress_changed.clear()
                    value = latest_progress
                    if value is not None and value > last:
                        await context.report_progress(value, "tela_sampling")
                        last = value
                        next_update = loop.time() + 1
            except Exception:
                logger.exception("Could not publish Tela progress for job %s", context.job_id)
                context.cancel_event.set()

        async def started(pid: int, group: int) -> None:
            try:
                if latest_progress is None:
                    await context.report_progress(None, f"tela_cli_started pid={pid} pgid={group}")
            except Exception:
                context.cancel_event.set()
                raise

        execution = self.executor_for(context).start(
            command, logs, cancellation=context.cancel_event, on_start=started, on_line=on_line,
            secrets=(
                *self.secrets, str(self.config.model_root), str(command.cwd),
                str(context.working_directory), command.argv[0],
            ),
        )
        self._attempts[context.attempt_id] = execution
        progress_task = asyncio.create_task(publish_progress())
        stop_sampling = asyncio.Event()
        sampler = asyncio.create_task(self._sample_during_execution(context.gpu_uuid, stop_sampling))
        try:
            result = await execution.wait()
        except BaseException:
            stop_sampling.set()
            await sampler
            raise
        finally:
            progress_task.cancel()
            await asyncio.gather(progress_task, return_exceptions=True)
        stop_sampling.set()
        samples = await sampler
        used_values = [sample["used_bytes"] for sample in samples if sample["used_bytes"] is not None]
        utilization_values = [sample["utilization_percent"] for sample in samples
                              if sample["utilization_percent"] is not None]
        rate = self.gpu_settings.rental_hourly_rate
        estimate = None
        if rate is not None:
            estimate = str((rate * Decimal(str(result.duration_seconds)) / Decimal(3600)).quantize(Decimal("0.0001")))
        performance = {
            "gpu_used_bytes_sampled_peak": max(used_values, default=None),
            "gpu_utilization_peak_percent": max(utilization_values, default=None),
            "gpu_samples": len(samples), "estimated_gpu_cost": estimate,
            "cost_currency": self.gpu_settings.rental_currency if estimate is not None else None,
            "rental_hourly_rate": str(rate) if rate is not None else None,
        }
        await self._record(context, result, performance)
        if result.error_code:
            raise EngineExecutionError(result.error_code, result.error_message or "Tela execution failed")
        if result.cancel_requested or context.cancel_event.is_set():
            raise ExecutionCancelled
        if not result.output_files:
            raise EngineExecutionError("TELA_OUTPUT_MISSING", "Tela did not declare any outputs")
        output = []
        for path in result.output_files:
            if not path.exists() and not path.is_symlink():
                raise EngineExecutionError("TELA_OUTPUT_MISSING", "Expected Tela output was not created")
            try:
                verified = contained(context.working_directory / "output", path)
                info = verified.stat()
                if not verified.is_file() or info.st_nlink != 1 or info.st_size == 0:
                    raise ValueError
            except (EngineExecutionError, OSError, ValueError) as exc:
                raise EngineExecutionError("TELA_OUTPUT_INVALID", "Expected Tela output is not a valid staged file") from exc
            output.append(verified)
        model_settings = context.model_config.get("settings")
        budget = model_settings.get("vram_budget") if isinstance(model_settings, dict) else context.model_config.get("vram_budget")
        quantization = model_settings.get("quant") if isinstance(model_settings, dict) else context.model_config.get("quant")
        return EngineResult(output, {
            "executor": self.name,
            "exit_code": result.exit_code,
            "process_id": result.process_id,
            "process_group_id": result.process_group_id,
            "started_at": result.started_at.isoformat(),
            "finished_at": result.finished_at.isoformat(),
            "duration_seconds": result.duration_seconds, "startup_seconds": result.startup_seconds,
            "lease_id": context.gpu_lease_id,
            "log_truncated": result.log_truncated,
            "quantization": quantization,
            "vram_budget": budget,
            "performance": {
                **performance,
            },
        })

    async def cancel(self, context: ExecutionContext) -> None:
        execution = self._attempts.get(context.attempt_id)
        if execution is not None:
            execution.stop()
        context.cancel_event.set()

    async def release(self, context: ExecutionContext) -> bool:
        if context.gpu_release_confirmed is not None:
            return context.gpu_release_confirmed
        context.gpu_release_confirmed = False
        execution = self._attempts.pop(context.attempt_id, None)
        if execution is None:
            context.gpu_release_confirmed = True
            return True
        try:
            result = await execution.wait()
        except EngineExecutionError as exc:
            context.gpu_release_confirmed = exc.code == "TELA_PROCESS_START_FAILED"
            return context.gpu_release_confirmed
        await self._record(context, result)
        if not result.termination_confirmed:
            return False
        if result.process_id is None:
            context.gpu_release_confirmed = True
            return True
        context.gpu_release_confirmed = context.gpu_uuid is not None and await self._device_idle(
            context.gpu_uuid, after=result.finished_at
        )
        return context.gpu_release_confirmed

    @staticmethod
    async def _record(
        context: ExecutionContext, result: CliResult, performance: dict[str, Any] | None = None,
    ) -> None:
        try:
            await asyncio.to_thread(record_execution, context, result, performance)
        except (OSError, EngineExecutionError):
            logger.warning("Could not record Tela execution for attempt %s", context.attempt_id)
