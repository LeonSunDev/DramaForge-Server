from __future__ import annotations

import asyncio
import json
import logging
import os
from collections.abc import Mapping
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from app.config.settings import TelaSettings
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
from app.gpu.monitor import GpuMonitor
from app.gpu.resources import ResourceRequest

# These tables only acquire entries after the target executable and model
# operation have been verified. They are intentionally empty in Phase 2.1.
VERIFIED_OPERATIONS: dict[str, VerifiedOperation] = {}
SERVER_CHECKPOINTS: dict[str, Path] = {}
logger = logging.getLogger(__name__)


def record_execution(context: ExecutionContext, result: CliResult) -> None:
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
        }, stream)


class TelaCliEngine:
    name = "tela"
    supports_cancellation = True
    preserve_attempt_logs = True
    uses_tela_artifacts = True

    def __init__(
        self, config: TelaSettings, monitor: GpuMonitor,
        operations: Mapping[str, VerifiedOperation],
        models: Mapping[str, Path], *, secrets: tuple[str, ...] = (),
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
        self._attempts: dict[str, CliExecution] = {}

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

    async def _device_idle(self, gpu_uuid: str, *, after: datetime | None = None) -> bool:
        snapshot = await self.monitor.snapshot(fresh=True)
        if not snapshot.nvml_available:
            return False
        age = (datetime.now(UTC) - snapshot.collected_at).total_seconds()
        if not 0 <= age <= 5 or (after is not None and snapshot.collected_at < after):
            return False
        return any(device.uuid == gpu_uuid and device.processes == () for device in snapshot.devices)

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
        if not await self._device_idle(context.gpu_uuid):
            raise EngineExecutionError("TELA_GPU_BUSY", "The allocated GPU is occupied or its state is unknown")
        await context.verify_execution()
        if context.cancel_event.is_set():
            raise ExecutionCancelled

        async def started(pid: int, group: int) -> None:
            try:
                await context.report_progress(None, f"tela_cli_started pid={pid} pgid={group}")
            except Exception:
                context.cancel_event.set()
                raise

        execution = self.executor_for(context).start(
            command, logs, cancellation=context.cancel_event, on_start=started,
            secrets=(
                *self.secrets, str(self.config.model_root), str(command.cwd),
                str(context.working_directory), command.argv[0],
            ),
        )
        self._attempts[context.attempt_id] = execution
        result = await execution.wait()
        await self._record(context, result)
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
    async def _record(context: ExecutionContext, result: CliResult) -> None:
        try:
            await asyncio.to_thread(record_execution, context, result)
        except (OSError, EngineExecutionError):
            logger.warning("Could not record Tela execution for attempt %s", context.attempt_id)
