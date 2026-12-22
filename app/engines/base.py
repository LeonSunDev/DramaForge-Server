from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol

from PIL import Image

from app.gpu.resources import ResourceRequest
from app.media.video_output import VideoOutput


class EngineExecutionError(RuntimeError):
    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code


class ExecutionCancelled(Exception):
    pass


ProgressReporter = Callable[[float | None, str | None], Awaitable[None]]


@dataclass
class ExecutionContext:
    job_id: str
    attempt_id: str
    model_id: str
    model_config: dict[str, Any]
    working_directory: Path
    input_paths: list[Path]
    parameters: dict[str, Any]
    cancel_event: asyncio.Event
    report_progress: ProgressReporter
    gpu_uuid: str | None = None
    gpu_index: int | None = None
    gpu_lease_id: str | None = None
    job_type: str = ""
    worker_id: str = ""
    verify_execution: Callable[[], Awaitable[None]] | None = None
    gpu_release_confirmed: bool | None = None


@dataclass(frozen=True)
class OutputDerivation:
    source_asset_id: str
    kind: str


@dataclass(frozen=True)
class ImageOutput:
    """Contract for a single static PNG at the requested size."""

    width: int
    height: int


@dataclass(frozen=True)
class EngineResult:
    output_files: list[Path]
    metadata: dict[str, Any]
    derivations: dict[Path, OutputDerivation] = field(default_factory=dict)
    image_output: ImageOutput | None = None
    video_output: VideoOutput | None = None


class InferenceEngine(Protocol):
    name: str
    supports_cancellation: bool

    def capabilities(self) -> dict[str, Any]: ...

    def resource_request(self, model_config: dict[str, Any]) -> ResourceRequest: ...

    async def validate(self, task_type: str, parameters: dict[str, Any]) -> None: ...

    async def prepare(self, context: ExecutionContext) -> None: ...

    async def execute(self, context: ExecutionContext) -> EngineResult: ...

    async def cancel(self, context: ExecutionContext) -> None: ...

    async def release(self, context: ExecutionContext) -> bool | None:
        """GPU engines return True only after all local and external GPU work has stopped."""
        ...


class MockEngine:
    """Test executor that performs cancellable work and writes a valid PNG."""

    name = "mock"
    supports_cancellation = True

    def capabilities(self) -> dict[str, Any]:
        return {"requires_gpu": False, "supports_cancellation": True, "test_only": True}

    def resource_request(self, model_config: dict[str, Any]) -> ResourceRequest:
        return ResourceRequest()

    async def validate(self, task_type: str, parameters: dict[str, Any]) -> None:
        if not task_type:
            raise EngineExecutionError("INVALID_TASK", "Task type is required")
        steps = parameters.get("mock_steps", 3)
        delay = parameters.get("mock_delay_seconds", 0.01)
        if not isinstance(steps, int) or not 1 <= steps <= 1000:
            raise EngineExecutionError("INVALID_PARAMETERS", "mock_steps must be an integer from 1 to 1000")
        if not isinstance(delay, (int, float)) or not 0 <= delay <= 5:
            raise EngineExecutionError("INVALID_PARAMETERS", "mock_delay_seconds must be between 0 and 5")

    async def prepare(self, context: ExecutionContext) -> None:
        (context.working_directory / "input").mkdir(parents=True, exist_ok=True)
        (context.working_directory / "output").mkdir(parents=True, exist_ok=True)
        (context.working_directory / "logs").mkdir(parents=True, exist_ok=True)

    async def execute(self, context: ExecutionContext) -> EngineResult:
        steps = int(context.parameters.get("mock_steps", 3))
        delay = float(context.parameters.get("mock_delay_seconds", 0.01))
        for step in range(steps):
            if context.cancel_event.is_set():
                raise ExecutionCancelled
            if delay > 0:
                try:
                    await asyncio.wait_for(context.cancel_event.wait(), timeout=delay)
                except TimeoutError:
                    pass
                else:
                    raise ExecutionCancelled
            else:
                await asyncio.sleep(0)
            await context.report_progress(
                (step + 1) / steps * 0.8,
                "mock_execution" if step == 0 else None,
            )
        if context.cancel_event.is_set():
            raise ExecutionCancelled
        if context.parameters.get("mock_fail") is True:
            raise EngineExecutionError("MOCK_FAILURE", "Mock task was configured to fail")
        color = context.parameters.get("mock_color", "#376fd0")
        if not isinstance(color, str):
            raise EngineExecutionError("INVALID_PARAMETERS", "mock_color must be a color string")
        output = context.working_directory / "output" / "mock-result.png"
        try:
            Image.new("RGB", (64, 64), color).save(output, format="PNG")
        except (OSError, ValueError) as exc:
            raise EngineExecutionError("MOCK_OUTPUT_FAILED", "Could not create mock output image") from exc
        await context.report_progress(1.0, "output_ready")
        return EngineResult([output], {"executor": self.name, "format": "png"})

    async def cancel(self, context: ExecutionContext) -> None:
        context.cancel_event.set()

    async def release(self, context: ExecutionContext) -> None:
        return None


class EngineRegistry:
    def __init__(self) -> None:
        self._engines: dict[str, InferenceEngine] = {}

    def register(self, engine: InferenceEngine) -> None:
        self._engines[engine.name] = engine

    def get(self, name: str) -> InferenceEngine:
        try:
            return self._engines[name]
        except KeyError as exc:
            raise LookupError(f"Inference engine '{name}' is unavailable") from exc

    def names(self) -> list[str]:
        return list(self._engines)
