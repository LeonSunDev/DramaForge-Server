from __future__ import annotations

import asyncio
import logging
import os
import shutil
import socket
import uuid
from dataclasses import dataclass
from pathlib import Path

import anyio
from sqlalchemy.exc import OperationalError
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.database import Asset
from app.engines.base import (
    EngineExecutionError,
    EngineRegistry,
    ExecutionCancelled,
    ExecutionContext,
    InferenceEngine,
)
from app.gpu.manager import GpuAllocation, GpuManager, wait_until_retry
from app.gpu.resources import ResourceRequest
from app.media.validator import MediaValidationError
from app.tasks.service import ClaimLost, JobClaim, JobConflict, JobService

logger = logging.getLogger(__name__)


class CancellationUnsupported(JobConflict):
    pass


@dataclass
class ActiveExecution:
    claim: JobClaim
    cancel_event: asyncio.Event
    engine: InferenceEngine | None = None
    context: ExecutionContext | None = None
    shutdown_requested: bool = False
    executor_started: bool = False
    gpu: GpuAllocation | None = None
    gpu_heartbeat: asyncio.Task[None] | None = None
    gpu_lost: bool = False


class JobRunner:
    """One-process persistent scheduler with one active executor."""

    def __init__(
        self,
        sessions: async_sessionmaker[AsyncSession],
        engines: EngineRegistry,
        storage_root: Path,
        *,
        poll_interval: float = 0.1,
        execution_timeout: float = 900,
        heartbeat_interval: float = 5,
        worker_id: str | None = None,
        gpu_manager: GpuManager | None = None,
    ) -> None:
        self.sessions = sessions
        self.service = JobService(sessions)
        self.engines = engines
        self.storage_root = storage_root.resolve()
        self.poll_interval = poll_interval
        self.execution_timeout = execution_timeout
        self.heartbeat_interval = heartbeat_interval
        self.worker_id = worker_id or f"{socket.gethostname()}:{os.getpid()}:{uuid.uuid4()}"
        self.gpu_manager = gpu_manager
        self._stopping = asyncio.Event()
        self._dispatch_lock = asyncio.Lock()
        self._task: asyncio.Task[None] | None = None
        self.active: ActiveExecution | None = None

    @property
    def task(self) -> asyncio.Task[None] | None:
        return self._task

    def start(self) -> None:
        if self._task is not None and not self._task.done():
            raise RuntimeError("The persistent job scheduler is already running")
        self._stopping = asyncio.Event()
        self._task = asyncio.create_task(self._run(), name="dramaforge-job-scheduler")

    async def stop(self, timeout: float) -> None:
        task = self._task
        if task is None:
            return
        self._stopping.set()
        active = self.active
        if active is not None:
            active.shutdown_requested = True
            active.cancel_event.set()
        try:
            await asyncio.wait_for(asyncio.shield(task), timeout=timeout)
        except TimeoutError:
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)
        finally:
            if task.done():
                self._task = None

    async def cancel(self, job_id: str) -> str:
        async with self._dispatch_lock:
            return await self._request_cancel(job_id)

    async def _request_cancel(self, job_id: str) -> str:
        active = self.active
        if active is None or active.claim.job_id != job_id:
            return await self.service.request_cancel(job_id)
        engine = active.engine
        if active.executor_started and engine is not None and not engine.supports_cancellation:
            raise CancellationUnsupported(
                f"Engine '{engine.name}' does not support active cancellation"
            )
        status = await self.service.request_cancel(job_id, active.claim)
        active.cancel_event.set()
        if active.executor_started and active.context is not None and engine is not None:
            await engine.cancel(active.context)
        return status

    async def _claim(self) -> ActiveExecution | None:
        async with self._dispatch_lock:
            if self._stopping.is_set():
                return None
            claim = await self.service.claim_next(self.worker_id, engine_ids=self.engines.names())
            if claim is None:
                return None
            active = ActiveExecution(claim=claim, cancel_event=asyncio.Event())
            self.active = active
            return active

    async def _run(self) -> None:
        try:
            while not self._stopping.is_set():
                try:
                    active = await self._claim()
                except OperationalError:
                    logger.exception("could not claim a queued job")
                    active = None
                if active is None:
                    try:
                        await asyncio.wait_for(self._stopping.wait(), timeout=self.poll_interval)
                    except TimeoutError:
                        pass
                    continue
                try:
                    if self._stopping.is_set():
                        active.shutdown_requested = True
                        active.cancel_event.set()
                    await self._execute(active)
                finally:
                    if active.gpu is not None:
                        active.gpu.lock.close()
                    if active.gpu_heartbeat is not None:
                        active.gpu_heartbeat.cancel()
                        await asyncio.gather(active.gpu_heartbeat, return_exceptions=True)
                    self.active = None
        except asyncio.CancelledError:
            raise
        except Exception:
            logger.exception("job scheduler loop stopped unexpectedly")
            raise

    async def _input_paths(self, claim: JobClaim, directory: Path) -> list[Path]:
        asset_root = self.storage_root / "assets"
        inputs: list[tuple[Path, Path]] = []
        async with self.sessions() as session:
            for asset_id in claim.input_asset_ids:
                asset = await session.get(Asset, asset_id)
                if asset is None:
                    raise FileNotFoundError(f"Input asset {asset_id} disappeared")
                path = Path(asset.path)
                resolved = path.resolve(strict=True)
                if path.absolute() != resolved or asset_root not in resolved.parents or not resolved.is_file():
                    raise ValueError(f"Input asset {asset_id} is outside managed storage")
                suffix = Path(asset.filename).suffix[:16]
                if getattr(self.engines.get(claim.engine_id), "uses_tela_artifacts", False):
                    suffix = {
                        "image/png": ".png", "image/jpeg": ".jpg", "image/webp": ".webp",
                        "video/mp4": ".mp4", "video/webm": ".webm", "video/x-matroska": ".mkv",
                        "audio/wav": ".wav", "audio/mpeg": ".mp3", "audio/mp4": ".m4a",
                        "audio/flac": ".flac", "audio/aac": ".aac",
                    }.get(
                        asset.media_type, suffix,
                    )
                target = directory / f"{len(inputs)}{suffix}"
                inputs.append((resolved, target))
        for source, target in inputs:
            await anyio.to_thread.run_sync(shutil.copyfile, source, target)
        return [target for _, target in inputs]

    def _attempt_directory(self, claim: JobClaim) -> Path:
        if claim.job_id in {".", ".."} or Path(claim.job_id).name != claim.job_id:
            raise ValueError("Job ID cannot be used as a directory name")
        jobs_root = self.storage_root / "jobs"
        jobs_root.mkdir(parents=True, exist_ok=True)
        if jobs_root.is_symlink() or jobs_root.resolve().parent != self.storage_root:
            raise ValueError("Job work directory is unsafe")
        job_dir = jobs_root / claim.job_id
        if job_dir.is_symlink():
            raise ValueError("Job work directory cannot be a symbolic link")
        job_dir.mkdir(exist_ok=True)
        attempt_dir = job_dir / claim.attempt_id
        attempt_dir.mkdir(exist_ok=False)
        return attempt_dir

    async def _heartbeat(self, active: ActiveExecution) -> None:
        while not active.cancel_event.is_set():
            await asyncio.sleep(self.heartbeat_interval)
            if active.cancel_event.is_set():
                return
            if not await self.service.heartbeat(active.claim):
                active.cancel_event.set()
                if active.executor_started and active.context is not None and active.engine is not None and active.engine.supports_cancellation:
                    await active.engine.cancel(active.context)
                return

    async def _acquire_gpu(self, active: ActiveExecution, request: ResourceRequest) -> None:
        manager = self.gpu_manager
        if manager is None or not request.exclusive_gpu:
            raise EngineExecutionError("GPU_POLICY_UNAVAILABLE", "Exclusive GPU scheduling is required")
        await self.service.transition(
            active.claim, "waiting_gpu", expected={"preparing"}, message="Waiting for an exclusive GPU"
        )
        reason = "GPU_UNAVAILABLE"
        last_reason = None
        try:
            async with asyncio.timeout(manager.config.acquisition_timeout_seconds):
                while not active.cancel_event.is_set():
                    allocation, reason = await manager.try_acquire(active.claim, request, self.worker_id)
                    if allocation is not None:
                        active.gpu = allocation
                        active.gpu_heartbeat = asyncio.create_task(
                            self._gpu_heartbeat(active, manager, allocation),
                            name=f"gpu-heartbeat-{active.claim.attempt_id}",
                        )
                        return
                    if reason == "CLAIM_LOST":
                        raise ClaimLost(reason)
                    if reason != last_reason:
                        await self.service.report_progress(active.claim, None, reason)
                        last_reason = reason
                    await wait_until_retry(active.cancel_event, manager.config.monitor_interval_seconds)
                raise ExecutionCancelled
        except TimeoutError as exc:
            raise EngineExecutionError("GPU_ACQUISITION_TIMEOUT", f"GPU wait timed out: {reason}") from exc

    async def _gpu_heartbeat(
        self, active: ActiveExecution, manager: GpuManager, allocation: GpuAllocation
    ) -> None:
        while True:
            await asyncio.sleep(manager.config.lease_heartbeat_seconds)
            try:
                if await manager.leases.heartbeat(allocation.owner):
                    continue
            except Exception:
                logger.exception("could not renew GPU lease %s", allocation.owner.lease_id)
            active.gpu_lost = True
            active.cancel_event.set()
            if active.executor_started and active.engine and active.context and active.engine.supports_cancellation:
                await active.engine.cancel(active.context)
            return

    async def _finish_gpu(self, active: ActiveExecution, *, confirmed: bool) -> bool:
        allocation = active.gpu
        manager = self.gpu_manager
        if allocation is None or manager is None:
            return True
        try:
            if active.gpu_heartbeat is not None:
                active.gpu_heartbeat.cancel()
                await asyncio.gather(active.gpu_heartbeat, return_exceptions=True)
            return await manager.finish(allocation, confirmed=confirmed)
        finally:
            allocation.lock.close()
            active.gpu = None

    async def _verify_gpu(self, active: ActiveExecution) -> None:
        if active.gpu is None or self.gpu_manager is None:
            return
        if not await self.gpu_manager.leases.heartbeat(active.gpu.owner):
            active.gpu_lost = True
            raise ClaimLost("GPU lease is no longer current")

    async def _execute(self, active: ActiveExecution) -> None:
        claim = active.claim
        working_directory: Path | None = None
        heartbeat: asyncio.Task[None] | None = None
        context: ExecutionContext | None = None
        executor: InferenceEngine | None = None
        released = False
        release_attempted = False
        failure: tuple[str, str] | None = None
        forced_stop = False

        async def report(progress: float | None, stage: str | None) -> None:
            await self.service.report_progress(claim, progress, stage)

        async def verify_execution() -> None:
            if active.cancel_event.is_set():
                raise ExecutionCancelled
            if not await self.service.owns_running_job(claim):
                raise ClaimLost("Execution ownership changed before process launch")
            await self._verify_gpu(active)

        try:
            executor = self.engines.get(claim.engine_id)
            active.engine = executor
            working_directory = self._attempt_directory(claim)
            inputs = working_directory / "input"
            inputs.mkdir()
            heartbeat = asyncio.create_task(self._heartbeat(active), name=f"heartbeat-{claim.attempt_id}")
            await executor.validate(claim.job_type, claim.parameters)
            resources = executor.resource_request(claim.model_config)
            if executor.capabilities().get("requires_gpu") and not resources.requires_gpu:
                raise EngineExecutionError("INVALID_GPU_REQUEST", "Engine requires a GPU")
            if resources.requires_gpu:
                await self._acquire_gpu(active, resources)
            owner = active.gpu.owner if active.gpu is not None else None
            runner_timeout = getattr(executor, "runner_timeout_seconds", self.execution_timeout)
            if (timeout_for := getattr(executor, "runner_timeout_for", None)) is not None:
                runner_timeout = timeout_for(claim.job_type)
            async with asyncio.timeout(runner_timeout):
                context = ExecutionContext(
                    job_id=claim.job_id,
                    attempt_id=claim.attempt_id,
                    model_id=claim.model_id,
                    model_config=claim.model_config,
                    working_directory=working_directory,
                    input_paths=await self._input_paths(claim, inputs),
                    parameters=claim.parameters,
                    cancel_event=active.cancel_event,
                    report_progress=report,
                    gpu_uuid=owner.gpu_uuid if owner is not None else None,
                    gpu_index=owner.device_id if owner is not None else None,
                    gpu_lease_id=owner.lease_id if owner is not None else None,
                    job_type=claim.job_type,
                    worker_id=claim.worker_id,
                    verify_execution=verify_execution,
                )
                active.context = context
                if active.cancel_event.is_set():
                    raise ExecutionCancelled
                await self._verify_gpu(active)
                active.executor_started = True
                await executor.prepare(context)
                if active.cancel_event.is_set():
                    raise ExecutionCancelled
                await self._verify_gpu(active)
                await self.service.transition(
                    claim, "running", expected={"waiting_gpu" if owner is not None else "preparing"},
                    message=f"Attempt {claim.attempt_number} started",
                )
                result = await executor.execute(context)
                if active.cancel_event.is_set():
                    raise ExecutionCancelled
            await self.service.transition(
                claim, "postprocessing", expected={"running"},
                message="Executor completed; validating output assets",
            )
            release_attempted = True
            async with asyncio.timeout(getattr(executor, "release_timeout_seconds", 5)):
                confirmation = await executor.release(context)
            released = owner is None or confirmation is True
            if not await self._finish_gpu(active, confirmed=released) or active.gpu_lost:
                active.gpu_lost = True
                raise EngineExecutionError("GPU_RELEASE_UNCONFIRMED", "GPU ownership or termination could not be confirmed")
            if active.cancel_event.is_set():
                raise ExecutionCancelled
            await self.service.complete(
                claim, result.output_files, result.metadata,
                derivations=result.derivations, image_output=result.image_output, video_output=result.video_output,
            )
            return
        except (ExecutionCancelled, ClaimLost):
            pass
        except TimeoutError:
            failure = ("EXECUTION_TIMEOUT", "Executor exceeded configured timeout")
            if active.executor_started and executor is not None and context is not None and executor.supports_cancellation:
                await executor.cancel(context)
        except EngineExecutionError as exc:
            failure = (exc.code, str(exc))
        except MediaValidationError as exc:
            failure = (
                "TELA_OUTPUT_INVALID" if getattr(executor, "uses_tela_artifacts", False) else "OUTPUT_INVALID",
                str(exc) if exc.code == "VIDEO_OUTPUT_INVALID" else "Executor output failed media validation",
            )
        except asyncio.CancelledError:
            forced_stop = True
            raise
        except Exception:
            logger.exception("job execution failed job_id=%s attempt_id=%s", claim.job_id, claim.attempt_id)
            failure = ("EXECUTION_FAILED", "The executor could not finish the task")
        finally:
            if heartbeat is not None:
                heartbeat.cancel()
                await asyncio.gather(heartbeat, return_exceptions=True)
            try:
                if active.executor_started and executor is not None and context is not None and not release_attempted:
                    try:
                        async with asyncio.timeout(getattr(executor, "release_timeout_seconds", 5)):
                            confirmation = await executor.release(context)
                        released = active.gpu is None or confirmation is True
                    except Exception:
                        logger.exception("engine resource release failed attempt_id=%s", claim.attempt_id)
            finally:
                if active.gpu is not None:
                    try:
                        confirmed = (released or not active.executor_started) and not forced_stop
                        if not await self._finish_gpu(active, confirmed=confirmed):
                            active.gpu_lost = True
                    except Exception:
                        active.gpu_lost = True
                        logger.exception("GPU lease could not be finalized for %s", claim.attempt_id)
            if working_directory is not None and not (forced_stop or active.gpu_lost):
                try:
                    if getattr(executor, "preserve_attempt_logs", False):
                        for name in ("input", "output"):
                            if (directory := working_directory / name).exists():
                                await anyio.to_thread.run_sync(shutil.rmtree, directory)
                    else:
                        await anyio.to_thread.run_sync(shutil.rmtree, working_directory)
                except OSError:
                    logger.exception("could not clean attempt directory attempt_id=%s", claim.attempt_id)
            if forced_stop:
                try:
                    await self.service.interrupt(claim, "Scheduler forced the executor to stop")
                except ClaimLost:
                    pass

        # Cancel and complete contend on the same job row. A cancel might already
        # be committed even if the in-memory notification has not been delivered.
        try:
            if active.gpu_lost:
                await self.service.interrupt(
                    claim, "GPU execution stop or lease ownership could not be confirmed",
                    error_code=(
                        "TELA_TERMINATION_UNCONFIRMED" if getattr(executor, "uses_tela_artifacts", False)
                        else "WORKER_SHUTDOWN"
                    ),
                )
            elif active.shutdown_requested:
                await self.service.interrupt(
                    claim, "Scheduler shutdown stopped the executor",
                    safe_to_retry=executor is None or (executor.name == "mock" and (released or context is None)),
                )
            else:
                if failure is not None:
                    try:
                        await self.service.fail(
                            claim, *failure, safe_to_retry=released or not active.executor_started
                        )
                        return
                    except ClaimLost:
                        pass
                if released or not active.executor_started:
                    await self.service.confirm_canceled(claim, "Executor stopped and released its resources")
                else:
                    await self.service.interrupt(claim, "Executor resource release could not be confirmed")
        except ClaimLost:
            logger.info("claim is no longer active job_id=%s", claim.job_id)
