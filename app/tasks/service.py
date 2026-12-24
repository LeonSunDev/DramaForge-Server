from __future__ import annotations

import hashlib
import json
import uuid
from dataclasses import dataclass, replace
from datetime import UTC, datetime
from pathlib import Path
from time import monotonic
from typing import Any, cast

from sqlalchemy import exists, func, select, update
from sqlalchemy.engine import CursorResult
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.config.settings import settings
from app.database import Asset, GpuLease, Job, JobAttempt, JobEvent, JobInputAsset, JobOutputAsset
from app.database.repositories import JobRepository
from app.engines.base import ImageOutput, OutputDerivation
from app.media.validator import MediaValidationError
from app.media.video_output import VideoOutput
from app.services.asset_service import AssetService, PublishedAsset
from app.tasks.state import can_transition


class JobConflict(RuntimeError):
    pass


class ClaimLost(RuntimeError):
    pass


class JobNotFound(LookupError):
    pass


@dataclass(frozen=True)
class CreatedJob:
    job: Job
    reused: bool


@dataclass(frozen=True)
class JobClaim:
    job_id: str
    attempt_id: str
    attempt_number: int
    worker_id: str
    claim_token: str
    job_type: str
    model_id: str
    engine_id: str
    model_config: dict[str, Any]
    parameters: dict[str, Any]
    input_asset_ids: list[str]


def utcnow() -> datetime:
    return datetime.now(UTC)


def _affected_rows(result: Any) -> int:
    return cast(CursorResult[Any], result).rowcount


class JobService:
    """Database operations for persistent jobs; each method owns short transactions."""

    def __init__(self, sessions: async_sessionmaker[AsyncSession]) -> None:
        self.sessions = sessions

    @staticmethod
    def normalize_request(
        job_type: str,
        model_id: str,
        engine_id: str,
        priority: int,
        input_asset_ids: list[str],
        parameters: dict[str, Any],
    ) -> tuple[dict[str, Any], str]:
        normalized = {
            "job_type": job_type,
            "model_id": model_id,
            "engine_id": engine_id,
            "priority": priority,
            "input_asset_ids": list(input_asset_ids),
            "parameters": parameters,
        }
        encoded = json.dumps(normalized, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)
        return json.loads(encoded), hashlib.sha256(encoded.encode("utf-8")).hexdigest()

    async def create(
        self,
        *,
        job_type: str,
        model_id: str,
        engine_id: str,
        priority: int,
        input_asset_ids: list[str],
        parameters: dict[str, Any],
        idempotency_key: str | None,
        model_config: dict[str, Any] | None = None,
        idempotency_parameters: dict[str, Any] | None = None,
    ) -> CreatedJob:
        unique_inputs = list(dict.fromkeys(input_asset_ids))
        request_snapshot, request_hash = self.normalize_request(
            job_type, model_id, engine_id, priority, unique_inputs, parameters
        )
        if idempotency_parameters is not None:
            # Server-resolved random values belong to the snapshot, not the request identity.
            _, request_hash = self.normalize_request(
                job_type, model_id, engine_id, priority, unique_inputs, idempotency_parameters
            )
        request_snapshot["model_config"] = json.loads(json.dumps(model_config or {}, allow_nan=False))
        async with self.sessions() as session:
            try:
                async with session.begin():
                    if unique_inputs:
                        found = set(
                            (
                                await session.execute(
                                    select(Asset.id).where(Asset.id.in_(unique_inputs))
                                )
                            ).scalars()
                        )
                        if found != set(unique_inputs):
                            raise JobNotFound("One or more input assets do not exist")
                    job = Job(
                        type=job_type,
                        model_id=model_id,
                        engine_id=engine_id,
                        priority=priority,
                        snapshot=request_snapshot,
                        parameters=request_snapshot["parameters"],
                        request_hash=request_hash,
                        idempotency_key=idempotency_key,
                        source_asset_id=unique_inputs[0] if unique_inputs else None,
                        status="queued",
                        current_stage="queued",
                    )
                    await JobRepository(session).add(job)
                    session.add_all(
                        JobInputAsset(job_id=job.id, asset_id=asset_id) for asset_id in unique_inputs
                    )
                    session.add(JobEvent(job_id=job.id, status="queued", message="Task queued"))
                    await session.flush()
                return CreatedJob(job, False)
            except IntegrityError:
                await session.rollback()
                if idempotency_key is None:
                    raise
                existing = (
                    await session.execute(
                        select(Job).where(Job.idempotency_key == idempotency_key)
                    )
                ).scalar_one_or_none()
                if existing is None:
                    raise
                existing_hash = existing.request_hash
                if existing_hash is None:
                    _, existing_hash = self.normalize_request(
                        existing.type, existing.model_id, existing.engine_id, existing.priority,
                        [existing.source_asset_id] if existing.source_asset_id else [],
                        existing.parameters,
                    )
                if existing_hash != request_hash:
                    raise JobConflict("Idempotency-Key was already used with different request content")
                return CreatedJob(existing, True)

    async def get(self, job_id: str) -> Job | None:
        async with self.sessions() as session:
            return await JobRepository(session).get(job_id)

    async def page(self, *, offset: int = 0, limit: int = 100, status: str | None = None) -> list[Job]:
        async with self.sessions() as session:
            return await JobRepository(session).page(offset=offset, limit=limit, status=status)

    async def input_asset_ids(self, job_id: str) -> list[str]:
        async with self.sessions() as session:
            rows = await session.execute(
                select(JobInputAsset.asset_id)
                .where(JobInputAsset.job_id == job_id)
                .order_by(JobInputAsset.asset_id)
            )
            asset_ids = list(rows.scalars())
            snapshot = await session.scalar(select(Job.snapshot).where(Job.id == job_id))
            ordered = (snapshot or {}).get("input_asset_ids")
            if isinstance(ordered, list) and len(ordered) == len(asset_ids) and set(ordered) == set(asset_ids):
                return ordered
            return asset_ids

    async def output_asset_ids(self, job_id: str) -> list[str]:
        async with self.sessions() as session:
            rows = await session.execute(
                select(JobOutputAsset.asset_id)
                .where(JobOutputAsset.job_id == job_id)
                .order_by(JobOutputAsset.asset_id)
            )
            return list(rows.scalars())

    async def events(self, job_id: str) -> list[JobEvent]:
        async with self.sessions() as session:
            rows = await session.execute(
                select(JobEvent).where(JobEvent.job_id == job_id).order_by(JobEvent.created_at, JobEvent.id)
            )
            return list(rows.scalars())

    async def attempts(self, job_id: str) -> list[JobAttempt]:
        async with self.sessions() as session:
            rows = await session.execute(
                select(JobAttempt)
                .where(JobAttempt.job_id == job_id)
                .order_by(JobAttempt.attempt_number.asc())
            )
            return list(rows.scalars())

    async def claim_next(
        self, worker_id: str, *, engine_ids: list[str] | None = None
    ) -> JobClaim | None:
        if engine_ids == []:
            return None
        now = utcnow()
        attempt_id = str(uuid.uuid4())
        token = str(uuid.uuid4())
        async with self.sessions() as session:
            async with session.begin():
                candidates = select(Job.id).where(Job.status == "queued")
                if engine_ids is not None:
                    candidates = candidates.where(Job.engine_id.in_(engine_ids))
                candidate_id = (
                    candidates
                    .order_by(Job.priority.desc(), Job.created_at.asc(), Job.id.asc())
                    .limit(1)
                    .scalar_subquery()
                )
                result = await session.execute(
                    update(Job)
                    .where(Job.id == candidate_id, Job.status == "queued")
                    .values(
                        status="preparing",
                        attempts=Job.attempts + 1,
                        started_at=func.coalesce(Job.started_at, now),
                        finished_at=None,
                        updated_at=now,
                        progress=None,
                        current_stage="preparing",
                        cancel_requested_at=None,
                        error=None,
                        error_code=None,
                        error_message=None,
                    )
                    .returning(
                        Job.id,
                        Job.attempts,
                        Job.type,
                        Job.model_id,
                        Job.engine_id,
                        Job.parameters,
                        Job.snapshot,
                    )
                )
                row = result.first()
                if row is None:
                    return None
                job_id, number, job_type, model_id, engine_id, parameters, snapshot = row
                input_rows = await session.execute(
                    select(JobInputAsset.asset_id)
                    .where(JobInputAsset.job_id == job_id)
                    .order_by(JobInputAsset.asset_id)
                )
                input_ids = list(input_rows.scalars())
                if "input_asset_ids" in snapshot and set(snapshot["input_asset_ids"]) == set(input_ids):
                    input_ids = snapshot["input_asset_ids"]
                session.add(
                    JobAttempt(
                        id=attempt_id,
                        job_id=job_id,
                        attempt_number=number,
                        worker_id=worker_id,
                        claim_token=token,
                        status="preparing",
                        heartbeat_at=now,
                        started_at=now,
                    )
                )
                session.add(JobEvent(job_id=job_id, status="preparing", message=f"Attempt {number} claimed"))
            return JobClaim(
                job_id=job_id,
                attempt_id=attempt_id,
                attempt_number=number,
                worker_id=worker_id,
                claim_token=token,
                job_type=job_type,
                model_id=model_id,
                engine_id=engine_id,
                model_config=snapshot.get("model_config", {}),
                parameters=dict(parameters or {}),
                input_asset_ids=input_ids,
            )

    @staticmethod
    def _owns(job_id: str, attempt_id: str, claim_token: str):
        return exists(
            select(JobAttempt.id).where(
                JobAttempt.id == attempt_id,
                JobAttempt.job_id == job_id,
                JobAttempt.claim_token == claim_token,
                JobAttempt.attempt_number == Job.attempts,
                JobAttempt.status == Job.status,
            )
        )

    async def transition(
        self,
        claim: JobClaim,
        target: str,
        *,
        expected: set[str],
        message: str,
        current_stage: str | None = None,
    ) -> None:
        if target not in {"waiting_gpu", "running", "postprocessing"} or not expected or any(
            not can_transition(source, target) for source in expected
        ):
            raise JobConflict(f"Invalid transition to {target}")
        now = utcnow()
        async with self.sessions() as session, session.begin():
            result = await session.execute(
                update(Job)
                .where(
                    Job.id == claim.job_id,
                    Job.status.in_(expected),
                    self._owns(claim.job_id, claim.attempt_id, claim.claim_token),
                )
                .values(status=target, current_stage=current_stage or target, updated_at=now)
            )
            if _affected_rows(result) != 1:
                raise ClaimLost("Execution claim is no longer active")
            await session.execute(
                update(JobAttempt)
                .where(
                    JobAttempt.id == claim.attempt_id,
                    JobAttempt.job_id == claim.job_id,
                    JobAttempt.claim_token == claim.claim_token,
                )
                .values(status=target, heartbeat_at=now)
            )
            session.add(JobEvent(job_id=claim.job_id, status=target, message=message))

    async def report_progress(
        self,
        claim: JobClaim,
        progress: float | None,
        stage: str | None,
    ) -> None:
        if progress is not None and not 0 <= progress <= 1:
            raise ValueError("Executor progress must be between 0 and 1")
        now = utcnow()
        async with self.sessions() as session, session.begin():
            result = await session.execute(
                update(Job)
                .where(
                    Job.id == claim.job_id,
                    Job.status.in_({"preparing", "waiting_gpu", "running", "postprocessing"}),
                    self._owns(claim.job_id, claim.attempt_id, claim.claim_token),
                )
                .values(
                    progress=progress,
                    current_stage=stage if stage is not None else Job.current_stage,
                    updated_at=now,
                )
            )
            if _affected_rows(result) != 1:
                raise ClaimLost("Execution claim is no longer active")
            await session.execute(
                update(JobAttempt)
                .where(JobAttempt.id == claim.attempt_id, JobAttempt.claim_token == claim.claim_token)
                .values(heartbeat_at=now)
            )
            if stage is not None:
                current = (
                    await session.execute(select(Job.status).where(Job.id == claim.job_id))
                ).scalar_one()
                session.add(JobEvent(job_id=claim.job_id, status=current, message=f"Stage: {stage}"))

    async def owns_running_job(self, claim: JobClaim) -> bool:
        async with self.sessions() as session:
            job = await session.scalar(select(Job.id).where(
                Job.id == claim.job_id, Job.status == "running",
                self._owns(claim.job_id, claim.attempt_id, claim.claim_token),
            ))
        return job is not None

    async def heartbeat(self, claim: JobClaim) -> bool:
        now = utcnow()
        async with self.sessions() as session, session.begin():
            result = await session.execute(
                update(JobAttempt)
                .where(
                    JobAttempt.id == claim.attempt_id,
                    JobAttempt.job_id == claim.job_id,
                    JobAttempt.claim_token == claim.claim_token,
                    JobAttempt.status.in_({"preparing", "waiting_gpu", "running", "postprocessing", "canceling"}),
                    exists(select(Job.id).where(
                        Job.id == claim.job_id,
                        Job.attempts == JobAttempt.attempt_number,
                        Job.status == JobAttempt.status,
                    )),
                )
                .values(heartbeat_at=now)
            )
            return _affected_rows(result) == 1

    async def request_cancel(self, job_id: str, claim: JobClaim | None = None) -> str:
        now = utcnow()
        async with self.sessions() as session, session.begin():
            if claim is None:
                result = await session.execute(
                    update(Job)
                    .where(Job.id == job_id, Job.status == "queued")
                    .values(
                        status="canceled", finished_at=now, updated_at=now,
                        current_stage="canceled", cancel_requested_at=now,
                    )
                )
                if _affected_rows(result) != 1:
                    raise JobConflict("Only a queued job can be canceled without an active executor")
                session.add(JobEvent(job_id=job_id, status="canceled", message="Canceled while queued"))
                return "canceled"
            if claim.job_id != job_id:
                raise ClaimLost("Claim does not belong to this job")
            result = await session.execute(
                update(Job)
                .where(
                    Job.id == job_id,
                    Job.status.in_({"preparing", "waiting_gpu", "running", "postprocessing"}),
                    self._owns(job_id, claim.attempt_id, claim.claim_token),
                )
                .values(
                    status="canceling",
                    cancel_requested_at=now,
                    updated_at=now,
                    current_stage="canceling",
                )
            )
            if _affected_rows(result) != 1:
                raise JobConflict("Job is no longer in a cancelable state")
            await session.execute(
                update(JobAttempt)
                .where(JobAttempt.id == claim.attempt_id, JobAttempt.claim_token == claim.claim_token)
                .values(status="canceling", heartbeat_at=now)
            )
            session.add(JobEvent(job_id=job_id, status="canceling", message="Cancellation requested"))
            return "canceling"

    async def confirm_canceled(self, claim: JobClaim, message: str = "Execution stopped") -> None:
        now = utcnow()
        async with self.sessions() as session, session.begin():
            result = await session.execute(
                update(Job)
                .where(
                    Job.id == claim.job_id,
                    Job.status == "canceling",
                    self._owns(claim.job_id, claim.attempt_id, claim.claim_token),
                )
                .values(status="canceled", finished_at=now, updated_at=now, current_stage="canceled")
            )
            if _affected_rows(result) != 1:
                raise ClaimLost("Cancellation claim is no longer active")
            await session.execute(
                update(JobAttempt)
                .where(JobAttempt.id == claim.attempt_id, JobAttempt.claim_token == claim.claim_token)
                .values(status="canceled", safe_to_retry=True, finished_at=now, heartbeat_at=now)
            )
            session.add(JobEvent(job_id=claim.job_id, status="canceled", message=message))

    async def fail(self, claim: JobClaim, code: str, message: str, *, safe_to_retry: bool = True) -> None:
        now = utcnow()
        async with self.sessions() as session, session.begin():
            result = await session.execute(
                update(Job)
                .where(
                    Job.id == claim.job_id,
                    Job.status.in_({"preparing", "waiting_gpu", "running", "postprocessing"}),
                    self._owns(claim.job_id, claim.attempt_id, claim.claim_token),
                )
                .values(
                    status="failed",
                    error=message,
                    error_code=code,
                    error_message=message,
                    current_stage="failed",
                    finished_at=now,
                    updated_at=now,
                )
            )
            if _affected_rows(result) != 1:
                raise ClaimLost("Execution claim is no longer active")
            await session.execute(
                update(JobAttempt)
                .where(JobAttempt.id == claim.attempt_id, JobAttempt.claim_token == claim.claim_token)
                .values(
                    status="failed",
                    safe_to_retry=safe_to_retry,
                    error_code=code,
                    error_message=message,
                    finished_at=now,
                    heartbeat_at=now,
                )
            )
            session.add(JobEvent(job_id=claim.job_id, status="failed", message=f"{code}: {message}"))

    async def interrupt(
        self, claim: JobClaim, message: str, *, safe_to_retry: bool = False,
        error_code: str = "WORKER_SHUTDOWN",
    ) -> None:
        now = utcnow()
        async with self.sessions() as session, session.begin():
            result = await session.execute(
                update(Job)
                .where(
                    Job.id == claim.job_id,
                    Job.status.in_({"preparing", "waiting_gpu", "running", "postprocessing", "canceling"}),
                    self._owns(claim.job_id, claim.attempt_id, claim.claim_token),
                )
                .values(
                    status="interrupted",
                    error=error_code,
                    error_code=error_code,
                    error_message=message,
                    current_stage="interrupted",
                    finished_at=now,
                    updated_at=now,
                )
            )
            if _affected_rows(result) != 1:
                raise ClaimLost("Execution claim is no longer active")
            await session.execute(
                update(JobAttempt)
                .where(JobAttempt.id == claim.attempt_id, JobAttempt.claim_token == claim.claim_token)
                .values(
                    status="interrupted",
                    safe_to_retry=safe_to_retry,
                    error_code=error_code,
                    error_message=message,
                    finished_at=now,
                    heartbeat_at=now,
                )
            )
            session.add(JobEvent(job_id=claim.job_id, status="interrupted", message=message))

    async def complete(
        self,
        claim: JobClaim,
        output_files: list[Path],
        result_metadata: dict[str, Any],
        *,
        derivations: dict[Path, OutputDerivation] | None = None,
        image_output: ImageOutput | None = None,
        video_output: VideoOutput | None = None,
    ) -> list[str]:
        if image_output is not None and len(output_files) != 1:
            raise MediaValidationError("INVALID_MEDIA", "Expected one static PNG output")
        if video_output is not None and len(output_files) != 1:
            raise MediaValidationError("VIDEO_OUTPUT_INVALID", "Expected one MP4 output")
        if not output_files:
            raise ValueError("Executor returned no output files")
        async with self.sessions() as session:
            valid = await session.scalar(
                select(Job.id).where(
                    Job.id == claim.job_id, Job.status == "postprocessing",
                    self._owns(claim.job_id, claim.attempt_id, claim.claim_token),
                )
            )
            if valid is None:
                raise ClaimLost("Execution claim is no longer active")
            input_paths = list(await session.scalars(
                select(Asset.path).join(JobInputAsset, JobInputAsset.asset_id == Asset.id)
                .where(JobInputAsset.job_id == claim.job_id)
            ))
        allowed_root = (
            settings.storage_root.resolve() / "jobs" / claim.job_id / claim.attempt_id / "output"
        )
        prepared = []
        validation_started = monotonic()
        for path in output_files:
            resolved = path.resolve(strict=True)
            if path.is_symlink() or allowed_root not in resolved.parents or not resolved.is_file():
                raise ValueError("Executor output must be a regular file inside its attempt directory")
            if resolved.stat().st_nlink != 1 or any(
                Path(input_path).is_file() and resolved.samefile(input_path) for input_path in input_paths
            ):
                raise ValueError("Executor output cannot be a hard link to another file")
            derivation = (derivations or {}).get(path)
            if derivation is not None and derivation.source_asset_id not in claim.input_asset_ids:
                raise ValueError("An output derivation must reference a registered job input")
            asset = await AssetService.prepare_file(resolved, resolved.name)
            metadata = asset.metadata
            if image_output is not None and (
                metadata.mime_type != "image/png"
                or metadata.frame_count != 1
                or metadata.format_name != "PNG"
                or metadata.animated is not False
                or (metadata.width, metadata.height) != (image_output.width, image_output.height)
            ):
                raise MediaValidationError("INVALID_MEDIA", "Expected one static PNG at the requested size")
            if video_output is not None:
                metadata = await video_output.validate(
                    resolved, metadata, settings.ffprobe_binary, settings.probe_timeout_seconds,
                )
                asset = replace(asset, metadata=metadata)
                result_metadata = {**result_metadata, "video": metadata.model_dump(mode="json", exclude_none=True)}
            prepared.append((asset, derivation))

        validation_seconds = monotonic() - validation_started
        now = utcnow()
        published: list[PublishedAsset] = []
        async with self.sessions() as session:
            try:
                async with session.begin():
                    # This conditional write reserves ownership and serializes against cancel.
                    result = await session.execute(
                        update(Job)
                        .where(
                            Job.id == claim.job_id,
                            Job.status == "postprocessing",
                            self._owns(claim.job_id, claim.attempt_id, claim.claim_token),
                        )
                        .values(updated_at=now)
                    )
                    if _affected_rows(result) != 1:
                        raise ClaimLost("Execution claim is no longer active")
                    output_ids: list[str] = []
                    asset_service = AssetService(session)
                    publication_started = monotonic()
                    for prepared_asset, derivation in prepared:
                        result_asset = await asset_service.publish_prepared(prepared_asset)
                        published.append(result_asset)
                        if derivation is not None and derivation.source_asset_id != result_asset.asset.id:
                            await asset_service.link_derivation(
                                derivation.source_asset_id, result_asset.asset.id, derivation.kind,
                                job_id=claim.job_id, parameters=claim.parameters,
                            )
                        if result_asset.asset.id not in output_ids:
                            output_ids.append(result_asset.asset.id)
                    result_metadata = {
                        **result_metadata, "media_validation_seconds": validation_seconds,
                        "asset_publication_seconds": monotonic() - publication_started,
                    }
                    now = utcnow()
                    result = await session.execute(
                        update(Job)
                        .where(
                            Job.id == claim.job_id,
                            Job.status == "postprocessing",
                            self._owns(claim.job_id, claim.attempt_id, claim.claim_token),
                        )
                        .values(
                            status="completed",
                            progress=1.0,
                            output_asset_id=output_ids[0],
                            current_stage="completed",
                            finished_at=now,
                            updated_at=now,
                        )
                    )
                    if _affected_rows(result) != 1:
                        raise ClaimLost("Execution claim is no longer active")
                    await session.execute(
                        update(JobAttempt)
                        .where(
                            JobAttempt.id == claim.attempt_id,
                            JobAttempt.job_id == claim.job_id,
                            JobAttempt.claim_token == claim.claim_token,
                        )
                        .values(
                            status="completed",
                            safe_to_retry=True,
                            output_asset_ids=output_ids,
                            result_metadata=result_metadata,
                            finished_at=now,
                            heartbeat_at=now,
                        )
                    )
                    session.add_all(
                        JobOutputAsset(job_id=claim.job_id, asset_id=asset_id)
                        for asset_id in output_ids
                    )
                    session.add(JobEvent(job_id=claim.job_id, status="completed", message="Task completed"))
                return output_ids
            except BaseException:
                await session.rollback()
                for item in published:
                    if not item.created or item.target_path is None:
                        continue
                    still_referenced = (
                        await session.execute(
                            select(Asset.id).where(Asset.path == str(item.target_path))
                        )
                    ).scalar_one_or_none()
                    if still_referenced is None:
                        item.target_path.unlink(missing_ok=True)
                raise

    async def retry(self, job_id: str, max_attempts: int) -> Job:
        now = utcnow()
        async with self.sessions() as session:
            async with session.begin():
                # SQLite serializes writers before we inspect and reset the state.
                await session.execute(
                    update(Job).where(Job.id == job_id).values(updated_at=Job.updated_at)
                )
                job = await session.get(Job, job_id)
                if job is None:
                    raise JobNotFound(job_id)
                if job.engine_id.startswith("tela-acceptance-"):
                    raise JobConflict("Run a new local plan to repeat acceptance jobs")
                if job.status not in {"failed", "canceled", "interrupted"}:
                    raise JobConflict(f"Job in state {job.status} cannot be retried")
                if job.attempts >= max_attempts:
                    raise JobConflict("Maximum job attempts reached")
                if await session.scalar(select(GpuLease.id).where(
                    GpuLease.job_id == job_id, GpuLease.status.in_(("active", "blocked"))
                ).limit(1)) is not None:
                    raise JobConflict("The GPU lease still requires termination confirmation")
                latest = (
                    await session.execute(
                        select(JobAttempt.status, JobAttempt.safe_to_retry)
                        .where(JobAttempt.job_id == job_id)
                        .order_by(JobAttempt.attempt_number.desc())
                        .limit(1)
                    )
                ).one_or_none()
                if latest is not None:
                    previous_status, safe_to_retry = latest
                    if previous_status not in {"failed", "canceled", "interrupted"}:
                        raise JobConflict("The previous executor has not confirmed termination")
                    if not safe_to_retry:
                        raise JobConflict("The previous executor termination is unconfirmed; retry is unsafe")
                elif job.status == "interrupted" and job.engine_id != "mock":
                    raise JobConflict("The previous executor termination is unconfirmed; retry is unsafe")
                old_status = job.status
                if not can_transition(old_status, "queued"):
                    raise JobConflict("Retry state transition is not allowed")
                job.status = "queued"
                job.progress = None
                job.current_stage = "queued"
                job.error = None
                job.error_code = None
                job.error_message = None
                job.finished_at = None
                job.cancel_requested_at = None
                job.updated_at = now
                session.add(JobEvent(job_id=job_id, status="queued", message="Retry queued; original snapshot retained"))
            return job

    async def recover_incomplete(self) -> int:
        now = utcnow()
        active_job_states = {"preparing", "waiting_gpu", "running", "postprocessing", "canceling"}
        active_attempt_states = {"preparing", "waiting_gpu", "running", "postprocessing", "canceling"}
        async with self.sessions() as session, session.begin():
            jobs = list(
                (
                    await session.execute(select(Job).where(
                        Job.status.in_(active_job_states),
                        ~exists(select(GpuLease.id).where(
                            GpuLease.job_id == Job.id, GpuLease.status == "active",
                        )),
                    ))
                ).scalars()
            )
            for job in jobs:
                old_status = job.status
                job.status = "interrupted"
                job.error_code = "WORKER_LOST"
                job.error_message = "Service restarted before this attempt was confirmed complete"
                job.error = job.error_message
                job.current_stage = "interrupted"
                job.finished_at = now
                job.updated_at = now
                session.add(
                    JobEvent(
                        job_id=job.id,
                        status="interrupted",
                        message=f"Attempt recovered as interrupted from {old_status}",
                    )
                )
            for job in jobs:
                attempts = await session.execute(
                    select(JobAttempt).where(
                        JobAttempt.job_id == job.id,
                        JobAttempt.status.in_(active_attempt_states),
                    )
                )
                for attempt in attempts.scalars():
                    attempt.status = "interrupted"
                    attempt.safe_to_retry = job.engine_id == "mock"
                    attempt.error_code = "WORKER_LOST"
                    attempt.error_message = "Owning service process is no longer running"
                    attempt.finished_at = now
                    attempt.heartbeat_at = now
            return len(jobs)
