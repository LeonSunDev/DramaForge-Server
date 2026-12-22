import asyncio
import time
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path
from threading import Event
from typing import Any

import pytest
from fastapi.testclient import TestClient
from PIL import Image
from sqlalchemy import select, update
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine

from app import main
from app.config.settings import settings
from app.database import (
    Asset,
    AssetDerivation,
    Base,
    Job,
    JobEvent,
    JobInputAsset,
    configure_sqlite_engine,
)
from app.engines.base import OutputDerivation
from app.tasks.runner import JobRunner
from app.tasks.service import ClaimLost, JobConflict, JobService
from tests.test_migrations import alembic

AUTH = {"Authorization": "Bearer test-secret"}


async def create_store(tmp_path: Path) -> tuple[Any, async_sessionmaker[AsyncSession], JobService]:
    engine = create_async_engine(f"sqlite+aiosqlite:///{tmp_path / 'jobs.sqlite3'}")
    configure_sqlite_engine(engine)
    async with engine.begin() as connection:
        await connection.run_sync(Base.metadata.create_all)
    sessions = async_sessionmaker(engine, expire_on_commit=False)
    return engine, sessions, JobService(sessions)


async def create_job(
    service: JobService,
    *,
    priority: int = 0,
    parameters: dict[str, Any] | None = None,
    key: str | None = None,
    inputs: list[str] | None = None,
):
    return await service.create(
        job_type="mock",
        model_id="mock-test-only",
        engine_id="mock",
        priority=priority,
        input_asset_ids=inputs or [],
        parameters=parameters or {},
        idempotency_key=key,
    )


@pytest.mark.asyncio
async def test_atomic_claim_allows_only_one_concurrent_executor(tmp_path: Path) -> None:
    engine, sessions, service = await create_store(tmp_path)
    try:
        created = await create_job(service)
        claims = await asyncio.gather(
            *(JobService(sessions).claim_next(f"worker-{index}") for index in range(8)),
            return_exceptions=True,
        )
        actual = [claim for claim in claims if not isinstance(claim, BaseException) and claim is not None]
        errors = [claim for claim in claims if isinstance(claim, BaseException)]
        assert not errors
        assert len(actual) == 1
        claim = actual[0]
        assert claim.job_id == created.job.id and claim.claim_token
        attempts = await service.attempts(claim.job_id)
        assert len(attempts) == 1 and attempts[0].claim_token == claim.claim_token
        assert attempts[0].attempt_number == 1
    finally:
        await engine.dispose()


@pytest.mark.asyncio
async def test_priority_creation_order_and_stable_id_tiebreak(tmp_path: Path) -> None:
    engine, sessions, service = await create_store(tmp_path)
    try:
        first = (await create_job(service, priority=5)).job
        second = (await create_job(service, priority=5)).job
        low = (await create_job(service, priority=1)).job
        timestamp = datetime(2025, 1, 1, tzinfo=UTC)
        async with sessions() as session, session.begin():
            await session.execute(
                update(Job).where(Job.id.in_([first.id, second.id, low.id])).values(created_at=timestamp)
            )
        claims = [await service.claim_next("priority-worker") for _ in range(3)]
        assert [claim.job_id for claim in claims if claim is not None] == [
            min(first.id, second.id),
            max(first.id, second.id),
            low.id,
        ]
    finally:
        await engine.dispose()


@pytest.mark.asyncio
async def test_idempotent_concurrent_creation_and_input_asset_relation(tmp_path: Path) -> None:
    engine, sessions, service = await create_store(tmp_path)
    try:
        async with sessions() as session:
            asset = Asset(
                filename="input.png",
                media_type="image/png",
                path=str(tmp_path / "input.png"),
                sha256="input-hash",
                size=1,
            )
            session.add(asset)
            await session.commit()
            asset_id = asset.id
        results = await asyncio.gather(
            *(
                create_job(
                    JobService(sessions),
                    parameters={"amount": 2},
                    key="same-key",
                    inputs=[asset_id],
                )
                for _ in range(8)
            ),
            return_exceptions=True,
        )
        errors = [item for item in results if isinstance(item, BaseException)]
        assert not errors
        successful = [item for item in results if not isinstance(item, BaseException)]
        assert len({item.job.id for item in successful}) == 1
        assert sum(not item.reused for item in successful) == 1
        assert sum(item.reused for item in successful) == 7
        job = successful[0].job
        async with sessions() as session:
            stored = await session.get(JobInputAsset, (job.id, asset_id))
            assert stored is not None
            rows = await session.execute(select(Job).where(Job.idempotency_key == "same-key"))
            assert len(list(rows.scalars())) == 1
        with pytest.raises(JobConflict):
            await create_job(service, parameters={"amount": 3}, key="same-key", inputs=[asset_id])
    finally:
        await engine.dispose()


@pytest.mark.asyncio
async def test_queued_cancel_and_stale_claim_cannot_change_state(tmp_path: Path) -> None:
    engine, _sessions, service = await create_store(tmp_path)
    try:
        queued = (await create_job(service)).job
        assert await service.request_cancel(queued.id) == "canceled"
        assert await service.claim_next("worker") is None
        canceled_events = await service.events(queued.id)
        assert [event.status for event in canceled_events] == ["queued", "canceled"]

        active = (await create_job(service)).job
        claim = await service.claim_next("worker")
        assert claim is not None and claim.job_id == active.id
        with pytest.raises(JobConflict):
            await service.transition(claim, "running", expected={"queued"}, message="invalid")
        await service.transition(claim, "running", expected={"preparing"}, message="started")
        stale = replace(claim, claim_token="stale-claim-token")
        with pytest.raises(ClaimLost):
            await service.report_progress(stale, 0.5, "stale")
        with pytest.raises(ClaimLost):
            await service.transition(stale, "postprocessing", expected={"running"}, message="stale")
        current = await service.get(active.id)
        assert current is not None and current.status == "running" and current.progress is None
        events = await service.events(active.id)
        assert [event.status for event in events] == ["queued", "preparing", "running"]
    finally:
        await engine.dispose()


@pytest.mark.asyncio
async def test_retry_is_single_winner_and_preserves_original_snapshot(tmp_path: Path) -> None:
    engine, sessions, service = await create_store(tmp_path)
    try:
        original = (await create_job(service, parameters={"prompt": "immutable", "seed": 4})).job
        claim = await service.claim_next("worker-1")
        assert claim is not None
        await service.fail(claim, "TEST_FAILURE", "first run failed")
        retries = await asyncio.gather(
            JobService(sessions).retry(original.id, 3),
            JobService(sessions).retry(original.id, 3),
            return_exceptions=True,
        )
        assert sum(isinstance(result, Job) for result in retries) == 1
        assert sum(isinstance(result, JobConflict) for result in retries) == 1
        queued = await service.get(original.id)
        assert queued is not None and queued.status == "queued"
        assert queued.parameters == {"prompt": "immutable", "seed": 4}
        assert queued.snapshot["parameters"] == queued.parameters
        second = await service.claim_next("worker-2")
        assert second is not None and second.attempt_number == 2
        assert second.attempt_id != claim.attempt_id and second.claim_token != claim.claim_token
        attempts = await service.attempts(original.id)
        assert [attempt.status for attempt in attempts] == ["failed", "preparing"]
        assert await service.heartbeat(claim) is False
        with pytest.raises(ClaimLost):
            await service.transition(claim, "running", expected={"preparing"}, message="old attempt")
        await service.transition(second, "running", expected={"preparing"}, message="new attempt")
        await service.transition(second, "postprocessing", expected={"running"}, message="new output")
        with pytest.raises(ClaimLost):
            await service.complete(claim, [tmp_path / "nonexistent.png"], {})
        assert (await service.get(original.id)).status == "postprocessing"
        assert await service.output_asset_ids(original.id) == []
        await service.fail(second, "TEST_FAILURE", "second run failed")
        with pytest.raises(JobConflict, match="Maximum"):
            await service.retry(original.id, 2)
    finally:
        await engine.dispose()


def wait_job(client: TestClient, job_id: str, expected: set[str], timeout: float = 5) -> dict[str, Any]:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        response = client.get(f"/v1/jobs/{job_id}", headers=AUTH)
        assert response.status_code == 200, response.text
        job = response.json()
        if job["status"] in expected:
            return job
        time.sleep(0.02)
    raise AssertionError(f"Job {job_id} did not reach {expected}")


def test_mock_job_creates_valid_downloadable_asset_and_idempotent_api(
    client: TestClient, tmp_path: Path
) -> None:
    image = tmp_path / "input.png"
    Image.new("RGB", (12, 9), "orange").save(image)
    upload = client.post(
        "/v1/assets", headers=AUTH, files={"file": ("input.png", image.read_bytes(), "image/png")}
    )
    assert upload.status_code == 200, upload.text
    input_id = upload.json()["id"]
    body = {"input_asset_ids": [input_id], "parameters": {"mock_color": "#123456"}}
    submitted = client.post(
        "/v1/dev/mock-jobs", headers={**AUTH, "Idempotency-Key": "mock-integration"}, json=body
    )
    assert submitted.status_code == 200, submitted.text
    duplicate = client.post(
        "/v1/dev/mock-jobs", headers={**AUTH, "Idempotency-Key": "mock-integration"}, json=body
    )
    assert duplicate.json()["id"] == submitted.json()["id"]
    assert duplicate.json()["idempotent_reuse"] is True
    conflict = client.post(
        "/v1/dev/mock-jobs",
        headers={**AUTH, "Idempotency-Key": "mock-integration"},
        json={"input_asset_ids": [input_id], "parameters": {"mock_color": "#ffffff"}},
    )
    assert conflict.status_code == 409

    job_id = submitted.json()["id"]
    completed = wait_job(client, job_id, {"completed", "failed"})
    assert completed["status"] == "completed", completed
    assert completed["input_asset_ids"] == [input_id]
    assert completed["progress"] == 1.0
    assert len(completed["output_asset_ids"]) == 1
    output = client.get(f"/v1/jobs/{job_id}/content", headers=AUTH)
    assert output.status_code == 200 and output.content.startswith(b"\x89PNG\r\n\x1a\n")
    output_asset = client.get(
        f"/v1/assets/{completed['output_asset_id']}", headers=AUTH
    ).json()
    assert output_asset["media_type"] == "image/png"
    assert output_asset["metadata"]["width"] == 64
    assert client.get(f"/v1/assets/{input_id}/content", headers=AUTH).content == image.read_bytes()
    assert client.post(f"/v1/jobs/{job_id}/cancel", headers=AUTH).status_code == 409
    assert client.get("/v1/jobs?status=completed&limit=1", headers=AUTH).json()["data"][0]["id"] == job_id
    attempts = client.get(f"/v1/jobs/{job_id}/attempts", headers=AUTH).json()["data"]
    assert len(attempts) == 1
    assert attempts[0]["status"] == "completed"
    assert attempts[0]["output_asset_ids"] == completed["output_asset_ids"]
    assert attempts[0]["result_metadata"]["executor"] == "mock"
    statuses = [event["status"] for event in client.get(f"/v1/jobs/{job_id}/logs", headers=AUTH).json()["data"]]
    assert statuses[0] == "queued" and statuses[-1] == "completed"


def test_running_mock_job_cancellation_stops_executor(client: TestClient) -> None:
    submitted = client.post(
        "/v1/dev/mock-jobs",
        headers=AUTH,
        json={"parameters": {"mock_steps": 100, "mock_delay_seconds": 0.01}},
    )
    assert submitted.status_code == 200
    job_id = submitted.json()["id"]
    deadline = time.monotonic() + 3
    while time.monotonic() < deadline:
        job = client.get(f"/v1/jobs/{job_id}", headers=AUTH).json()
        if job["status"] in {"running", "preparing"} and job["progress"] is not None:
            break
        time.sleep(0.01)
    canceled = client.post(f"/v1/jobs/{job_id}/cancel", headers=AUTH)
    assert canceled.status_code == 200, canceled.text
    assert canceled.json()["status"] == "canceling"
    final = wait_job(client, job_id, {"canceled", "completed"})
    assert final["status"] == "canceled"
    assert final["output_asset_ids"] == []
    attempt = client.get(f"/v1/jobs/{job_id}/attempts", headers=AUTH).json()["data"][0]
    assert attempt["status"] == "canceled" and attempt["safe_to_retry"] is True
    assert not (settings.storage_root / "jobs" / job_id / attempt["attempt_id"]).exists()


def test_execution_timeout_records_failure_and_allows_explicit_retry(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(client.app.state.scheduler, "execution_timeout", 0.05)
    parameters = {"mock_steps": 100, "mock_delay_seconds": 0.05}
    submitted = client.post("/v1/dev/mock-jobs", headers=AUTH, json={"parameters": parameters})
    assert submitted.status_code == 200, submitted.text
    job_id = submitted.json()["id"]
    first = wait_job(client, job_id, {"failed", "completed"})
    assert first["status"] == "failed" and first["error_code"] == "EXECUTION_TIMEOUT"
    assert first["output_asset_ids"] == []
    assert client.post(f"/v1/jobs/{job_id}/retry", headers=AUTH).status_code == 200
    second = wait_job(client, job_id, {"failed", "completed"})
    assert second["attempts"] == 2 and second["parameters"] == parameters
    attempts = client.get(f"/v1/jobs/{job_id}/attempts", headers=AUTH).json()["data"]
    assert [row["error_code"] for row in attempts] == ["EXECUTION_TIMEOUT", "EXECUTION_TIMEOUT"]
    assert attempts[0]["attempt_id"] != attempts[1]["attempt_id"]


def test_cancel_wins_race_with_output_completion(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    entered = Event()
    release = Event()
    original_complete = JobService.complete

    async def pause_before_commit(
        service: JobService, claim, output_files, result_metadata, **kwargs
    ) -> list[str]:
        entered.set()
        await asyncio.to_thread(release.wait, 3)
        return await original_complete(service, claim, output_files, result_metadata, **kwargs)

    monkeypatch.setattr(JobService, "complete", pause_before_commit)
    submitted = client.post("/v1/dev/mock-jobs", headers=AUTH, json={"parameters": {}})
    assert submitted.status_code == 200
    job_id = submitted.json()["id"]
    assert entered.wait(3), "executor never reached output transaction"
    canceled = client.post(f"/v1/jobs/{job_id}/cancel", headers=AUTH)
    release.set()
    assert canceled.status_code == 200, canceled.text
    final = wait_job(client, job_id, {"canceled", "completed"})
    assert final["status"] == "canceled"
    assert final["output_asset_ids"] == []


@pytest.mark.asyncio
async def test_output_derivation_and_completion_share_one_transaction(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    engine, sessions, service = await create_store(tmp_path)
    monkeypatch.setattr(settings, "storage_root", tmp_path)
    try:
        source_path = tmp_path / "original.png"
        Image.new("RGB", (8, 8), "red").save(source_path)
        async with sessions() as session:
            source = Asset(
                filename=source_path.name, media_type="image/png", path=str(source_path),
                sha256="source", size=source_path.stat().st_size,
            )
            session.add(source)
            await session.commit()
        job = (await create_job(service, inputs=[source.id], parameters={"seed": 42})).job
        claim = await service.claim_next("worker")
        assert claim is not None
        await service.transition(claim, "running", expected={"preparing"}, message="started")
        await service.transition(claim, "postprocessing", expected={"running"}, message="ready")
        output = tmp_path / "jobs" / job.id / claim.attempt_id / "output" / "new.png"
        output.parent.mkdir(parents=True)
        Image.new("RGB", (8, 8), "blue").save(output)
        output_ids = await service.complete(
            claim, [output], {}, derivations={output: OutputDerivation(source.id, "mock-transform")}
        )
        async with sessions() as session:
            edge = await session.scalar(select(AssetDerivation).where(AssetDerivation.job_id == job.id))
            assert edge is not None and edge.source_asset_id == source.id
            assert edge.derived_asset_id == output_ids[0] and edge.parameters == {"seed": 42}
        assert (await service.get(job.id)).status == "completed"
        assert (await service.attempts(job.id))[0].output_asset_ids == output_ids
    finally:
        await engine.dispose()


@pytest.mark.asyncio
async def test_restart_recovers_incomplete_without_replaying_completed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    await asyncio.to_thread(alembic, tmp_path, "upgrade", "head")
    engine = create_async_engine(f"sqlite+aiosqlite:///{tmp_path / 'migration-test.sqlite3'}")
    configure_sqlite_engine(engine)
    sessions = async_sessionmaker(engine, expire_on_commit=False)
    service = JobService(sessions)
    storage_root = tmp_path / "service-storage"
    try:
        active = (await create_job(service, priority=10)).job
        active_claim = await service.claim_next("old-worker")
        assert active_claim is not None and active_claim.job_id == active.id
        await service.transition(active_claim, "running", expected={"preparing"}, message="started")
        external = (await service.create(
            job_type="external", model_id="external", engine_id="external",
            priority=0, input_asset_ids=[], parameters={}, idempotency_key=None,
        )).job
        assert await service.claim_next("old-external-worker", engine_ids=["external"]) is not None
        queued = (await create_job(service, priority=1)).job
        completed = (await create_job(service, priority=0)).job
        async with sessions() as session, session.begin():
            await session.execute(
                update(Job)
                .where(Job.id == completed.id)
                .values(status="completed", finished_at=datetime.now(UTC), progress=1.0)
            )
            session.add(JobEvent(job_id=completed.id, status="completed", message="already done"))

        monkeypatch.setattr(main, "Session", sessions)
        monkeypatch.setattr(main, "engine", engine)
        monkeypatch.setattr(settings, "storage_root", storage_root)
        monkeypatch.setattr(settings, "environment", "test")

        async def init_test_db() -> None:
            storage_root.mkdir(parents=True, exist_ok=True)
            async with engine.begin() as connection:
                await connection.run_sync(Base.metadata.create_all)

        monkeypatch.setattr(main, "init_db", init_test_db)
        app = main.create_app()
        with TestClient(app):
            task_handle = app.state.scheduler.task
            deadline = time.monotonic() + 3
            while time.monotonic() < deadline:
                current_queued = await service.get(queued.id)
                if current_queued is not None and current_queued.status == "completed":
                    break
                await asyncio.sleep(0.02)
            assert task_handle is not None and not task_handle.done()
        assert task_handle is not None and task_handle.done()

        recovered = await service.get(active.id)
        assert recovered is not None and recovered.status == "interrupted"
        assert recovered.attempts == 1
        old_attempts = await service.attempts(active.id)
        assert len(old_attempts) == 1 and old_attempts[0].status == "interrupted"
        assert old_attempts[0].safe_to_retry is True
        assert (await service.get(external.id)).status == "interrupted"
        with pytest.raises(JobConflict, match="unconfirmed"):
            await service.retry(external.id, 3)
        stored_queued = await service.get(queued.id)
        assert stored_queued is not None and stored_queued.status == "completed"
        assert stored_queued.attempts == 1
        stored_completed = await service.get(completed.id)
        assert stored_completed is not None and stored_completed.status == "completed"
        assert stored_completed.attempts == 0
    finally:
        await engine.dispose()


@pytest.mark.asyncio
async def test_runner_shutdown_leaves_no_scheduler_coroutine(tmp_path: Path) -> None:
    engine, sessions, service = await create_store(tmp_path)
    try:
        from app.engines.base import EngineRegistry, MockEngine

        engines = EngineRegistry()
        engines.register(MockEngine())
        runner = JobRunner(sessions, engines, tmp_path / "storage", poll_interval=0.01)
        job = (await create_job(service, parameters={"mock_steps": 100, "mock_delay_seconds": 1})).job
        runner.start()
        task = runner.task
        assert task is not None and not task.done()
        async with asyncio.timeout(3):
            while (await service.get(job.id)).status != "running":
                await asyncio.sleep(0.01)
        await runner.stop(timeout=1)
        assert task.done() and runner.task is None
        assert (await service.get(job.id)).status == "interrupted"
        assert (await service.attempts(job.id))[0].safe_to_retry is True
    finally:
        await engine.dispose()
