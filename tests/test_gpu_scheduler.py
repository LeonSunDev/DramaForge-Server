import asyncio
from typing import Any

import pytest
from fastapi.testclient import TestClient

from app.config.settings import GpuSettings
from app.engines.base import EngineRegistry, EngineResult, ExecutionContext, MockEngine
from app.gpu.leases import LeaseStore
from app.gpu.manager import GpuManager
from app.gpu.resources import ResourceRequest
from app.tasks.runner import JobRunner
from app.tasks.service import JobConflict, JobService
from tests.test_gpu_leases import SimulatedMonitor, simulated_device
from tests.test_job_scheduler import AUTH, create_store, wait_job


class SimulatedGpuEngine(MockEngine):
    name = "gpu-test"

    def __init__(self, leases: LeaseStore) -> None:
        self.leases = leases
        self.started = asyncio.Event()
        self.release_entered = asyncio.Event()
        self.release_gate = asyncio.Event()
        self.release_gate.set()
        self.concurrent = 0
        self.peak = 0

    def capabilities(self) -> dict[str, Any]:
        return {**super().capabilities(), "requires_gpu": True}

    def resource_request(self, model_config: dict[str, Any]) -> ResourceRequest:
        return ResourceRequest(requires_gpu=True, required_vram_mb=2048)

    async def prepare(self, context: ExecutionContext) -> None:
        assert context.gpu_uuid == "GPU-a"
        assert context.gpu_index == 0
        held = await self.leases.list(held_only=True)
        assert len(held) == 1 and held[0].id == context.gpu_lease_id
        await super().prepare(context)

    async def execute(self, context: ExecutionContext) -> EngineResult:
        self.started.set()
        self.concurrent += 1
        self.peak = max(self.peak, self.concurrent)
        try:
            return await super().execute(context)
        finally:
            self.concurrent -= 1

    async def release(self, context: ExecutionContext) -> bool:
        self.release_entered.set()
        await self.release_gate.wait()
        return not context.parameters.get("unconfirmed", False)


async def enqueue(service: JobService, **parameters: Any) -> str:
    return (await service.create(
        job_type="mock", model_id="test-gpu", engine_id="gpu-test", priority=0,
        input_asset_ids=[], parameters=parameters, idempotency_key=None,
    )).job.id


async def wait_state(service: JobService, job_id: str, state: str, *, stage: str | None = None) -> None:
    async with asyncio.timeout(4):
        while True:
            job = await service.get(job_id)
            assert job is not None
            if job.status == state and (stage is None or job.current_stage == stage):
                return
            if job.status in {"completed", "failed", "canceled", "interrupted"}:
                pytest.fail(f"Expected {state}, got {job.status}: {job.error_message}")
            await asyncio.sleep(0.01)


async def setup_runner(tmp_path, monkeypatch, *, free_mb=4096, wait=1, execution_timeout=5):
    from app.config.settings import settings

    db, sessions, service = await create_store(tmp_path)
    monkeypatch.setattr(settings, "storage_root", tmp_path / "storage")
    config = GpuSettings(
        min_free_vram_mb=1024, lease_heartbeat_seconds=0.015, lease_timeout_seconds=0.5,
        acquisition_timeout_seconds=wait, monitor_interval_seconds=0.015,
    )
    monitor = SimulatedMonitor(simulated_device(vram_mb=free_mb))
    leases = LeaseStore(sessions, config.lease_timeout_seconds)
    gpu = GpuManager(config, monitor, leases, tmp_path / "gpu-locks")
    executor = SimulatedGpuEngine(leases)
    registry = EngineRegistry()
    registry.register(executor)
    runner = JobRunner(
        sessions, registry, settings.storage_root, poll_interval=0.01,
        execution_timeout=execution_timeout, gpu_manager=gpu,
    )
    runner.start()
    return db, service, runner, executor, monitor, leases


@pytest.mark.asyncio
async def test_scheduled_jobs_wait_for_vram_and_never_overlap_on_same_gpu(tmp_path, monkeypatch) -> None:
    db, service, runner, executor, monitor, leases = await setup_runner(tmp_path, monkeypatch, free_mb=2000)
    assert runner.gpu_manager is not None
    competitor = JobRunner(
        runner.sessions, runner.engines, runner.storage_root, poll_interval=0.01,
        execution_timeout=5, gpu_manager=runner.gpu_manager,
    )
    try:
        first = await enqueue(service, mock_steps=15)
        await wait_state(service, first, "waiting_gpu", stage="GPU_INSUFFICIENT_VRAM")
        assert not executor.started.is_set() and await leases.list() == []
        monitor.devices = (simulated_device(),)
        await wait_state(service, first, "running")
        competitor.start()
        second = await enqueue(service)
        await wait_state(service, second, "waiting_gpu", stage="GPU_LOCK_BUSY")
        await wait_state(service, first, "completed")
        await wait_state(service, second, "completed")
        assert executor.peak == 1
        assert len(await leases.list()) == 2 and await leases.list(held_only=True) == []
        assert len(await service.output_asset_ids(first)) == 1
    finally:
        await competitor.stop(1)
        await runner.stop(1)
        await db.dispose()


@pytest.mark.asyncio
async def test_gpu_wait_timeout_cancel_waiting_and_cancel_queued(tmp_path, monkeypatch) -> None:
    db, service, runner, executor, _, leases = await setup_runner(tmp_path, monkeypatch, free_mb=1, wait=0.25)
    try:
        first = await enqueue(service)
        await wait_state(service, first, "waiting_gpu", stage="GPU_INSUFFICIENT_VRAM")
        queued = await enqueue(service)
        assert await runner.cancel(queued) == "canceled"
        await wait_state(service, first, "failed")
        failed = await service.get(first)
        assert failed is not None and failed.error_code == "GPU_ACQUISITION_TIMEOUT"
        second = await enqueue(service)
        await wait_state(service, second, "waiting_gpu", stage="GPU_INSUFFICIENT_VRAM")
        assert await runner.cancel(second) == "canceling"
        await wait_state(service, second, "canceled")
        assert not executor.started.is_set() and not await leases.list()
    finally:
        await runner.stop(1)
        await db.dispose()


@pytest.mark.asyncio
async def test_cancel_running_holds_gpu_until_executor_confirms_stop(tmp_path, monkeypatch) -> None:
    db, service, runner, executor, _, leases = await setup_runner(tmp_path, monkeypatch)
    try:
        executor.release_gate.clear()
        job_id = await enqueue(service, mock_steps=100, mock_delay_seconds=0.1)
        await wait_state(service, job_id, "running")
        await asyncio.wait_for(executor.started.wait(), timeout=2)
        before = (await leases.list(held_only=True))[0]
        assert await runner.cancel(job_id) == "canceling"
        await asyncio.wait_for(executor.release_entered.wait(), timeout=2)
        assert (await leases.list(held_only=True))[0].status == "active"
        assert (await service.get(job_id)).status == "canceling"
        async with asyncio.timeout(1):
            while (await leases.list(held_only=True))[0].heartbeat_at == before.heartbeat_at:
                await asyncio.sleep(0.01)
        executor.release_gate.set()
        await wait_state(service, job_id, "canceled")
        assert not await leases.list(held_only=True)
        assert not await service.output_asset_ids(job_id)
    finally:
        executor.release_gate.set()
        await runner.stop(1)
        await db.dispose()


@pytest.mark.asyncio
@pytest.mark.parametrize("timeout", [False, True])
async def test_failure_releases_gpu_after_confirmed_stop(tmp_path, monkeypatch, timeout) -> None:
    db, service, runner, _, _, leases = await setup_runner(tmp_path, monkeypatch, execution_timeout=0.2)
    try:
        job_id = await enqueue(service, mock_fail=True, mock_steps=100 if timeout else 1)
        await wait_state(service, job_id, "failed")
        job = await service.get(job_id)
        assert job is not None and job.error_code == ("EXECUTION_TIMEOUT" if timeout else "MOCK_FAILURE")
        assert (await leases.list())[0].status == "released"
    finally:
        await runner.stop(1)
        await db.dispose()


@pytest.mark.asyncio
async def test_unconfirmed_release_blocks_gpu_and_prohibits_retry(tmp_path, monkeypatch) -> None:
    db, service, runner, _, _, leases = await setup_runner(tmp_path, monkeypatch, wait=0.15)
    try:
        job_id = await enqueue(service, unconfirmed=True)
        await wait_state(service, job_id, "interrupted")
        assert await service.output_asset_ids(job_id) == []
        blocked = (await leases.list(held_only=True))[0]
        assert blocked.status == "blocked" and blocked.reason == "EXECUTION_STOP_UNCONFIRMED"
        with pytest.raises(JobConflict, match="termination"):
            await service.retry(job_id, 3)
        successor = await enqueue(service)
        await wait_state(service, successor, "failed")
        assert len(await leases.list()) == 1
    finally:
        await runner.stop(1)
        await db.dispose()


def test_cpu_mock_downloads_without_gpu_lease(client: TestClient) -> None:
    submitted = client.post("/v1/dev/mock-jobs", headers=AUTH, json={})
    assert submitted.status_code == 200
    job_id = submitted.json()["id"]
    job = wait_job(client, job_id, {"completed", "failed"})
    assert job["status"] == "completed"
    assert client.get(f"/v1/jobs/{job_id}/content", headers=AUTH).content.startswith(b"\x89PNG")
    assert client.get("/v1/gpu/leases", headers=AUTH).json() == {"data": []}
    assert client.get("/v1/gpu/leases").status_code == 401


def test_gpu_status_api_includes_observed_device_and_waiting_count(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    monitor = SimulatedMonitor(simulated_device(vram_mb=512))
    monkeypatch.setattr(client.app.state.gpu, "monitor", monitor)
    assert client.get("/v1/gpu/status").status_code == 401
    response = client.get("/v1/gpu/status", headers=AUTH)
    assert response.status_code == 200
    status = response.json()
    assert status["nvml_available"] is True and status["waiting_gpu_jobs"] == 0
    device = status["devices"][0]
    assert device["uuid"] == "GPU-a" and device["free_bytes"] == 512 * 1024 * 1024
    assert device["blocking_reason"] == "GPU_INSUFFICIENT_VRAM" and not device["schedulable"]
    assert status["held_leases"] == [] and device["temperature_c"] is None
