import asyncio
import sys
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest
from sqlalchemy import update
from sqlalchemy.exc import IntegrityError

from app.config.settings import GpuSettings
from app.database import GpuLease
from app.gpu.leases import LeaseStore
from app.gpu.lock import GpuFileLock
from app.gpu.manager import MIB, GpuManager
from app.gpu.monitor import GpuDevice, GpuSnapshot
from app.gpu.resources import ResourceRequest
from app.tasks.service import JobClaim, JobConflict, JobService
from tests.test_job_scheduler import create_job, create_store


class SimulatedMonitor:
    def __init__(self, *devices: GpuDevice) -> None:
        self.devices = devices

    async def snapshot(self, *, fresh: bool = False) -> GpuSnapshot:
        return GpuSnapshot(True, self.devices, datetime.now(UTC))


def simulated_device(uuid: str = "GPU-a", index: int = 0, vram_mb: int = 4096) -> GpuDevice:
    return GpuDevice(id=index, uuid=uuid, name="Test GPU", total_bytes=vram_mb * MIB,
                     free_bytes=vram_mb * MIB, processes=())


async def waiting_claim(service: JobService, worker: str) -> JobClaim:
    await create_job(service)
    claim = await service.claim_next(worker)
    assert claim is not None
    await service.transition(claim, "waiting_gpu", expected={"preparing"}, message="test")
    return claim


@pytest.mark.asyncio
async def test_gpu_lease_concurrency_heartbeat_release_and_device_isolation(tmp_path: Path) -> None:
    engine, sessions, service = await create_store(tmp_path)
    try:
        store = LeaseStore(sessions, 30)
        manager = GpuManager(GpuSettings(), SimulatedMonitor(
            simulated_device(), simulated_device("GPU-b", 1),
        ), store, tmp_path / "locks")
        first = await waiting_claim(service, "worker-a")
        second = await waiting_claim(service, "worker-b")
        request_a = ResourceRequest(requires_gpu=True, preferred_gpu_uuid="GPU-a")
        results = await asyncio.gather(
            manager.try_acquire(first, request_a, "worker-a"),
            manager.try_acquire(second, request_a, "worker-b"),
        )
        winners = [held for held, _ in results if held is not None]
        assert len(winners) == 1
        held = winners[0]
        loser = second if held.owner.claim == first else first
        other, _ = await manager.try_acquire(
            loser, ResourceRequest(requires_gpu=True, preferred_gpu_uuid="GPU-b"), loser.worker_id
        )
        assert other is not None
        rows = await store.list(held_only=True)
        assert {lease.gpu_uuid for lease in rows} == {"GPU-a", "GPU-b"}
        before = next(row.heartbeat_at for row in rows if row.id == held.owner.lease_id)
        assert await store.heartbeat(held.owner)
        after = next(row.heartbeat_at for row in await store.list() if row.id == held.owner.lease_id)
        assert before is not None and after is not None and before < after
        assert not await store.release(replace(held.owner, lease_token="stale"))
        assert not await store.release(replace(held.owner, claim=loser))
        assert await manager.finish(held, confirmed=True)
        assert await store.release(held.owner)
        successor = await waiting_claim(service, "worker-c")
        next_lease, _ = await manager.try_acquire(successor, request_a, "worker-c")
        assert next_lease is not None and next_lease.owner.lease_id != held.owner.lease_id
        assert not await store.release(replace(next_lease.owner, lease_token=held.owner.lease_token))
        assert not await store.heartbeat(held.owner)
        assert await manager.finish(next_lease, confirmed=True)
        assert await manager.finish(other, confirmed=True)
        assert await store.list(held_only=True) == []
    finally:
        await engine.dispose()


@pytest.mark.asyncio
async def test_concurrent_lease_records_are_protected_by_sqlite_constraints(tmp_path: Path) -> None:
    engine, sessions, service = await create_store(tmp_path)
    try:
        first = await waiting_claim(service, "a")
        second = await waiting_claim(service, "b")
        store = LeaseStore(sessions, 30)
        # Exercise the SQLite layer independently from flock contention.
        initial, independent = await asyncio.gather(
            store.acquire(first, "GPU-a", 0, "a"), store.acquire(second, "GPU-b", 1, "b")
        )
        assert initial[0] is not None and independent[0] is not None
        async with sessions() as session:
            second_id = independent[0].lease_id
            with pytest.raises(IntegrityError):
                await session.execute(update(GpuLease).where(GpuLease.id == second_id).values(gpu_uuid="GPU-a"))
            await session.rollback()
        assert {row.gpu_uuid for row in await store.list(held_only=True)} == {"GPU-a", "GPU-b"}
    finally:
        await engine.dispose()


@pytest.mark.asyncio
async def test_invalid_claim_and_database_error_release_os_lock(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    engine, sessions, service = await create_store(tmp_path)
    try:
        store = LeaseStore(sessions, 30)
        manager = GpuManager(GpuSettings(), SimulatedMonitor(simulated_device()), store, tmp_path)
        claim = await waiting_claim(service, "ok")
        resource = ResourceRequest(requires_gpu=True)
        assert await manager.try_acquire(replace(claim, claim_token="invalid"), resource, "stale") == (None, "CLAIM_LOST")

        async def fail(*args):
            raise RuntimeError("database unavailable")

        with monkeypatch.context() as patch:
            patch.setattr(store, "acquire", fail)
            with pytest.raises(RuntimeError, match="database unavailable"):
                await manager.try_acquire(claim, resource, "ok")
        held, _ = await manager.try_acquire(claim, resource, "ok")
        assert held is not None
        assert await manager.finish(held, confirmed=True)
    finally:
        await engine.dispose()


CRASH_OWNER = """\
import asyncio
import sys
from pathlib import Path
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine
from app.gpu.lock import GpuFileLock
from app.gpu.leases import LeaseStore
from app.tasks.service import JobClaim

async def main():
    db_url, lock_dir, job, attempt, token = sys.argv[1:]
    lock = GpuFileLock(Path(lock_dir), "GPU-a")
    assert lock.acquire()
    db = create_async_engine(db_url)
    try:
        claim = JobClaim(job, attempt, 1, "child", token, "mock", "test", "mock", {}, {}, [])
        store = LeaseStore(async_sessionmaker(db, expire_on_commit=False), 20)
        lease, _ = await store.acquire(claim, "GPU-a", 0, "child")
        assert lease is not None
        print("ready", flush=True)
        await asyncio.Event().wait()
    finally:
        await db.dispose()
        lock.close()

asyncio.run(main())
"""


@pytest.mark.asyncio
async def test_dead_process_releases_flock_but_lease_remains_blocked(tmp_path: Path) -> None:
    engine, sessions, service = await create_store(tmp_path)
    client = None
    try:
        claim = await waiting_claim(service, "child")
        lock_dir = tmp_path / "locks"
        client = await asyncio.create_subprocess_exec(
            sys.executable, "-c", CRASH_OWNER, str(engine.url), str(lock_dir),
            claim.job_id, claim.attempt_id, claim.claim_token,
            stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE,
        )
        assert client.stdout is not None
        assert await asyncio.wait_for(client.stdout.readline(), timeout=4) == b"ready\n"
        store = LeaseStore(sessions, 20)
        manager = GpuManager(GpuSettings(), SimulatedMonitor(simulated_device()), store, lock_dir)
        async with sessions() as session, session.begin():
            await session.execute(update(GpuLease).values(expires_at=datetime.now(UTC) - timedelta(seconds=1)))
        status = await manager.status()
        assert status["devices"][0]["blocking_reason"] == "GPU_LEASE_HEARTBEAT_EXPIRED"
        await manager.recover()
        assert (await store.list(held_only=True))[0].status == "active"
        client.kill()
        await asyncio.wait_for(client.communicate(), timeout=4)
        probe = GpuFileLock(lock_dir, "GPU-a")
        assert probe.acquire()
        probe.close()
        await manager.recover()
        await service.recover_incomplete()
        assert (await service.get(claim.job_id)).status == "interrupted"
        blocked = (await store.list(held_only=True))[0]
        assert blocked.status == "blocked" and blocked.reason == "OWNER_LOCK_MISSING"
        with pytest.raises(JobConflict, match="GPU lease"):
            await service.retry(claim.job_id, 3)
        next_claim = await waiting_claim(service, "new")
        assert await manager.try_acquire(
            next_claim, ResourceRequest(requires_gpu=True), "new"
        ) == (None, "OWNER_LOCK_MISSING")
    finally:
        if client is not None and client.returncode is None:
            client.kill()
            await client.wait()
        await engine.dispose()


@pytest.mark.asyncio
async def test_old_attempt_of_same_job_cannot_access_replacement_lease(tmp_path: Path) -> None:
    engine, sessions, service = await create_store(tmp_path)
    try:
        old = await waiting_claim(service, "old")
        store = LeaseStore(sessions, 30)
        manager = GpuManager(GpuSettings(), SimulatedMonitor(simulated_device()), store, tmp_path)
        request = ResourceRequest(requires_gpu=True)
        first, _ = await manager.try_acquire(old, request, "old")
        assert first is not None and await manager.finish(first, confirmed=True)
        await service.fail(old, "TEST_FAILURE", "retry")
        await service.retry(old.job_id, 3)
        new = await service.claim_next("new")
        assert new is not None and old.job_id == new.job_id and old.attempt_id != new.attempt_id
        await service.transition(new, "waiting_gpu", expected={"preparing"}, message="retry")
        second, _ = await manager.try_acquire(new, request, "new")
        assert second is not None
        stale = replace(second.owner, claim=old)
        assert not await store.heartbeat(stale)
        assert not await store.release(stale)
        assert await store.release(first.owner)
        assert (await store.list(held_only=True))[0].id == second.owner.lease_id
        assert await manager.finish(second, confirmed=True)
    finally:
        await engine.dispose()
