import asyncio
import sys
from pathlib import Path

import pytest
from PIL import Image

from app.config.settings import GpuSettings, TelaSettings, settings
from app.engines.base import EngineRegistry
from app.engines.tela.command_builder import VerifiedOperation
from app.engines.tela.engine import TelaCliEngine
from app.engines.tela.progress import read_attempt_log
from app.gpu.leases import LeaseStore
from app.gpu.manager import GpuManager
from app.gpu.monitor import GpuProcess
from app.tasks.runner import JobRunner
from app.tasks.service import JobConflict, JobService
from tests.test_gpu_leases import SimulatedMonitor, simulated_device
from tests.test_gpu_scheduler import wait_state
from tests.test_job_scheduler import create_store

GPU_UUID = "GPU-a"


async def setup_tela(tmp_path: Path, monkeypatch, *, low_vram=False, timeout=4):
    db, sessions, service = await create_store(tmp_path)
    storage = tmp_path / "storage"
    monkeypatch.setattr(settings, "storage_root", storage)
    config = GpuSettings(
        min_free_vram_mb=1, monitor_interval_seconds=0.03, lease_heartbeat_seconds=0.08,
        lease_timeout_seconds=3, acquisition_timeout_seconds=4,
    )
    monitor = SimulatedMonitor(simulated_device(vram_mb=0 if low_vram else 4096))
    leases = LeaseStore(sessions, config.lease_timeout_seconds)
    gpu = GpuManager(config, monitor, leases, tmp_path / "locks")
    models = tmp_path / "model"
    models.mkdir()
    checkpoint = models / "test-png"
    Image.new("RGB", (8, 7), (10, 30, 50)).save(checkpoint, format="PNG")
    tool = tmp_path / "test_cli.py"
    tool.write_text("""
import os, shutil, signal, sys, time
from pathlib import Path
prompt, model, output = sys.argv[1:]
assert os.environ['CUDA_VISIBLE_DEVICES'] == 'GPU-a'
signal.signal(signal.SIGTERM, lambda *args: exit(0))
Path("started").touch()
print("fixture ready", flush=True)
if prompt == "wait":
    time.sleep(20)
elif prompt == "invalid":
    Path(output).write_text("not media")
elif prompt == "linked":
    Path(output).symlink_to(model)
elif prompt != "missing":
    shutil.copyfile(model, output)
""")
    engine = TelaCliEngine(
        TelaSettings(
            enabled=True, executable=sys.executable, model_root=models,
            execution_timeout_seconds=timeout, termination_grace_seconds=0.2,
        ),
        monitor, {"fixture": VerifiedOperation(
            "synthetic fixture only", frozenset({"prompt"}), (0, 0), "result.png",
            lambda params, model, inputs, output: (str(tool), params.prompt, str(model), str(output)),
        )}, {"fixture-model": checkpoint},
    )
    registry = EngineRegistry()
    registry.register(engine)
    runner = JobRunner(sessions, registry, storage, poll_interval=0.01, gpu_manager=gpu)
    runner.start()
    return db, service, runner, monitor, leases


async def enqueue(service: JobService, prompt: str) -> str:
    return (await service.create(
        job_type="fixture", model_id="fixture-model", engine_id="tela", priority=0,
        input_asset_ids=[], parameters={"prompt": prompt}, idempotency_key=None,
        model_config={"required_vram_mb": 10},
    )).job.id


@pytest.mark.asyncio
async def test_tela_child_starts_only_after_gpu_lease_and_publishes_validated_output(tmp_path, monkeypatch) -> None:
    db, service, runner, monitor, leases = await setup_tela(tmp_path, monkeypatch, low_vram=True)
    try:
        job_id = await enqueue(service, "success")
        await wait_state(service, job_id, "waiting_gpu", stage="GPU_INSUFFICIENT_VRAM")
        attempt = (await service.attempts(job_id))[0]
        assert not await leases.list() and attempt.output_asset_ids == []
        assert not (settings.storage_root / "jobs" / job_id / attempt.id / "started").exists()
        monitor.devices = (simulated_device(),)
        await wait_state(service, job_id, "completed")
        job = await service.get(job_id)
        assert job is not None and job.progress is None
        attempt = (await service.attempts(job_id))[0]
        assert attempt.result_metadata["process_id"] > 0
        assert (await leases.list())[0].status == "released"
        assert len(await service.output_asset_ids(job_id)) == 1
        log = read_attempt_log(settings.storage_root, job_id, attempt.id, 4096)
        assert log is not None and "fixture ready" in log["text"]
        assert any("tela_cli_started pid=" in event.message for event in await service.events(job_id))
    finally:
        await runner.stop(2)
        await db.dispose()


@pytest.mark.asyncio
@pytest.mark.parametrize("occupied", [False, True])
async def test_tela_cancel_confirmed_or_gpu_remains_blocked(tmp_path, monkeypatch, occupied) -> None:
    db, service, runner, monitor, leases = await setup_tela(tmp_path, monkeypatch)
    try:
        job_id = await enqueue(service, "wait")
        async with asyncio.timeout(4):
            while not list((settings.storage_root / "jobs").glob("*/*/started")):
                await asyncio.sleep(0.02)
        assert (await leases.list())[0].status == "active"
        if occupied:
            gpu = simulated_device()
            monitor.devices = (type(gpu)(id=0, uuid=GPU_UUID, processes=(GpuProcess(123),)),)
        assert await runner.cancel(job_id) == "canceling"
        await wait_state(service, job_id, "interrupted" if occupied else "canceled")
        lease = (await leases.list())[0]
        assert lease.status == ("blocked" if occupied else "released")
        assert not await service.output_asset_ids(job_id)
        job = await service.get(job_id)
        assert job is not None
        attempt = (await service.attempts(job_id))[0]
        directory = settings.storage_root / "jobs" / job_id / attempt.id
        assert (directory / "logs" / "tela.log").exists()
        if occupied:
            assert job.error_code == "TELA_TERMINATION_UNCONFIRMED" and (directory / "output").exists()
            with pytest.raises(JobConflict, match="GPU lease"):
                await service.retry(job_id, 3)
        else:
            assert not (directory / "output").exists()
    finally:
        await runner.stop(2)
        await db.dispose()


@pytest.mark.asyncio
@pytest.mark.parametrize(("prompt", "code"), [
    ("missing", "TELA_OUTPUT_MISSING"), ("invalid", "TELA_OUTPUT_INVALID"),
    ("linked", "TELA_OUTPUT_INVALID"),
])
async def test_zero_exit_does_not_publish_missing_or_invalid_outputs(tmp_path, monkeypatch, prompt, code) -> None:
    db, service, runner, _, leases = await setup_tela(tmp_path, monkeypatch)
    try:
        job_id = await enqueue(service, prompt)
        await wait_state(service, job_id, "failed")
        job = await service.get(job_id)
        assert job is not None and job.error_code == code
        assert not await service.output_asset_ids(job_id)
        assert (await leases.list())[0].status == "released"
    finally:
        await runner.stop(2)
        await db.dispose()


@pytest.mark.asyncio
async def test_tela_timeout_is_classified_and_releases_gpu_after_confirmation(tmp_path, monkeypatch) -> None:
    db, service, runner, _, leases = await setup_tela(tmp_path, monkeypatch, timeout=0.5)
    try:
        job_id = await enqueue(service, "wait")
        await wait_state(service, job_id, "failed")
        job = await service.get(job_id)
        assert job is not None and job.error_code == "TELA_EXECUTION_TIMEOUT"
        assert not await service.output_asset_ids(job_id)
        assert (await leases.list())[0].status == "released"
        attempt = (await service.attempts(job_id))[0]
        path = settings.storage_root / "jobs" / job_id / attempt.id / "logs" / "tela-execution.json"
        assert '"timed_out": true' in path.read_text()
    finally:
        await runner.stop(2)
        await db.dispose()
