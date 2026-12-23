import asyncio
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from pathlib import Path
from threading import Event
from types import SimpleNamespace
from typing import Any

import pytest
from pydantic import ValidationError
from sqlalchemy.ext.asyncio import async_sessionmaker

from app.config.settings import GpuSettings, load_settings
from app.gpu.leases import LeaseStore
from app.gpu.manager import MIB, GpuManager
from app.gpu.monitor import GpuDevice, GpuSnapshot, NvmlMonitor, read_nvml
from app.gpu.resources import ResourceRequest


class FakeNvml:
    class NVMLError(Exception):
        pass

    NVML_TEMPERATURE_GPU = 0

    def __init__(self, *, unavailable: bool = False) -> None:
        self.unavailable = unavailable
        self.shutdown = 0

    def nvmlInit(self) -> None:
        if self.unavailable:
            raise self.NVMLError

    def nvmlShutdown(self) -> None:
        self.shutdown += 1

    def nvmlDeviceGetCount(self) -> int:
        return 1

    def nvmlSystemGetDriverVersion(self) -> bytes:
        return b"test-driver"

    def nvmlDeviceGetHandleByIndex(self, index: int) -> int:
        return index

    def nvmlDeviceGetMemoryInfo(self, _handle: int) -> Any:
        return SimpleNamespace(total=24 * 1024 * MIB, used=4 * MIB, free=24 * 1024 * MIB - 4 * MIB)

    def nvmlDeviceGetUUID(self, _handle: int) -> bytes:
        return b"GPU-test01"

    def nvmlDeviceGetName(self, _handle: int) -> str:
        return "Test GPU"

    def nvmlDeviceGetCudaComputeCapability(self, _handle: int) -> tuple[int, int]:
        return 8, 6

    def nvmlDeviceGetUtilizationRates(self, _handle: int) -> Any:
        return SimpleNamespace(gpu=25, memory=10)

    def nvmlDeviceGetTemperature(self, _handle: int, _kind: int) -> int:
        raise self.NVMLError

    def nvmlDeviceGetComputeRunningProcesses(self, _handle: int) -> list[Any]:
        return [SimpleNamespace(pid=123, usedGpuMemory=2**64 - 1)]


def test_nvml_unavailable_is_reported_without_shutdown() -> None:
    nvml = FakeNvml(unavailable=True)
    snapshot = read_nvml(nvml)
    assert not snapshot.nvml_available and snapshot.devices == ()
    assert snapshot.reason == "NVMLError" and nvml.shutdown == 0


def test_nvml_fields_and_unknown_values() -> None:
    nvml = FakeNvml()
    snapshot = read_nvml(nvml)
    assert snapshot.nvml_available and nvml.shutdown == 1
    device = snapshot.devices[0]
    assert (device.uuid, device.id, device.name, device.driver_version) == (
        "GPU-test01", 0, "Test GPU", "test-driver"
    )
    assert (device.free_bytes, device.used_bytes) == (24 * 1024 * MIB - 4 * MIB, 4 * MIB)
    assert device.utilization_percent == 25 and device.memory_utilization_percent == 10
    assert device.temperature_c is None and snapshot.collected_at.tzinfo == UTC
    assert (device.compute_capability, device.architecture) == ("8.6", "Ampere (SM 86)")
    assert device.processes is not None and device.processes[0].pid == 123
    assert device.processes[0].used_bytes is None


@pytest.mark.asyncio
async def test_monitor_runs_off_loop_and_caches_completed_read() -> None:
    start, release = Event(), Event()
    calls = 0

    def read() -> GpuSnapshot:
        nonlocal calls
        calls += 1
        start.set()
        assert release.wait(2)
        return GpuSnapshot(True, (), datetime.now(UTC))

    monitor = NvmlMonitor(10, read)
    pending = asyncio.create_task(monitor.snapshot())
    try:
        assert await asyncio.to_thread(start.wait, 1)
        assert not pending.done()
    finally:
        release.set()
    first = await pending
    assert await monitor.snapshot() is first
    assert calls == 1
    assert await monitor.snapshot(fresh=True) is not first and calls == 2


def test_vram_rechecks_stale_unknown_and_external_state(tmp_path: Path) -> None:
    config = GpuSettings(allowed_devices=[1], min_free_vram_mb=1024, monitor_interval_seconds=1)
    manager = GpuManager(config, NvmlMonitor(1), LeaseStore(async_sessionmaker(), 30), tmp_path)
    sample = GpuSnapshot(True, (), datetime.now(UTC))
    gpu = GpuDevice(id=1, uuid="GPU-a", free_bytes=3000 * MIB, processes=())
    demand = ResourceRequest(requires_gpu=True, required_vram_mb=2000)
    assert manager.precheck(sample, gpu, demand) == "GPU_INSUFFICIENT_VRAM"
    assert manager.precheck(sample, gpu, ResourceRequest(requires_gpu=True)) is None
    assert manager.precheck(sample, replace(gpu, id=2), demand) == "GPU_NOT_ALLOWED"
    assert manager.precheck(sample, replace(gpu, free_bytes=None), demand) == "GPU_MEMORY_UNKNOWN"
    assert manager.precheck(sample, replace(gpu, processes=None), demand) == "GPU_PROCESSES_UNKNOWN"
    stale = replace(sample, collected_at=sample.collected_at - timedelta(seconds=30))
    assert manager.precheck(stale, gpu, demand) == "GPU_MONITOR_STALE"
    occupied = read_nvml(FakeNvml()).devices[0]
    assert manager.precheck(sample, replace(occupied, id=1), demand) == "GPU_EXTERNAL_COMPUTE_PROCESS"


def test_custom_and_recommended_budgets_recheck_live_free_memory(tmp_path: Path) -> None:
    config = GpuSettings(min_free_vram_mb=1024)
    manager = GpuManager(config, NvmlMonitor(1), LeaseStore(async_sessionmaker(), 30), tmp_path)
    now = datetime.now(UTC)
    device = GpuDevice(id=0, uuid="GPU-a", total_bytes=12 * 1024 * MIB,
                       free_bytes=11 * 1024 * MIB, processes=())
    sample = GpuSnapshot(True, (device,), now)
    recommended = ResourceRequest(requires_gpu=True, use_recommended_vram_budget=True)
    assert manager.precheck(sample, device, recommended) is None
    too_low = replace(device, free_bytes=8 * 1024 * MIB)
    assert manager.precheck(GpuSnapshot(True, (too_low,), now), too_low, recommended) == "GPU_INSUFFICIENT_VRAM"
    custom = ResourceRequest(requires_gpu=True, required_vram_mb=8 * 1024)
    assert manager.precheck(sample, device, custom) is None
    assert manager.precheck(GpuSnapshot(True, (too_low,), now), too_low, custom) == "GPU_INSUFFICIENT_VRAM"


def test_gpu_yaml_and_environment_override(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    path = tmp_path / "config.yaml"
    path.write_text("gpu:\n  min_free_vram_mb: 2048\n  allowed_devices: [0, GPU-example]\n")
    monkeypatch.setenv("DF_CONFIG_FILE", str(path))
    monkeypatch.setenv("DF_GPU__MIN_FREE_VRAM_MB", "512")
    assert load_settings().gpu.min_free_vram_mb == 512
    assert load_settings().gpu.allowed_devices == [0, "GPU-example"]
    monkeypatch.setenv("DF_GPU__MAX_CONCURRENT_JOBS_PER_DEVICE", "2")
    with pytest.raises(ValidationError, match="max_concurrent"):
        load_settings()
