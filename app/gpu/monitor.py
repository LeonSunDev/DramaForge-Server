from __future__ import annotations

import asyncio
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from functools import partial
from time import monotonic
from typing import Any, Protocol, TypeVar

T = TypeVar("T")


@dataclass(frozen=True)
class GpuProcess:
    pid: int | None
    used_bytes: int | None = None


@dataclass(frozen=True)
class GpuDevice:
    id: int
    uuid: str | None
    name: str | None = None
    total_bytes: int | None = None
    used_bytes: int | None = None
    free_bytes: int | None = None
    utilization_percent: int | None = None
    memory_utilization_percent: int | None = None
    temperature_c: int | None = None
    driver_version: str | None = None
    processes: tuple[GpuProcess, ...] | None = None
    compute_capability: str | None = None
    architecture: str | None = None


@dataclass(frozen=True)
class GpuSnapshot:
    nvml_available: bool
    devices: tuple[GpuDevice, ...]
    collected_at: datetime
    reason: str | None = None


class GpuMonitor(Protocol):
    async def snapshot(self, *, fresh: bool = False) -> GpuSnapshot: ...


def _text(value: Any) -> str | None:
    if isinstance(value, bytes):
        return value.decode(errors="replace")
    return value if isinstance(value, str) else None


def _number(value: Any) -> int | None:
    # NVML may represent an unavailable byte count as UINT64_MAX.
    return value if isinstance(value, int) and 0 <= value < 2**64 - 1 else None


def _architecture(capability: Any) -> tuple[str | None, str | None]:
    if not isinstance(capability, tuple) or len(capability) != 2:
        return None, None
    major, minor = capability
    if type(major) is not int or type(minor) is not int or major < 1 or minor < 0:
        return None, None
    compute = f"{major}.{minor}"
    generation = {
        (7, 5): "Turing", (8, 0): "Ampere", (8, 6): "Ampere", (8, 9): "Ada Lovelace",
        (9, 0): "Hopper", (10, 0): "Blackwell", (10, 1): "Blackwell", (12, 0): "Blackwell",
    }.get((major, minor), "NVIDIA CUDA")
    return compute, f"{generation} (SM {major}{minor})"


def read_nvml(nvml: Any) -> GpuSnapshot:
    collected_at = datetime.now(UTC)
    try:
        nvml.nvmlInit()
    except (nvml.NVMLError, OSError, AttributeError) as exc:
        return GpuSnapshot(False, (), collected_at, type(exc).__name__)

    def optional(read: Callable[[], T]) -> T | None:
        try:
            return read()
        except (nvml.NVMLError, AttributeError, OSError):
            return None

    try:
        count = optional(lambda: nvml.nvmlDeviceGetCount())
        if count is None or count == 0:
            return GpuSnapshot(True, (), collected_at, "NO_DEVICES" if count == 0 else "DEVICE_ENUMERATION_FAILED")
        driver = _text(optional(lambda: nvml.nvmlSystemGetDriverVersion()))
        devices = []
        get_handle = getattr(nvml, "nvmlDeviceGetHandleByIndex", None)
        for index in range(count):
            handle = optional(partial(get_handle, index)) if get_handle is not None else None
            if handle is None:
                devices.append(GpuDevice(id=index, uuid=None, driver_version=driver))
                continue

            def probe(method: str, *args: Any, handle: Any = handle) -> Any:
                return optional(lambda: getattr(nvml, method)(handle, *args))

            memory = probe("nvmlDeviceGetMemoryInfo")
            rates = probe("nvmlDeviceGetUtilizationRates")
            processes = probe("nvmlDeviceGetComputeRunningProcesses")
            compute_capability, architecture = _architecture(probe("nvmlDeviceGetCudaComputeCapability"))
            devices.append(GpuDevice(
                id=index,
                uuid=_text(probe("nvmlDeviceGetUUID")),
                name=_text(probe("nvmlDeviceGetName")),
                total_bytes=_number(getattr(memory, "total", None)),
                used_bytes=_number(getattr(memory, "used", None)),
                free_bytes=_number(getattr(memory, "free", None)),
                utilization_percent=_number(getattr(rates, "gpu", None)),
                memory_utilization_percent=_number(getattr(rates, "memory", None)),
                temperature_c=_number(probe("nvmlDeviceGetTemperature", getattr(nvml, "NVML_TEMPERATURE_GPU", 0))),
                driver_version=driver,
                processes=None if processes is None else tuple(
                    GpuProcess(
                        _number(getattr(process, "pid", None)),
                        _number(getattr(process, "usedGpuMemory", None)),
                    )
                    for process in processes
                ),
                compute_capability=compute_capability,
                architecture=architecture,
            ))
        return GpuSnapshot(True, tuple(devices), collected_at)
    finally:
        optional(lambda: nvml.nvmlShutdown())


def devices() -> GpuSnapshot:
    try:
        import pynvml
    except (ImportError, OSError):
        return GpuSnapshot(False, (), datetime.now(UTC), "NVML_UNAVAILABLE")
    return read_nvml(pynvml)


class NvmlMonitor:
    def __init__(self, interval: float, reader: Callable[[], GpuSnapshot] = devices) -> None:
        self.interval = interval
        self.reader = reader
        self._sample: GpuSnapshot | None = None
        self._refresh_at = 0.0
        self._task: asyncio.Task[GpuSnapshot] | None = None

    async def snapshot(self, *, fresh: bool = False) -> GpuSnapshot:
        if self._task is not None and self._task.done():
            self._sample = self._task.result()
            self._refresh_at = monotonic() + self.interval
            self._task = None
        if not fresh and self._sample is not None and monotonic() < self._refresh_at:
            return self._sample
        if self._task is None:
            self._task = asyncio.create_task(asyncio.to_thread(self.reader))
        task = self._task
        try:
            sample = await asyncio.wait_for(asyncio.shield(task), timeout=2.0)
        except TimeoutError:
            return GpuSnapshot(False, (), datetime.now(UTC), "NVML_SAMPLE_TIMEOUT")
        if self._task is task:
            self._sample = sample
            self._refresh_at = monotonic() + self.interval
            self._task = None
        return sample
