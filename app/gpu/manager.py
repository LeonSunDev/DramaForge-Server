from __future__ import annotations

import asyncio
import logging
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any

from app.config.settings import GpuSettings
from app.database import GpuLease
from app.gpu.budgets import suggest_vram_budget
from app.gpu.leases import LeaseOwner, LeaseStore
from app.gpu.lock import GpuFileLock
from app.gpu.monitor import GpuDevice, GpuMonitor, GpuSnapshot
from app.gpu.resources import ResourceRequest

if TYPE_CHECKING:
    from app.tasks.service import JobClaim

logger = logging.getLogger(__name__)
MIB = 1024 * 1024


def utc(value: datetime) -> datetime:
    return value.replace(tzinfo=UTC) if value.tzinfo is None else value.astimezone(UTC)


@dataclass(frozen=True)
class GpuAllocation:
    owner: LeaseOwner
    lock: GpuFileLock


class GpuManager:
    def __init__(
        self, config: GpuSettings, monitor: GpuMonitor, leases: LeaseStore,
        lock_directory: Path,
    ) -> None:
        self.config = config
        self.monitor = monitor
        self.leases = leases
        self.lock_directory = lock_directory

    def allowed(self, device: GpuDevice) -> bool:
        allowed = self.config.allowed_devices
        return not allowed or any(str(value) in {device.uuid, str(device.id)} for value in allowed)

    def precheck(self, sample: GpuSnapshot, device: GpuDevice, request: ResourceRequest) -> str | None:
        if not self.config.enabled:
            return "GPU_DISABLED"
        if not sample.nvml_available:
            return sample.reason or "NVML_UNAVAILABLE"
        age = (datetime.now(UTC) - utc(sample.collected_at)).total_seconds()
        if age < 0 or age > max(1.0, 3 * self.config.monitor_interval_seconds):
            return "GPU_MONITOR_STALE"
        if not device.uuid:
            return "GPU_UUID_UNAVAILABLE"
        if not self.allowed(device):
            return "GPU_NOT_ALLOWED"
        if request.preferred_gpu_uuid and request.preferred_gpu_uuid != device.uuid:
            return "GPU_PREFERENCE_MISMATCH"
        if device.processes is None:
            return "GPU_PROCESSES_UNKNOWN"
        if device.processes:
            return "GPU_EXTERNAL_COMPUTE_PROCESS"
        if device.free_bytes is None:
            return "GPU_MEMORY_UNKNOWN"
        required_vram_mb = request.required_vram_mb
        if required_vram_mb is None and request.use_recommended_vram_budget:
            suggestion = suggest_vram_budget(
                device.total_bytes, device.free_bytes, minimum_reserve_mb=self.config.min_free_vram_mb,
            )
            required_vram_mb = suggestion.budget_mb
            if required_vram_mb is None:
                return "GPU_INSUFFICIENT_VRAM"
        if device.free_bytes < (self.config.min_free_vram_mb + (required_vram_mb or 0)) * MIB:
            return "GPU_INSUFFICIENT_VRAM"
        return None

    async def try_acquire(
        self, claim: JobClaim, request: ResourceRequest, instance_id: str
    ) -> tuple[GpuAllocation | None, str]:
        if not self.config.enabled:
            return None, "GPU_DISABLED"
        sample = await self.monitor.snapshot()
        reason = sample.reason or "NO_DEVICES"
        for device in sample.devices:
            denial = self.precheck(sample, device, request)
            if denial is not None or device.uuid is None:
                reason = denial or "GPU_UUID_UNAVAILABLE"
                continue
            lock = GpuFileLock(self.lock_directory, device.uuid)
            try:
                acquired = await lock.try_acquire()
            except OSError:
                logger.exception("GPU lock unavailable for %s", device.uuid)
                reason = "GPU_LOCK_UNAVAILABLE"
                continue
            if not acquired:
                reason = "GPU_LOCK_BUSY"
                continue
            keep_lock = False
            try:
                # The initial sample chooses a candidate. Recheck under the
                # flock before creating an ownership record and launching work.
                latest = await self.monitor.snapshot(fresh=True)
                current = next((item for item in latest.devices if item.uuid == device.uuid), None)
                if current is None:
                    reason = latest.reason or "GPU_NOT_PRESENT"
                    continue
                reason = self.precheck(latest, current, request) or ""
                if reason:
                    continue
                owner, denial = await self.leases.acquire(claim, device.uuid, current.id, instance_id)
                if owner is None:
                    reason = denial or "GPU_LEASE_REJECTED"
                    if reason == "CLAIM_LOST":
                        return None, reason
                    continue
                keep_lock = True
                return GpuAllocation(owner, lock), ""
            finally:
                if not keep_lock:
                    lock.close()
        return None, reason

    async def finish(self, allocation: GpuAllocation, *, confirmed: bool) -> bool:
        # Keep the OS lock until the lease is durably released or quarantined.
        # If the DB write fails the active row still fences subsequent owners.
        try:
            if confirmed and await self.leases.release(allocation.owner):
                return True
            await self.leases.quarantine(
                allocation.owner, "CLAIM_LOST_AT_RELEASE" if confirmed else "EXECUTION_STOP_UNCONFIRMED"
            )
            return False
        finally:
            allocation.lock.close()

    async def recover(self) -> None:
        for lease in await self.leases.list(held_only=True):
            if lease.status != "active" or lease.gpu_uuid is None:
                continue
            lock = GpuFileLock(self.lock_directory, lease.gpu_uuid)
            try:
                if await lock.try_acquire():
                    try:
                        await self.leases.recover(lease.gpu_uuid)
                    finally:
                        lock.close()
            except OSError:
                logger.exception("Could not inspect recovery lock for GPU %s", lease.gpu_uuid)

    async def status(self) -> dict[str, Any]:
        sample = await self.monitor.snapshot()
        held = await self.leases.list(held_only=True)
        legacy = next((row for row in held if row.gpu_uuid is None), None)
        active_by_device = {row.gpu_uuid: row for row in held}
        rows = []
        for device in sample.devices:
            lease = active_by_device.get(device.uuid)
            reason = self.precheck(sample, device, ResourceRequest())
            if lease is not None or legacy is not None:
                blocking_lease = lease or legacy
                if blocking_lease is not None:
                    reason = lease_block_reason(blocking_lease)
            elif reason is None and device.uuid is not None:
                lock = GpuFileLock(self.lock_directory, device.uuid)
                try:
                    if await lock.try_acquire():
                        lock.close()
                    else:
                        reason = "GPU_LOCK_BUSY"
                except OSError:
                    reason = "GPU_LOCK_UNAVAILABLE"
            rows.append({
                **asdict(device), "allowed": self.allowed(device),
                "schedulable": reason is None, "blocking_reason": reason,
                "current_job_id": lease.job_id if lease is not None and lease.status == "active" else None,
                "lease": lease_info(lease) if lease is not None else None,
                "collected_at": sample.collected_at,
            })
        return {
            "status": "available" if sample.nvml_available and sample.devices else "unavailable",
            "nvml_available": sample.nvml_available, "enabled": self.config.enabled,
            "reason": sample.reason, "devices": rows, "collected_at": sample.collected_at,
            "waiting_gpu_jobs": await self.leases.waiting_count(),
            "held_leases": [lease_info(row) for row in held],
        }


def lease_block_reason(lease: GpuLease) -> str:
    if lease.status == "blocked":
        return lease.reason or "LEASE_BLOCKED"
    if lease.expires_at is not None and utc(lease.expires_at) <= datetime.now(UTC):
        return "GPU_LEASE_HEARTBEAT_EXPIRED"
    return "GPU_LEASE_ACTIVE"


def lease_info(lease: GpuLease) -> dict[str, Any]:
    return {
        "lease_id": lease.id, "device_id": lease.device_id, "gpu_uuid": lease.gpu_uuid,
        "job_id": lease.job_id, "attempt_id": lease.attempt_id,
        "owner_instance_id": lease.owner_instance_id, "owner_pid": lease.owner_pid,
        "status": lease.status, "acquired_at": lease.acquired_at,
        "heartbeat_at": lease.heartbeat_at, "expires_at": lease.expires_at,
        "released_at": lease.released_at,
        "blocking_reason": lease_block_reason(lease) if lease.status != "released" else None,
    }


async def wait_until_retry(cancel: asyncio.Event, interval: float) -> None:
    try:
        await asyncio.wait_for(cancel.wait(), timeout=interval)
    except TimeoutError:
        pass
