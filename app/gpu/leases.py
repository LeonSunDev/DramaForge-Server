from __future__ import annotations

import os
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from typing import TYPE_CHECKING
from uuid import uuid4

from sqlalchemy import exists, or_, select, text, update
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.database import GpuLease, Job, JobAttempt, JobEvent

if TYPE_CHECKING:
    from app.tasks.service import JobClaim


@dataclass(frozen=True)
class LeaseOwner:
    lease_id: str
    lease_token: str
    gpu_uuid: str
    device_id: int
    instance_id: str
    claim: JobClaim


def _claim_matches(claim: JobClaim, statuses: tuple[str, ...]):
    return exists(
        select(Job.id).join(JobAttempt, JobAttempt.job_id == Job.id).where(
            Job.id == claim.job_id,
            Job.attempts == JobAttempt.attempt_number,
            Job.status.in_(statuses),
            Job.status == JobAttempt.status,
            JobAttempt.id == claim.attempt_id,
            JobAttempt.claim_token == claim.claim_token,
        )
    )


class LeaseStore:
    # The device flock must be held before entering acquisition or recovery.
    def __init__(self, sessions: async_sessionmaker[AsyncSession], timeout: float) -> None:
        self.sessions = sessions
        self.timeout = timeout

    async def acquire(
        self, claim: JobClaim, gpu_uuid: str, device_id: int, instance_id: str
    ) -> tuple[LeaseOwner | None, str | None]:
        async with self.sessions() as session, session.begin():
            await session.execute(text("BEGIN IMMEDIATE"))
            if not await session.scalar(select(_claim_matches(claim, ("waiting_gpu",)))):
                return None, "CLAIM_LOST"
            existing = await session.scalar(select(GpuLease).where(
                GpuLease.status.in_(("active", "blocked")),
                or_(GpuLease.gpu_uuid == gpu_uuid, GpuLease.gpu_uuid.is_(None)),
            ).order_by(GpuLease.gpu_uuid.is_not(None)).limit(1))
            if existing is not None:
                if existing.status == "active":
                    existing.status = "blocked"
                    existing.reason = "OWNER_LOCK_MISSING"
                return None, existing.reason or "LEASE_BLOCKED"
            held = await session.scalar(select(GpuLease.id).where(
                GpuLease.attempt_id == claim.attempt_id, GpuLease.status.in_(("active", "blocked"))
            ))
            if held is not None:
                return None, "ATTEMPT_ALREADY_HOLDS_GPU"
            owner = LeaseOwner(str(uuid4()), str(uuid4()), gpu_uuid, device_id, instance_id, claim)
            now = datetime.now(UTC)
            session.add(GpuLease(
                id=owner.lease_id, gpu_uuid=gpu_uuid, device_id=device_id, job_id=claim.job_id,
                attempt_id=claim.attempt_id, claim_token=claim.claim_token, lease_token=owner.lease_token,
                owner_instance_id=instance_id, owner_pid=os.getpid(), status="active", acquired_at=now,
                heartbeat_at=now, expires_at=now + timedelta(seconds=self.timeout),
            ))
            session.add(JobEvent(
                job_id=claim.job_id, status="waiting_gpu",
                message=f"GPU {gpu_uuid} acquired, lease {owner.lease_id}",
            ))
            return owner, None

    @staticmethod
    def _owner_matches(owner: LeaseOwner):
        return (
            GpuLease.id == owner.lease_id,
            GpuLease.lease_token == owner.lease_token,
            GpuLease.gpu_uuid == owner.gpu_uuid,
            GpuLease.job_id == owner.claim.job_id,
            GpuLease.attempt_id == owner.claim.attempt_id,
            GpuLease.claim_token == owner.claim.claim_token,
            GpuLease.owner_instance_id == owner.instance_id,
        )

    async def heartbeat(self, owner: LeaseOwner) -> bool:
        now = datetime.now(UTC)
        async with self.sessions() as session, session.begin():
            renewed = await session.scalar(update(GpuLease).where(
                *self._owner_matches(owner), GpuLease.status == "active", GpuLease.expires_at > now,
                _claim_matches(owner.claim, ("waiting_gpu", "running", "postprocessing", "canceling")),
            ).values(
                heartbeat_at=now, expires_at=now + timedelta(seconds=self.timeout)
            ).returning(GpuLease.id))
            return renewed is not None

    async def release(self, owner: LeaseOwner) -> bool:
        now = datetime.now(UTC)
        async with self.sessions() as session, session.begin():
            updated = await session.scalar(update(GpuLease).where(
                *self._owner_matches(owner), GpuLease.status == "active",
                GpuLease.expires_at > now,
                _claim_matches(owner.claim, ("waiting_gpu", "running", "postprocessing", "canceling")),
            ).values(status="released", released_at=now).returning(GpuLease.id))
            if updated is not None:
                return True
            return await session.scalar(select(GpuLease.id).where(
                *self._owner_matches(owner), GpuLease.status == "released"
            )) is not None

    async def quarantine(self, owner: LeaseOwner, reason: str) -> None:
        async with self.sessions() as session, session.begin():
            await session.execute(update(GpuLease).where(
                *self._owner_matches(owner), GpuLease.status == "active"
            ).values(status="blocked", reason=reason))

    async def recover(self, gpu_uuid: str) -> None:
        async with self.sessions() as session, session.begin():
            await session.execute(update(GpuLease).where(
                GpuLease.gpu_uuid == gpu_uuid, GpuLease.status == "active"
            ).values(status="blocked", reason="OWNER_LOCK_MISSING"))

    async def list(self, *, held_only: bool = False, limit: int = 100, offset: int = 0) -> list[GpuLease]:
        async with self.sessions() as session:
            query = select(GpuLease).order_by(GpuLease.acquired_at.desc(), GpuLease.id)
            if held_only:
                query = query.where(GpuLease.status.in_(("active", "blocked")))
            else:
                query = query.limit(limit).offset(offset)
            return list(await session.scalars(query))

    async def waiting_count(self) -> int:
        from sqlalchemy import func
        async with self.sessions() as session:
            return await session.scalar(select(func.count()).select_from(Job).where(Job.status == "waiting_gpu")) or 0
