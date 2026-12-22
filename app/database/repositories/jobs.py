from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.database.core import Job


class JobRepository:
    def __init__(self, session: AsyncSession) -> None:
        self.session = session

    async def add(self, job: Job) -> Job:
        self.session.add(job)
        await self.session.flush()
        return job

    async def get(self, job_id: str) -> Job | None:
        return await self.session.get(Job, job_id)

    async def page(self, offset: int = 0, limit: int = 100, *, status: str | None = None) -> list[Job]:
        query = select(Job)
        if status is not None:
            query = query.where(Job.status == status)
        result = await self.session.execute(
            query.order_by(Job.created_at.desc(), Job.id.asc()).offset(offset).limit(limit)
        )
        return list(result.scalars())

    async def delete(self, job: Job) -> None:
        await self.session.delete(job)
