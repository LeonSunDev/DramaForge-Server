from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.database.core import ModelRecord


class ModelRepository:
    def __init__(self, session: AsyncSession) -> None:
        self.session = session

    async def get(self, model_id: str) -> ModelRecord | None:
        return await self.session.get(ModelRecord, model_id)

    async def page(self, offset: int = 0, limit: int = 100) -> list[ModelRecord]:
        result = await self.session.execute(select(ModelRecord).order_by(ModelRecord.id).offset(offset).limit(limit))
        return list(result.scalars())
