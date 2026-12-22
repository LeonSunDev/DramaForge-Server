from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.database.core import Asset


class AssetRepository:
    def __init__(self, session: AsyncSession) -> None:
        self.session = session

    async def add(self, asset: Asset) -> Asset:
        self.session.add(asset)
        await self.session.flush()
        return asset

    async def get(self, asset_id: str) -> Asset | None:
        return await self.session.get(Asset, asset_id)

    async def by_hash(self, sha256: str) -> Asset | None:
        return (await self.session.execute(select(Asset).where(Asset.sha256 == sha256))).scalar_one_or_none()

    async def page(self, offset: int = 0, limit: int = 100) -> list[Asset]:
        result = await self.session.execute(select(Asset).order_by(Asset.created_at.desc()).offset(offset).limit(limit))
        return list(result.scalars())

    async def delete(self, asset: Asset) -> None:
        await self.session.delete(asset)
