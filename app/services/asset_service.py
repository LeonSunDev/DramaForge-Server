import hashlib
import os
import shutil
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from sqlalchemy import select, update
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.ext.asyncio import AsyncSession

from app.config.settings import settings
from app.database import Asset, AssetDerivation, Job
from app.media.types import MediaMetadata
from app.media.validator import validate_media


@dataclass
class PublishedAsset:
    asset: Asset
    metadata: MediaMetadata
    created: bool
    target_path: Path | None = None

@dataclass(frozen=True)
class PreparedAsset:
    path: Path
    filename: str
    sha256: str
    size: int
    metadata: MediaMetadata

@dataclass
class DerivedAssetResult:
    source: Asset
    output: Asset
    relation: AssetDerivation | None
    unchanged: bool

class AssetService:
    def __init__(self, session: AsyncSession) -> None:
        self.session = session

    async def publish_file(self, path: Path, filename: str, declared_mime_type: str | None = None, *, sha256: str | None = None, size: int | None = None) -> PublishedAsset:
        prepared = await self.prepare_file(path, filename, declared_mime_type, sha256=sha256, size=size)
        return await self.publish_prepared(prepared)

    @staticmethod
    async def prepare_file(path: Path, filename: str, declared_mime_type: str | None = None, *, sha256: str | None = None, size: int | None = None) -> PreparedAsset:
        if sha256 is None or size is None:
            digest = hashlib.sha256()
            size = 0
            with path.open('rb') as stream:
                for chunk in iter(lambda: stream.read(1024 * 1024), b''):
                    size += len(chunk); digest.update(chunk)
            sha256 = digest.hexdigest()
        metadata = await validate_media(path, declared_mime_type=declared_mime_type, sha256=sha256, max_bytes=settings.max_upload_bytes, max_image_pixels=settings.max_image_pixels, max_video_duration_seconds=settings.max_video_duration_seconds, max_audio_duration_seconds=settings.max_audio_duration_seconds, ffprobe_binary=settings.ffprobe_binary, probe_timeout_seconds=settings.probe_timeout_seconds)
        return PreparedAsset(path, filename, sha256, size, metadata)

    async def publish_prepared(self, prepared: PreparedAsset) -> PublishedAsset:
        path, filename, sha256, size, metadata = (
            prepared.path, prepared.filename, prepared.sha256, prepared.size, prepared.metadata
        )
        existing = (await self.session.execute(select(Asset).where(Asset.sha256 == sha256))).scalar_one_or_none()
        if existing:
            if not Path(existing.path).is_file():
                raise OSError('Registered asset storage is missing')
            return PublishedAsset(existing, metadata, False)
        root = settings.storage_root.resolve()
        assets_root = root / 'assets'; assets_root.mkdir(parents=True, exist_ok=True)
        if assets_root.is_symlink() or assets_root.resolve().parent != root:
            raise OSError('Asset storage directory is unsafe')
        target = assets_root / str(uuid.uuid4())
        # Hard-link creation is atomic and fails rather than replacing an existing path.
        os.link(path, target)
        asset = Asset(id=target.name, filename=Path(filename).name[:255], media_type=metadata.mime_type, path=str(target), sha256=sha256, size=size, metadata_json=metadata.model_dump(mode='json'), validation_status='valid', validation_level='structural')
        self.session.add(asset)
        try:
            await self.session.flush()
        except SQLAlchemyError:
            target.unlink(missing_ok=True)
            raise
        return PublishedAsset(asset, metadata, True, target)

    async def register_derived_asset(self, source_asset_id: str, output_path: Path, derivation_type: str, *, job_id: str | None = None, parameters: dict[str, Any] | None = None) -> DerivedAssetResult:
        root = settings.storage_root.resolve()
        work_root = (root / 'jobs').resolve()
        resolved = output_path.resolve(strict=True)
        if work_root not in resolved.parents or output_path.is_symlink() or not resolved.is_file():
            raise ValueError('Output must be a regular file inside controlled jobs directory')
        staging = root / 'temp' / f'{uuid.uuid4()}.derived'
        staging.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(resolved, staging)
        digest = hashlib.sha256()
        size = 0
        with staging.open('rb') as stream:
            for chunk in iter(lambda: stream.read(1024 * 1024), b''):
                size += len(chunk); digest.update(chunk)
        published: PublishedAsset | None = None
        try:
            metadata = await validate_media(staging, sha256=digest.hexdigest(), max_bytes=settings.max_upload_bytes, max_image_pixels=settings.max_image_pixels, max_video_duration_seconds=settings.max_video_duration_seconds, max_audio_duration_seconds=settings.max_audio_duration_seconds, ffprobe_binary=settings.ffprobe_binary, probe_timeout_seconds=settings.probe_timeout_seconds)
            async with self.session.begin():
                # Acquire SQLite's writer reservation before graph checks so reverse concurrent links serialize.
                await self.session.execute(update(Asset).where(Asset.id == source_asset_id).values(id=Asset.id))
                source = await self.session.get(Asset, source_asset_id)
                if source is None or not Path(source.path).is_file():
                    raise LookupError('Source asset missing')
                if job_id is not None and await self.session.get(Job, job_id) is None:
                    raise LookupError('Job not found')
                published = await self.publish_file(staging, resolved.name, metadata.mime_type, sha256=digest.hexdigest(), size=size)
                if published.asset.id == source_asset_id:
                    return DerivedAssetResult(source, source, None, True)
                relation = await self.link_derivation(source_asset_id, published.asset.id, derivation_type, job_id, parameters)
            return DerivedAssetResult(source, published.asset, relation, False)
        except Exception:
            if published is not None and published.created and published.target_path is not None:
                # This path was created exclusively by this call; remove only if DB has no committed reference.
                await self.session.rollback()
                still_referenced = (await self.session.execute(select(Asset.id).where(Asset.path == str(published.target_path)))).scalar_one_or_none()
                if still_referenced is None:
                    published.target_path.unlink(missing_ok=True)
            raise
        finally:
            staging.unlink(missing_ok=True)

    async def link_derivation(self, source_id: str, output_id: str, derivation_type: str, job_id: str | None = None, parameters: dict[str, Any] | None = None) -> AssetDerivation:
        # SQLite serializes writers; obtain the write reservation before reading the graph.
        await self.session.execute(update(Asset).where(Asset.id == source_id).values(id=Asset.id))
        if source_id == output_id:
            raise ValueError('Unchanged output cannot derive from itself')
        if await self.session.get(Asset, source_id) is None or await self.session.get(Asset, output_id) is None:
            raise LookupError('Source or output asset not found')
        duplicate = (await self.session.execute(select(AssetDerivation).where(AssetDerivation.source_asset_id == source_id, AssetDerivation.derived_asset_id == output_id, AssetDerivation.kind == derivation_type))).scalar_one_or_none()
        if duplicate is not None:
            raise ValueError('Duplicate derivation')
        queue = [output_id]; seen: set[str] = set()
        while queue:
            current = queue.pop()
            if current == source_id: raise ValueError('Derivation cycle rejected')
            if current in seen: continue
            seen.add(current)
            rows = (await self.session.execute(select(AssetDerivation.derived_asset_id).where(AssetDerivation.source_asset_id == current))).scalars()
            queue.extend(rows)
        relation = AssetDerivation(source_asset_id=source_id, derived_asset_id=output_id, kind=derivation_type, job_id=job_id, parameters=parameters)
        self.session.add(relation); await self.session.flush(); return relation

    async def get_derivations(self, asset_id: str) -> list[AssetDerivation]:
        return list((await self.session.execute(select(AssetDerivation).where(AssetDerivation.source_asset_id == asset_id))).scalars())

    async def get_sources(self, asset_id: str) -> list[AssetDerivation]:
        return list((await self.session.execute(select(AssetDerivation).where(AssetDerivation.derived_asset_id == asset_id))).scalars())
