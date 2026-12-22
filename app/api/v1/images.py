from __future__ import annotations

from pathlib import Path
from typing import Any

import anyio
from fastapi import HTTPException
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.database import Asset
from app.engines.base import EngineExecutionError
from app.engines.tela.command_builder import contained
from app.engines.tela.models.catalog import H3Catalog
from app.engines.tela.models.h3_image import H3ImageModel, ImageRequest
from app.tasks.service import JobConflict, JobNotFound, JobService


def image_error(status: int, code: str, message: str) -> HTTPException:
    return HTTPException(status, detail={"code": code, "message": message})


def usable_image(asset: Asset, asset_root: Path, max_side: int, max_pixels: int) -> bool:
    metadata = asset.metadata_json
    width, height = metadata.get("width"), metadata.get("height")
    if not (
        asset.validation_status == "valid"
        and asset.media_type in {"image/png", "image/jpeg", "image/webp"}
        and metadata.get("media_type") == "image"
        and metadata.get("animated") is False
        and type(width) is int and 0 < width <= max_side
        and type(height) is int and 0 < height <= max_side
        and width * height <= max_pixels
    ):
        return False
    return managed_asset(asset, asset_root)


def managed_asset(asset: Asset, asset_root: Path) -> bool:
    try:
        path = contained(asset_root, Path(asset.path))
        return path.is_file() and path.stat().st_size == asset.size
    except (EngineExecutionError, OSError):
        return False


async def check_image_inputs(
    sessions: async_sessionmaker[AsyncSession], storage_root: Path, profile: H3ImageModel,
    reference_asset_ids: list[str],
) -> None:
    if reference_asset_ids:
        asset_root = storage_root.resolve() / "assets"
        async with sessions() as session:
            for asset_id in reference_asset_ids:
                asset = await session.get(Asset, asset_id)
                if asset is None:
                    raise image_error(404, "INPUT_ASSET_NOT_FOUND", "Reference image asset not found")
                if not await anyio.to_thread.run_sync(usable_image, asset, asset_root, profile.limits.max_reference_side, profile.limits.max_reference_pixels):
                    raise image_error(422, "INVALID_REFERENCE_IMAGE", "Reference must be a usable supported static image within the configured limits")


async def submit_image(
    catalog: H3Catalog, sessions: async_sessionmaker[AsyncSession], storage_root: Path,
    body: ImageRequest, idempotency_key: str | None,
) -> dict[str, Any]:
    profile = catalog.models.get(body.model_id)
    if not isinstance(profile, H3ImageModel):
        raise image_error(404, "MODEL_NOT_FOUND", "H3 Image model not found")
    try:
        parameters = profile.resolve(body)
    except ValueError as exc:
        # The detailed Pydantic representation can contain prompt text.
        message = "Negative prompt requires CFG greater than 1" if (
            body.negative_prompt is not None and (body.cfg or profile.defaults.cfg) <= 1
        ) else "Requested dimensions, steps, CFG or reference count exceed the configured model limits"
        raise image_error(422, "INVALID_IMAGE_PARAMETERS", message) from exc
    state = await catalog.status(profile)
    if not state.available or profile.verification is None:
        code = state.reason or "TELA_CAPABILITY_UNVERIFIED"
        raise image_error(503 if code == "TELA_GPU_UNAVAILABLE" else 409, code, "H3 Image model is unavailable")
    task = body.task_type()
    if (
        task not in profile.verification.tasks
        or (body.negative_prompt and not profile.verification.negative_prompt)
        or not profile.verification.permits(task, len(body.reference_asset_ids), parameters.model_dump(exclude_none=True))
    ):
        raise image_error(409, "TELA_CAPABILITY_UNVERIFIED", "This image operation has no matching hardware verification")
    await check_image_inputs(sessions, storage_root, profile, body.reference_asset_ids)
    identity = body.model_dump(mode="json", exclude_none=True, exclude={"model_id", "reference_asset_ids"})
    if body.seed == -1:
        identity.pop("seed", None)
    try:
        created = await JobService(sessions).create(
            job_type=task, model_id=profile.id, engine_id="tela", priority=0,
            input_asset_ids=body.reference_asset_ids, parameters=parameters.model_dump(exclude_none=True),
            idempotency_key=idempotency_key, model_config=profile.snapshot(), idempotency_parameters=identity,
        )
    except JobConflict as exc:
        raise image_error(409, "IDEMPOTENCY_CONFLICT", str(exc)) from exc
    except JobNotFound as exc:
        raise image_error(404, "INPUT_ASSET_NOT_FOUND", "Reference image asset not found") from exc
    except IntegrityError as exc:
        raise image_error(409, "IMAGE_JOB_CONFLICT", "Could not register image task and its references") from exc
    return {"job_id": created.job.id, "status": created.job.status, "idempotent_reuse": created.reused}
