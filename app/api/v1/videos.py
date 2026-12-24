from pathlib import Path
from typing import Any, Literal

import anyio
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.api.v1.images import image_error, managed_asset, usable_image
from app.database import Asset
from app.engines.tela.models.catalog import H3Catalog
from app.engines.tela.models.h3_video import FPS, H3VideoModel, VideoParameters, VideoRequest
from app.tasks.service import JobConflict, JobNotFound, JobService

Role = Literal["image", "video", "audio"]


def usable_input(asset: Asset, root: Path, role: Role, model: H3VideoModel, params: VideoParameters) -> bool:
    limits = model.limits
    if role == "image":
        return usable_image(asset, root, limits.max_reference_side, limits.max_reference_pixels)
    meta = asset.metadata_json
    duration = meta.get("duration_seconds")
    if (
        asset.validation_status != "valid" or meta.get("media_type") != role
        or not isinstance(duration, (int, float)) or not duration > 0
        or not managed_asset(asset, root)
    ):
        return False
    if role == "audio":
        # Require one known-length standalone soundtrack for the selected timeline.
        return (
            asset.media_type in {"audio/wav", "audio/mpeg", "audio/flac", "audio/mp4", "audio/aac"}
            and meta.get("audio_stream_count") == 1
            and bool(meta.get("sample_rate") and meta.get("channels"))
            and abs(duration - params.effective_duration_seconds) <= 1 / FPS + 0.001
        )
    width, height = meta.get("width"), meta.get("height")
    return (
        asset.media_type in {"video/mp4", "video/webm", "video/x-matroska"}
        and meta.get("video_stream_count") == 1 and meta.get("audio_stream_count") in (0, 1)
        and duration <= limits.max_reference_video_seconds
        and type(width) is int and 0 < width <= limits.max_reference_side
        and type(height) is int and 0 < height <= limits.max_reference_side
        and width * height <= limits.max_reference_pixels
    )


async def check_video_inputs(
    sessions: async_sessionmaker[AsyncSession], root: Path, model: H3VideoModel, body: VideoRequest,
    params: VideoParameters,
) -> list[str]:
    inputs: list[tuple[str, Role]] = [
        (asset_id, "image") for asset_id in dict.fromkeys(
            [body.first_frame_asset_id, body.last_frame_asset_id, *body.reference_asset_ids]
        ) if asset_id is not None
    ]
    inputs.extend((asset_id, "video") for asset_id in body.reference_video_asset_ids)
    if body.audio_asset_id is not None:
        inputs.append((body.audio_asset_id, "audio"))
    if len({asset_id for asset_id, _ in inputs}) != len(inputs):
        raise image_error(422, "INVALID_VIDEO_PARAMETERS", "An asset cannot serve incompatible media roles")
    if inputs:
        asset_root = root.resolve() / "assets"
        total_reference_video_seconds = 0.0
        async with sessions() as session:
            for asset_id, role in inputs:
                asset = await session.get(Asset, asset_id)
                if asset is None:
                    raise image_error(404, "INPUT_ASSET_NOT_FOUND", "Video input asset not found")
                if not await anyio.to_thread.run_sync(usable_input, asset, asset_root, role, model, params):
                    raise image_error(422, "INVALID_VIDEO_INPUT", f"Input asset is invalid for the {role} role or its configured limits")
                if role == "video":
                    total_reference_video_seconds += float(asset.metadata_json["duration_seconds"])
                    if total_reference_video_seconds > model.limits.max_total_reference_video_seconds:
                        raise image_error(
                            422,
                            "INVALID_VIDEO_INPUT",
                            "Reference videos exceed the configured total duration limit",
                        )
    return [asset_id for asset_id, _ in inputs]


async def submit_video(
    catalog: H3Catalog, sessions: async_sessionmaker[AsyncSession], root: Path,
    body: VideoRequest, idempotency_key: str | None,
) -> dict[str, Any]:
    model = catalog.models.get(body.model_id)
    if not isinstance(model, H3VideoModel):
        raise image_error(404, "MODEL_NOT_FOUND", "H3 Video model not found")
    try:
        params = model.resolve(body)
    except ValueError as exc:
        detail = exc.args[0] if type(exc) is ValueError else "Invalid video parameters"
        raise image_error(422, "INVALID_VIDEO_PARAMETERS", detail) from exc
    status = await catalog.status(model)
    if not status.available:
        code = status.reason or "TELA_NOT_CONFIGURED"
        raise image_error(503 if code == "TELA_GPU_UNAVAILABLE" else 409, code, "H3 Video model is unavailable")
    if body.lora_ids:
        available = await anyio.to_thread.run_sync(catalog.available_lora_ids, model)
        if not set(body.lora_ids) <= available:
            raise image_error(409, "TELA_WEIGHTS_UNAVAILABLE", "A selected LoRA file is unavailable")
    input_ids = await check_video_inputs(sessions, root, model, body, params)
    identity = body.model_dump(mode="json", exclude_none=True, exclude={"model_id"})
    if not body.lora_ids:
        identity.pop("lora_ids", None)
    if body.seed == -1:
        identity.pop("seed", None)
    try:
        created = await JobService(sessions).create(
            job_type=body.mode, model_id=model.id, engine_id="tela", priority=0,
            input_asset_ids=input_ids, parameters=params.model_dump(exclude_none=True),
            idempotency_key=idempotency_key, model_config=model.snapshot(), idempotency_parameters=identity,
        )
    except JobConflict as exc:
        raise image_error(409, "IDEMPOTENCY_CONFLICT", str(exc)) from exc
    except JobNotFound as exc:
        raise image_error(404, "INPUT_ASSET_NOT_FOUND", "Video input asset not found") from exc
    except IntegrityError as exc:
        raise image_error(409, "VIDEO_JOB_CONFLICT", "Could not register video task and its inputs") from exc
    return {"job_id": created.job.id, "status": created.job.status, "idempotent_reuse": created.reused}
