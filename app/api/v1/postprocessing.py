from __future__ import annotations

import secrets
from functools import partial
from pathlib import Path
from typing import Literal

import anyio
from pydantic import Field, ValidationError, field_validator, model_validator
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.api.v1.images import image_error, managed_asset, usable_image
from app.config.settings import FaceMaskSettings
from app.database import Asset
from app.engines.face_mask import (
    FACE_MASK_MODEL, FACE_MASK_TASK, FaceMaskParameters, face_mask_available, face_mask_config,
)
from app.engines.tela.models.catalog import H3Catalog
from app.engines.tela.models.h3_video import H3VideoModel, FPS, PRESETS
from app.engines.tela.models.postprocessing import (
    FACE_FIX_TASK,
    SEEDVR2_TASK,
    FaceFixCropSize,
    FaceFixParameters,
    SeedVR2Parameters,
    SeedVR2Profile,
)
from app.engines.tela.models.h3_image import SEED_MAX, Schema
from app.tasks.service import JobConflict, JobNotFound, JobService


class FaceFixRequest(Schema):
    model_id: str = Field(pattern=r"^[A-Za-z0-9][A-Za-z0-9_-]{0,79}$")
    video_asset_id: str = Field(min_length=1, max_length=128)
    mask_asset_id: str = Field(min_length=1, max_length=128)
    reference_asset_ids: list[str] = Field(default_factory=list, max_length=16)
    prompt: str = Field(min_length=1, max_length=16384)
    seed: int = Field(default=-1, ge=-1, le=SEED_MAX)
    denoise: float = Field(default=0.65, gt=0, le=1, allow_inf_nan=False)
    crop_size: FaceFixCropSize = "auto"
    lora_id: str | None = Field(default=None, pattern=r"^[A-Za-z0-9][A-Za-z0-9_-]{0,79}$")
    mask_invert: bool = False
    mask_grow_px: int = Field(default=0, ge=0, le=256)
    mask_feather_px: int = Field(default=12, ge=0, le=256)

    @field_validator("prompt")
    @classmethod
    def prompt_text(cls, value: str) -> str:
        if not value.strip() or "\x00" in value or value.lstrip().startswith("@"):
            raise ValueError("Prompt must contain literal text")
        try:
            value.encode("utf-8")
        except UnicodeEncodeError as exc:
            raise ValueError("Prompt must be valid UTF-8") from exc
        return value

    @model_validator(mode="after")
    def ids_are_unique(self) -> FaceFixRequest:
        ids = [self.video_asset_id, self.mask_asset_id, *self.reference_asset_ids]
        if len(set(ids)) != len(ids):
            raise ValueError("FaceFix input asset IDs must be unique")
        return self


class SeedVR2Request(Schema):
    model_id: str = Field(pattern=r"^[A-Za-z0-9][A-Za-z0-9_-]{0,79}$")
    video_asset_id: str = Field(min_length=1, max_length=128)
    scale: Literal[2] = 2
    color_fix: Literal["lab", "wavelet", "adain", "off"] = "lab"


class FaceMaskRequest(Schema):
    video_asset_id: str = Field(min_length=1, max_length=128)
    min_face_size: int = Field(default=32, ge=24, le=512)
    detection_interval: int = Field(default=1, ge=1, le=12)
    max_gap_frames: int = Field(default=8, ge=0, le=72)
    padding: float = Field(default=1.5, ge=1, le=3, allow_inf_nan=False)
    feather_px: int = Field(default=12, ge=0, le=128)
    max_faces: int = Field(default=16, ge=1, le=32)


def valid_video(
    asset: Asset, root: Path, *, max_duration: float, max_side: int, max_audio_streams: int = 1,
) -> bool:
    meta = asset.metadata_json
    duration, width, height = meta.get("duration_seconds"), meta.get("width"), meta.get("height")
    return bool(
        asset.validation_status == "valid" and asset.media_type == "video/mp4"
        and meta.get("media_type") == "video" and meta.get("video_stream_count") == 1
        and type(meta.get("audio_stream_count")) is int
        and 0 <= meta["audio_stream_count"] <= max_audio_streams
        and isinstance(duration, (int, float)) and 0 < duration <= max_duration
        and type(width) is int and 0 < width <= max_side
        and type(height) is int and 0 < height <= max_side
        and managed_asset(asset, root)
    )


async def load_asset(session: AsyncSession, asset_id: str) -> Asset:
    asset = await session.get(Asset, asset_id)
    if asset is None:
        raise image_error(404, "INPUT_ASSET_NOT_FOUND", "Input asset not found")
    return asset


async def submit_face_mask(
    sessions: async_sessionmaker[AsyncSession], storage_root: Path, ffmpeg: str, settings: FaceMaskSettings,
    body: FaceMaskRequest, idempotency_key: str | None,
) -> dict[str, object]:
    if not await anyio.to_thread.run_sync(face_mask_available, ffmpeg, settings):
        raise image_error(503, "FACE_DETECTOR_UNAVAILABLE", "Check face dependencies, configured model and FFmpeg")
    async with sessions() as session:
        video = await load_asset(session, body.video_asset_id)
    root = storage_root.resolve() / "assets"
    if not await anyio.to_thread.run_sync(
        partial(valid_video, video, root, max_duration=120, max_side=3840),
    ):
        raise image_error(422, "INVALID_FACE_MASK_VIDEO", "Face masks require a valid MP4 up to 120 seconds")
    meta = video.metadata_json
    if meta.get("rotation") not in (None, 0) or meta["width"] * meta["height"] > 8_294_400:
        raise image_error(422, "INVALID_FACE_MASK_VIDEO", "Face masks require unrotated video up to 8.3 megapixels")
    if not meta.get("avg_frame_rate") or meta.get("r_frame_rate") != meta.get("avg_frame_rate"):
        raise image_error(422, "INVALID_FACE_MASK_TIMELINE", "Face masks require a constant frame rate video")
    try:
        parameters = FaceMaskParameters(
            **body.model_dump(), width=meta["width"], height=meta["height"],
            fps=meta.get("avg_frame_rate"), frames=meta.get("frame_count"),
            duration_seconds=meta["duration_seconds"],
        )
    except ValidationError as exc:
        raise image_error(
            422, "INVALID_FACE_MASK_PARAMETERS",
            "Use even dimensions, a known 1–60 fps timeline and a gap covering the detection interval",
        ) from exc
    try:
        created = await JobService(sessions).create(
            job_type=FACE_MASK_TASK, model_id=FACE_MASK_MODEL, engine_id="face-mask", priority=0,
            input_asset_ids=[body.video_asset_id], parameters=parameters.model_dump(exclude_none=True),
            idempotency_key=idempotency_key, model_config=face_mask_config(settings),
            idempotency_parameters=body.model_dump(mode="json"),
        )
    except JobConflict as exc:
        raise image_error(409, "IDEMPOTENCY_CONFLICT", str(exc)) from exc
    except JobNotFound as exc:
        raise image_error(404, "INPUT_ASSET_NOT_FOUND", "Face mask source asset not found") from exc
    except IntegrityError as exc:
        raise image_error(409, "FACE_MASK_JOB_CONFLICT", "Could not register the face mask task") from exc
    return {"job_id": created.job.id, "status": created.job.status, "idempotent_reuse": created.reused}


async def submit_face_fix(
    catalog: H3Catalog,
    sessions: async_sessionmaker[AsyncSession],
    storage_root: Path,
    body: FaceFixRequest,
    idempotency_key: str | None,
) -> dict[str, object]:
    model = catalog.models.get(body.model_id)
    if not isinstance(model, H3VideoModel) or model.family != "h3-ref2va":
        raise image_error(404, "MODEL_NOT_FOUND", "H3 FaceFix requires a configured Ref2VA model")
    status = await catalog.status(model)
    if not status.available:
        code = status.reason or "TELA_NOT_CONFIGURED"
        raise image_error(503 if code == "TELA_GPU_UNAVAILABLE" else 409, code, "H3 FaceFix model is unavailable")
    if len(body.reference_asset_ids) > model.limits.max_image_references:
        raise image_error(422, "INVALID_FACEFIX_REFERENCE", "FaceFix reference count exceeds the configured model limit")
    if body.lora_id is not None:
        if body.lora_id not in model.face_fix_lora_ids:
            raise image_error(422, "INVALID_FACEFIX_LORA", "LoRA is not approved for this FaceFix profile")
        if body.lora_id not in await anyio.to_thread.run_sync(catalog.available_lora_ids, model):
            raise image_error(409, "TELA_WEIGHTS_UNAVAILABLE", "FaceFix LoRA weight is unavailable")

    root = storage_root.resolve() / "assets"
    async with sessions() as session:
        video = await load_asset(session, body.video_asset_id)
        mask = await load_asset(session, body.mask_asset_id)
        references = [await load_asset(session, asset_id) for asset_id in body.reference_asset_ids]

    if not await anyio.to_thread.run_sync(
        partial(valid_video, video, root, max_duration=120, max_side=8192),
    ):
        raise image_error(422, "INVALID_FACEFIX_VIDEO", "FaceFix requires a valid MP4 with one video stream and at most one audio stream")
    if not await anyio.to_thread.run_sync(
        partial(valid_video, mask, root, max_duration=120, max_side=8192, max_audio_streams=0),
    ):
        raise image_error(422, "INVALID_FACEFIX_MASK", "FaceFix mask must be a silent MP4 with one video stream")

    video_meta, mask_meta = video.metadata_json, mask.metadata_json
    frames, fps = video_meta.get("frame_count"), video_meta.get("avg_frame_rate")
    if type(frames) is not int or frames < 5 or (frames - 5) % 17 or frames > model.limits.max_frames or fps != str(FPS):
        raise image_error(422, "INVALID_FACEFIX_TIMELINE", "FaceFix video must have a known 24 fps H3 timeline (17k + 5 frames)")
    width, height = video_meta["width"], video_meta["height"]
    sampler, steps, _, _ = PRESETS[model.preset]
    try:
        model.check_parameters(width, height, frames, steps, 1.0, sampler)
    except ValueError as exc:
        raise image_error(422, "INVALID_FACEFIX_GEOMETRY", "FaceFix video geometry is outside the configured H3 limits") from exc
    if (
        (video_meta.get("width"), video_meta.get("height")) != (mask_meta.get("width"), mask_meta.get("height"))
        or mask_meta.get("avg_frame_rate") != fps
        or type(mask_meta.get("frame_count")) is not int or mask_meta["frame_count"] != frames
        or abs(float(video_meta["duration_seconds"]) - float(mask_meta["duration_seconds"])) > 1 / FPS + 0.001
    ):
        raise image_error(422, "FACEFIX_MASK_MISMATCH", "FaceFix mask must match the source video size, frame rate and frame count")
    for reference in references:
        if not await anyio.to_thread.run_sync(
            partial(usable_image, reference, root, model.limits.max_reference_side, model.limits.max_reference_pixels),
        ):
            raise image_error(422, "INVALID_FACEFIX_REFERENCE", "FaceFix references must be valid static images within the model limits")

    seed = body.seed if body.seed >= 0 else secrets.randbelow(SEED_MAX + 1)
    parameters = FaceFixParameters(
        prompt=body.prompt, seed=seed, denoise=body.denoise,
        crop_size=body.crop_size, lora_id=body.lora_id,
        mask_invert=body.mask_invert, mask_grow_px=body.mask_grow_px,
        mask_feather_px=body.mask_feather_px, video_asset_id=body.video_asset_id,
        mask_asset_id=body.mask_asset_id, reference_asset_ids=body.reference_asset_ids,
        width=video_meta["width"], height=video_meta["height"], frames=frames, source_fps=fps,
        audio_stream_count=video_meta["audio_stream_count"],
    )
    input_ids = [body.video_asset_id, body.mask_asset_id, *body.reference_asset_ids]
    identity = body.model_dump(mode="json", exclude={"model_id", "seed"})
    try:
        created = await JobService(sessions).create(
            job_type=FACE_FIX_TASK, model_id=model.id, engine_id="tela", priority=0,
            input_asset_ids=input_ids, parameters=parameters.model_dump(exclude_none=True),
            idempotency_key=idempotency_key, model_config=model.snapshot(), idempotency_parameters=identity,
        )
    except JobConflict as exc:
        raise image_error(409, "IDEMPOTENCY_CONFLICT", str(exc)) from exc
    except JobNotFound as exc:
        raise image_error(404, "INPUT_ASSET_NOT_FOUND", "FaceFix input asset not found") from exc
    except IntegrityError as exc:
        raise image_error(409, "FACEFIX_JOB_CONFLICT", "Could not register FaceFix task and its inputs") from exc
    return {"job_id": created.job.id, "status": created.job.status, "idempotent_reuse": created.reused}


async def submit_seedvr2(
    catalog: H3Catalog,
    sessions: async_sessionmaker[AsyncSession],
    storage_root: Path,
    body: SeedVR2Request,
    idempotency_key: str | None,
) -> dict[str, object]:
    model = catalog.upscalers.get(body.model_id)
    if not isinstance(model, SeedVR2Profile):
        raise image_error(404, "MODEL_NOT_FOUND", "SeedVR2 profile not found")
    status = await catalog.upscaler_status(model)
    if not status.available:
        code = status.reason or "TELA_NOT_CONFIGURED"
        raise image_error(503 if code == "TELA_GPU_UNAVAILABLE" else 409, code, "SeedVR2 model is unavailable")
    async with sessions() as session:
        video = await load_asset(session, body.video_asset_id)
    root = storage_root.resolve() / "assets"
    if not await anyio.to_thread.run_sync(
        partial(valid_video, video, root, max_duration=model.max_duration_seconds, max_side=model.max_side),
    ):
        raise image_error(422, "INVALID_SEEDVR2_VIDEO", "SeedVR2 requires a valid MP4 with one video stream and at most one audio stream")
    meta = video.metadata_json
    width, height = meta["width"], meta["height"]
    source_fps = meta.get("avg_frame_rate")
    if not isinstance(source_fps, str) or not source_fps:
        raise image_error(422, "INVALID_SEEDVR2_VIDEO", "SeedVR2 requires a source video with a known frame rate")
    output_width, output_height = width * body.scale, height * body.scale
    if output_width > 8192 or output_height > 8192:
        raise image_error(422, "INVALID_SEEDVR2_VIDEO", "2x SeedVR2 output would exceed the supported dimensions")
    parameters = SeedVR2Parameters(
        prompt="SeedVR2 video upscaling", video_asset_id=body.video_asset_id,
        width=width, height=height, output_width=output_width, output_height=output_height,
        frames=meta.get("frame_count"), source_fps=source_fps,
        audio_stream_count=meta["audio_stream_count"], duration_seconds=meta["duration_seconds"],
        color_fix=body.color_fix, scale=body.scale,
    )
    identity = body.model_dump(mode="json", exclude={"model_id"})
    try:
        created = await JobService(sessions).create(
            job_type=SEEDVR2_TASK, model_id=model.id, engine_id="tela", priority=0,
            input_asset_ids=[body.video_asset_id], parameters=parameters.model_dump(exclude_none=True),
            idempotency_key=idempotency_key, model_config=model.snapshot(), idempotency_parameters=identity,
        )
    except JobConflict as exc:
        raise image_error(409, "IDEMPOTENCY_CONFLICT", str(exc)) from exc
    except JobNotFound as exc:
        raise image_error(404, "INPUT_ASSET_NOT_FOUND", "SeedVR2 input asset not found") from exc
    except IntegrityError as exc:
        raise image_error(409, "SEEDVR2_JOB_CONFLICT", "Could not register SeedVR2 task and its input") from exc
    return {"job_id": created.job.id, "status": created.job.status, "idempotent_reuse": created.reused}
