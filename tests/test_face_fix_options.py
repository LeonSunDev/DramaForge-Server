import asyncio
from pathlib import Path

import pytest
from pydantic import ValidationError

from app.api.v1.postprocessing import FaceFixRequest
from app.config.settings import TelaSettings
from app.engines.base import EngineExecutionError, ExecutionContext
from app.engines.tela.models.h3_video import H3VideoModel
from app.engines.tela.models.postprocessing import FACE_FIX_TASK, FaceFixParameters, face_fix_operations
from tests.test_h3_video import profile


def face_fix_profile(tmp_path, **overrides):
    return profile(
        tmp_path, "h3-ref2va",
        additional_loras=[{"id": "faceswap", "name": "FaceSwap", "path": "loras/faceswap.safetensors", "strength": 1.0}],
        **overrides,
    )


async def report_progress(progress, message):
    pass


def test_face_fix_crop_and_approved_lora(tmp_path):
    model = H3VideoModel.model_validate(face_fix_profile(tmp_path, face_fix_lora_ids=["faceswap"]))
    config = TelaSettings(model_root=tmp_path / "weights")
    for path in (model.text_encoder, model.video_vae, "loras/faceswap.safetensors"):
        weight = Path(path)
        if not weight.is_absolute():
            weight = config.model_root / weight
        weight.parent.mkdir(parents=True, exist_ok=True)
        weight.touch()
    (tmp_path / "input").mkdir()
    parameters = {
        "prompt": "Faceswap, preserve identity.", "seed": 42, "crop_size": "768x768", "lora_id": "faceswap",
        "video_asset_id": "video", "mask_asset_id": "mask", "reference_asset_ids": ["ref"],
        "width": 512, "height": 768, "frames": 73, "source_fps": "24", "audio_stream_count": 0,
    }
    context = ExecutionContext("job", "attempt", model.id, model.snapshot(), tmp_path, [], parameters,
                               asyncio.Event(), report_progress)
    operation = face_fix_operations(config)[FACE_FIX_TASK]
    args = operation.context_arguments(
        FaceFixParameters.model_validate(parameters), context, Path("checkpoint"),
        (Path("video"), Path("mask"), Path("ref")), tmp_path / "result.mp4",
    )
    assert args[args.index("--size") + 1] == "768x768"
    assert args.count("--lora") == 2
    assert f"{config.model_root}/loras/faceswap.safetensors:1:fold" in args
    assert args[args.index("--ref") + 1] == "ref"


def test_face_fix_rejects_unapproved_lora_and_invalid_options(tmp_path):
    with pytest.raises(ValidationError):
        H3VideoModel.model_validate(face_fix_profile(tmp_path, face_fix_lora_ids=["missing"]))
    with pytest.raises(ValidationError):
        H3VideoModel.model_validate(face_fix_profile(tmp_path, face_fix_lora_ids=["faceswap", "faceswap"]))
    body = {"model_id": "ref", "video_asset_id": "video", "mask_asset_id": "mask", "prompt": "Restore face"}
    assert FaceFixRequest.model_validate(body).crop_size == "auto"
    for option in ({"crop_size": "4096x4096"}, {"lora_id": "../weights"}):
        with pytest.raises(ValidationError):
            FaceFixRequest.model_validate({**body, **option})

    model = H3VideoModel.model_validate(face_fix_profile(tmp_path))
    config = TelaSettings(model_root=tmp_path / "weights")
    for path in (model.text_encoder, model.video_vae):
        weight = Path(path)
        weight.parent.mkdir(parents=True, exist_ok=True)
        weight.touch()
    params = {"prompt": "Restore", "seed": 42, "lora_id": "faceswap", "video_asset_id": "video",
              "mask_asset_id": "mask", "width": 512, "height": 768, "frames": 73,
              "source_fps": "24", "audio_stream_count": 0}
    context = ExecutionContext("job", "attempt", model.id, model.snapshot(), tmp_path, [], params,
                               asyncio.Event(), report_progress)
    with pytest.raises(EngineExecutionError, match="not approved"):
        face_fix_operations(config)[FACE_FIX_TASK].context_arguments(
            FaceFixParameters.model_validate(params), context, Path("checkpoint"),
            (Path("video"), Path("mask")), tmp_path / "result.mp4",
        )
