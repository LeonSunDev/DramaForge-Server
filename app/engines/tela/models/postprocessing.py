from __future__ import annotations

from pathlib import Path
from typing import Literal

from pydantic import Field, field_validator

from app.config.settings import TelaSettings
from app.engines.base import EngineExecutionError, ExecutionContext
from app.engines.tela.command_builder import RenderParameters, VerifiedOperation, model_file
from app.engines.tela.models.h3_image import Schema, SEED_MAX
from app.engines.tela.models.h3_video import H3VideoModel, PRESETS

SEEDVR2_TASK = "seedvr2_upscale"
FACE_FIX_TASK = "h3_face_fix"
SEEDVR2_VAE = "seedvr2_ema_vae_fp16.safetensors"
FaceFixCropSize = Literal["auto", "512x512", "768x768", "1024x1024"]


class SeedVR2Profile(Schema):
    id: str = Field(pattern=r"^[A-Za-z0-9][A-Za-z0-9_-]{0,79}$")
    name: str = Field(min_length=1, max_length=100)
    family: Literal["seedvr2"] = "seedvr2"
    enabled: bool = True
    checkpoint: str
    vae: str = f"vae/{SEEDVR2_VAE}"
    quant: Literal["auto", "int8", "bf16"] = "auto"
    vram_budget: str = Field(default="auto", pattern=r"^(?:auto|[1-9][0-9]{0,4}(?:mb|mib|gb|gib))$")
    required_vram_mb: int | None = Field(default=None, ge=0, le=1048576)
    max_duration_seconds: float = Field(default=120, gt=0, le=600, allow_inf_nan=False)
    max_side: int = Field(default=2048, ge=32, le=4096)

    @field_validator("checkpoint", "vae")
    @classmethod
    def safe_model_path(cls, value: str) -> str:
        path = Path(value)
        if "\x00" in value or "\n" in value or ":" in value or (
            not path.is_absolute() and (not path.parts or ".." in path.parts)
        ):
            raise ValueError("SeedVR2 weights must use safe local paths under the model root")
        return value

    def snapshot(self) -> dict[str, object]:
        return self.model_dump(mode="json")


class FaceFixParameters(RenderParameters):
    prompt: str = Field(min_length=1, max_length=16384)
    negative_prompt: str | None = None
    seed: int = Field(ge=0, le=SEED_MAX)
    denoise: float = Field(default=0.65, gt=0, le=1, allow_inf_nan=False)
    crop_size: FaceFixCropSize = "auto"
    lora_id: str | None = Field(default=None, pattern=r"^[A-Za-z0-9][A-Za-z0-9_-]{0,79}$")
    mask_invert: bool = False
    mask_grow_px: int = Field(default=0, ge=0, le=256)
    mask_feather_px: int = Field(default=12, ge=0, le=256)
    video_asset_id: str
    mask_asset_id: str
    reference_asset_ids: list[str] = Field(default_factory=list, max_length=16)
    width: int = Field(ge=32, le=8192)
    height: int = Field(ge=32, le=8192)
    frames: int = Field(ge=5, le=14405)
    source_fps: str
    audio_stream_count: int = Field(ge=0, le=1)


class SeedVR2Parameters(RenderParameters):
    video_asset_id: str
    width: int = Field(ge=32, le=4096)
    height: int = Field(ge=32, le=4096)
    output_width: int = Field(ge=64, le=8192)
    output_height: int = Field(ge=64, le=8192)
    frames: int | None = Field(default=None, ge=1, le=1000000)
    source_fps: str | None = None
    audio_stream_count: int = Field(ge=0, le=1)
    duration_seconds: float = Field(gt=0, le=600, allow_inf_nan=False)
    color_fix: Literal["lab", "wavelet", "adain", "off"] = "lab"
    scale: Literal[2] = 2


def upscaler_profiles(path: Path | None) -> dict[str, SeedVR2Profile]:
    if path is None:
        return {}
    import yaml

    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict) or not isinstance(data.get("upscalers", []), list):
        raise ValueError("Model configuration upscalers must be a list")
    profiles = [SeedVR2Profile.model_validate(row) for row in data.get("upscalers", [])]
    indexed = {profile.id: profile for profile in profiles}
    if len(indexed) != len(profiles):
        raise ValueError("Upscaler model IDs must be unique")
    return indexed


def upscaler_dependencies(config: TelaSettings, profile: SeedVR2Profile) -> dict[str, Path | None]:
    resolved: dict[str, Path | None] = {"checkpoint": None, "vae": None}
    for label, value in (("checkpoint", profile.checkpoint), ("vae", profile.vae)):
        try:
            resolved[label] = model_file(config, Path(value))
        except EngineExecutionError:
            pass
    return resolved


def seedvr2_operations(config: TelaSettings) -> dict[str, VerifiedOperation]:
    def argv(
        params: RenderParameters,
        context: ExecutionContext,
        checkpoint: Path,
        inputs: tuple[Path, ...],
        output: Path,
    ) -> tuple[str, ...]:
        request = SeedVR2Parameters.model_validate(context.parameters)
        profile = SeedVR2Profile.model_validate(context.model_config)
        if len(inputs) != 1 or ":" in str(checkpoint):
            raise EngineExecutionError("INVALID_PARAMETERS", "SeedVR2 requires one controlled video input")
        dependencies = upscaler_dependencies(config, profile)
        vae = dependencies.get("vae")
        if vae is None or ":" in str(vae):
            raise EngineExecutionError("TELA_WEIGHTS_UNAVAILABLE", "SeedVR2 VAE is unavailable")
        spec = f"{checkpoint}:x{request.scale}:vae={vae}:quant={profile.quant}:color-fix={request.color_fix}"
        return (
            "render", "--models", str(config.model_root), "-i", str(inputs[0]),
            "--upscaler", spec, "--vram-budget", profile.vram_budget,
            "--video-codec", "libx264", "--crf", "16",
            "--offline", "--metadata", "none", "-o", str(output),
        )

    return {
        SEEDVR2_TASK: VerifiedOperation(
            "Tela v0.5.24 docs/cli.md: native SeedVR2 3D video upscaler",
            frozenset(SeedVR2Parameters.model_fields), (1, 1), "result.mp4", None,
            parameter_model=SeedVR2Parameters, context_arguments=argv,
        )
    }


def face_fix_operations(config: TelaSettings) -> dict[str, VerifiedOperation]:
    def argv(
        params: RenderParameters,
        context: ExecutionContext,
        checkpoint: Path,
        inputs: tuple[Path, ...],
        output: Path,
    ) -> tuple[str, ...]:
        request = FaceFixParameters.model_validate(context.parameters)
        profile = H3VideoModel.model_validate({
            key: value for key, value in context.model_config.items() if key != "required_vram_mb"
        })
        if profile.family != "h3-ref2va" or len(inputs) != 2 + len(request.reference_asset_ids):
            raise EngineExecutionError("INVALID_PARAMETERS", "H3 FaceFix requires an H3 Ref2VA model and matching inputs")
        if profile.text_encoder is None:
            raise EngineExecutionError("TELA_WEIGHTS_UNAVAILABLE", "H3 FaceFix text encoder is unavailable")
        encoder = model_file(config, Path(profile.text_encoder))
        video_vae = model_file(config, Path(profile.video_vae))
        _, steps, shift, knots = PRESETS[profile.preset]
        lora = "none"
        if profile.lora is not None:
            lora_path = model_file(config, Path(profile.lora))
            if ":" in str(lora_path):
                raise EngineExecutionError("TELA_PATH_INVALID", "Resolved LoRA path contains a Tela delimiter")
            lora = f"{lora_path}:1.0:fold"
        extra_lora = None
        if request.lora_id is not None:
            selected = next((item for item in profile.additional_loras if item.id == request.lora_id), None)
            if request.lora_id not in profile.face_fix_lora_ids or selected is None:
                raise EngineExecutionError("INVALID_PARAMETERS", "LoRA is not approved for this FaceFix profile")
            path = model_file(config, Path(selected.path))
            if ":" in str(path):
                raise EngineExecutionError("TELA_PATH_INVALID", "FaceFix LoRA path contains a Tela delimiter")
            extra_lora = f"{path}:{selected.strength:g}:fold"
        mask_parts = [str(inputs[1])]
        if request.mask_invert:
            mask_parts.append("invert")
        if request.mask_grow_px:
            mask_parts.append(f"grow={request.mask_grow_px}")
        if request.mask_feather_px:
            mask_parts.append(f"feather={request.mask_feather_px}")
        if any(":" in part for part in mask_parts):
            raise EngineExecutionError("TELA_PATH_INVALID", "FaceFix mask path contains a Tela delimiter")
        args = [
            "render", "--models", str(config.model_root), "--checkpoint", str(checkpoint),
            "--text-encoder", str(encoder), "--video-vae", str(video_vae),
            "--quant", f"dit={profile.quant.dit}", "--quant", f"text={profile.quant.text}",
            "--quant", f"vae-video-enc={profile.quant.video_vae_encoder}",
            "--quant", f"vae-video-dec={profile.quant.video_vae_decoder}",
            "--lora", lora, "--sampler", PRESETS[profile.preset][0], "--cfg", "1.0",
            "--shift", shift, "--spark", "on", "--seed", str(request.seed),
            "--vram-budget", profile.vram_budget, "--crf", str(profile.defaults.crf),
            "--video-codec", profile.defaults.video_codec, "--canvas", str(inputs[0]),
            "--mask", ":".join(mask_parts), "--facefix", "--denoise", str(request.denoise),
            "--audio", str(inputs[0]) if request.audio_stream_count else "none",
            "--preview", "off", "--offline", "--metadata", "none",
        ]
        if extra_lora is not None:
            args.extend(("--lora", extra_lora))
        if request.crop_size != "auto":
            args.extend(("--size", request.crop_size))
        if profile.ram_budget != "auto":
            args.extend(("--ram-budget", profile.ram_budget))
        if profile.spill_dir is not None:
            args.extend(("--spill-dir", profile.spill_dir))
        args.extend(("--knots", knots) if knots else ("--steps", str(steps)))
        for reference in inputs[2:]:
            args.extend(("--ref", str(reference)))
        from app.engines.tela.models.h3_image import write_prompt

        args.extend(("--prompt", write_prompt(context, "prompt.txt", request.prompt), "-o", str(output)))
        return tuple(args)

    return {
        FACE_FIX_TASK: VerifiedOperation(
            "Tela v0.5.24 docs/cli.md: H3 canvas/mask FaceFix",
            frozenset(FaceFixParameters.model_fields), (2, 18), "result.mp4", None,
            parameter_model=FaceFixParameters, context_arguments=argv,
        )
    }
