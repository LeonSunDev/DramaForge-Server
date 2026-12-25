from __future__ import annotations

import math
import secrets
from decimal import Decimal
from pathlib import Path
from typing import Annotated, Any, Literal

from pydantic import Field, field_validator, model_validator

from app.config.settings import TelaSettings
from app.engines.base import EngineExecutionError, ExecutionContext
from app.engines.tela.command_builder import RenderParameters, VerifiedOperation, model_file
from app.engines.tela.models.h3_image import (
    SEED_MAX,
    ImageRequest,
    ImageResources,
    Schema,
    write_prompt,
)

Mode = Literal["text_to_video", "image_to_video", "last_frame_to_video", "first_last_frame", "reference_to_video"]
Audio = Literal["generate", "none", "forced"]
Sampler = Literal["euler", "lcm"]
Codec = Literal["libx264", "h264_nvenc", "auto"]
KEYFRAMES: dict[str, tuple[bool, bool]] = {
    "text_to_video": (False, False), "image_to_video": (True, False),
    "last_frame_to_video": (False, True), "first_last_frame": (True, True),
    "reference_to_video": (False, False),
}
FPS = 24
VIDEO_VAE = "minimax_h3_video_vae_int8_convrot.safetensors"
AUDIO_VAE = "minimax_h3_audio_vae_fp32.safetensors"
PRESETS: dict[str, tuple[Sampler, int, str, str | None]] = {
    "base": ("euler", 25, "6/3", None),
    "lightx2v-8": ("euler", 8, "6/3", "1.0,0.976744,0.947368,0.909091,0.857143,0.782609,0.666667,0.461538,0.0"),
    "pika-6": ("lcm", 6, "12/3", "1.0,0.972973,0.923077,0.8,0.571429,0.333333,0.0"),
}
VIDEO_FLAGS = {
    "--models", "--checkpoint", "--text-encoder", "--video-vae", "--quant", "--lora", "--sampler",
    "--shift", "--cfg", "--size", "--frames", "--audio", "--seed", "--prompt", "-o",
    "--preview", "--offline", "--metadata", "--vram-budget", "--crf", "--video-codec", "--spark",
}


class VideoCase(Schema):
    mode: Mode
    audio_mode: Audio
    image_references: int = Field(default=0, ge=0, le=16)
    video_references: int = Field(default=0, ge=0, le=16)
    lora_ids: list[Annotated[str, Field(min_length=1, max_length=80, pattern=r"^[A-Za-z0-9][A-Za-z0-9_-]*$")]] = Field(
        default_factory=list, max_length=16
    )
    negative_prompt: bool = False

    @model_validator(mode="after")
    def roles(self) -> VideoCase:
        has_references = bool(self.image_references or self.video_references)
        if self.mode == "reference_to_video" and not has_references:
            raise ValueError("Reference-to-video mode requires at least one reference")
        if self.mode == "text_to_video" and has_references:
            raise ValueError("Text-to-video mode cannot include reference inputs")
        if len(set(self.lora_ids)) != len(self.lora_ids):
            raise ValueError("LoRA IDs must be unique within a generation case")
        if self.audio_mode == "forced" and self.video_references:
            raise ValueError("External audio is supported without reference videos only")
        return self


class VideoLoRA(Schema):
    id: str = Field(min_length=1, max_length=80, pattern=r"^[A-Za-z0-9][A-Za-z0-9_-]*$")
    name: str = Field(min_length=1, max_length=100)
    path: str
    strength: float = Field(default=1.0, gt=0, le=4, allow_inf_nan=False)


class VideoRequest(Schema):
    model_id: str = Field(pattern=r"^[A-Za-z0-9][A-Za-z0-9_-]{0,79}$")
    mode: Mode
    prompt: str = Field(min_length=1, max_length=16384)
    negative_prompt: str | None = Field(default=None, min_length=1, max_length=16384)
    width: int | None = Field(default=None, ge=32, le=8192)
    height: int | None = Field(default=None, ge=32, le=8192)
    frames: int | None = Field(default=None, ge=5, le=14405)
    duration_seconds: float | None = Field(default=None, gt=0, le=600, allow_inf_nan=False)
    seed: int | None = Field(default=None, ge=-1, le=SEED_MAX)
    steps: int | None = Field(default=None, ge=1, le=1000)
    cfg: float | None = Field(default=None, ge=1, le=100, allow_inf_nan=False)
    sampler: Sampler | None = None
    first_frame_asset_id: str | None = Field(default=None, min_length=1, max_length=128)
    last_frame_asset_id: str | None = Field(default=None, min_length=1, max_length=128)
    reference_asset_ids: list[str] = Field(default_factory=list, max_length=16)
    reference_video_asset_ids: list[str] = Field(default_factory=list, max_length=16)
    lora_ids: list[Annotated[str, Field(min_length=1, max_length=80, pattern=r"^[A-Za-z0-9][A-Za-z0-9_-]*$")]] = Field(
        default_factory=list, max_length=16
    )
    audio_mode: Audio | None = None
    audio_asset_id: str | None = Field(default=None, min_length=1, max_length=128)
    crf: int | None = Field(default=None, ge=0, le=51)
    video_codec: Codec | None = None

    @field_validator("prompt", "negative_prompt")
    @classmethod
    def prompt_text(cls, value: str | None) -> str | None:
        return ImageRequest.prompt_text(value)

    @model_validator(mode="after")
    def inputs(self) -> VideoRequest:
        if (bool(self.first_frame_asset_id), bool(self.last_frame_asset_id)) != KEYFRAMES[self.mode]:
            raise ValueError("First and last frame assets must match the selected mode")
        refs = self.reference_asset_ids + self.reference_video_asset_ids
        if any(not 1 <= len(ref) <= 128 for ref in refs) or len(set(refs)) != len(refs):
            raise ValueError("Reference asset IDs must be nonempty and unique")
        if len(set(self.lora_ids)) != len(self.lora_ids):
            raise ValueError("LoRA IDs must be unique")
        frame_ids = {asset_id for asset_id in (self.first_frame_asset_id, self.last_frame_asset_id) if asset_id}
        if frame_ids.intersection(self.reference_asset_ids):
            raise ValueError("A keyframe asset cannot also be submitted as an ordinary image reference")
        VideoCase(mode=self.mode, audio_mode=self.audio_mode or "none", image_references=len(self.reference_asset_ids),
                  video_references=len(self.reference_video_asset_ids))
        if (self.audio_mode == "forced") != (self.audio_asset_id is not None):
            raise ValueError("Forced audio requires exactly one standalone audio asset")
        return self


class VideoParameters(RenderParameters):
    width: int
    height: int
    seed: int
    steps: int
    frames: int
    duration_seconds: float | None = None
    requested_frames: int | None = None
    effective_duration_seconds: float
    cfg: float
    sampler: Sampler
    audio_mode: Audio
    crf: int
    video_codec: Codec
    shared_keyframe: bool = False
    image_references: int = 0
    video_references: int = 0
    lora_ids: list[str] = Field(default_factory=list, max_length=16)

    @field_validator("prompt", "negative_prompt")
    @classmethod
    def literal_text(cls, value: str | None) -> str | None:
        return ImageRequest.prompt_text(value)

    def case(self, mode: Mode) -> VideoCase:
        return VideoCase(mode=mode, audio_mode=self.audio_mode, image_references=self.image_references,
                         video_references=self.video_references, lora_ids=self.lora_ids,
                         negative_prompt=self.negative_prompt is not None)


class VideoLimits(Schema):
    min_side: int = Field(default=256, ge=32, le=8192)
    max_side: int = Field(default=1344, ge=32, le=8192)
    max_pixels: int = Field(default=1032192, gt=0)
    min_frames: int = Field(default=5, ge=5)
    max_frames: int = Field(default=651, le=14400)
    max_steps: int = Field(default=1000, ge=1, le=1000)
    max_cfg: float = Field(default=100, ge=1, le=100, allow_inf_nan=False)
    max_image_references: int = Field(default=9, ge=0, le=16)
    max_video_references: int = Field(default=3, ge=0, le=16)
    max_reference_side: int = Field(default=8192, ge=32)
    max_reference_pixels: int = Field(default=67_108_864, gt=0)
    max_reference_video_seconds: float = Field(default=15, gt=0, allow_inf_nan=False)
    max_total_reference_video_seconds: float = Field(default=15, gt=0, allow_inf_nan=False)


class VideoDefaults(Schema):
    width: int = 768
    height: int = 512
    frames: int = 73
    cfg: float = Field(default=1, ge=1, le=100, allow_inf_nan=False)
    audio_mode: Literal["generate", "none"] = "generate"
    crf: int = Field(default=16, ge=0, le=51)
    video_codec: Codec = "libx264"


class VideoQuantization(Schema):
    dit: Literal["int8", "w4a8"] = "int8"
    text: Literal["int8", "int4"] = "int8"
    video_vae_encoder: Literal["int8"] = "int8"
    video_vae_decoder: Literal["int8"] = "int8"
    audio_vae: Literal["fp32"] = "fp32"


class H3VideoModel(Schema):
    id: str = Field(pattern=r"^[A-Za-z0-9][A-Za-z0-9_-]{0,79}$")
    name: str = Field(min_length=1, max_length=100)
    family: Literal["h3-fl2va", "h3-ref2va"]
    engine: Literal["tela-cli"] = "tela-cli"
    enabled: bool = True
    checkpoint: str
    text_encoder: str | None = None
    video_vae: str
    audio_vae: str
    lora: str | None = None
    additional_loras: list[VideoLoRA] = Field(default_factory=list, max_length=16)
    # Operator-approved for this profile's FaceFix workflow after GPU acceptance.
    face_fix_lora_ids: list[str] = Field(default_factory=list, max_length=16)
    preset: Literal["base", "lightx2v-8", "pika-6"] = "base"
    quant: VideoQuantization = Field(default_factory=VideoQuantization)
    vram_budget: str = Field(default="auto", pattern=r"^(?:auto|[1-9][0-9]{0,4}(?:mb|mib|gb|gib))$")
    ram_budget: str = Field(default="auto", pattern=r"^(?:auto|[1-9][0-9]{0,5}(?:mb|mib|gb|gib))$")
    spill_dir: str | None = None
    modes: list[Mode] = Field(min_length=1)
    audio_modes: list[Audio] = Field(default=["generate", "none"], min_length=1)
    resources: ImageResources = Field(default_factory=ImageResources)
    defaults: VideoDefaults = Field(default_factory=VideoDefaults)
    limits: VideoLimits = Field(default_factory=VideoLimits)
    # Accept and discard legacy attestation data when loading old YAML files.
    verification: Any = Field(default=None, exclude=True, repr=False)

    @model_validator(mode="after")
    def profile(self) -> H3VideoModel:
        files = (self.checkpoint, self.text_encoder, self.video_vae, self.audio_vae, self.lora,
                 *(lora.path for lora in self.additional_loras))
        if any(
            "\x00" in p or "\n" in p or ":" in p
            or (not Path(p).is_absolute() and (not Path(p).parts or ".." in Path(p).parts))
            for p in files if p is not None
        ):
            raise ValueError("Video weights require safe local paths under the model root")
        additional_lora_ids = [lora.id for lora in self.additional_loras]
        additional_lora_paths = [lora.path for lora in self.additional_loras]
        if len(set(additional_lora_ids)) != len(additional_lora_ids) or len(set(additional_lora_paths)) != len(additional_lora_paths):
            raise ValueError("Additional LoRA IDs and paths must be unique")
        if (len(set(self.face_fix_lora_ids)) != len(self.face_fix_lora_ids)
                or not set(self.face_fix_lora_ids) <= set(additional_lora_ids)
                or (self.face_fix_lora_ids and self.family != "h3-ref2va")):
            raise ValueError("FaceFix LoRA IDs must be unique configured Ref2VA additional LoRAs")
        if self.lora is not None and self.lora in additional_lora_paths:
            raise ValueError("The preset LoRA cannot also be listed as an additional LoRA")
        allowed = {"reference_to_video"} if self.family == "h3-ref2va" else set(KEYFRAMES) - {"reference_to_video"}
        if not set(self.modes) <= allowed or len(set(self.modes)) != len(self.modes):
            raise ValueError("Generation modes must match the model family")
        if (self.preset == "base") != (self.lora is None) or (
            self.preset == "lightx2v-8" and self.family != "h3-fl2va"
        ) or (self.preset == "pika-6" and self.family != "h3-ref2va"):
            raise ValueError("Distilled presets require the corresponding family and explicit LoRA")
        if self.defaults.audio_mode not in self.audio_modes:
            raise ValueError("Default audio mode must be enabled")
        if self.spill_dir is not None and (not Path(self.spill_dir).is_absolute() or "\x00" in self.spill_dir or "\n" in self.spill_dir):
            raise ValueError("spill_dir must be an absolute local directory")
        d = self.defaults
        self.check_parameters(d.width, d.height, d.frames, PRESETS[self.preset][1], d.cfg, PRESETS[self.preset][0])
        return self

    def validate_case(self, case: VideoCase) -> None:
        if case.mode not in self.modes or case.audio_mode not in self.audio_modes:
            raise ValueError("Video mode or audio mode is unsupported by this profile")
        if case.image_references > self.limits.max_image_references or case.video_references > self.limits.max_video_references:
            raise ValueError("Reference count exceeds the configured profile limit")
        if not set(case.lora_ids) <= {lora.id for lora in self.additional_loras}:
            raise ValueError("LoRA selection includes an unconfigured model")
        if case.negative_prompt and (self.preset != "base" or self.limits.max_cfg <= 1):
            raise ValueError("Negative prompt is unavailable for this preset")

    def check_parameters(self, width: int, height: int, frames: int, steps: int, cfg: float, sampler: Sampler) -> None:
        limits = self.limits
        expected_sampler, expected_steps, _, knots = PRESETS[self.preset]
        if width % 32 or height % 32 or not all(limits.min_side <= side <= limits.max_side for side in (width, height)) or width * height > limits.max_pixels:
            raise ValueError("Dimensions must be multiples of 32 within the configured limits")
        if not limits.min_frames <= frames <= limits.max_frames or (frames - 5) % 17:
            raise ValueError("Frame count must be 17k + 5 within the configured interval")
        if not 1 <= steps <= limits.max_steps or not 1 <= cfg <= limits.max_cfg or sampler != expected_sampler:
            raise ValueError("Steps, CFG or sampler are outside the configured profile")
        if knots and (steps != expected_steps or cfg != 1):
            raise ValueError("Distilled preset requires its fixed steps, sampler, CFG and knots")

    def resolve(self, body: VideoRequest) -> VideoParameters:
        d = self.defaults
        sampler, default_steps, _, _ = PRESETS[self.preset]
        frames = body.frames
        if body.duration_seconds is not None:
            minimum = math.ceil(Decimal(str(body.duration_seconds)) * FPS)
            rounded = 5 + 17 * max(0, (minimum - 5 + 16) // 17)
            if frames is not None and frames != rounded:
                raise ValueError("frames conflicts with duration rounded to the next 17k + 5 frame count")
            frames = rounded
        frames = frames if frames is not None else d.frames
        params = VideoParameters(
            prompt=body.prompt, negative_prompt=body.negative_prompt,
            width=body.width or d.width, height=body.height or d.height, frames=frames,
            duration_seconds=body.duration_seconds, requested_frames=body.frames, effective_duration_seconds=frames / FPS,
            seed=body.seed if body.seed is not None and body.seed >= 0 else secrets.randbelow(SEED_MAX + 1),
            steps=body.steps or default_steps, cfg=body.cfg or d.cfg, sampler=body.sampler or sampler,
            audio_mode=body.audio_mode or d.audio_mode, crf=d.crf if body.crf is None else body.crf,
            video_codec=body.video_codec or d.video_codec, image_references=len(body.reference_asset_ids),
            video_references=len(body.reference_video_asset_ids), lora_ids=body.lora_ids,
            shared_keyframe=body.first_frame_asset_id is not None and body.first_frame_asset_id == body.last_frame_asset_id,
        )
        self.validate_case(params.case(body.mode))
        self.check_parameters(params.width, params.height, params.frames, params.steps, params.cfg, params.sampler)
        if params.negative_prompt is not None and params.cfg <= 1:
            raise ValueError("Negative prompt requires CFG greater than 1")
        if params.cfg > 1 and params.negative_prompt is None:
            raise ValueError("CFG greater than 1 requires a non-empty negative prompt")
        return params

    def snapshot(self) -> dict[str, Any]:
        data = self.model_dump(mode="json")
        if not self.face_fix_lora_ids:
            data.pop("face_fix_lora_ids", None)
        return {**data, "required_vram_mb": self.resources.required_vram_mb}

    def flags(self, case: VideoCase) -> set[str]:
        flags = VIDEO_FLAGS | ({"--steps"} if self.preset == "base" else {"--knots"})
        first, last = KEYFRAMES[case.mode]
        has_references = bool(case.image_references or case.video_references)
        return flags | ({"--first-frame"} if first else set()) | ({"--last-frame"} if last else set()) | (
            {"--ref"} if has_references else set()
        ) | ({"--prompt-neg"} if case.negative_prompt else set())


def video_operations(config: TelaSettings) -> dict[str, VerifiedOperation]:
    def argv(
        params: RenderParameters, context: ExecutionContext, checkpoint: Path, inputs: tuple[Path, ...], output: Path,
    ) -> tuple[str, ...]:
        assert isinstance(params, VideoParameters)
        profile = H3VideoModel.model_validate({k: v for k, v in context.model_config.items() if k != "required_vram_mb"})
        first, last = KEYFRAMES[context.job_type]
        if len(inputs) != first + last - params.shared_keyframe + params.image_references + params.video_references + (params.audio_mode == "forced"):
            raise EngineExecutionError("INVALID_PARAMETERS", "Staged assets do not match video roles")
        if profile.text_encoder is None or any(":" in str(path) for path in inputs):
            raise EngineExecutionError("TELA_PATH_INVALID", "Video dependency or reference path is invalid")
        _, _, shift, knots = PRESETS[profile.preset]
        encoder = model_file(config, Path(profile.text_encoder))
        vae = model_file(config, Path(profile.video_vae))
        lora = "none"
        if profile.lora:
            path = model_file(config, Path(profile.lora))
            if ":" in str(path):
                raise EngineExecutionError("TELA_PATH_INVALID", "Resolved LoRA path contains a Tela delimiter")
            lora = f"{path}:1.0:fold"
        args = [
            "render", "--models", str(config.model_root), "--checkpoint", str(checkpoint), "--text-encoder", str(encoder),
            "--video-vae", str(vae), "--quant", f"dit={profile.quant.dit}", "--quant", f"text={profile.quant.text}",
            "--quant", f"vae-video-enc={profile.quant.video_vae_encoder}",
            "--quant", f"vae-video-dec={profile.quant.video_vae_decoder}",
            "--lora", lora, "--sampler", params.sampler, "--cfg", str(params.cfg), "--shift", shift, "--spark", "on",
            "--size", f"{params.width}x{params.height}", "--frames", str(params.frames),
            "--seed", str(params.seed), "--vram-budget", profile.vram_budget,
            "--crf", str(params.crf), "--video-codec", params.video_codec,
            "--preview", "off", "--offline", "--metadata", "none",
        ]
        additional_loras = {item.id: item for item in profile.additional_loras}
        for lora_id in params.lora_ids:
            selected = additional_loras.get(lora_id)
            if selected is None:
                raise EngineExecutionError("INVALID_PARAMETERS", "Selected LoRA is not configured for this model")
            path = model_file(config, Path(selected.path))
            if ":" in str(path):
                raise EngineExecutionError("TELA_PATH_INVALID", "Resolved LoRA path contains a Tela delimiter")
            args.extend(("--lora", f"{path}:{selected.strength:g}:fold"))
        if profile.ram_budget != "auto":
            args.extend(("--ram-budget", profile.ram_budget))
        if profile.spill_dir is not None:
            args.extend(("--spill-dir", profile.spill_dir))
        args.extend(("--knots", knots) if knots else ("--steps", str(params.steps)))
        args.extend(("--audio", str(inputs[-1]) if params.audio_mode == "forced" else params.audio_mode))
        if first:
            args.extend(("--first-frame", str(inputs[0])))
        if last:
            args.extend(("--last-frame", str(inputs[int(first and not params.shared_keyframe)])))
        reference_start = first + last - int(params.shared_keyframe)
        reference_end = reference_start + params.image_references + params.video_references
        for path in inputs[reference_start:reference_end]:
            args.extend(("--ref", str(path)))
        args.extend(("--prompt", write_prompt(context, "prompt.txt", params.prompt)))
        if params.negative_prompt is not None:
            args.extend(("--prompt-neg", write_prompt(context, "negative-prompt.txt", params.negative_prompt)))
        args.extend(("-o", str(output)))
        return tuple(args)

    fields = frozenset(VideoParameters.model_fields) - {"duration", "fps"}
    return {mode: VerifiedOperation(
        "Tela v0.5.24 video CLI documentation and geometry source",
        fields, (0, 33), "result.mp4", None, parameter_model=VideoParameters, context_arguments=argv,
    ) for mode in KEYFRAMES}
