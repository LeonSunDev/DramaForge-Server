from __future__ import annotations

import hashlib
import json
import os
import secrets
from collections.abc import Callable
from pathlib import Path
from typing import Annotated, Any, Literal, cast

import yaml
from pydantic import BaseModel, ConfigDict, Field, TypeAdapter, field_validator, model_validator

from app.config.settings import TelaSettings
from app.engines.base import EngineExecutionError, ExecutionContext
from app.engines.tela.command_builder import (
    RenderParameters,
    VerifiedOperation,
    contained,
    model_file,
)

H3_IMAGE_VAES = ("ostris_h3_image_vae_fp16.safetensors", "minimax_h3_image_vae_fp16.safetensors")
ImageTask = Literal["text_to_image", "image_to_image", "multi_reference_image"]
TASK_TYPES: tuple[ImageTask, ...] = ("text_to_image", "image_to_image", "multi_reference_image")
SEED_MAX = 2**31 - 1
H3_FLAGS = frozenset({
    "--models", "--checkpoint", "--text-encoder", "--quant", "--vram-budget", "--lora",
    "--image-vae", "--frames", "--size", "--steps", "--seed", "--cfg", "--sampler",
    "--preview", "--offline", "--metadata", "--prompt", "-o",
})


class Schema(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, hide_input_in_errors=True)


class ImageRequest(Schema):
    model_id: str = Field(pattern=r"^[A-Za-z0-9][A-Za-z0-9_-]{0,79}$")
    prompt: str = Field(min_length=1, max_length=16384)
    negative_prompt: str | None = Field(default=None, min_length=1, max_length=16384)
    width: int | None = Field(default=None, ge=1, le=8192)
    height: int | None = Field(default=None, ge=1, le=8192)
    steps: int | None = Field(default=None, ge=1, le=1000)
    seed: int | None = Field(default=None, ge=-1, le=SEED_MAX)
    cfg: float | None = Field(default=None, ge=1, le=100, allow_inf_nan=False)
    sampler: Literal["euler"] | None = None
    reference_asset_ids: list[Annotated[str, Field(min_length=1, max_length=128)]] = Field(
        default_factory=list, max_length=32
    )

    @field_validator("prompt", "negative_prompt")
    @classmethod
    def prompt_text(cls, value: str | None) -> str | None:
        if value is not None and (not value.strip() or "\x00" in value):
            raise ValueError("Prompt must contain text and no NUL")
        if value is not None:
            try:
                value.encode("utf-8")
            except UnicodeEncodeError as exc:
                raise ValueError("Prompt must be valid UTF-8") from exc
        return value

    @model_validator(mode="after")
    def request_constraints(self) -> ImageRequest:
        if len(set(self.reference_asset_ids)) != len(self.reference_asset_ids):
            raise ValueError("Duplicate reference asset IDs are not allowed")
        if self.negative_prompt is not None and self.cfg is not None and self.cfg <= 1:
            raise ValueError("Negative prompt requires CFG greater than 1")
        return self

    def task_type(self) -> ImageTask:
        return TASK_TYPES[min(len(self.reference_asset_ids), 2)]


class H3Parameters(RenderParameters):
    # The mapped CLI never sees the user's string as a path. Both prompts
    # are written to fixed server-created files and passed via Tela @file.
    @field_validator("prompt", "negative_prompt")
    @classmethod
    def literal_text(cls, value: str | None) -> str | None:
        return ImageRequest.prompt_text(value)

    width: int = Field(ge=1, le=8192)
    height: int = Field(ge=1, le=8192)
    steps: int = Field(ge=1, le=1000)
    seed: int = Field(ge=0, le=SEED_MAX)
    cfg: float = Field(ge=1, le=100, allow_inf_nan=False)
    sampler: Literal["euler"] = "euler"

    @model_validator(mode="after")
    def check_cfg(self) -> H3Parameters:
        if self.negative_prompt is not None and self.cfg <= 1:
            raise ValueError("Negative prompt requires CFG greater than 1")
        return self


class ImageLimits(Schema):
    # Deployment limits. They are not claims about H3's maximum resolution.
    min_side: int = Field(default=256, ge=1, le=8192)
    max_side: int = Field(default=1536, ge=1, le=8192)
    side_multiple: int = Field(default=16, ge=1, le=128)
    max_pixels: int = Field(default=2359296, ge=1, le=67108864)
    max_steps: int = Field(default=50, ge=1, le=1000)
    max_cfg: float = Field(default=8, ge=1, le=100, allow_inf_nan=False)
    max_references: int = Field(default=3, ge=0, le=32)
    max_reference_side: int = Field(default=2048, ge=1, le=16384)
    max_reference_pixels: int = Field(default=4194304, ge=1, le=67108864)


class ImageDefaults(Schema):
    width: int = Field(default=1024, ge=1, le=8192)
    height: int = Field(default=1024, ge=1, le=8192)
    steps: int = Field(default=25, ge=1, le=1000)
    cfg: float = Field(default=1, ge=1, le=100, allow_inf_nan=False)
    sampler: Literal["euler"] = "euler"


class ImageQuantization(Schema):
    dit: Literal["int8", "w4a8"] = "int8"
    text: Literal["int8", "int4"] = "int8"


def weight_layout_for_quantization(dit: str, text: str) -> str:
    if dit == "int8" and text == "int8":
        return "int8-convrot"
    if dit == "w4a8" and text == "int4":
        return "int4-w4a8"
    return "mixed"


class ImageSettings(Schema):
    quant: ImageQuantization = Field(default_factory=ImageQuantization)
    vram_budget: str = Field(default="auto", pattern=r"^(?:auto|[1-9][0-9]{0,4}(?:mb|mib|gb|gib))$")
    ram_budget: str = Field(default="auto", pattern=r"^(?:auto|[1-9][0-9]{0,5}(?:mb|mib|gb|gib))$")
    spill_dir: str | None = None
    lora: Literal["none"] = "none"
    image_vae: Literal["auto"] = "auto"
    image_vae_path: str | None = None

    @field_validator("spill_dir")
    @classmethod
    def absolute_spill_dir(cls, value: str | None) -> str | None:
        if value is not None and (not Path(value).is_absolute() or "\x00" in value or "\n" in value):
            raise ValueError("spill_dir must be an absolute local directory")
        return value


class ImageResources(Schema):
    requires_gpu: Literal[True] = True
    exclusive_gpu: Literal[True] = True
    required_vram_mb: int | None = Field(default=None, ge=0, le=1048576)


Digest = Annotated[str, Field(pattern=r"^[0-9a-f]{64}$")]


def fingerprint_json(data: dict[str, Any]) -> str:
    encoded = json.dumps(data, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(encoded.encode()).hexdigest()


def parameter_case(task: str, inputs: int, parameters: dict[str, Any]) -> dict[str, Any]:
    shape = {
        key: value for key, value in parameters.items()
        if key not in {"prompt", "negative_prompt", "seed", "duration_seconds", "requested_frames"}
    }
    if shape.get("lora_ids") == []:
        shape.pop("lora_ids")
    return {"task": task, "inputs": inputs, "negative_prompt": parameters.get("negative_prompt") is not None, **shape}


def profile_fingerprint(profile: Schema) -> str:
    data = profile.model_dump(mode="json", exclude={"enabled", "name", "verification"})
    if getattr(profile, "additional_loras", None) == []:
        data.pop("additional_loras", None)
    elif isinstance(data.get("additional_loras"), list):
        for lora in data["additional_loras"]:
            if isinstance(lora, dict):
                lora.pop("name", None)
    return fingerprint_json(data)


class Verification(Schema):
    """Operator attestation for the exact installation and tested modes."""

    cli_version: Literal["0.5.24", "0.5.26"]
    cli_sha256: Digest
    checkpoint_sha256: Digest
    text_encoder_sha256: Digest
    weight_layout: Literal["int8-convrot", "int4-w4a8", "mixed"]
    gpu_uuid: str = Field(pattern=r"^GPU-[0-9a-fA-F-]{1,96}$")
    profile_sha256: Digest | None = None
    vram_budget: str | None = Field(default=None, pattern=r"^[1-9][0-9]{0,4}(?:mb|mib|gb|gib)$")
    quantization: dict[str, str] | None = None
    parameter_cases: list[Digest] = Field(default_factory=list, max_length=256)

    def permits(self, task: str, inputs: int, parameters: dict[str, Any]) -> bool:
        return not self.parameter_cases or fingerprint_json(parameter_case(task, inputs, parameters)) in self.parameter_cases


class ImageVerification(Verification):
    image_vae_sha256: Digest
    tasks: list[ImageTask] = Field(min_length=1, max_length=3)
    negative_prompt: bool = False


class H3ImageModel(Schema):
    id: str = Field(pattern=r"^[A-Za-z0-9][A-Za-z0-9_-]{0,79}$")
    name: str = Field(min_length=1, max_length=100)
    engine: Literal["tela-cli"] = "tela-cli"
    family: Literal["h3-image"] = "h3-image"
    enabled: bool = False
    checkpoint: str
    text_encoder: str | None = None
    resources: ImageResources = Field(default_factory=ImageResources)
    settings: ImageSettings = Field(default_factory=ImageSettings)
    limits: ImageLimits = Field(default_factory=ImageLimits)
    defaults: ImageDefaults = Field(default_factory=ImageDefaults)
    verification: ImageVerification | None = None

    @model_validator(mode="after")
    def model_constraints(self) -> H3ImageModel:
        for value in (self.checkpoint, self.text_encoder, self.settings.image_vae_path):
            if value is not None:
                path = Path(value)
                if "\x00" in value or "\n" in value or ":" in value or (
                    not path.is_absolute() and (not path.parts or ".." in path.parts)
                ):
                    raise ValueError("Model weights must use safe local paths under the model root")
        if self.verification is not None:
            tasks = self.verification.tasks
            if len(set(tasks)) != len(tasks) or any(TASK_TYPES.index(task) > self.limits.max_references for task in tasks):
                raise ValueError("Verified tasks must be unique and within this profile's reference limits")
        if self.limits.min_side > self.limits.max_side:
            raise ValueError("Minimum image size exceeds maximum image size")
        self.validate_limits(
            self.defaults.width, self.defaults.height, self.defaults.steps, self.defaults.cfg, 0,
        )
        return self

    def validate_limits(self, width: int, height: int, steps: int, cfg: float, refs: int) -> None:
        limits = self.limits
        if (
            any(not limits.min_side <= side <= limits.max_side or side % limits.side_multiple
                for side in (width, height))
            or width * height > limits.max_pixels
        ):
            raise ValueError("Image dimensions exceed this model profile's configured limits")
        if steps > limits.max_steps or cfg > limits.max_cfg:
            raise ValueError("Steps or CFG exceed this model profile's configured limits")
        if refs > limits.max_references:
            raise ValueError("Too many references for this model profile")

    def resolve(self, request: ImageRequest, *, seed_generator: Callable[[int], int] = secrets.randbelow) -> H3Parameters:
        defaults = self.defaults
        config = defaults.model_dump()
        for key in ("width", "height", "steps", "cfg", "sampler"):
            if (value := getattr(request, key)) is not None:
                config[key] = value
        seed = request.seed if request.seed is not None and request.seed >= 0 else seed_generator(SEED_MAX + 1)
        resolved = H3Parameters(
            **config, prompt=request.prompt, negative_prompt=request.negative_prompt, seed=seed,
        )
        self.validate_limits(resolved.width, resolved.height, resolved.steps, resolved.cfg, len(request.reference_asset_ids))
        return resolved

    def snapshot(self) -> dict[str, Any]:
        value = self.model_dump(mode="json")
        value["required_vram_mb"] = self.resources.required_vram_mb
        return value


def load_h3_models(path: Path | None) -> dict[str, H3ImageModel]:
    if path is None:
        return {}
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict) or set(data) != {"models"}:
        raise ValueError("Model configuration requires a models list")
    models = TypeAdapter(list[H3ImageModel]).validate_python(data["models"])
    indexed = {model.id: model for model in models}
    if len(indexed) != len(models):
        raise ValueError("Model IDs must be unique")
    return indexed


def write_prompt(context: ExecutionContext, name: str, value: str) -> str:
    input_root = context.working_directory / "input"
    path = contained(input_root, input_root / name, exists=False)
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8", newline="") as stream:
        stream.write(value)
    return f"@{path}"


def h3_operations(config: TelaSettings) -> dict[str, VerifiedOperation]:
    def argv(
        params: RenderParameters, context: ExecutionContext, checkpoint: Path,
        references: tuple[Path, ...], output: Path,
    ) -> tuple[str, ...]:
        request = cast(H3Parameters, params)
        profile = H3ImageModel.model_validate({
            key: value for key, value in context.model_config.items() if key != "required_vram_mb"
        })
        if profile.text_encoder is None or profile.settings.image_vae_path is None:
            raise EngineExecutionError("TELA_CAPABILITY_UNVERIFIED", "H3 Image dependencies must be pinned explicitly")
        encoder = model_file(config, Path(profile.text_encoder))
        if any(":" in str(path) for path in references):
            raise EngineExecutionError("TELA_PATH_INVALID", "Reference paths cannot contain Tela reference delimiters")
        args = [
            "render", "--models", str(config.model_root), "--checkpoint", str(checkpoint),
            "--text-encoder", str(encoder), "--quant", f"dit={profile.settings.quant.dit}",
            "--quant", f"text={profile.settings.quant.text}",
            "--vram-budget", profile.settings.vram_budget, "--lora", "none",
            "--image-vae", profile.settings.image_vae, "--frames", "1", "--size", f"{request.width}x{request.height}",
            "--steps", str(request.steps), "--seed", str(request.seed),
            "--cfg", str(request.cfg), "--sampler", request.sampler,
            "--preview", "off", "--offline", "--metadata", "none",
        ]
        if profile.settings.ram_budget != "auto":
            args.extend(("--ram-budget", profile.settings.ram_budget))
        if profile.settings.spill_dir is not None:
            args.extend(("--spill-dir", profile.settings.spill_dir))
        for reference in references:
            args.extend(("--ref", str(reference)))
        args.extend(("--prompt", write_prompt(context, "prompt.txt", request.prompt)))
        if request.negative_prompt is not None:
            args.extend(("--prompt-neg", write_prompt(context, "negative-prompt.txt", request.negative_prompt)))
        args.extend(("-o", str(output)))
        return tuple(args)

    return {
        task: VerifiedOperation(
            "Tela v0.5.24 docs/cli.md; runtime checked separately",
            frozenset({"prompt", "negative_prompt", "width", "height", "steps", "seed", "cfg", "sampler"}),
            count, "result.png", None,
            parameter_model=H3Parameters, context_arguments=argv,
        )
        for task, count in zip(TASK_TYPES, ((0, 0), (1, 1), (2, 32)), strict=True)
    }
