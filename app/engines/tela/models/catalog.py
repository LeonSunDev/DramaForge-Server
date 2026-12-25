from __future__ import annotations

import asyncio
import hashlib
import stat
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import yaml

from app.config.settings import TelaSettings
from app.engines.base import EngineExecutionError, EngineResult, ExecutionContext, ImageOutput, OutputDerivation
from app.engines.tela.command_builder import find_executable, model_file
from app.engines.tela.engine import TelaCliEngine
from app.engines.tela.executor import CliExecutor
from app.engines.tela.models.h3_image import (
    H3_IMAGE_VAES,
    SEED_MAX,
    TASK_TYPES,
    H3ImageModel,
    H3Parameters,
    h3_operations,
)
from app.engines.tela.models.h3_video import (
    AUDIO_VAE,
    FPS,
    KEYFRAMES,
    PRESETS,
    VIDEO_VAE,
    H3VideoModel,
    VideoCase,
    VideoParameters,
    video_operations,
)
from app.engines.tela.models.postprocessing import (
    FACE_FIX_TASK,
    SEEDVR2_TASK,
    SeedVR2Parameters,
    SeedVR2Profile,
    face_fix_operations,
    seedvr2_operations,
    upscaler_dependencies,
)
from app.gpu.budgets import parse_vram_budget_mb
from app.gpu.manager import GpuManager
from app.gpu.resources import ResourceRequest
from app.media.video_output import VideoOutput

ModelProfile = H3ImageModel | H3VideoModel


def load_model_profiles(path: Path | None) -> dict[str, ModelProfile]:
    if path is None:
        return {}
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    if (not isinstance(data, dict) or not set(data) <= {"models", "upscalers"}
            or "models" not in data or not isinstance(data["models"], list)):
        raise ValueError("Model configuration requires a models list")
    profiles: dict[str, ModelProfile] = {}
    for row in data["models"]:
        if not isinstance(row, dict):
            raise TypeError("Model profile must be a mapping")
        schema = H3ImageModel if row.get("family", "h3-image") == "h3-image" else H3VideoModel
        profile = schema.model_validate(row)
        if profile.id in profiles:
            raise ValueError("Model IDs must be unique")
        profiles[profile.id] = profile
    return profiles


def model_dependencies(config: TelaSettings, model: ModelProfile) -> dict[str, Path | None]:
    paths: dict[str, str | None] = {"checkpoint": model.checkpoint, "text_encoder": model.text_encoder}
    if isinstance(model, H3VideoModel):
        paths["video_vae"] = model.video_vae if Path(model.video_vae).name == VIDEO_VAE else None
        paths["audio_vae"] = model.audio_vae if Path(model.audio_vae).name == AUDIO_VAE else None
        if model.lora is not None:
            paths["lora"] = model.lora
        for lora in model.additional_loras:
            paths[f"additional_lora_{lora.id}"] = lora.path
    else:
        image_vae = model.settings.image_vae_path
        paths["image_vae"] = image_vae if image_vae and Path(image_vae).name in H3_IMAGE_VAES else None

    checked = dict.fromkeys(paths)
    for label, value in paths.items():
        if value is not None:
            try:
                checked[label] = model_file(config, Path(value))
            except EngineExecutionError:
                continue
    return checked


def quantization_weight_errors(model: ModelProfile) -> list[str]:
    """Require the selected checkpoint filenames to identify the configured upstream layout."""
    expected: dict[str, str]
    if isinstance(model, H3ImageModel):
        paths = {"dit": model.checkpoint, "text": model.text_encoder}
        expected = {"dit": model.settings.quant.dit, "text": model.settings.quant.text}
    else:
        paths = {"dit": model.checkpoint, "text": model.text_encoder, "video_vae": model.video_vae,
                 "audio_vae": model.audio_vae}
        expected = {
            "dit": model.quant.dit, "text": model.quant.text,
            "video_vae": model.quant.video_vae_encoder, "audio_vae": model.quant.audio_vae,
        }

    def matches(path: str | None, value: str) -> bool:
        if path is None:
            return False
        name = Path(path).name.casefold().replace("-", "_")
        if value == "w4a8" or value == "int4":
            return "int4" in name or "w4a8" in name
        if value == "int8":
            return "int8" in name and ("convrot" in name or name.endswith("int8.safetensors"))
        if value == "fp32":
            return "fp32" in name
        return False

    return [name for name, value in expected.items() if not matches(paths[name], value)]


@dataclass(frozen=True)
class ModelStatus:
    reason: str | None
    cli_present: bool
    weights_present: bool
    gpu_available: bool

    @property
    def available(self) -> bool:
        return self.reason is None


class H3Catalog:
    def __init__(
        self, config: TelaSettings, gpu: GpuManager, models: dict[str, ModelProfile],
        *, upscalers: dict[str, SeedVR2Profile] | None = None, secrets: tuple[str, ...] = (),
    ) -> None:
        self.config = config
        self.gpu = gpu
        self.models = models
        self.upscalers = upscalers or {}
        if set(models).intersection(self.upscalers):
            raise ValueError("H3 and upscaler model IDs must be unique")
        self.secrets = secrets
        self._digests: dict[Path, tuple[tuple[int, int, int, int, int], str]] = {}

    def _weights(self, model: ModelProfile) -> tuple[Path, ...]:
        weights = {
            label: path for label, path in model_dependencies(self.config, model).items()
            if not label.startswith("additional_lora_")
        }
        if any(path is None for path in weights.values()):
            return ()
        return tuple(path for path in weights.values() if path is not None)

    def available_lora_ids(self, model: H3VideoModel) -> set[str]:
        dependencies = model_dependencies(self.config, model)
        return {
            lora.id for lora in model.additional_loras
            if dependencies.get(f"additional_lora_{lora.id}") is not None
        }

    def fingerprints(self, executable: Path, weights: dict[str, Path | None]) -> dict[str, str]:
        """Compute fingerprints for optional acceptance reports."""
        if any(path is None for path in weights.values()):
            raise OSError("Model dependencies are missing")

        def identity(path: Path) -> tuple[int, int, int, int, int]:
            info = path.stat()
            if not stat.S_ISREG(info.st_mode):
                raise OSError("Not a regular file")
            return info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns

        result = {}
        for label, path in {"cli": executable, **weights}.items():
            if path is None:
                continue
            stamp = identity(path)
            cached = self._digests.get(path)
            if cached is None or cached[0] != stamp:
                with path.open("rb") as stream:
                    digest = hashlib.file_digest(stream, "sha256").hexdigest()
                if identity(path) != stamp:
                    raise OSError("Installation changed while checking its fingerprint")
                cached = stamp, digest
                self._digests[path] = cached
            result[f"{label}_sha256"] = cached[1]
        return result

    async def status(self, model: ModelProfile) -> ModelStatus:
        sample = await self.gpu.monitor.snapshot()
        gpu_available = bool(
            self.gpu.config.enabled and sample.nvml_available
            and any(self.gpu.allowed(device) for device in sample.devices)
        )
        weights = await asyncio.to_thread(self._weights, model)
        executable = None
        try:
            executable = await asyncio.to_thread(find_executable, self.config.executable)
        except EngineExecutionError:
            pass
        status = ModelStatus("TELA_NOT_CONFIGURED", executable is not None, bool(weights), gpu_available)
        if not self.config.enabled or not model.enabled:
            return status
        if executable is None:
            return replace(status, reason="TELA_NOT_INSTALLED")
        if not weights:
            return replace(status, reason="TELA_WEIGHTS_UNAVAILABLE")
        if quantization_weight_errors(model):
            return replace(status, reason="TELA_QUANTIZATION_WEIGHT_MISMATCH")
        if not gpu_available:
            return replace(status, reason="TELA_GPU_UNAVAILABLE")
        return replace(status, reason=None)

    async def describe(self, model: ModelProfile) -> dict[str, Any]:
        state = await self.status(model)
        if isinstance(model, H3VideoModel):
            sampler, steps, shift, knots = PRESETS[model.preset]
            has_reference_mode = any(mode == "reference_to_video" or any(KEYFRAMES[mode]) for mode in model.modes)
            available_ids = await asyncio.to_thread(self.available_lora_ids, model) if state.available else set()
            loras = [lora for lora in model.additional_loras if lora.id in available_ids]
            cases = []
            if state.available:
                for mode in model.modes:
                    if mode == "reference_to_video" and not (
                        model.limits.max_image_references or model.limits.max_video_references
                    ):
                        continue
                    for audio in model.audio_modes:
                        if (mode == "reference_to_video" and audio == "forced"
                                and model.limits.max_image_references == 0):
                            continue
                        cases.append(VideoCase(
                            mode=mode, audio_mode=audio,
                            image_references=int(mode == "reference_to_video" and model.limits.max_image_references > 0),
                            video_references=int(mode == "reference_to_video" and model.limits.max_image_references == 0),
                        ).model_dump())
            return {
                "id": model.id, "name": model.name, "engine": model.engine, "family": model.family,
                "enabled": model.enabled, "tasks": model.modes, "audio_modes": model.audio_modes,
                "supports_first_frame": any(KEYFRAMES[mode][0] for mode in model.modes),
                "supports_last_frame": any(KEYFRAMES[mode][1] for mode in model.modes),
                "supports_multi_reference_image": has_reference_mode and model.limits.max_image_references >= 2,
                "supports_reference_video": has_reference_mode and model.limits.max_video_references > 0,
                "supports_face_fix": model.family == "h3-ref2va" and state.available,
                "face_fix": {
                    "requires_source_video": True, "requires_synchronized_mask_video": True,
                    "accepts_reference_images": model.family == "h3-ref2va",
                    "automatic_face_detection": False,
                    "crop_sizes": ["auto", "512x512", "768x768", "1024x1024"],
                    "available_loras": [{"id": lora.id, "name": lora.name, "strength": lora.strength}
                                        for lora in loras if lora.id in model.face_fix_lora_ids],
                } if model.family == "h3-ref2va" else None,
                "supports_mixed_keyframe_references": any(any(KEYFRAMES[mode]) for mode in model.modes)
                    and bool(model.limits.max_image_references or model.limits.max_video_references),
                "available_loras": [{"id": lora.id, "name": lora.name, "strength": lora.strength} for lora in loras],
                "available_lora_combinations": [[lora.id] for lora in loras],
                "available_tasks": list(model.modes) if state.available else [],
                "available_cases": cases,
                "parameter_defaults": {**model.defaults.model_dump(), "sampler": sampler, "steps": steps},
                "configured_limits": {**model.limits.model_dump(), "side_multiple": 32},
                "timeline": {"fps": FPS, "first_frame_count": 5, "frame_count_increment": 17,
                             "duration_rounding": "up", "output_duration_tolerance_seconds": 1 / FPS + 0.001},
                "preset": {"id": model.preset, "shift": shift, "knots": knots},
                "quantization": model.quant.model_dump(), "vram_budget": model.vram_budget,
                "ram_budget": model.ram_budget, "spill_dir_configured": model.spill_dir is not None,
                "availability": "available" if state.available else "unavailable", "reason": state.reason,
                "implemented": True, "documented": True, "cli_version_target": "0.5.24",
                "cli_present": state.cli_present, "weights_present": state.weights_present,
                "gpu_available": state.gpu_available, "real_inference": "not_tracked",
            }
        limits = model.limits
        return {
            "id": model.id, "name": model.name, "engine": model.engine, "family": model.family,
            "enabled": model.enabled, "tasks": list(TASK_TYPES),
            "supports_reference_image": limits.max_references >= 1,
            "supports_multi_reference_image": limits.max_references >= 2,
            "available_tasks": [task for task in TASK_TYPES if state.available and
                                limits.max_references >= TASK_TYPES.index(task)],
            "parameter_defaults": model.defaults.model_dump(), "configured_limits": limits.model_dump(),
            "parameters": {
                "prompt": {"required": True, "max_length": 16384},
                "negative_prompt": {"requires_cfg_above": 1, "max_length": 16384},
                "width": {"min": limits.min_side, "max": limits.max_side, "multiple": limits.side_multiple},
                "height": {"min": limits.min_side, "max": limits.max_side, "multiple": limits.side_multiple},
                "steps": {"min": 1, "max": limits.max_steps}, "cfg": {"min": 1, "max": limits.max_cfg},
                "seed": {"min": 0, "max": SEED_MAX, "random": -1}, "sampler": {"choices": ["euler"]},
                "reference_asset_ids": {"max_items": limits.max_references, "ordered": True},
            },
            "quantization": model.settings.quant.model_dump(), "vram_budget": model.settings.vram_budget,
            "ram_budget": model.settings.ram_budget, "spill_dir_configured": model.settings.spill_dir is not None,
            "availability": "available" if state.available else "unavailable", "reason": state.reason,
            "implemented": True, "documented": True, "cli_version_target": "0.5.24",
            "cli_present": state.cli_present, "weights_present": state.weights_present,
            "gpu_available": state.gpu_available, "real_inference": "not_tracked",
        }

    async def describe_all(self) -> list[dict[str, Any]]:
        descriptions = [await self.describe(model) for model in self.models.values()]
        descriptions.extend([await self.describe_upscaler(model) for model in self.upscalers.values()])
        return descriptions

    async def upscaler_status(self, model: SeedVR2Profile) -> ModelStatus:
        sample = await self.gpu.monitor.snapshot()
        gpu_available = bool(
            self.gpu.config.enabled and sample.nvml_available
            and any(self.gpu.allowed(device) for device in sample.devices)
        )
        dependencies = await asyncio.to_thread(upscaler_dependencies, self.config, model)
        executable = None
        try:
            executable = await asyncio.to_thread(find_executable, self.config.executable)
        except EngineExecutionError:
            pass
        status = ModelStatus("TELA_NOT_CONFIGURED", executable is not None,
                             all(path is not None for path in dependencies.values()), gpu_available)
        if not self.config.enabled or not model.enabled:
            return status
        if executable is None:
            return replace(status, reason="TELA_NOT_INSTALLED")
        if not status.weights_present:
            return replace(status, reason="TELA_WEIGHTS_UNAVAILABLE")
        if not gpu_available:
            return replace(status, reason="TELA_GPU_UNAVAILABLE")
        return replace(status, reason=None)

    async def describe_upscaler(self, model: SeedVR2Profile) -> dict[str, Any]:
        state = await self.upscaler_status(model)
        return {
            "id": model.id, "name": model.name, "engine": "tela-cli", "family": model.family,
            "enabled": model.enabled, "tasks": [SEEDVR2_TASK],
            "available_tasks": [SEEDVR2_TASK] if state.available else [],
            "scale_factors": [2], "quantization": model.quant, "vram_budget": model.vram_budget,
            "configured_limits": {
                "max_duration_seconds": model.max_duration_seconds, "max_side": model.max_side,
            },
            "availability": "available" if state.available else "unavailable", "reason": state.reason,
            "implemented": True, "documented": True, "cli_version_target": "0.5.24",
            "cli_present": state.cli_present, "weights_present": state.weights_present,
            "gpu_available": state.gpu_available, "real_inference": "not_tracked",
        }


class H3Engine(TelaCliEngine):
    def __init__(self, catalog: H3Catalog, *, include_disabled: bool = False) -> None:
        super().__init__(
            catalog.config, catalog.gpu.monitor,
            {
                **h3_operations(catalog.config), **video_operations(catalog.config),
                **face_fix_operations(catalog.config), **seedvr2_operations(catalog.config),
            },
            {
                **{model.id: Path(model.checkpoint) for model in catalog.models.values() if model.enabled or include_disabled},
                **{model.id: Path(model.checkpoint) for model in catalog.upscalers.values() if model.enabled or include_disabled},
            },
            secrets=catalog.secrets, gpu_settings=catalog.gpu.config,
        )
        self.catalog = catalog
        self.video_executor = CliExecutor(
            timeout=self.config.video_execution_timeout_seconds, grace=self.config.termination_grace_seconds,
            log_limit=self.config.log_buffer_bytes,
        )

    def executor_for(self, context: ExecutionContext) -> CliExecutor:
        return self.video_executor if context.job_type in KEYFRAMES or context.job_type in {
            FACE_FIX_TASK, SEEDVR2_TASK,
        } else self.executor

    def runner_timeout_for(self, task: str) -> float:
        if task in KEYFRAMES or task in {FACE_FIX_TASK, SEEDVR2_TASK}:
            return self.config.video_execution_timeout_seconds + self.config.termination_grace_seconds + 20
        return self.runner_timeout_seconds

    def resource_request(self, model_config: dict[str, Any]) -> ResourceRequest:
        required_vram_mb = model_config.get("required_vram_mb")
        if isinstance(model_config.get("settings"), dict):
            budget = model_config["settings"].get("vram_budget", "auto")
        else:
            budget = model_config.get("vram_budget", "auto")
        if required_vram_mb is None and budget != "auto":
            required_vram_mb = parse_vram_budget_mb(budget)
        request = ResourceRequest(
            requires_gpu=True, exclusive_gpu=True, resource_type="tela_cli",
            required_vram_mb=required_vram_mb, use_recommended_vram_budget=budget == "auto",
        )
        return request

    async def execute(self, context: ExecutionContext) -> EngineResult:
        upscaler = self.catalog.upscalers.get(context.model_id)
        if context.job_type == SEEDVR2_TASK:
            if upscaler is None or upscaler.snapshot() != context.model_config:
                raise EngineExecutionError("TELA_MODEL_CHANGED", "The submitted SeedVR2 profile is no longer installed")
            status = await self.catalog.upscaler_status(upscaler)
            if not status.available:
                raise EngineExecutionError(status.reason or "TELA_NOT_CONFIGURED", "SeedVR2 installation is not ready")
            params = SeedVR2Parameters.model_validate(context.parameters)
            result = await super().execute(context)
            return replace(result, video_output=VideoOutput(
                params.output_width, params.output_height, params.frames, params.source_fps,
                "preserve", expected_audio_stream_count=params.audio_stream_count,
                expected_duration_seconds=params.duration_seconds,
            ), derivations={
                result.output_files[0]: OutputDerivation(params.video_asset_id, "seedvr2_upscale"),
            })
        model = self.catalog.models.get(context.model_id)
        snapshot = {key: value for key, value in context.model_config.items() if key != "verification"}
        if model is None or model.snapshot() != snapshot:
            raise EngineExecutionError("TELA_MODEL_CHANGED", "The submitted H3 Image profile is no longer installed")
        if isinstance(model, H3VideoModel):
            if context.job_type == FACE_FIX_TASK:
                return await self.execute_face_fix(model, context)
            return await self.execute_video(model, context)
        if context.job_type != TASK_TYPES[min(len(context.input_paths), 2)]:
            raise EngineExecutionError("INVALID_PARAMETERS", "Image task does not match its reference count")
        status = await self.catalog.status(model)
        if not status.available:
            raise EngineExecutionError(status.reason or "TELA_NOT_CONFIGURED", "H3 Image installation is not ready")
        request = H3Parameters.model_validate(context.parameters)
        model.validate_limits(request.width, request.height, request.steps, request.cfg, len(context.input_paths))
        result = await super().execute(context)
        return replace(result, image_output=ImageOutput(width=request.width, height=request.height))

    async def execute_face_fix(self, model: H3VideoModel, context: ExecutionContext) -> EngineResult:
        from app.engines.tela.models.postprocessing import FaceFixParameters

        params = FaceFixParameters.model_validate(context.parameters)
        status = await self.catalog.status(model)
        if model.family != "h3-ref2va" or not status.available:
            raise EngineExecutionError(
                status.reason or "TELA_UNSUPPORTED_OPERATION", "H3 FaceFix requires an available Ref2VA model",
            )
        result = await super().execute(context)
        return replace(result, video_output=VideoOutput(
            params.width, params.height, params.frames, params.source_fps,
            "preserve", expected_audio_stream_count=params.audio_stream_count,
        ), derivations={
            result.output_files[0]: OutputDerivation(params.video_asset_id, "h3_face_fix"),
        })

    async def execute_video(self, model: H3VideoModel, context: ExecutionContext) -> EngineResult:
        params = VideoParameters.model_validate(context.parameters)
        mode = next((mode for mode in model.modes if mode == context.job_type), None)
        status = await self.catalog.status(model)
        if not status.available:
            raise EngineExecutionError(status.reason or "TELA_NOT_CONFIGURED", "H3 Video installation is not ready")
        if mode is None:
            raise EngineExecutionError("INVALID_PARAMETERS", "Video mode is not configured")
        model.validate_case(params.case(mode))
        if params.lora_ids:
            available = await asyncio.to_thread(self.catalog.available_lora_ids, model)
            if not set(params.lora_ids) <= available:
                raise EngineExecutionError("TELA_WEIGHTS_UNAVAILABLE", "A selected LoRA file is unavailable")
        model.check_parameters(params.width, params.height, params.frames, params.steps, params.cfg, params.sampler)
        result = await super().execute(context)
        return replace(result, video_output=VideoOutput(params.width, params.height, params.frames, FPS, params.audio_mode))
