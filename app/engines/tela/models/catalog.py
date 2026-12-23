from __future__ import annotations

import asyncio
import hashlib
import stat
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import yaml

from app.config.settings import TelaSettings
from app.engines.base import EngineExecutionError, EngineResult, ExecutionContext, ImageOutput
from app.engines.tela.capabilities import probe_cli
from app.engines.tela.command_builder import find_executable, model_file
from app.engines.tela.engine import TelaCliEngine
from app.engines.tela.executor import CliExecutor
from app.engines.tela.models.h3_image import (
    H3_FLAGS,
    H3_IMAGE_VAES,
    SEED_MAX,
    TASK_TYPES,
    H3ImageModel,
    H3Parameters,
    h3_operations,
    profile_fingerprint,
    weight_layout_for_quantization,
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
from app.gpu.budgets import parse_vram_budget_mb
from app.gpu.manager import GpuManager
from app.gpu.resources import ResourceRequest
from app.media.video_output import VideoOutput

ModelProfile = H3ImageModel | H3VideoModel


def load_model_profiles(path: Path | None) -> dict[str, ModelProfile]:
    if path is None:
        return {}
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict) or set(data) != {"models"} or not isinstance(data["models"], list):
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
    root = config.model_root
    def rooted(path: str) -> Path:
        candidate = Path(path)
        return candidate if candidate.is_absolute() else root / candidate

    paths: dict[str, str | None] = {"checkpoint": model.checkpoint, "text_encoder": model.text_encoder}
    if isinstance(model, H3VideoModel):
        paths["video_vae"] = model.video_vae if rooted(model.video_vae) == root / "vae" / VIDEO_VAE else None
        paths["audio_vae"] = model.audio_vae if rooted(model.audio_vae) == root / "vae" / AUDIO_VAE else None
        if model.lora is not None:
            paths["lora"] = model.lora
        for lora in model.additional_loras:
            paths[f"additional_lora_{lora.id}"] = lora.path
    else:
        candidates = (root / "vae" / name for name in H3_IMAGE_VAES)
        selected = next((path for path in candidates if path.exists() or path.is_symlink()), None)
        paths["image_vae"] = (
            model.settings.image_vae_path
            if selected is not None and rooted(model.settings.image_vae_path or "") == selected
            else None
        )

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


def quantization_layout(model: ModelProfile) -> str:
    quant = model.settings.quant if isinstance(model, H3ImageModel) else model.quant
    return weight_layout_for_quantization(quant.dit, quant.text)


FileIdentity = tuple[int, int, int, int, int]


def file_identity(path: Path) -> FileIdentity:
    info = path.stat()
    if not stat.S_ISREG(info.st_mode):
        raise OSError("Not a regular file")
    return info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns


@dataclass(frozen=True)
class ModelStatus:
    reason: str | None
    cli_present: bool
    weights_present: bool
    gpu_available: bool
    cli_help_confirmed: bool = False
    inference_verified: bool = False
    video_cases: tuple[VideoCase, ...] = ()

    @property
    def available(self) -> bool:
        return self.reason is None


class H3Catalog:
    def __init__(
        self, config: TelaSettings, gpu: GpuManager, models: dict[str, ModelProfile],
        *, secrets: tuple[str, ...] = (),
    ) -> None:
        self.config = config
        self.gpu = gpu
        self.models = models
        self.secrets = secrets
        self._checks = asyncio.Lock()
        self._digests: dict[Path, tuple[FileIdentity, str]] = {}
        self._probe: tuple[Path, FileIdentity, dict[str, Any]] | None = None

    def _weights(self, model: ModelProfile) -> tuple[Path, ...]:
        weights = model_dependencies(self.config, model)
        if any(path is None for path in weights.values()):
            return ()
        return tuple(path for path in weights.values() if path is not None)

    def fingerprints(self, executable: Path, weights: dict[str, Path | None]) -> dict[str, str]:
        if any(path is None for path in weights.values()):
            raise OSError("Model dependencies are missing")
        return {
            f"{label}_sha256": self._digest(path, file_identity(path))
            for label, path in {"cli": executable, **weights}.items() if path is not None
        }

    def _digest(self, path: Path, identity: FileIdentity) -> str:
        cached = self._digests.get(path)
        if cached is None or cached[0] != identity:
            with path.open("rb") as stream:
                digest = hashlib.file_digest(stream, "sha256").hexdigest()
            if file_identity(path) != identity:
                raise OSError("Installation changed while checking its fingerprint")
            cached = identity, digest
            self._digests[path] = cached
        return cached[1]

    def _fingerprints_match(self, files: tuple[Path, ...], expected: tuple[str, ...]) -> bool:
        return all(self._digest(path, file_identity(path)) == digest
                   for path, digest in zip(files, expected, strict=True))

    async def status(self, model: ModelProfile) -> ModelStatus:
        verification = model.verification
        sample = await self.gpu.monitor.snapshot()
        gpu_available = bool(
            self.gpu.config.enabled and sample.nvml_available and verification
            and any(device.uuid == verification.gpu_uuid and self.gpu.allowed(device)
                    for device in sample.devices)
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
        if (
            verification is None or verification.profile_sha256 is None or verification.vram_budget is None
            or verification.quantization is None or verification.profile_sha256 != profile_fingerprint(model)
            or verification.vram_budget != (model.settings.vram_budget if isinstance(model, H3ImageModel)
                                            else model.vram_budget)
            or verification.quantization != (model.settings.quant.model_dump() if isinstance(model, H3ImageModel)
                                             else model.quant.model_dump())
            or verification.weight_layout != quantization_layout(model)
        ):
            return replace(status, reason="TELA_CAPABILITY_UNVERIFIED")
        async with self._checks:
            try:
                identity = await asyncio.to_thread(file_identity, executable)
                sha = await asyncio.to_thread(self._digest, executable, identity)
                if sha != verification.cli_sha256:
                    return replace(status, reason="TELA_CLI_FINGERPRINT_MISMATCH")
                if self._probe is None or self._probe[:2] != (executable, identity):
                    report = await probe_cli(self.config, secrets=self.secrets)
                    if await asyncio.to_thread(file_identity, executable) != identity:
                        return replace(status, reason="TELA_CLI_FINGERPRINT_MISMATCH")
                    # A timeout or spawn failure is recoverable. Probe again on a later request.
                    if report["probes"].get("render_help", {}).get("ok"):
                        self._probe = executable, identity, report
                else:
                    report = self._probe[2]
                if report["version"] != verification.cli_version or not report["probes"].get("render_help", {}).get("ok"):
                    return replace(status, reason="TELA_CLI_INCOMPATIBLE")
                observed = set(report["render_flags_observed"])
                ram_budget = model.settings.ram_budget if isinstance(model, H3ImageModel) else model.ram_budget
                spill_dir = model.settings.spill_dir if isinstance(model, H3ImageModel) else model.spill_dir
                required_budget_flags = ({"--ram-budget"} if ram_budget != "auto" else set()) | (
                    {"--spill-dir"} if spill_dir is not None else set()
                )
                missing_budget_flags = required_budget_flags - observed
                if missing_budget_flags:
                    return replace(status, reason="TELA_CLI_INCOMPATIBLE")
                expected: tuple[str, ...] = (verification.checkpoint_sha256, verification.text_encoder_sha256)
                if isinstance(model, H3VideoModel):
                    assert model.verification is not None
                    evidence = model.verification
                    video_cases = tuple(case for case in evidence.cases if model.flags(case) <= observed)
                    if not video_cases:
                        return replace(status, reason="TELA_CLI_INCOMPATIBLE")
                    status = replace(status, video_cases=video_cases)
                    expected += (evidence.video_vae_sha256, evidence.audio_vae_sha256)
                    if evidence.lora_sha256 is not None:
                        expected += (evidence.lora_sha256,)
                    expected += tuple(
                        evidence.additional_lora_sha256s[lora.id] for lora in model.additional_loras
                    )
                else:
                    assert model.verification is not None
                    required_flags = set(H3_FLAGS)
                    if any(task != "text_to_image" for task in model.verification.tasks):
                        required_flags.add("--ref")
                    if model.verification.negative_prompt:
                        required_flags.add("--prompt-neg")
                    if not required_flags <= observed:
                        return replace(status, reason="TELA_CLI_INCOMPATIBLE")
                    expected += (model.verification.image_vae_sha256,)
                status = replace(status, cli_help_confirmed=True)
                if not gpu_available:
                    return replace(status, reason="TELA_GPU_UNAVAILABLE")
                if not await asyncio.to_thread(self._fingerprints_match, weights, expected):
                    return replace(status, reason="TELA_WEIGHT_FINGERPRINT_MISMATCH")
                if quantization_weight_errors(model):
                    return replace(status, reason="TELA_QUANTIZATION_WEIGHT_MISMATCH")
            except OSError:
                return replace(status, reason="TELA_INSTALLATION_UNAVAILABLE")
        return replace(status, reason=None, inference_verified=True)

    async def describe(self, model: ModelProfile) -> dict[str, Any]:
        state = await self.status(model)
        if isinstance(model, H3VideoModel):
            sampler, steps, shift, knots = PRESETS[model.preset]
            available = state.video_cases if state.available else ()
            has_reference_mode = any(
                mode == "reference_to_video" or any(KEYFRAMES[mode]) for mode in model.modes
            )
            available_lora_ids = {lora_id for case in available for lora_id in case.lora_ids}
            available_lora_combinations: list[list[str]] = []
            seen_lora_combinations: set[tuple[str, ...]] = set()
            for case in available:
                selection = tuple(case.lora_ids)
                if selection and selection not in seen_lora_combinations:
                    seen_lora_combinations.add(selection)
                    available_lora_combinations.append(list(selection))
            return {
                "id": model.id, "name": model.name, "engine": model.engine, "family": model.family,
                "enabled": model.enabled, "tasks": model.modes, "audio_modes": model.audio_modes,
                "supports_first_frame": any(KEYFRAMES[mode][0] for mode in model.modes),
                "supports_last_frame": any(KEYFRAMES[mode][1] for mode in model.modes),
                "supports_multi_reference_image": has_reference_mode and model.limits.max_image_references >= 2,
                "supports_reference_video": has_reference_mode and model.limits.max_video_references > 0,
                "supports_mixed_keyframe_references": any(
                    case.mode != "reference_to_video" and (case.image_references or case.video_references)
                    for case in available
                ),
                "available_loras": [
                    {"id": lora.id, "name": lora.name, "strength": lora.strength}
                    for lora in model.additional_loras if lora.id in available_lora_ids
                ],
                "available_lora_combinations": available_lora_combinations,
                "available_tasks": list(dict.fromkeys(case.mode for case in available)),
                "available_cases": [case.model_dump() for case in available],
                "operator_attested_cases": [case.model_dump() for case in model.verification.cases] if model.verification else [],
                "unverified_modes": [mode for mode in model.modes if not any(case.mode == mode for case in available)],
                "parameter_defaults": {**model.defaults.model_dump(), "sampler": sampler, "steps": steps},
                "configured_limits": {**model.limits.model_dump(), "side_multiple": 32},
                "timeline": {"fps": FPS, "first_frame_count": 5, "frame_count_increment": 17,
                             "duration_rounding": "up", "output_duration_tolerance_seconds": 1 / FPS + 0.001},
                "preset": {"id": model.preset, "shift": shift, "knots": knots},
                "quantization": model.quant.model_dump(),
                "vram_budget": model.vram_budget, "ram_budget": model.ram_budget,
                "spill_dir_configured": model.spill_dir is not None,
                "availability": "available" if state.available else "unavailable", "reason": state.reason,
                "implemented": True, "documented": True, "cli_version_target": "0.5.24",
                "cli_present": state.cli_present, "weights_present": state.weights_present,
                "cli_help_confirmed": state.cli_help_confirmed, "gpu_available": state.gpu_available,
                "real_inference": "operator_verified" if state.inference_verified else "unverified",
            }
        verification = model.verification
        tested = list(verification.tasks) if verification else []
        limits = model.limits
        return {
            "id": model.id, "name": model.name, "engine": model.engine, "family": model.family,
            "enabled": model.enabled, "tasks": list(TASK_TYPES),
            "supports_reference_image": limits.max_references >= 1,
            "supports_multi_reference_image": limits.max_references >= 2,
            "operator_attested_tasks": tested,
            "available_tasks": [
                task for task in tested if state.available and
                limits.max_references >= TASK_TYPES.index(task)
            ],
            "parameter_defaults": model.defaults.model_dump(),
            "configured_limits": limits.model_dump(),
            "parameters": {
                "prompt": {"required": True, "max_length": 16384},
                "negative_prompt": {
                    "requires_cfg_above": 1, "max_length": 16384,
                    "operator_attested": bool(verification and verification.negative_prompt),
                },
                "width": {"min": limits.min_side, "max": limits.max_side, "multiple": limits.side_multiple},
                "height": {"min": limits.min_side, "max": limits.max_side, "multiple": limits.side_multiple},
                "steps": {"min": 1, "max": limits.max_steps},
                "cfg": {"min": 1, "max": limits.max_cfg},
                "seed": {"min": 0, "max": SEED_MAX, "random": -1},
                "sampler": {"choices": ["euler"]},
                "reference_asset_ids": {"max_items": limits.max_references, "ordered": True},
            },
            "quantization": model.settings.quant.model_dump(),
            "vram_budget": model.settings.vram_budget, "ram_budget": model.settings.ram_budget,
            "spill_dir_configured": model.settings.spill_dir is not None,
            "availability": "available" if state.available else "unavailable",
            "reason": state.reason,
            "implemented": True, "documented": True, "cli_version_target": "0.5.24",
            "cli_present": state.cli_present, "weights_present": state.weights_present,
            "cli_help_confirmed": state.cli_help_confirmed, "gpu_available": state.gpu_available,
            "real_inference": "operator_verified" if state.inference_verified else "unverified",
        }

    async def describe_all(self) -> list[dict[str, Any]]:
        return [await self.describe(model) for model in self.models.values()]


class H3Engine(TelaCliEngine):
    def __init__(self, catalog: H3Catalog, *, include_disabled: bool = False) -> None:
        super().__init__(
            catalog.config, catalog.gpu.monitor,
            {**h3_operations(catalog.config), **video_operations(catalog.config)},
            {model.id: Path(model.checkpoint) for model in catalog.models.values() if model.enabled or include_disabled},
            secrets=catalog.secrets, gpu_settings=catalog.gpu.config,
        )
        self.catalog = catalog
        self.video_executor = CliExecutor(
            timeout=self.config.video_execution_timeout_seconds, grace=self.config.termination_grace_seconds,
            log_limit=self.config.log_buffer_bytes,
        )

    def executor_for(self, context: ExecutionContext) -> CliExecutor:
        return self.video_executor if context.job_type in KEYFRAMES else self.executor

    def runner_timeout_for(self, task: str) -> float:
        if task in KEYFRAMES:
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
        verification = model_config.get("verification")
        if isinstance(verification, dict):
            request = request.model_copy(update={"preferred_gpu_uuid": verification.get("gpu_uuid")})
        return request

    async def execute(self, context: ExecutionContext) -> EngineResult:
        model = self.catalog.models.get(context.model_id)
        if model is None or model.snapshot() != context.model_config:
            raise EngineExecutionError("TELA_MODEL_CHANGED", "The submitted H3 Image profile is no longer installed")
        if isinstance(model, H3VideoModel):
            return await self.execute_video(model, context)
        verification = model.verification
        if (
            verification is None or context.gpu_uuid != verification.gpu_uuid
            or context.job_type not in verification.tasks
            or not verification.permits(context.job_type, len(context.input_paths), context.parameters)
            or (context.parameters.get("negative_prompt") is not None and not verification.negative_prompt)
        ):
            raise EngineExecutionError("TELA_CAPABILITY_UNVERIFIED", "This operation lacks matching runtime verification")
        status = await self.catalog.status(model)
        if not status.available:
            raise EngineExecutionError(status.reason or "TELA_CAPABILITY_UNVERIFIED", "H3 Image installation is not ready")
        request = H3Parameters.model_validate(context.parameters)
        model.validate_limits(request.width, request.height, request.steps, request.cfg, len(context.input_paths))
        result = await super().execute(context)
        return replace(result, image_output=ImageOutput(width=request.width, height=request.height))

    async def execute_video(self, model: H3VideoModel, context: ExecutionContext) -> EngineResult:
        params = VideoParameters.model_validate(context.parameters)
        mode = next((mode for mode in model.modes if mode == context.job_type), None)
        status = await self.catalog.status(model)
        if not status.available:
            raise EngineExecutionError(status.reason or "TELA_CAPABILITY_UNVERIFIED", "H3 Video installation is not ready")
        if (
            mode is None or model.verification is None or context.gpu_uuid != model.verification.gpu_uuid
            or params.case(mode) not in status.video_cases
            or not model.verification.permits(mode, len(context.input_paths), context.parameters)
        ):
            raise EngineExecutionError("TELA_CAPABILITY_UNVERIFIED", "This video operation lacks matching runtime verification")
        model.check_parameters(params.width, params.height, params.frames, params.steps, params.cfg, params.sampler)
        result = await super().execute(context)
        return replace(result, video_output=VideoOutput(params.width, params.height, params.frames, FPS, params.audio_mode))
