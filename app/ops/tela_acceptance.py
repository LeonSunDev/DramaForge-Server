from __future__ import annotations

import argparse
import asyncio
import json
import os
import platform
import re
import signal
import uuid
from dataclasses import asdict, dataclass, replace
from datetime import UTC, datetime
from pathlib import Path
from time import monotonic
from typing import Any, Literal

from fastapi import HTTPException
from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator
from sqlalchemy import select
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.ext.asyncio import AsyncEngine, AsyncSession, async_sessionmaker

from app.api.v1.images import check_image_inputs
from app.api.v1.videos import check_video_inputs
from app.config.settings import Settings, settings
from app.database import Asset, GpuLease, Job, Session, engine
from app.database.revisions import assert_database_current
from app.engines.base import (
    EngineExecutionError,
    EngineRegistry,
    EngineResult,
    ExecutionContext,
    ImageOutput,
)
from app.engines.tela.capabilities import probe_cli
from app.engines.tela.command_builder import CliCommand, find_executable
from app.engines.tela.engine import TelaCliEngine
from app.engines.tela.executor import read_process_record
from app.engines.tela.models.catalog import (
    H3Catalog,
    H3Engine,
    ModelProfile,
    load_model_profiles,
    model_dependencies,
    quantization_layout,
    quantization_weight_errors,
)
from app.engines.tela.models.h3_image import (
    H3ImageModel,
    ImageRequest,
    fingerprint_json,
    parameter_case,
    profile_fingerprint,
)
from app.engines.tela.models.h3_video import FPS, H3VideoModel, VideoRequest
from app.gpu.leases import LeaseStore
from app.gpu.manager import GpuManager
from app.gpu.monitor import GpuMonitor, NvmlMonitor
from app.gpu.resources import ResourceRequest
from app.media.video_output import VideoOutput
from app.ops.tela_diagnostics import host_info
from app.storage.maintenance import StorageLock
from app.tasks.runner import JobRunner
from app.tasks.service import JobConflict

SUPPORTED_ACCEPTANCE_CLI_VERSIONS = frozenset({"0.5.24", "0.5.26"})


class AcceptanceCase(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid", hide_input_in_errors=True)
    request: dict[str, Any]
    repeat: int = Field(default=1, ge=1, le=30)
    expect: Literal["completed", "canceled", "timeout"] = "completed"
    cancel_after_seconds: float | None = Field(default=None, ge=0, le=600, allow_inf_nan=False)

    @model_validator(mode="after")
    def cancel_policy(self) -> AcceptanceCase:
        if (self.expect == "canceled") != (self.cancel_after_seconds is not None):
            raise ValueError("A cancellation case requires cancel_after_seconds")
        return self


class Plan(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid", hide_input_in_errors=True)
    cases: list[AcceptanceCase] = Field(min_length=1, max_length=50)
    sample_interval_seconds: float = Field(default=0.25, ge=0.1, le=5, allow_inf_nan=False)

    @model_validator(mode="after")
    def bounded_plan(self) -> Plan:
        if sum(case.repeat for case in self.cases) > 100:
            raise ValueError("Acceptance plans support at most 100 executions")
        return self


@dataclass(frozen=True)
class PreparedCase:
    model: ModelProfile
    task: str
    parameters: dict[str, Any]
    inputs: list[str]
    fingerprints: dict[str, str]


class AcceptanceEngine(H3Engine):
    """Registered only in the local, storage-locked acceptance process."""

    def __init__(self, catalog: H3Catalog, name: str, gpu_uuid: str, flags: set[str], cli_version: str) -> None:
        super().__init__(catalog, include_disabled=True)
        self.name = name
        self.gpu_uuid = gpu_uuid
        self.flags = flags
        self.cli_version = cli_version
        self.verified_commands: dict[str, list[str]] = {}

    def resource_request(self, model_config: dict[str, Any]) -> ResourceRequest:
        return ResourceRequest(
            requires_gpu=True, exclusive_gpu=True, resource_type="tela_cli",
            required_vram_mb=model_config["required_vram_mb"], preferred_gpu_uuid=self.gpu_uuid,
        )

    def verify_command(self, context: ExecutionContext, command: CliCommand) -> None:
        flags = sorted({arg for arg in command.argv[2:] if arg.startswith("--") or arg == "-o"})
        self.verified_commands[context.attempt_id] = flags
        missing = sorted(set(flags) - self.flags)
        if missing:
            raise EngineExecutionError("TELA_CLI_INCOMPATIBLE", "Unconfirmed CLI flags: " + ", ".join(missing))
        if command.env.get("CUDA_VISIBLE_DEVICES") != self.gpu_uuid:
            raise EngineExecutionError("TELA_GPU_MISMATCH", "CUDA device scope differs from the requested UUID")

    async def execute(self, context: ExecutionContext) -> EngineResult:
        model = self.catalog.models.get(context.model_id)
        snapshot = dict(context.model_config)
        expected = snapshot.pop("acceptance_fingerprints", None)
        if model is None or snapshot != model.snapshot() or context.gpu_uuid != self.gpu_uuid or not expected:
            raise EngineExecutionError("TELA_ACCEPTANCE_SCOPE_CHANGED", "Acceptance model, evidence or GPU changed")
        try:
            observed = await asyncio.to_thread(
                fingerprints, self.catalog, model,
            )
        except (EngineExecutionError, OSError) as exc:
            raise EngineExecutionError("TELA_INSTALLATION_UNAVAILABLE", "Acceptance dependencies changed") from exc
        if observed != expected:
            raise EngineExecutionError("TELA_WEIGHT_FINGERPRINT_MISMATCH", "The binary or model dependencies changed")
        context.model_config = snapshot
        result = await TelaCliEngine.execute(self, context)
        params = context.parameters
        if isinstance(model, H3VideoModel):
            requirement = VideoOutput(params["width"], params["height"], params["frames"], FPS, params["audio_mode"])
            return replace(result, video_output=requirement)
        return replace(result, image_output=ImageOutput(params["width"], params["height"]))


def fingerprints(catalog: H3Catalog, model: ModelProfile) -> dict[str, str]:
    executable = find_executable(catalog.config.executable)
    weights = model_dependencies(catalog.config, model)
    missing = [name for name, path in weights.items() if path is None]
    if missing:
        raise EngineExecutionError("TELA_WEIGHTS_UNAVAILABLE", f"{model.id}: missing or uncontrolled {', '.join(missing)}")
    return catalog.fingerprints(executable, weights)


async def prepare_case(
    acceptance: AcceptanceEngine, sessions: async_sessionmaker[AsyncSession],
    root: Path, case: AcceptanceCase,
) -> PreparedCase:
    model_id = case.request.get("model_id")
    model = acceptance.catalog.models.get(model_id) if isinstance(model_id, str) else None
    if model is None:
        raise ValueError("An acceptance request must identify a configured model")
    if isinstance(model, H3ImageModel):
        image = ImageRequest.model_validate(case.request)
        params = model.resolve(image).model_dump(exclude_none=True)
        task: str = image.task_type()
        inputs = image.reference_asset_ids
        await check_image_inputs(sessions, root, model, inputs)
    else:
        video = VideoRequest.model_validate(case.request)
        resolved = model.resolve(video)
        params = resolved.model_dump(exclude_none=True)
        task = video.mode
        inputs = await check_video_inputs(sessions, root, model, video, resolved)
    if quantization_weight_errors(model):
        raise EngineExecutionError("TELA_QUANTIZATION_WEIGHT_MISMATCH", "Weight files do not match configured quantization")
    return PreparedCase(model, task, params, inputs, await asyncio.to_thread(fingerprints, acceptance.catalog, model))


def seconds(start: datetime | None, end: datetime | None) -> float | None:
    if start is None or end is None:
        return None
    elapsed = (end - start).total_seconds()
    return elapsed if elapsed >= 0 else None


def parse_clock(value: Any) -> datetime | None:
    if not isinstance(value, str):
        return None
    try:
        date = datetime.fromisoformat(value)
    except ValueError:
        return None
    return date if date.tzinfo is not None else date.replace(tzinfo=UTC)


def summarize_performance(
    job: Job, claimed: datetime | None, waiting: datetime | None, leased: datetime | None,
    execution: dict[str, Any], result: dict[str, Any], samples: list[dict[str, Any]],
) -> dict[str, Any]:
    start = parse_clock(execution.get("started_at"))
    end = parse_clock(execution.get("finished_at"))
    pid = execution.get("process_id")
    during = [sample for sample in samples if start is not None and end is not None and
              start <= sample["observed_at"] <= end]
    used = [sample["used_bytes"] for sample in during if sample["used_bytes"] is not None]
    utilization = [sample["utilization_percent"] for sample in during if sample["utilization_percent"] is not None]
    engine_performance = result.get("performance", {})
    return {
        "queue_seconds": seconds(job.created_at, claimed),
        "gpu_wait_seconds": seconds(waiting, leased),
        "cli_startup_seconds": execution.get("startup_seconds"),
        "cli_supervised_seconds": execution.get("duration_seconds"),
        "model_load_seconds": None, "inference_seconds": None, "vae_decode_seconds": None, "video_encode_seconds": None,
        "media_validation_seconds": result.get("media_validation_seconds"),
        "asset_publication_seconds": result.get("asset_publication_seconds"),
        "job_seconds": seconds(job.created_at, job.finished_at),
        "gpu_used_bytes_sampled_peak": max(used, default=engine_performance.get("gpu_used_bytes_sampled_peak")),
        "gpu_utilization_percent_samples": utilization, "gpu_samples": during,
        "cli_pid_observed_on_selected_gpu": any(pid in (sample["pids"] or []) for sample in during) if pid is not None else False,
        "estimated_gpu_cost": engine_performance.get("estimated_gpu_cost"),
        "cost_currency": engine_performance.get("cost_currency"),
        "rental_hourly_rate": engine_performance.get("rental_hourly_rate"),
        "gpu_utilization_peak_percent": engine_performance.get("gpu_utilization_peak_percent"),
    }


async def gpu_sample(monitor: GpuMonitor, gpu_uuid: str) -> dict[str, Any]:
    snapshot = await monitor.snapshot(fresh=True)
    device = next((device for device in snapshot.devices if device.uuid == gpu_uuid), None)
    return {
        "observed_at": snapshot.collected_at,
        "used_bytes": device.used_bytes if device else None,
        "free_bytes": device.free_bytes if device else None,
        "utilization_percent": device.utilization_percent if device else None,
        "pids": [proc.pid for proc in device.processes if proc.pid is not None]
        if device and device.processes is not None else None,
        "compute_processes_known": bool(device and device.processes is not None),
        "compute_idle": bool(device and device.processes == ()),
    }


def candidate(case: PreparedCase, gpu_uuid: str, cli_version: str) -> dict[str, Any]:
    shape = parameter_case(case.task, len(case.inputs), case.parameters)
    quant = case.model.settings.quant if isinstance(case.model, H3ImageModel) else case.model.quant
    budget = case.model.settings.vram_budget if isinstance(case.model, H3ImageModel) else case.model.vram_budget
    if budget == "auto":
        raise ValueError("Hardware verification requires a fixed VRAM budget")
    lora_fingerprints = {
        key: value for key, value in case.fingerprints.items() if not key.startswith("additional_lora_")
    }
    base = {
        **lora_fingerprints, "cli_version": cli_version, "gpu_uuid": gpu_uuid,
        "weight_layout": quantization_layout(case.model), "vram_budget": budget,
        "quantization": quant.model_dump(),
        "profile_sha256": profile_fingerprint(case.model), "parameter_cases": [fingerprint_json(shape)],
    }
    if isinstance(case.model, H3ImageModel):
        return {**base, "tasks": [case.task], "negative_prompt": shape["negative_prompt"]}
    return {**base, "cases": [{
        "mode": case.task, "audio_mode": shape["audio_mode"], "image_references": shape["image_references"],
        "video_references": shape["video_references"], "lora_ids": shape.get("lora_ids", []),
        "negative_prompt": shape["negative_prompt"],
    }], "additional_lora_sha256s": {
        lora.id: case.fingerprints[f"additional_lora_{lora.id}_sha256"] for lora in case.model.additional_loras
    }}


async def execute_case(
    runner: JobRunner, acceptance: AcceptanceEngine, prepared: PreparedCase, case: AcceptanceCase,
    interval: float, stop: asyncio.Event, *, simulated: bool,
) -> dict[str, Any]:
    monitor = acceptance.monitor
    gpu_uuid = acceptance.gpu_uuid
    before = await gpu_sample(monitor, gpu_uuid)
    created = await runner.service.create(
        job_type=prepared.task, model_id=prepared.model.id, engine_id=acceptance.name, priority=0,
        input_asset_ids=prepared.inputs, parameters=prepared.parameters, idempotency_key=None,
        model_config={**prepared.model.snapshot(), "acceptance_fingerprints": prepared.fingerprints},
    )
    job_id = created.job.id
    samples: list[dict[str, Any]] = []
    skipped_samples = 0
    first_notice = None
    canceled = False
    while True:
        if runner.task is None or runner.task.done():
            raise RuntimeError("The acceptance scheduler stopped")
        job = await runner.service.get(job_id)
        if job is None:
            raise RuntimeError("The acceptance job is missing")
        if job.status in {"completed", "failed", "canceled", "interrupted"}:
            break
        if not canceled:
            if (
                case.cancel_after_seconds is not None and job.status == "running" and first_notice is None
                and (job.current_stage or "").startswith("tela_cli_started ")
            ):
                first_notice = monotonic()
            if stop.is_set() or (first_notice is not None and case.cancel_after_seconds is not None
                                and monotonic() - first_notice >= case.cancel_after_seconds):
                try:
                    await runner.cancel(job_id)
                    canceled = True
                except JobConflict:
                    pass
        if job.status == "running":
            if len(samples) < 20000:
                samples.append(await gpu_sample(monitor, gpu_uuid))
            else:
                skipped_samples += 1
        await asyncio.sleep(interval)
    attempts = await runner.service.attempts(job_id)
    attempt = attempts[-1] if attempts else None
    async with runner.sessions() as session:
        lease = await session.scalar(select(GpuLease).where(GpuLease.job_id == job_id))
        asset = await session.get(Asset, job.output_asset_id) if job.output_asset_id else None
    events = await runner.service.events(job_id)
    waiting = next((row.created_at for row in events if row.status == "waiting_gpu"), None)
    data = {}
    if attempt:
        path = runner.storage_root / "jobs" / job_id / attempt.id / "logs" / "tela-execution.json"
        data = await asyncio.to_thread(read_process_record, path)
    after = await gpu_sample(monitor, gpu_uuid)
    stopped = bool(data.get("termination_confirmed") and lease and lease.status == "released")
    result_metadata = (attempt.result_metadata or {}) if attempt else {}
    perf = summarize_performance(
        job, attempt.started_at if attempt else None, waiting, lease.acquired_at if lease else None,
        data, result_metadata, samples,
    )
    perf["gpu_sample_limit_skipped_polls"] = skipped_samples
    validation = bool(asset and job.status == "completed")
    matched = job.status == case.expect or (case.expect == "timeout" and job.error_code == "TELA_EXECUTION_TIMEOUT")
    passed = matched and stopped and after["compute_idle"] and (case.expect != "completed" or validation)
    mapping_observed = perf["cli_pid_observed_on_selected_gpu"]
    if not simulated and case.expect == "completed":
        passed = passed and mapping_observed
    budget = (prepared.model.settings.vram_budget if isinstance(prepared.model, H3ImageModel)
              else prepared.model.vram_budget)
    candidate_ready = passed and validation and not simulated and budget != "auto"
    command_flags = acceptance.verified_commands.pop(attempt.id, []) if attempt else []
    return {
        "job_id": job_id, "attempt_id": attempt.id if attempt else None,
        "model_id": prepared.model.id, "model_family": prepared.model.family, "mode": prepared.task,
        "parameter_case": parameter_case(prepared.task, len(prepared.inputs), prepared.parameters),
        "seed": prepared.parameters["seed"], "requested_duration_seconds": prepared.parameters.get("duration_seconds"),
        "requested_frames": prepared.parameters.get("requested_frames"),
        "vram_budget": budget,
        "quantization": (prepared.model.settings.quant if isinstance(prepared.model, H3ImageModel)
                         else prepared.model.quant).model_dump(),
        "fingerprints": prepared.fingerprints, "expected_outcome": case.expect,
        "status": job.status, "error_code": job.error_code,
        "cli_flags": command_flags, "missing_cli_flags": sorted(set(command_flags) - acceptance.flags),
        "cli_exit_code": data.get("exit_code"), "gpu_uuid": gpu_uuid,
        "lease_status": lease.status if lease else None, "termination_confirmed": data.get("termination_confirmed"),
        "gpu_before": before, "gpu_after": after, "performance": perf,
        "media_validated": validation, "output_asset_id": asset.id if asset else None,
        "output_bytes": asset.size if asset else None,
        "media_metadata": result_metadata.get("video", asset.metadata_json if asset else None),
        "passed": passed,
        "verification_candidate": candidate(prepared, gpu_uuid, acceptance.cli_version) if candidate_ready else None,
    }


async def run_plan(
    config: Settings, database: AsyncEngine, sessions: async_sessionmaker[AsyncSession],
    monitor: GpuMonitor, gpu_uuid: str, plan: Plan, stop: asyncio.Event, *, simulated: bool,
) -> dict[str, Any]:
    root = config.storage_root.resolve()
    report: dict[str, Any] = {
        "kind": "simulated_test" if simulated else "linux_tela_acceptance", "started_at": datetime.now(UTC),
        "gpu_uuid": gpu_uuid, "sample_interval_seconds": plan.sample_interval_seconds, "runs": [],
        "cost_configuration": {
            "rental_hourly_rate": str(config.gpu.rental_hourly_rate) if config.gpu.rental_hourly_rate is not None else None,
            "currency": config.gpu.rental_currency if config.gpu.rental_hourly_rate is not None else None,
        },
    }
    storage_lock = StorageLock(root)
    if not storage_lock.acquire():
        raise RuntimeError("Storage is in use; run acceptance in a maintenance window")
    try:
        await assert_database_current(database)
        gpu = GpuManager(config.gpu, monitor, LeaseStore(sessions, config.gpu.lease_timeout_seconds),
                         config.gpu.lock_directory or root / "runtime" / "gpu-locks")
        sample = await monitor.snapshot(fresh=True)
        device = next((item for item in sample.devices if item.uuid == gpu_uuid), None)
        if not config.gpu.enabled or not sample.nvml_available or device is None or not gpu.allowed(device):
            raise RuntimeError("The selected GPU UUID is unavailable or prohibited by the configured GPU policy")
        await gpu.recover()
        report["gpu_device"] = asdict(device)
        report["host"] = await asyncio.to_thread(host_info, root)
        local = config.tela.model_copy(update={"enabled": True})
        secrets = (config.api_key, config.database_url, config.tela_url, str(Path.home()),
                   *map(str, local.model_allowed_roots))
        executable = find_executable(local.executable)
        catalog = H3Catalog(local, gpu, load_model_profiles(local.models_file), secrets=secrets)
        installed_digest = await asyncio.to_thread(catalog.fingerprints, executable, {})
        cli = await probe_cli(local, secrets=secrets)
        report["tela_version"] = cli["version"]
        if cli["version"] not in SUPPORTED_ACCEPTANCE_CLI_VERSIONS or not cli["probes"].get("render_help", {}).get("ok"):
            versions = " or ".join(sorted(SUPPORTED_ACCEPTANCE_CLI_VERSIONS))
            raise RuntimeError(f"Acceptance requires Tela {versions} with working render help")
        if installed_digest != await asyncio.to_thread(catalog.fingerprints, find_executable(local.executable), {}):
            raise RuntimeError("Tela changed during the version and help probe")
        registry = EngineRegistry()
        acceptance = AcceptanceEngine(
            catalog, f"tela-acceptance-{uuid.uuid4()}", gpu_uuid,
            set(cli["render_flags_observed"]), cli["version"],
        )
        registry.register(acceptance)
        runner = JobRunner(sessions, registry, root, gpu_manager=gpu)
        count: dict[str, int] = {}
        runner.start()
        try:
            for case in plan.cases:
                for _ in range(case.repeat):
                    if stop.is_set():
                        break
                    prepared = await prepare_case(acceptance, sessions, root, case)
                    if prepared.fingerprints["cli_sha256"] != installed_digest["cli_sha256"]:
                        raise RuntimeError("Tela changed after the version and help probe")
                    count[prepared.model.id] = count.get(prepared.model.id, 0) + 1
                    row = await execute_case(runner, acceptance, prepared, case, plan.sample_interval_seconds, stop,
                                             simulated=simulated)
                    report["runs"].append({**row, "model_run_index": count[prepared.model.id]})
                    if not row["passed"]:
                        stop.set()
        finally:
            await runner.stop(config.scheduler_shutdown_timeout_seconds)
    except (EngineExecutionError, HTTPException, OSError, RuntimeError, ValueError, SQLAlchemyError) as exc:
        # Preserve a report for validation and deployment failures without leaking arbitrary paths or input text.
        report["error"] = (
            exc.code if isinstance(exc, EngineExecutionError) else type(exc).__name__
        )
        if isinstance(exc, EngineExecutionError) and exc.code == "TELA_WEIGHTS_UNAVAILABLE":
            report["missing_dependencies"] = str(exc)
    finally:
        storage_lock.release()
    report["finished_at"] = datetime.now(UTC)
    report["passed"] = "error" not in report and not stop.is_set() and len(report["runs"]) == sum(case.repeat for case in plan.cases)
    return report


async def invoke(args: argparse.Namespace, plan: Plan) -> dict[str, Any]:
    stop = asyncio.Event()
    loop = asyncio.get_running_loop()
    for signum in (signal.SIGINT, signal.SIGTERM):
        loop.add_signal_handler(signum, stop.set)
    try:
        return await run_plan(settings, engine, Session, NvmlMonitor(settings.gpu.monitor_interval_seconds),
                              args.gpu_uuid, plan, stop, simulated=False)
    finally:
        for signum in (signal.SIGINT, signal.SIGTERM):
            loop.remove_signal_handler(signum)
        await engine.dispose()


def main() -> None:
    parser = argparse.ArgumentParser(description="Run local Tela acceptance jobs using the configured database and GPU leases.")
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--gpu-uuid", required=True)
    args = parser.parse_args()
    if platform.system() != "Linux" or re.fullmatch(r"GPU-[0-9a-fA-F-]{1,96}", args.gpu_uuid) is None:
        parser.exit(2, "Acceptance execution requires Linux and a full NVIDIA GPU UUID. Use tela-doctor.sh for diagnosis.\n")
    try:
        plan = Plan.model_validate_json(args.plan.read_bytes())
        fd = os.open(args.output, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600)
    except (OSError, ValidationError):
        parser.exit(2, "Use a valid acceptance plan and a new writable report path.\n")
    with os.fdopen(fd, "w", encoding="utf-8") as stream:
        try:
            report = asyncio.run(invoke(args, plan))
        except (OSError, RuntimeError) as exc:
            report = {
                "kind": "linux_tela_acceptance", "passed": False,
                "error": str(exc) if type(exc) is RuntimeError else type(exc).__name__, "runs": [],
            }
        json.dump(report, stream, ensure_ascii=False, indent=2, default=str, allow_nan=False)
        stream.write("\n")
    raise SystemExit(0 if report["passed"] else 1)


if __name__ == "__main__":
    main()
