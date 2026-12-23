import asyncio
import json
import sys
from datetime import UTC, datetime, timedelta

import pytest
import yaml
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine

from app.config.settings import GpuSettings, Settings, TelaSettings, settings
from app.database import Job, configure_sqlite_engine
from app.engines.base import EngineExecutionError
from app.engines.tela.command_builder import model_file
from app.engines.tela.models.catalog import load_model_profiles
from app.engines.tela.models.h3_image import H3ImageModel, ImageVerification
from app.ops.tela_acceptance import Plan, PreparedCase, candidate, run_plan, summarize_performance
from app.ops.tela_diagnostics import diagnostic_report, write_report
from app.storage.maintenance import StorageLock
from tests.test_gpu_leases import SimulatedMonitor, simulated_device
from tests.test_h3_image_api import RENDER_HELP
from tests.test_migrations import alembic

IMAGE = {"model_id": "local-image", "prompt": "湖面", "width": 256, "height": 256}
SCRIPT = r"""
import sys
import time
from pathlib import Path
from PIL import Image

args = sys.argv[1:]
if args == ["--version"]:
    print("tela v0.5.24")
elif args == ["--help"]:
    print("render Render a still")
    print("doctor Diagnostics")
elif args == ["render", "--help"]:
    print(HELP)
elif args == ["doctor", "--help"]:
    print("doctor local-test-secret /irrelevant/user/path")
else:
    import os
    assert os.environ["CUDA_VISIBLE_DEVICES"] == "GPU-a"
    assert "--offline" in args
    Path(STARTED).touch()
    prompt = Path(args[args.index("--prompt") + 1][1:]).read_text()
    if prompt == "hold":
        time.sleep(30)
    size = tuple(int(x) for x in args[args.index("--size") + 1].split("x"))
    Image.new("RGB", size, "blue").save(args[args.index("-o") + 1])
"""


def setup(tmp_path, *, missing_flag=None):
    root = tmp_path / "weights"
    (root / "vae").mkdir(parents=True)
    files = [root / "minimax_h3_image_pruned_int8_convrot.safetensors",
             root / "qwen3vl_32b_minimax_h3_int8_convrot.safetensors",
             root / "vae" / "ostris_h3_image_vae_fp16.safetensors"]
    for file in files:
        file.write_text(f"simulated {file.name}")
    model = {
        "id": "local-image", "name": "Disabled test profile", "checkpoint": str(files[0]),
        "text_encoder": str(files[1]), "settings": {"image_vae_path": str(files[2]), "vram_budget": "1gib"},
    }
    config = tmp_path / "models.yaml"
    config.write_text(yaml.safe_dump({"models": [model]}))
    executable = tmp_path / "fake-tela"
    help_text = RENDER_HELP.replace(missing_flag, "") if missing_flag else RENDER_HELP
    executable.write_text(
        f"#!{sys.executable}\nHELP = {help_text!r}\nSTARTED = {str(tmp_path / 'started')!r}\n" + SCRIPT
    )
    executable.chmod(0o700)
    url = f"sqlite+aiosqlite:///{tmp_path / 'migration-test.sqlite3'}"
    return Settings(
        _env_file=None, environment="test", api_key="local-test-secret",
        storage_root=tmp_path / "storage", database_url=url,
        gpu=GpuSettings(min_free_vram_mb=0, monitor_interval_seconds=0.05, acquisition_timeout_seconds=1),
        tela=TelaSettings(
            enabled=False, executable=str(executable), model_root=root, models_file=config,
            termination_grace_seconds=0.2, execution_timeout_seconds=2, capability_probe_timeout_seconds=2,
        ),
    )


@pytest.mark.asyncio
async def test_read_only_doctor_redacts_and_reports_missing_dependencies(tmp_path):
    config = setup(tmp_path, missing_flag="--seed")
    (config.tela.model_root / "qwen3vl_32b_minimax_h3_int8_convrot.safetensors").unlink()
    result = await diagnostic_report(config, SimulatedMonitor(simulated_device()))
    assert result["host"]["sqlite"] and result["gpu"]["devices"][0]["uuid"] == "GPU-a"
    assert result["probes"]["doctor_help"]["ok"]
    assert result["models"][0]["dependencies"]["text_encoder"] is False
    assert "--seed" in result["models"][0]["missing_flags_by_mode"]["text_to_image"]
    target = tmp_path / "report.json"
    write_report(target, result)
    saved = target.read_text()
    assert result["version"] == "0.5.24"
    assert not ("local-test-secret" in saved or "/irrelevant/user/path" in saved or str(tmp_path) in saved)
    assert target.stat().st_mode & 0o777 == 0o600
    with pytest.raises(FileExistsError):
        write_report(target, result)
    assert not (tmp_path / "migration-test.sqlite3").exists()


@pytest.mark.asyncio
@pytest.mark.parametrize("missing_flag", [None, "--seed"])
async def test_local_acceptance_reuses_queue_and_lease_with_disabled_profile(tmp_path, monkeypatch, missing_flag):
    config = setup(tmp_path, missing_flag=missing_flag)
    monkeypatch.setattr(settings, "storage_root", config.storage_root)
    alembic(tmp_path, "upgrade", "head")
    database = create_async_engine(config.database_url)
    configure_sqlite_engine(database)
    sessions = async_sessionmaker(database, expire_on_commit=False)
    plan = Plan.model_validate({
        "cases": [
            {"request": IMAGE, "repeat": 2},
            {"request": {**IMAGE, "prompt": "hold"}, "expect": "canceled", "cancel_after_seconds": 0},
            {"request": {**IMAGE, "prompt": "hold"}, "expect": "timeout"},
        ],
        "sample_interval_seconds": 0.1,
    })
    try:
        report = await run_plan(config, database, sessions, SimulatedMonitor(simulated_device()),
                                "GPU-a", plan, asyncio.Event(), simulated=True)
    finally:
        await database.dispose()
    runs = report["runs"]
    assert report["kind"] == "simulated_test"
    if missing_flag:
        assert not report["passed"] and not (tmp_path / "started").exists()
        assert runs[0]["missing_cli_flags"] == [missing_flag]
        assert runs[0]["lease_status"] == "released"
    else:
        assert report["passed"], report
        assert [run["status"] for run in runs] == ["completed", "completed", "canceled", "failed"]
        assert [run["model_run_index"] for run in runs] == [1, 2, 3, 4]
        assert runs[0]["output_bytes"] and runs[0]["media_validated"]
        assert runs[0]["performance"]["cli_startup_seconds"] >= 0
        assert runs[0]["performance"]["asset_publication_seconds"] >= 0
        assert runs[0]["performance"]["media_validation_seconds"] >= 0
        assert all(row["lease_status"] == "released" for row in runs)
    assert all(row["verification_candidate"] is None for row in runs)
    assert all(not profile.enabled for profile in load_model_profiles(config.tela.models_file).values())


@pytest.mark.asyncio
async def test_acceptance_refuses_service_lock(tmp_path):
    config = setup(tmp_path)
    lock = StorageLock(config.storage_root)
    assert lock.acquire()
    database = create_async_engine(config.database_url)
    try:
        with pytest.raises(RuntimeError, match="Storage is in use"):
            await run_plan(config, database, async_sessionmaker(database),
                           SimulatedMonitor(simulated_device()), "GPU-a",
                           Plan.model_validate({"cases": [{"request": IMAGE}]}), asyncio.Event(), simulated=True)
    finally:
        lock.release()
        await database.dispose()
    assert not (tmp_path / "started").exists()


def test_model_symlinks_require_resolved_approved_root(tmp_path):
    root = tmp_path / "models"
    root.mkdir()
    external = tmp_path / "external"
    external.mkdir()
    file = external / "weights"
    file.write_bytes(b"fixture")
    link = root / "link"
    link.symlink_to(file)
    with pytest.raises(EngineExecutionError):
        model_file(TelaSettings(model_root=root), link)
    assert model_file(TelaSettings(model_root=root, model_allowed_roots=(external,)), link) == file


def test_candidate_scopes_parameters_without_storing_prompt(tmp_path):
    config = setup(tmp_path)
    model = load_model_profiles(config.tela.models_file)["local-image"]
    params = {"width": 256, "height": 256, "seed": 21, "prompt": "private prompt"}
    case = PreparedCase(model, "text_to_image", params, [], {
        f"{name}_sha256": "1" * 64 for name in ("cli", "checkpoint", "text_encoder", "image_vae")
    })
    record = candidate(case, "GPU-a")
    evidence = ImageVerification.model_validate(record)
    assert evidence.vram_budget == "1gib" and evidence.quantization == {"dit": "int8", "text": "int8"}
    assert "private prompt" not in json.dumps(record)
    assert evidence.permits("text_to_image", 0, {**params, "seed": 42, "prompt": "another"})
    assert not evidence.permits("text_to_image", 0, {**params, "width": 512})
    assert not evidence.permits("image_to_image", 1, params)


def test_verified_budget_change_leaves_profile_unverified(tmp_path):
    config = setup(tmp_path)
    model = load_model_profiles(config.tela.models_file)["local-image"]
    case = PreparedCase(model, "text_to_image", {"width": 256, "height": 256, "seed": 21}, [], {
        f"{name}_sha256": "1" * 64 for name in ("cli", "checkpoint", "text_encoder", "image_vae")
    })
    evidence = candidate(case, "GPU-a")
    changed = model.model_dump(mode="json")
    changed["settings"]["vram_budget"] = "2gib"
    changed["verification"] = evidence
    loaded = H3ImageModel.model_validate(changed)
    assert loaded.verification is not None
    assert loaded.verification.vram_budget != loaded.settings.vram_budget


def test_performance_uses_actual_time_bounds_and_nullable_stages():
    now = datetime.now(UTC)
    job = Job(created_at=now, finished_at=now + timedelta(seconds=10))
    execution = {"started_at": (now + timedelta(seconds=3)).isoformat(),
                 "finished_at": (now + timedelta(seconds=8)).isoformat(), "process_id": 42}
    observations = [
        {"observed_at": now + timedelta(seconds=t), "used_bytes": value, "utilization_percent": 50, "pids": pids}
        for t, value, pids in [(0, 90, []), (5, 60, [42]), (9, 100, None)]
    ]
    perf = summarize_performance(
        job, now + timedelta(seconds=1), now + timedelta(seconds=1), now + timedelta(seconds=2),
        execution, {}, observations,
    )
    assert perf["queue_seconds"] == perf["gpu_wait_seconds"] == 1
    assert perf["gpu_used_bytes_sampled_peak"] == 60 and perf["cli_pid_observed_on_selected_gpu"]
    assert perf["inference_seconds"] is None and perf["cli_startup_seconds"] is None


def test_performance_records_operator_cost_estimate() -> None:
    now = datetime.now(UTC)
    job = Job(created_at=now, finished_at=now + timedelta(seconds=10))
    perf = summarize_performance(
        job, now, now, now, {}, {"performance": {
            "estimated_gpu_cost": "0.0500", "cost_currency": "USD", "rental_hourly_rate": "18.0000",
            "gpu_used_bytes_sampled_peak": 7 * 1024**3,
        }}, [],
    )
    assert perf["estimated_gpu_cost"] == "0.0500"
    assert perf["cost_currency"] == "USD"
    assert perf["gpu_used_bytes_sampled_peak"] == 7 * 1024**3
