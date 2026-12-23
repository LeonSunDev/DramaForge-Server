import hashlib
import io
import json
import sys
import time
from collections.abc import Callable, Iterator
from contextlib import AbstractContextManager, contextmanager
from dataclasses import replace
from pathlib import Path

import pytest
import yaml
from fastapi.testclient import TestClient
from PIL import Image

from app import main
from app.config.settings import GpuSettings, TelaSettings, settings
from app.engines.tela.models.h3_image import H3ImageModel, profile_fingerprint
from app.gpu.monitor import GpuProcess
from tests.test_gpu_leases import SimulatedMonitor, simulated_device
from tests.test_job_scheduler import AUTH, wait_job
from tests.test_migrations import alembic
from tests.test_phase1_e2e import configure_app

ENDPOINT = "/v1/images/generations"
BODY = {"model_id": "h3-image-test", "prompt": "一张静物画", "width": 256, "height": 256}
# This fixture enumerates documented flags independently of the production allowlist.
RENDER_HELP = (
    "--models --checkpoint --text-encoder --quant --vram-budget --lora --image-vae "
    "--frames --size --steps --seed --cfg --sampler --preview --offline --metadata --ram-budget --spill-dir "
    "--prompt --prompt-neg --ref -o"
)

CLI = r"""
import json
import os
import sys
import time
from pathlib import Path
from PIL import Image

args = sys.argv[1:]
if args == ["--help"]:
    print("  render  Render a video or still")
    sys.exit(0)
if args == ["--version"]:
    print(VERSION)
    sys.exit(0)
if args == ["render", "--help"]:
    print(HELP)
    sys.exit(0)

def value(name):
    return args[args.index(name) + 1]

assert args[0] == "render"
assert os.environ["CUDA_VISIBLE_DEVICES"] == "GPU-a"
assert os.environ["TELA_OFFLINE"] == "1"
assert os.environ["COMFYUI_MODELS"] == "off"
attempt = Path(os.environ["TMPDIR"])
path = Path(value("-o"))
assert path == attempt / "output" / "result.png" and not path.exists()
prompt_path = Path(value("--prompt").removeprefix("@"))
assert prompt_path == attempt / "input" / "prompt.txt"
assert prompt_path.stat().st_mode & 0o777 == 0o600
prompt = prompt_path.read_bytes().decode("utf-8")
negative = Path(value("--prompt-neg").removeprefix("@")).read_text() if "--prompt-neg" in args else None
references = [Path(args[i + 1]) for i, arg in enumerate(args) if arg == "--ref"]
assert all(ref.parent == attempt / "input" and ref.suffix == ".png" for ref in references)
pixels = []
for ref in references:
    with Image.open(ref) as image:
        pixels.append(image.getpixel((0, 0)))
with open(TRACE, "a", encoding="utf-8") as trace:
    trace.write(json.dumps({
        "argv": args, "prompt": prompt, "negative": negative, "pixels": pixels, "pid": os.getpid()
    }) + "\n")
print("simulated render started", flush=True)
if prompt == "wait for cancellation":
    while not Path(RELEASE).exists():
        time.sleep(0.02)
width, height = map(int, value("--size").split("x"))
if prompt == "bad bytes":
    path.write_bytes(b"invalid PNG")
elif prompt == "wrong format":
    Image.new("RGB", (width, height)).save(path, format="JPEG")
elif prompt == "animated":
    image = Image.new("RGB", (width, height))
    image.save(path, save_all=True, append_images=[Image.new("RGB", (width, height), "red")])
else:
    Image.new("RGB", (width + (16 if prompt == "wrong size" else 0), height), "green").save(path)
"""


@pytest.fixture
def image_service(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> Callable[..., AbstractContextManager[TestClient]]:
    @contextmanager
    def run(*, condition: str = "ready", monitor: SimulatedMonitor | None = None) -> Iterator[TestClient]:
        configure_app(tmp_path, monkeypatch, environment="test")
        alembic(tmp_path, "upgrade", "head")

        async def existing_migration() -> None:
            pass

        monkeypatch.setattr(main, "init_db", existing_migration)
        monkeypatch.setattr(settings, "gpu", GpuSettings(
            enabled=True, monitor_interval_seconds=0.05, min_free_vram_mb=0,
            lock_directory=tmp_path / "gpu-locks",
        ))
        root = tmp_path / "weights"
        (root / "vae").mkdir(parents=True)
        checkpoint = root / "minimax_h3_image_pruned_int8_convrot.safetensors"
        encoder = root / "qwen3vl_32b_minimax_h3_int8_convrot.safetensors"
        vae = root / "vae" / "minimax_h3_image_vae_fp16.safetensors"
        for file in (checkpoint, encoder, vae):
            file.write_bytes(f"test fixture for {file.name}".encode())
        executable = tmp_path / "tela"
        trace = tmp_path / "renders.jsonl"
        release = tmp_path / "finish-render"
        help_text = RENDER_HELP.replace("--ref", "") if condition == "missing_ref_flag" else RENDER_HELP
        if condition == "missing_spill_flag":
            help_text = help_text.replace("--spill-dir", "")
        version = "tela v0.5.23" if condition == "wrong_version" else "tela v0.5.24"
        executable.write_text(
            f"#!{sys.executable}\nTRACE = {str(trace)!r}\nRELEASE = {str(release)!r}\n"
            f"VERSION = {version!r}\nHELP = {help_text!r}\n" + CLI
        )
        executable.chmod(0o700)

        def digest(file: Path) -> str:
            return hashlib.sha256(file.read_bytes()).hexdigest()

        model = {
            "id": BODY["model_id"], "name": "H3 Image integration fixture", "enabled": condition != "disabled",
            "checkpoint": str(checkpoint), "text_encoder": str(encoder),
            "settings": {"image_vae_path": str(vae), "vram_budget": "1gib"},
        }
        if condition in {"low_vram", "missing_spill_flag"}:
            model["settings"].update(ram_budget="8gib", spill_dir=str(tmp_path / "spill"))
        profile = H3ImageModel.model_validate(model)
        verification = {
            "cli_version": "0.5.24", "cli_sha256": digest(executable),
            "checkpoint_sha256": digest(checkpoint), "text_encoder_sha256": digest(encoder),
            "image_vae_sha256": digest(vae), "weight_layout": "int8-convrot", "gpu_uuid": "GPU-a",
            "profile_sha256": profile_fingerprint(profile), "vram_budget": profile.settings.vram_budget,
            "quantization": profile.settings.quant.model_dump(),
            "tasks": ["text_to_image", "image_to_image", "multi_reference_image"], "negative_prompt": True,
        }
        if condition == "legacy_verification":
            verification.pop("profile_sha256")
            verification.pop("vram_budget")
            verification.pop("quantization")
        if condition == "budget_changed":
            model["settings"]["vram_budget"] = "2gib"
        if condition == "text_only":
            verification.update(tasks=["text_to_image"], negative_prompt=False)
        model["verification"] = None if condition == "unverified" else verification
        if condition == "missing_cli":
            executable.unlink()
        if condition == "changed_cli":
            with executable.open("a") as stream:
                stream.write("\n# changed installation\n")
        if condition == "missing_weight":
            checkpoint.unlink()
        if condition == "changed_weight":
            checkpoint.write_bytes(b"another checkpoint")
        if condition == "vae_precedence":
            (root / "vae" / "ostris_h3_image_vae_fp16.safetensors").write_bytes(b"another vae")
        models_file = tmp_path / "models.yaml"
        models_file.write_text(yaml.safe_dump({"models": [model]}))
        monkeypatch.setattr(settings, "tela", TelaSettings(
            enabled=True, executable=str(executable), model_root=root, models_file=models_file,
            termination_grace_seconds=0.2, execution_timeout_seconds=20, capability_probe_timeout_seconds=3,
        ))
        devices = () if condition == "no_gpu" else (simulated_device(),)
        with TestClient(main.create_app(gpu_monitor=monitor or SimulatedMonitor(*devices))) as client:
            yield client

    return run


def submit(client: TestClient, **values) -> str:
    response = client.post(ENDPOINT, headers=AUTH, json={**BODY, **values})
    assert response.status_code == 202, response.text
    result = response.json()
    assert result["status"] == "queued"
    return result["job_id"]


def upload(client: TestClient, color: str, name: str = "ref.png") -> tuple[str, bytes]:
    buffer = io.BytesIO()
    Image.new("RGB", (16, 12), color).save(buffer, format="PNG")
    response = client.post("/v1/assets", headers=AUTH, files={"file": (name, buffer.getvalue(), "image/png")})
    assert response.status_code == 200, response.text
    return response.json()["id"], buffer.getvalue()


def traces(tmp_path: Path) -> list:
    trace = tmp_path / "renders.jsonl"
    return [json.loads(item) for item in trace.read_text().splitlines()] if trace.exists() else []


def wait_for_trace(tmp_path: Path) -> dict:
    deadline = time.monotonic() + 8
    while time.monotonic() < deadline:
        records = traces(tmp_path)
        if records:
            return records[0]
        time.sleep(0.02)
    pytest.fail("CLI did not start")


def test_image_cli_mapping_gpu_lease_prompt_and_download(image_service, tmp_path: Path) -> None:
    prompt = '@secret.txt\n中文与引号 "$ ; *"\n'
    with image_service() as client:
        assert client.post(ENDPOINT, json=BODY).status_code == 401
        model = client.get(f"/v1/models/{BODY['model_id']}", headers=AUTH).json()
        assert model["cli_help_confirmed"] and model["weights_present"] and model["gpu_available"]
        assert model["availability"] == "available" and model["real_inference"] == "operator_verified"
        assert model["available_tasks"] == ["text_to_image", "image_to_image", "multi_reference_image"]
        assert client.get("/v1/models", headers=AUTH).json()["data"] == [model]
        assert client.get("/v1/engines/tela/status", headers=AUTH).json()["available"]
        caps = client.get("/v1/capabilities", headers=AUTH).json()
        assert caps["execution"]["h3_image"] == "available" and caps["gpu"]["inference_available"]
        job_id = submit(client, prompt=prompt, negative_prompt="@literal negative", cfg=2, seed=42, steps=7)
        job = wait_job(client, job_id, {"completed", "failed"}, timeout=10)
        assert job["status"] == "completed", job
        assert job["type"] == "text_to_image" and job["parameters"]["seed"] == 42
        record, = traces(tmp_path)
        assert record["prompt"] == prompt and record["negative"] == "@literal negative"
        args = record["argv"]
        assert args[args.index("--prompt") + 1].endswith("/prompt.txt") and prompt not in args
        assert args[args.index("--size") + 1] == "256x256"
        for flag, value in {
            "--frames": "1", "--steps": "7", "--lora": "none", "--seed": "42", "--cfg": "2.0",
            "--sampler": "euler", "--preview": "off", "--metadata": "none", "--image-vae": "auto",
            "--vram-budget": "1gib",
        }.items():
            assert args[args.index(flag) + 1] == value
        assert [args[i + 1] for i, arg in enumerate(args) if arg == "--quant"] == ["dit=int8", "text=int8"]
        assert "--offline" in args and "--ref" not in args
        assert args[args.index("--checkpoint") + 1] == str(
            tmp_path / "weights" / "minimax_h3_image_pruned_int8_convrot.safetensors"
        )
        assert args[args.index("--text-encoder") + 1] == str(
            tmp_path / "weights" / "qwen3vl_32b_minimax_h3_int8_convrot.safetensors"
        )
        attempt, = client.get(f"/v1/jobs/{job_id}/attempts", headers=AUTH).json()["data"]
        lease, = client.get("/v1/gpu/leases", headers=AUTH).json()["data"]
        assert lease["lease_id"] == attempt["result_metadata"]["lease_id"]
        assert lease["gpu_uuid"] == "GPU-a" and lease["status"] == "released"
        output = client.get(f"/v1/jobs/{job_id}/content", headers=AUTH)
        assert output.status_code == 200 and output.headers["content-type"] == "image/png"
        with Image.open(io.BytesIO(output.content)) as image:
            image.load()
            assert image.size == (256, 256) and image.format == "PNG"
        asset = client.get(f"/v1/assets/{job['output_asset_id']}", headers=AUTH).json()
        assert asset["sha256"] == hashlib.sha256(output.content).hexdigest()
        assert asset["metadata"]["width"] == 256 and asset["metadata"]["frame_count"] == 1


def test_low_vram_parameters_are_passed_only_when_configured(image_service, tmp_path: Path) -> None:
    with image_service(condition="low_vram") as client:
        job_id = submit(client)
        assert wait_job(client, job_id, {"completed", "failed"})["status"] == "completed"
    args = traces(tmp_path)[0]["argv"]
    assert args[args.index("--vram-budget") + 1] == "1gib"
    assert args[args.index("--ram-budget") + 1] == "8gib"
    assert args[args.index("--spill-dir") + 1] == str(tmp_path / "spill")


def test_configured_low_vram_flags_must_be_in_actual_cli_help(image_service) -> None:
    with image_service(condition="missing_spill_flag") as client:
        response = client.post(ENDPOINT, headers=AUTH, json=BODY)
        assert response.status_code == 409
        assert response.json()["detail"]["code"] == "TELA_CLI_INCOMPATIBLE"


def test_single_and_multi_reference_order_protection_and_seed_replay(image_service, tmp_path: Path) -> None:
    with image_service() as client:
        red = upload(client, "red")
        blue = upload(client, "blue", "blue.data")
        sources = sorted((red, blue), reverse=True)
        ids = [asset_id for asset_id, _ in sources]
        single = submit(client, reference_asset_ids=ids[:1], seed=7)
        single_job = wait_job(client, single, {"completed", "failed"})
        assert single_job["type"] == "image_to_image" and single_job["status"] == "completed", single_job
        headers = {**AUTH, "Idempotency-Key": "ordered-refs"}
        body = {**BODY, "reference_asset_ids": ids, "seed": -1}
        first = client.post(ENDPOINT, headers=headers, json=body)
        assert first.status_code == 202, first.text
        job_id = first.json()["job_id"]
        replay = client.post(ENDPOINT, headers=headers, json={**body, "seed": None})
        assert replay.status_code == 202 and replay.json()["job_id"] == job_id
        latest = wait_job(client, job_id, {"completed", "failed"})
        assert latest["status"] == "completed", latest
        assert latest["type"] == "multi_reference_image" and latest["input_asset_ids"] == ids
        assert 0 <= latest["parameters"]["seed"] <= 2**31 - 1
        rejected = client.post(ENDPOINT, headers=headers, json={**body, "reference_asset_ids": ids[::-1]})
        assert rejected.status_code == 409 and rejected.json()["detail"]["code"] == "IDEMPOTENCY_CONFLICT"
        renders = traces(tmp_path)
        assert len(renders) == 2
        assert renders[1]["argv"][renders[1]["argv"].index("--seed") + 1] == str(latest["parameters"]["seed"])
        expected = [[255, 0, 0] if asset_id == red[0] else [0, 0, 255] for asset_id in ids]
        assert renders[0]["pixels"] == expected[:1] and renders[1]["pixels"] == expected
        for asset_id, content in sources:
            assert client.get(f"/v1/assets/{asset_id}/content", headers=AUTH).content == content


@pytest.mark.parametrize(("condition", "code", "http_status"), [
    ("disabled", "TELA_NOT_CONFIGURED", 409),
    ("missing_cli", "TELA_NOT_INSTALLED", 409),
    ("unverified", "TELA_CAPABILITY_UNVERIFIED", 409),
    ("missing_weight", "TELA_WEIGHTS_UNAVAILABLE", 409),
    ("vae_precedence", "TELA_WEIGHTS_UNAVAILABLE", 409),
    ("wrong_version", "TELA_CLI_INCOMPATIBLE", 409),
    ("missing_ref_flag", "TELA_CLI_INCOMPATIBLE", 409),
    ("legacy_verification", "TELA_CAPABILITY_UNVERIFIED", 409),
    ("budget_changed", "TELA_CAPABILITY_UNVERIFIED", 409),
    ("changed_cli", "TELA_CLI_FINGERPRINT_MISMATCH", 409),
    ("changed_weight", "TELA_WEIGHT_FINGERPRINT_MISMATCH", 409),
    ("no_gpu", "TELA_GPU_UNAVAILABLE", 503),
])
def test_unavailable_profiles_do_not_enqueue(image_service, tmp_path, condition, code, http_status) -> None:
    with image_service(condition=condition) as client:
        response = client.post(ENDPOINT, headers=AUTH, json=BODY)
        assert response.status_code == http_status and response.json()["detail"]["code"] == code
        model = client.get(f"/v1/models/{BODY['model_id']}", headers=AUTH).json()
        assert model["availability"] == "unavailable" and model["real_inference"] == "unverified"
        assert client.get("/v1/jobs", headers=AUTH).json()["data"] == []
        assert traces(tmp_path) == []


def test_reject_unverified_operations_invalid_parameters_and_references(image_service, tmp_path) -> None:
    with image_service(condition="text_only") as client:
        asset_id, _ = upload(client, "red")
        invalid = [
            {"prompt": " "}, {"width": 255}, {"height": 257}, {"steps": 51}, {"cfg": 9},
            {"seed": 2**31}, {"seed": "42"}, {"negative_prompt": "shade", "cfg": 1},
            {"negative_prompt": "shade"}, {"sampler": "invalid"}, {"reference_asset_ids": [asset_id, asset_id]},
            {"checkpoint": "/etc/passwd"}, {"extra_args": ["--foo"]},
        ]
        for override in invalid:
            response = client.post(ENDPOINT, headers=AUTH, json={**BODY, **override})
            assert response.status_code == 422, response.text
        for override in ({"reference_asset_ids": [asset_id]}, {"negative_prompt": "shade", "cfg": 2}):
            response = client.post(ENDPOINT, headers=AUTH, json={**BODY, **override})
            assert response.status_code == 409 and response.json()["detail"]["code"] == "TELA_CAPABILITY_UNVERIFIED"
        assert client.post(ENDPOINT, headers=AUTH, json={**BODY, "model_id": "unknown"}).status_code == 404
        assert client.get("/v1/jobs", headers=AUTH).json()["data"] == []
        assert traces(tmp_path) == []


def test_reference_requires_existing_static_image_and_managed_file(image_service, tmp_path) -> None:
    with image_service() as client:
        asset_id, data = upload(client, "red")
        missing = client.post(ENDPOINT, headers=AUTH, json={**BODY, "reference_asset_ids": ["missing"]})
        assert missing.status_code == 404 and missing.json()["detail"]["code"] == "INPUT_ASSET_NOT_FOUND"
        blob, = [path for path in (tmp_path / "storage" / "assets").rglob("*") if path.is_file()]
        outside = tmp_path / "outside.png"
        outside.write_bytes(data)
        blob.unlink()
        blob.symlink_to(outside)
        invalid = client.post(ENDPOINT, headers=AUTH, json={**BODY, "reference_asset_ids": [asset_id]})
        assert invalid.status_code == 422 and invalid.json()["detail"]["code"] == "INVALID_REFERENCE_IMAGE"
        assert traces(tmp_path) == []


@pytest.mark.parametrize("prompt", ["bad bytes", "wrong format", "wrong size", "animated"])
def test_invalid_png_is_never_published(image_service, tmp_path, prompt) -> None:
    with image_service() as client:
        job_id = submit(client, prompt=prompt)
        job = wait_job(client, job_id, {"failed", "completed"})
        assert job["status"] == "failed" and job["error_code"] == "TELA_OUTPUT_INVALID", job
        assert not job["output_asset_ids"]
        assert client.get(f"/v1/jobs/{job_id}/content", headers=AUTH).status_code == 404
        assert not [path for path in (tmp_path / "storage" / "assets").rglob("*") if path.is_file()]


def test_cancel_running_image_and_retry_with_same_seed(image_service, tmp_path) -> None:
    with image_service() as client:
        asset_id, _ = upload(client, "red")
        job_id = submit(client, prompt="wait for cancellation", reference_asset_ids=[asset_id])
        started = wait_for_trace(tmp_path)
        running = wait_job(client, job_id, {"running"})
        assert running["progress"] is None
        lease, = client.get("/v1/gpu/leases", headers=AUTH).json()["data"]
        assert lease["status"] == "active"
        assert client.delete(f"/v1/assets/{asset_id}", headers=AUTH).status_code == 409
        canceled = client.post(f"/v1/jobs/{job_id}/cancel", headers=AUTH)
        assert canceled.status_code == 200, canceled.text
        job = wait_job(client, job_id, {"canceled", "failed"})
        assert job["status"] == "canceled" and not job["output_asset_ids"], job
        lease, = client.get("/v1/gpu/leases", headers=AUTH).json()["data"]
        assert lease["status"] == "released"
        (tmp_path / "finish-render").touch()
        retry = client.post(f"/v1/jobs/{job_id}/retry", headers=AUTH)
        assert retry.status_code == 200, retry.text
        job = wait_job(client, job_id, {"completed", "failed"})
        assert job["status"] == "completed" and job["parameters"]["seed"] == running["parameters"]["seed"], job
        _, restarted = traces(tmp_path)
        for launch in started, restarted:
            assert launch["argv"][launch["argv"].index("--seed") + 1] == str(job["parameters"]["seed"])
        attempts = client.get(f"/v1/jobs/{job_id}/attempts", headers=AUTH).json()["data"]
        assert [item["status"] for item in attempts] == ["canceled", "completed"]


def test_recheck_weights_after_queued_job_acquires_gpu(image_service, tmp_path) -> None:
    monitor = SimulatedMonitor(simulated_device(vram_mb=0))
    with image_service(monitor=monitor) as client:
        monitor.devices = (replace(simulated_device(), processes=(GpuProcess(pid=123, used_bytes=10),)),)
        job_id = submit(client)
        wait_job(client, job_id, {"waiting_gpu"})
        (tmp_path / "weights" / "minimax_h3_image_pruned_int8_convrot.safetensors").write_bytes(b"changed while queued")
        monitor.devices = (simulated_device(),)
        job = wait_job(client, job_id, {"failed", "completed"})
        assert job["status"] == "failed" and job["error_code"] == "TELA_WEIGHT_FINGERPRINT_MISMATCH", job
        assert traces(tmp_path) == []
