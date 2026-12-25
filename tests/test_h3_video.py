import asyncio
import hashlib
import io
import json
import shutil
import subprocess
import sys
import time
from dataclasses import replace
from pathlib import Path

import pytest
import yaml
from fastapi.testclient import TestClient
from PIL import Image
from pydantic import ValidationError

from app import main
from app.config.settings import GpuSettings, TelaSettings, settings
from app.engines.tela.models.catalog import load_model_profiles
from app.engines.tela.models.h3_image import profile_fingerprint
from app.engines.tela.models.h3_video import H3VideoModel, VideoRequest
from app.gpu.monitor import GpuProcess
from tests.test_gpu_leases import SimulatedMonitor, simulated_device
from tests.test_job_scheduler import AUTH, wait_job
from tests.test_migrations import alembic
from tests.test_phase1_e2e import configure_app

ROUTE = "/v1/videos/generations"
BODY = {"model_id": "fl", "mode": "text_to_video", "prompt": "湖面", "audio_mode": "none"}
HELP = (
    "--models --checkpoint --text-encoder --video-vae --quant --lora --sampler --shift --cfg --size "
    "--frames --audio --seed --prompt -o --preview --offline --metadata --vram-budget --crf --video-codec "
    "--steps --knots --first-frame --last-frame --ref --prompt-neg"
)
CLI = r"""
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from PIL import Image

args = sys.argv[1:]
if args in (["--version"], ["--help"], ["render", "--help"]):
    print({("--version",): "tela v0.5.24", ("--help",): "render  Render media", ("render", "--help"): HELP}[tuple(args)])
    sys.exit()

def arg(flag):
    return args[args.index(flag) + 1]

work = Path(os.environ["TMPDIR"])
assert os.environ["CUDA_VISIBLE_DEVICES"] == "GPU-a"
assert os.environ["TELA_OFFLINE"] == "1"
output = Path(arg("-o"))
assert output == work / "output" / "result.mp4" and not output.exists()
prompt_file = Path(arg("--prompt")[1:])
assert prompt_file == work / "input" / "prompt.txt"
prompt = prompt_file.read_text(encoding="utf-8")
negative = Path(arg("--prompt-neg")[1:]).read_text() if "--prompt-neg" in args else None
staged = []
for i, flag in enumerate(args):
    if flag in ("--first-frame", "--last-frame", "--ref"):
        source = Path(args[i + 1])
        assert source.parent == work / "input"
        if source.suffix == ".png":
            with Image.open(source) as image:
                staged.append([flag, image.getpixel((0, 0))])
        else:
            staged.append([flag, source.suffix])
with open(TRACE, "a") as trace:
    trace.write(json.dumps(dict(argv=args, prompt=prompt, negative=negative, staged=staged)) + "\n")
if prompt == "missing":
    sys.exit()
if prompt == "wait" and not Path(RELEASE).exists():
    time.sleep(60)
width, height = map(int, arg("--size").split("x"))
frames = int(arg("--frames"))
rate = 12 if prompt == "wrong rate" else 24
if prompt == "wrong size":
    width += 32
if prompt == "wrong frames":
    frames += 1
sound = (arg("--audio") != "none") ^ (prompt == "wrong audio")
command = [FFMPEG, "-nostdin", "-v", "error", "-threads", "1", "-filter_threads", "1"]
if prompt in ("audio only", "cover only"):
    command += ["-f", "lavfi", "-i", "sine=sample_rate=32000", "-t", "0.3", "-c:a", "aac"]
    if prompt == "cover only":
        cover = work / "input" / "cover.jpg"
        Image.new("RGB", (32, 32)).save(cover)
        command[8:8] = ["-i", str(cover)]
        command += ["-map", "1:a", "-map", "0:v", "-c:v", "copy", "-disposition:v", "attached_pic"]
else:
    command += ["-f", "lavfi", "-i", f"color=blue:s={width}x{height}:r={rate}"]
    if sound:
        command += ["-f", "lavfi", "-i", f"sine=sample_rate=32000:duration={frames / rate}", "-c:a", "aac"]
    command += ["-frames:v", str(frames), "-c:v", "libx264", "-preset", "ultrafast"]
subprocess.run([*command, str(output)], check=True)
"""


def profile(tmp_path, family="h3-fl2va", **kwargs):
    root = tmp_path / "weights"
    return {
        "id": "fl" if family == "h3-fl2va" else "ref", "name": "Video fixture", "family": family,
        "checkpoint": str(root / "minimax_h3_fl2va_pruned_int8_convrot.safetensors"),
        "text_encoder": str(root / "qwen3vl_32b_minimax_h3_int8_convrot.safetensors"),
        "video_vae": str(root / "vae" / "minimax_h3_video_vae_int8_convrot.safetensors"),
        "audio_vae": str(root / "vae" / "minimax_h3_audio_vae_fp32.safetensors"),
        "vram_budget": "1gib",
        "modes": ["text_to_video", "image_to_video", "last_frame_to_video", "first_last_frame"]
        if family == "h3-fl2va" else ["reference_to_video"],
        "audio_modes": ["none", "generate", "forced"],
        "defaults": {"width": 64, "height": 64, "frames": 5},
        "limits": {"min_side": 32, "max_video_references": 1},
        **kwargs,
    }


def test_base_video_cfg_requires_negative_prompt(tmp_path):
    model = H3VideoModel.model_validate(profile(tmp_path))
    request = {"model_id": "fl", "mode": "text_to_video", "prompt": "湖面", "cfg": 2.0}
    with pytest.raises(ValueError, match="requires a non-empty negative prompt"):
        model.resolve(VideoRequest.model_validate(request))
    result = model.resolve(VideoRequest.model_validate({**request, "negative_prompt": "blur, artifacts"}))
    assert result.cfg == 2.0 and result.negative_prompt == "blur, artifacts"
    with pytest.raises(ValueError, match="CFG greater than 1"):
        model.resolve(VideoRequest.model_validate({**request, "cfg": 1.0, "negative_prompt": "blur"}))


@pytest.fixture
def video_client(tmp_path, monkeypatch):
    configure_app(tmp_path, monkeypatch, environment="test")
    alembic(tmp_path, "upgrade", "head")

    async def noop():
        return None

    monkeypatch.setattr(main, "init_db", noop)
    ffmpeg = shutil.which("ffmpeg")
    assert ffmpeg and shutil.which("ffprobe")
    executable = tmp_path / "tela"
    trace = tmp_path / "trace.jsonl"
    release = tmp_path / "release"
    executable.write_text(
        f"#!{sys.executable}\nFFMPEG = {ffmpeg!r}\nHELP = {HELP!r}\nTRACE = {str(trace)!r}\nRELEASE = {str(release)!r}\n" + CLI
    )
    executable.chmod(0o700)
    turbo = str(tmp_path / "weights" / "turbo")
    data = [
        profile(tmp_path),
        profile(tmp_path, "h3-ref2va"),
        profile(tmp_path, id="turbo", preset="lightx2v-8", lora=turbo),
        profile(tmp_path, id="pending"),
    ]
    for model in data:
        verification = {
            "gpu_uuid": "GPU-a", "cli_version": "0.5.24", "weight_layout": "int8-convrot",
            "cli_sha256": hashlib.sha256(executable.read_bytes()).hexdigest(),
        }
        for key in ("checkpoint", "text_encoder", "video_vae", "audio_vae", "lora"):
            if key in model:
                weight = Path(model[key])
                weight.parent.mkdir(parents=True, exist_ok=True)
                weight.write_text(f"simulated {key}")
                verification[f"{key}_sha256"] = hashlib.sha256(weight.read_bytes()).hexdigest()
        if model["family"] == "h3-fl2va":
            cases = [{"mode": mode, "audio_mode": "none"} for mode in model["modes"]]
            cases += [{"mode": "text_to_video", "audio_mode": "generate"},
                      {"mode": "text_to_video", "audio_mode": "forced"}]
            if model.get("preset", "base") == "base":
                cases += [{"mode": "text_to_video", "audio_mode": "none", "negative_prompt": True}]
        else:
            cases = [{"mode": "reference_to_video", "audio_mode": "none", "image_references": 2},
                     {"mode": "reference_to_video", "audio_mode": "none", "video_references": 1}]
        profile_model = H3VideoModel.model_validate(model)
        verification.update(
            profile_sha256=profile_fingerprint(profile_model), vram_budget=profile_model.vram_budget,
            quantization=profile_model.quant.model_dump(),
        )
        model.update(enabled=True, verification={**verification, "cases": cases} if model["id"] != "pending" else None)
    file = tmp_path / "models.yaml"
    file.write_text(yaml.safe_dump({"models": data}))
    monkeypatch.setattr(settings, "tela", TelaSettings(
        executable=str(executable), models_file=file, model_root=tmp_path / "weights", enabled=True,
        execution_timeout_seconds=0.05, video_execution_timeout_seconds=4,
        termination_grace_seconds=0.2, capability_probe_timeout_seconds=2,
    ))
    monkeypatch.setattr(settings, "gpu", GpuSettings(min_free_vram_mb=0, monitor_interval_seconds=0.05))
    monitor = SimulatedMonitor(simulated_device())
    with TestClient(main.create_app(gpu_monitor=monitor)) as client:
        yield client, monitor, trace, release


def upload_image(client, color):
    image = io.BytesIO()
    Image.new("RGB", (64, 64), color).save(image, format="PNG")
    data = image.getvalue()
    response = client.post("/v1/assets", headers=AUTH, files={"file": ("image.png", data, "image/png")})
    assert response.status_code == 200, response.text
    return response.json()["id"], data


def submit(client, **params):
    result = client.post(ROUTE, headers=AUTH, json={**BODY, **params})
    assert result.status_code == 202, result.text
    return result.json()["job_id"]


def records(trace):
    return [json.loads(line) for line in trace.read_text().splitlines()] if trace.exists() else []


def completed(client, job_id):
    job = wait_job(client, job_id, {"completed", "failed"}, timeout=10)
    assert job["status"] == "completed", job
    return job


@pytest.mark.parametrize(("mode", "roles"), [
    ("text_to_video", []),
    ("image_to_video", [["--first-frame", [255, 0, 0]]]),
    ("last_frame_to_video", [["--last-frame", [0, 0, 255]]]),
    ("first_last_frame", [["--first-frame", [255, 0, 0]], ["--last-frame", [0, 0, 255]]]),
    ("reference_to_video", [["--ref", [0, 0, 255]], ["--ref", [255, 0, 0]]]),
])
def test_role_mapping_and_originals(video_client, mode, roles):
    client, _, trace, _ = video_client
    red, blue = upload_image(client, "red"), upload_image(client, "blue")
    params = {"mode": mode}
    if mode == "reference_to_video":
        params.update(model_id="ref", reference_asset_ids=[blue[0], red[0]])
    if mode in ("image_to_video", "first_last_frame"):
        params["first_frame_asset_id"] = red[0]
    if mode in ("last_frame_to_video", "first_last_frame"):
        params["last_frame_asset_id"] = blue[0]
    job = completed(client, submit(client, **params))
    record, = records(trace)
    args = record["argv"]
    assert args[args.index("--frames") + 1] == "5" and "--fps" not in args and "--offline" in args
    assert record["staged"] == roles and record["prompt"] == BODY["prompt"]
    assert job["type"] == mode and job["progress"] is None
    for asset_id, data in (red, blue):
        assert client.get(f"/v1/assets/{asset_id}/content", headers=AUTH).content == data


def test_audio_output_seed_replay_model_cards_and_download(video_client):
    client, _, trace, _ = video_client
    assert client.post(ROUTE, json=BODY).status_code == 401
    headers = {**AUTH, "Idempotency-Key": "h3-video-random"}
    body = {**BODY, "audio_mode": "generate", "duration_seconds": 0.2, "seed": -1}
    response = client.post(ROUTE, headers=headers, json=body)
    assert response.status_code == 202, response.text
    job_id = response.json()["job_id"]
    replay = client.post(ROUTE, headers=headers, json={**body, "seed": None})
    assert replay.json() == {"job_id": job_id, "status": replay.json()["status"], "idempotent_reuse": True}
    job = completed(client, job_id)
    assert job["parameters"]["duration_seconds"] == 0.2 and job["parameters"]["effective_duration_seconds"] == 5 / 24
    entry, = records(trace)
    assert str(job["parameters"]["seed"]) == entry["argv"][entry["argv"].index("--seed") + 1]
    attempt, = client.get(f"/v1/jobs/{job_id}/attempts", headers=AUTH).json()["data"]
    video = attempt["result_metadata"]["video"]
    assert video["frame_count"] == 5 and video["avg_frame_rate"] == "24"
    assert video["audio_codec_name"] == "aac" and video["audio_channels"] == 1 and video["audio_sample_rate"] == 32000
    assert "audio_minus_video_end_seconds" in video and video["audio_stream_count"] == 1
    content = client.get(f"/v1/jobs/{job_id}/content", headers=AUTH)
    assert content.status_code == 200 and content.headers["content-type"] == "video/mp4"
    assert hashlib.sha256(content.content).hexdigest() == video["sha256"]
    caps = client.get("/v1/capabilities", headers=AUTH).json()
    assert caps["execution"]["h3_video"] == "available" and caps["h3_video"]["implemented"]
    model = client.get("/v1/models/ref", headers=AUTH).json()
    assert all(case["image_references"] != 1 for case in model["available_cases"])


def test_distilled_preset_conflicts_and_unverified_cases(video_client):
    client, _, trace, _ = video_client
    asset, _ = upload_image(client, "red")
    job_id = submit(client, model_id="turbo")
    assert completed(client, job_id)["parameters"]["steps"] == 8
    args = records(trace)[0]["argv"]
    assert "--knots" in args and "--steps" not in args and args[args.index("--lora") + 1].endswith(":1.0:fold")
    for params in (
        {"model_id": "turbo", "steps": 6}, {"model_id": "turbo", "cfg": 2},
        {"frames": 20}, {"frames": 22, "duration_seconds": 0.2},
        {"audio_mode": "forced"}, {"model_id": "ref"},
        {"mode": "image_to_video", "last_frame_asset_id": asset}, {"extra_args": ["--fps"]},
    ):
        reply = client.post(ROUTE, headers=AUTH, json={**BODY, **params})
        assert reply.status_code == 422, reply.text
    for params in ({"model_id": "pending"}, {"model_id": "ref", "mode": "reference_to_video", "reference_asset_ids": [asset]}):
        reply = client.post(ROUTE, headers=AUTH, json={**BODY, **params})
        assert reply.status_code == 409 and reply.json()["detail"]["code"] == "TELA_CAPABILITY_UNVERIFIED"
    assert len(records(trace)) == 1


@pytest.mark.parametrize("prompt", ["missing", "audio only", "cover only", "wrong size", "wrong rate", "wrong frames", "wrong audio"])
def test_bad_output_is_never_published(video_client, prompt):
    client, _, trace, _ = video_client
    job_id = submit(client, prompt=prompt)
    job = wait_job(client, job_id, {"failed", "completed"}, timeout=10)
    assert job["status"] == "failed", job
    assert job["error_code"] == ("TELA_OUTPUT_MISSING" if prompt == "missing" else "TELA_OUTPUT_INVALID"), job
    assert not job["output_asset_ids"] and len(records(trace)) == 1
    assert client.get(f"/v1/jobs/{job_id}/content", headers=AUTH).status_code == 404


def test_wait_cancel_retry_and_video_specific_timeout(video_client):
    client, monitor, trace, release = video_client
    red, _ = upload_image(client, "red")
    monitor.devices = (replace(simulated_device(), processes=(GpuProcess(pid=123),)),)
    job_id = submit(client, prompt="wait", mode="image_to_video", first_frame_asset_id=red)
    wait_job(client, job_id, {"waiting_gpu"})
    assert not records(trace)
    monitor.devices = (simulated_device(),)
    deadline = time.monotonic() + 3
    while not records(trace) and time.monotonic() < deadline:
        time.sleep(0.02)
    assert records(trace)
    assert client.delete(f"/v1/assets/{red}", headers=AUTH).status_code == 409
    assert client.post(f"/v1/jobs/{job_id}/cancel", headers=AUTH).status_code == 200
    canceled = wait_job(client, job_id, {"canceled"}, timeout=10)
    assert client.get("/v1/gpu/leases", headers=AUTH).json()["data"][0]["status"] == "released"
    release.touch()
    assert client.post(f"/v1/jobs/{job_id}/retry", headers=AUTH).status_code == 200
    assert completed(client, job_id)["parameters"]["seed"] == canceled["parameters"]["seed"]
    release.unlink()
    timeout_job = submit(client, prompt="wait")
    assert wait_job(client, timeout_job, {"failed"}, timeout=10)["error_code"] == "TELA_EXECUTION_TIMEOUT"
    assert all(lease["status"] == "released" for lease in client.get("/v1/gpu/leases", headers=AUTH).json()["data"])


def test_profile_and_timeline_validation(tmp_path):
    config = profile(tmp_path)
    model = H3VideoModel.model_validate(config)
    params = model.resolve(VideoRequest.model_validate({**BODY, "duration_seconds": 5, "frames": 124}))
    assert params.frames == 124 and params.requested_frames == 124 and params.effective_duration_seconds == 124 / 24
    with pytest.raises(ValidationError):
        H3VideoModel.model_validate({**config, "preset": "pika-6", "lora": "/model/lora"})
    with pytest.raises(ValidationError):
        H3VideoModel.model_validate({**config, "modes": ["reference_to_video"]})
    assert "h3-image-int8" in load_model_profiles(Path("configs/models.example.yaml"))


def test_forced_audio_and_reference_video(video_client, tmp_path):
    client, _, trace, _ = video_client
    audio = tmp_path / "sound.wav"
    subprocess.run([
        "ffmpeg", "-v", "error", "-f", "lavfi", "-i", "sine=sample_rate=32000",
        "-t", "0.208333", str(audio),
    ], check=True)
    wave = client.post("/v1/assets", headers=AUTH, files={"file": ("sound.wav", audio.read_bytes(), "audio/wav")})
    assert wave.status_code == 200, wave.text
    result = completed(client, submit(client, audio_mode="forced", audio_asset_id=wave.json()["id"]))
    args = records(trace)[0]["argv"]
    assert args[args.index("--audio") + 1].endswith("/input/0.wav")
    guide_id = result["output_asset_id"]
    job_id = submit(client, model_id="ref", mode="reference_to_video", reference_video_asset_ids=[guide_id])
    assert completed(client, job_id)["input_asset_ids"] == [guide_id]
    assert records(trace)[1]["staged"] == [["--ref", ".mp4"]]


def test_controlled_prompt_files_and_shared_keyframe(video_client):
    client, _, trace, _ = video_client
    literal = '@bad.txt\n中文 "$;"'
    job_id = submit(client, prompt=literal, negative_prompt="@negative.txt", cfg=2)
    completed(client, job_id)
    assert records(trace)[0]["prompt"] == literal and records(trace)[0]["negative"] == "@negative.txt"
    red, _ = upload_image(client, "red")
    job_id = submit(client, mode="first_last_frame", first_frame_asset_id=red, last_frame_asset_id=red)
    assert completed(client, job_id)["input_asset_ids"] == [red]
    args = records(trace)[1]["argv"]
    assert args[args.index("--first-frame") + 1] == args[args.index("--last-frame") + 1]


@pytest.mark.asyncio
async def test_duration_validation_and_real_frame_count_fallback(tmp_path):
    from app.media.validator import MediaValidationError, validate_media
    from app.media.video_output import VideoOutput

    path = tmp_path / "timeline.mp4"
    process = await asyncio.create_subprocess_exec(
        "ffmpeg", "-v", "error", "-f", "lavfi", "-i", "color=s=64x64:r=24",
        "-frames:v", "5", "-c:v", "libx264", str(path),
    )
    assert await process.wait() == 0
    metadata = await validate_media(path)
    requirement = VideoOutput(64, 64, 5, 24, "none")
    with pytest.raises(MediaValidationError, match="duration"):
        await requirement.validate(path, metadata.model_copy(update={"video_duration_seconds": 2}), "ffprobe", 3)
    actual = await requirement.validate(path, metadata.model_copy(update={"frame_count": None}), "ffprobe", 3)
    assert actual.frame_count == 5
