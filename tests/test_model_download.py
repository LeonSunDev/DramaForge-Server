import argparse
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from app.ops import OpsError, install, model_download
from tests.test_installer import checkout  # noqa: F401


def tensor_file(path: Path) -> Path:
    header = json.dumps({"weight": {"dtype": "U8", "shape": [2], "data_offsets": [0, 2]}}).encode()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(len(header).to_bytes(8, "little") + header + b"ab")
    return path


def test_plan_includes_disabled_base_profiles_and_separates_optional() -> None:
    config = Path("configs/models.example.yaml")
    required = model_download.download_plan(config, "required")
    all_weights = model_download.download_plan(config, "all")
    assert required["diffusion_models/minimax_h3_fl2va_pruned_int8_convrot.safetensors"]
    assert required["vae/minimax_h3_video_vae_int8_convrot.safetensors"]
    assert not any(name.startswith(("loras/", "upscale_models/")) for name in required)
    assert all_weights["loras/MMH3-RealismSlider-V1.safetensors"] is False
    assert all_weights["upscale_models/seedvr2_3b_int8_convrot.safetensors"] is False


def test_download_reuses_existing_and_links_without_overwriting(tmp_path, monkeypatch) -> None:
    root = tmp_path / "model"
    existing = root / "vae/minimax_h3_audio_vae_fp32.safetensors"
    tensor_file(existing)
    label = "diffusion_models/minimax_h3_fl2va_pruned_int8_convrot.safetensors"
    monkeypatch.setattr(model_download, "download_plan", lambda *_: {
        label: True, "vae/minimax_h3_audio_vae_fp32.safetensors": True,
    })
    calls = []

    def fetch(weight, source, directory):
        calls.append((weight, source))
        return tensor_file(directory / weight.remote)

    model_download.download_missing(root, None, "required", "modelscope", fetch)
    assert len(calls) == 1 and calls[0][1] == "modelscope"
    assert (root / label).is_symlink() and (root / label).is_file()
    assert not existing.is_symlink()
    model_download.download_missing(root, None, "required", "modelscope", fetch)
    assert len(calls) == 1


def test_unknown_required_and_broken_links_are_preserved(tmp_path, monkeypatch) -> None:
    root = tmp_path / "model"
    target = root / "vae/minimax_h3_audio_vae_fp32.safetensors"
    target.parent.mkdir(parents=True)
    target.symlink_to(tmp_path / "missing")
    monkeypatch.setattr(model_download, "download_plan", lambda *_: {
        "vae/minimax_h3_audio_vae_fp32.safetensors": True, "vae/custom.safetensors": True,
    })
    with pytest.raises(OpsError, match="Model download incomplete"):
        model_download.download_missing(root, None, "required", "huggingface")
    assert target.is_symlink()


def test_validation_rejects_truncation_and_html(tmp_path) -> None:
    path = tensor_file(tmp_path / "weight")
    model_download.validate_safetensors(path)
    path.write_bytes(path.read_bytes()[:-1])
    with pytest.raises(OpsError):
        model_download.validate_safetensors(path)
    path.write_text("<html>error</html>")
    with pytest.raises(OpsError):
        model_download.validate_safetensors(path)


def test_huggingface_checks_metadata_and_hash(tmp_path, monkeypatch) -> None:
    import hashlib

    weight = model_download.Weight("example/repo", "vae/file.safetensors")
    path = tensor_file(tmp_path / weight.remote)
    data = path.read_bytes()
    metadata = SimpleNamespace(commit_hash="abc", size=len(data), etag=hashlib.sha256(data).hexdigest())
    sdk = SimpleNamespace(
        hf_hub_url=lambda *_: "url", get_hf_file_metadata=lambda _: metadata,
        hf_hub_download=lambda **kw: str(path) if kw["revision"] == "abc" else None,
    )
    monkeypatch.setitem(sys.modules, "huggingface_hub", sdk)
    assert model_download.fetch_weight(weight, "huggingface", tmp_path) == path
    metadata.etag = "0" * 64
    with pytest.raises(OpsError, match="SHA-256"):
        model_download.fetch_weight(weight, "huggingface", tmp_path)


def test_modelscope_uses_selected_hub(tmp_path, monkeypatch) -> None:
    weight = model_download.Weight("example/repo", "vae/file.safetensors")
    path = tensor_file(tmp_path / weight.remote)
    calls = []

    def download(**kwargs):
        calls.append(kwargs)
        return str(path)

    monkeypatch.setitem(sys.modules, "modelscope.hub.file_download", SimpleNamespace(model_file_download=download))
    assert model_download.fetch_weight(weight, "modelscope", tmp_path) == path
    assert calls[0]["model_id"] == weight.repo
    assert calls[0]["file_path"] == weight.remote


def test_noninteractive_selection_never_prompts() -> None:
    args = argparse.Namespace(check=False, download_models="required", model_source="modelscope", non_interactive=True)
    assert install.choose_model_download(args) == ["--download-models", "required", "--model-source", "modelscope"]
    args.download_models = None
    assert install.choose_model_download(args) == []


def test_installer_downloads_after_mount_and_installs_selected_sdk(request, tmp_path) -> None:
    from tests.test_installer import install

    environment = request.getfixturevalue("checkout")
    root, _ = environment
    tools = tmp_path / "tools"
    (tools / "huggingface_hub.py").write_text("""
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

header = json.dumps({"weight": {"dtype": "U8", "shape": [2], "data_offsets": [0, 2]}}).encode()
data = len(header).to_bytes(8, "little") + header + b"ab"

def hf_hub_url(repo, filename):
    return filename

def get_hf_file_metadata(url):
    return SimpleNamespace(commit_hash="test", size=len(data), etag=hashlib.sha256(data).hexdigest())

def hf_hub_download(*, repo_id, filename, revision, local_dir):
    path = Path(local_dir) / filename
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    return str(path)
""")
    mount = tmp_path / "mount"
    mounted = tensor_file(mount / "nested/minimax_h3_audio_vae_fp32.safetensors")
    result = install(
        environment, "--model-mount", str(mount), "--download-models", "required",
        "--model-source", "huggingface", "--non-interactive", "--skip-tela",
    )
    assert "Downloading missing model weights" in result.stdout
    assert ".[huggingface]" in (root / "dependency-args.txt").read_text()
    assert (root / "model/vae/minimax_h3_audio_vae_fp32.safetensors").resolve() == mounted.resolve()
    assert (root / "model/diffusion_models/minimax_h3_fl2va_pruned_int8_convrot.safetensors").is_file()
