"""Download known Tela weights from a selected model hub during installation only."""

from __future__ import annotations

import hashlib
import json
import os
import re
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from app.ops import OpsError


@dataclass(frozen=True)
class Weight:
    repo: str
    remote: str


# Additional repositories may only exist on one hub. Never silently switch hubs.
H3 = "Comfy-Org/MiniMax-H3"
IMAGE = "Comfy-Org/MiniMax-H3-Image"
SEED = "Comfy-Org/SeedVR2"
WEIGHTS = {
    **{f"diffusion_models/{name}": Weight(H3, f"diffusion_models/{name}") for name in (
        "minimax_h3_fl2va_pruned_int8_convrot.safetensors",
        "minimax_h3_ref2va_pruned_int8_convrot.safetensors",
    )},
    "text_encoders/qwen3vl_32b_minimax_h3_int8_convrot.safetensors":
        Weight(H3, "text_encoders/qwen3vl_32b_minimax_h3_int8_convrot.safetensors"),
    **{f"vae/{name}": Weight(H3, f"vae/{name}") for name in (
        "minimax_h3_video_vae_int8_convrot.safetensors",
        "minimax_h3_audio_vae_fp32.safetensors",
    )},
    "diffusion_models/minimax_h3_image_pruned_int8_convrot.safetensors":
        Weight(IMAGE, "diffusion_models/minimax_h3_image_pruned_int8_convrot.safetensors"),
    "vae/minimax_h3_image_vae_fp16.safetensors":
        Weight(IMAGE, "vae/minimax_h3_image_vae_fp16.safetensors"),
    "loras/minimax_h3_fl2v_turbo_8step_v1.0_768p_comfyui_bf16.safetensors":
        Weight(H3, "loras/minimax_h3_fl2v_turbo_8step_v1.0_768p_comfyui_bf16.safetensors"),
    "loras/minimax_h3_fl2v_turbo_8step_v1.0_768p_bf16.safetensors":
        Weight("lightx2v/Minimax-h3-Turbo", "minimax_h3_fl2v_turbo_8step_v1.0_768p_bf16.safetensors"),
    "loras/pika_h3_flex_ref2va_v1_bf16.safetensors":
        Weight("Pika-Labs/Pika-H3-Flex", "comfy/loras/pika_h3_flex_ref2va_comfy_bf16.safetensors"),
    **{f"upscale_models/{name}": Weight(SEED, f"diffusion_models/{name}") for name in (
        "seedvr2_3b_int8_convrot.safetensors", "seedvr2_7b_sharp_fp16.safetensors",
    )},
    "vae/seedvr2_ema_vae_fp16.safetensors": Weight(SEED, "vae/seedvr2_ema_vae_fp16.safetensors"),
}


def download_plan(models_file: Path | None, scope: str) -> dict[str, bool]:
    """Include base profiles even when disabled pending GPU acceptance."""
    from app.engines.tela.models.catalog import load_model_profiles
    from app.engines.tela.models.h3_image import H3ImageModel
    from app.engines.tela.models.postprocessing import upscaler_profiles

    plan: dict[str, bool] = {}

    def add(value: str | None, required: bool) -> None:
        if value:
            plan[value] = plan.get(value, False) or required

    for model in load_model_profiles(models_file).values():
        add(model.checkpoint, True)
        add(model.text_encoder, True)
        if isinstance(model, H3ImageModel):
            add(model.settings.image_vae_path, True)
        else:
            add(model.video_vae, True)
            add(model.audio_vae, True)
            if scope == "all":
                add(model.lora, False)
                for lora in model.additional_loras:
                    add(lora.path, False)
    if scope == "all":
        for model in upscaler_profiles(models_file).values():
            add(model.checkpoint, False)
            add(model.vae, False)
    return plan


def validate_safetensors(path: Path) -> None:
    """Reject truncated downloads, HTML error pages and invalid tensor offsets."""
    try:
        size = path.stat().st_size
        with path.open("rb") as stream:
            header_size = int.from_bytes(stream.read(8), "little")
            if not 2 <= header_size <= min(100_000_000, size - 8):
                raise ValueError
            header = json.loads(stream.read(header_size))
        if not isinstance(header, dict):
            raise TypeError
        ends = []
        for name, tensor in header.items():
            if name == "__metadata__":
                continue
            start, end = tensor["data_offsets"]
            if type(start) is not int or type(end) is not int or not 0 <= start <= end:
                raise ValueError
            ends.append(end)
        if not ends or max(ends) != size - 8 - header_size:
            raise ValueError
    except (OSError, ValueError, TypeError, KeyError, OverflowError):
        raise OpsError("Downloaded file is not a complete safetensors file.") from None


def fetch_weight(weight: Weight, source: str, directory: Path) -> Path:
    """Use the hub SDK for caching, retries, progress and resumable transfers."""
    try:
        if source == "huggingface":
            from huggingface_hub import get_hf_file_metadata, hf_hub_download, hf_hub_url

            url = hf_hub_url(weight.repo, weight.remote)
            metadata = get_hf_file_metadata(url)
            revision = metadata.commit_hash
            if not revision:
                raise OpsError("Hugging Face did not return a revision.")
            result = Path(hf_hub_download(
                repo_id=weight.repo, filename=weight.remote, revision=revision, local_dir=str(directory),
            ))
            if metadata.size is not None and result.stat().st_size != metadata.size:
                raise OpsError("Downloaded file size does not match Hugging Face metadata.")
            if metadata.etag and re.fullmatch(r"[a-fA-F0-9]{64}", metadata.etag):
                digest = hashlib.sha256()
                with result.open("rb") as stream:
                    for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
                        digest.update(chunk)
                if digest.hexdigest() != metadata.etag.lower():
                    raise OpsError("Downloaded file SHA-256 does not match Hugging Face metadata.")
        elif source == "modelscope":
            from modelscope.hub.file_download import model_file_download

            result = Path(model_file_download(
                model_id=weight.repo, file_path=weight.remote, revision="master", local_dir=str(directory),
                token=os.environ.get("MODELSCOPE_API_TOKEN"),
            ))
        else:
            raise OpsError("Unsupported model source.")
    except ImportError:
        raise OpsError("Download SDK missing. Rerun scripts/install.sh with --download-models.") from None
    except OpsError:
        raise
    except Exception as exc:  # noqa: BLE001
        # SDK exception messages may contain signed URLs or credentials.
        raise OpsError(f"{source} download failed ({type(exc).__name__}). Check repository access and network.") from None
    if not result.is_file() or directory.resolve() not in result.resolve().parents:
        raise OpsError("The download SDK returned a file outside the download directory.")
    validate_safetensors(result)
    return result


def download_missing(
    model_root: Path, models_file: Path | None, scope: str, source: str,
    fetch: Callable[[Weight, str, Path], Path] = fetch_weight,
) -> None:
    if model_root.is_symlink() or (model_root.exists() and not model_root.is_dir()):
        raise OpsError("The project model root must be a regular directory.")
    model_root.mkdir(parents=True, exist_ok=True)
    plan = download_plan(models_file, scope)
    failures = []
    for label, required in sorted(plan.items()):
        relative = Path(label)
        if relative.is_absolute() or len(relative.parts) != 2 or ".." in relative.parts:
            failures.append(f"Unsafe configured path: {label}")
            continue
        parent = model_root / relative.parent
        target = model_root / relative
        if parent.is_symlink() or (parent.exists() and not parent.is_dir()):
            failures.append(f"Unsafe model directory: {relative.parent}")
            continue
        if target.is_file() and target.stat().st_size > 0:
            print(f"PASS Model already present: {label}", flush=True)
            continue
        if os.path.lexists(target):
            failures.append(f"Existing invalid path preserved: {label}")
            continue
        weight = WEIGHTS.get(label)
        if weight is None:
            message = f"No registered download source for {label}"
            if required:
                failures.append(message)
            else:
                print(f"WARN {message}; install manually if needed.", flush=True)
            continue
        directory = model_root / ".downloads" / source
        if (model_root / ".downloads").is_symlink() or directory.is_symlink():
            failures.append("Download directory must not be a symlink.")
            continue
        print(f"==> Downloading {label} from {source} ({weight.repo})", flush=True)
        try:
            directory.mkdir(parents=True, exist_ok=True)
            downloaded = fetch(weight, source, directory)
            parent.mkdir(parents=True, exist_ok=True)
            target.symlink_to(downloaded.resolve(strict=True))
            print(f"PASS Linked downloaded model: {label}", flush=True)
        except (OpsError, OSError) as exc:
            detail = str(exc) if isinstance(exc, OpsError) else type(exc).__name__
            failures.append(f"{label}: {detail}")
            print(f"WARN {label}: {detail}", flush=True)
    if failures:
        raise OpsError("Model download incomplete. Rerun to retry. " + " | ".join(failures))
