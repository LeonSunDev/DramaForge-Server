from pathlib import Path

import pytest
import yaml
from pydantic import ValidationError

from app.config.settings import load_settings
from app.engines.tela.models.catalog import load_model_profiles, quantization_weight_errors
from app.engines.tela.models.h3_image import SEED_MAX, H3ImageModel, ImageRequest, load_h3_models


def model_data(tmp_path: Path) -> dict:
    return {
        "id": "h3-image-int8",
        "name": "MiniMax H3 Image INT8",
        "checkpoint": str(tmp_path / "checkpoint.safetensors"),
    }


def test_h3_catalog_config_and_environment_override(tmp_path, monkeypatch) -> None:
    profiles = [model_data(tmp_path), {**model_data(tmp_path), "id": "h3-image-int8-alt"}]
    model_file = tmp_path / "models.yaml"
    model_file.write_text(yaml.safe_dump({"models": profiles}))
    settings_file = tmp_path / "config.yaml"
    settings_file.write_text(yaml.safe_dump({"tela": {"models_file": str(model_file)}}))
    monkeypatch.setenv("DF_CONFIG_FILE", str(settings_file))
    monkeypatch.delenv("DF_TELA__MODELS_FILE", raising=False)
    configured = load_settings().tela
    models = load_h3_models(configured.models_file)
    assert list(models) == ["h3-image-int8", "h3-image-int8-alt"]
    assert all(not profile.enabled and not profile.verification for profile in models.values())
    assert models["h3-image-int8"].settings.quant.model_dump() == {"dit": "int8", "text": "int8"}
    overridden = tmp_path / "overridden.yaml"
    overridden.write_text("models: []\n")
    monkeypatch.setenv("DF_TELA__MODELS_FILE", str(overridden))
    assert load_h3_models(load_settings().tela.models_file) == {}


@pytest.mark.parametrize("override", [
    {"checkpoint": "../outside.safetensors"},
    {"checkpoint": "https://example.org/model.safetensors"},
    {"settings": {"quant": {"dit": "int4"}}},
    {"settings": {"image_vae_path": "../relative-vae"}},
    {"settings": {"image_vae": "another-file.safetensors"}},
    {"defaults": {"width": 1023}},
    {"limits": {"max_references": -1}},
    {"enabled": "true"},
])
def test_reject_invalid_profile(tmp_path, override) -> None:
    with pytest.raises(ValidationError):
        H3ImageModel.model_validate({**model_data(tmp_path), **override})


def test_duplicate_model_ids_are_rejected(tmp_path) -> None:
    config = tmp_path / "models.yaml"
    config.write_text(yaml.safe_dump({"models": [model_data(tmp_path)] * 2}))
    with pytest.raises(ValueError, match="unique"):
        load_h3_models(config)


def test_quantization_presets_require_matching_local_weight_layouts(tmp_path: Path) -> None:
    int4 = H3ImageModel.model_validate({
        **model_data(tmp_path),
        "checkpoint": str(tmp_path / "minimax_h3_image_int4.safetensors"),
        "text_encoder": str(tmp_path / "qwen3vl_32b_minimax_h3_int4.safetensors"),
        "settings": {"quant": {"dit": "w4a8", "text": "int4"}, "vram_budget": "6gib"},
    })
    assert quantization_weight_errors(int4) == []
    mismatch = H3ImageModel.model_validate({
        **model_data(tmp_path),
        "checkpoint": str(tmp_path / "minimax_h3_image_pruned_int8_convrot.safetensors"),
        "text_encoder": str(tmp_path / "qwen3vl_32b_minimax_h3_int8_convrot.safetensors"),
        "settings": {"quant": {"dit": "w4a8", "text": "int4"}},
    })
    assert quantization_weight_errors(mismatch) == ["dit", "text"]


def test_spill_directory_must_be_absolute(tmp_path: Path) -> None:
    with pytest.raises(ValidationError, match="absolute"):
        H3ImageModel.model_validate({**model_data(tmp_path), "settings": {"spill_dir": "relative/spill"}})


def test_low_vram_int4_examples_are_disabled_and_valid() -> None:
    models = load_model_profiles(Path("configs/models.low-vram.example.yaml"))
    assert set(models) == {"h3-image-int4-low-vram", "h3-fl2va-int4-low-vram"}
    assert all(not model.enabled and model.verification is None for model in models.values())
    image = models["h3-image-int4-low-vram"]
    assert isinstance(image, H3ImageModel)
    assert image.settings.quant.model_dump() == {"dit": "w4a8", "text": "int4"}
    assert image.settings.vram_budget == "10gib"


def test_resolve_effective_parameters_preserves_literal_prompt_and_generates_seed(tmp_path) -> None:
    profile = H3ImageModel.model_validate({
        **model_data(tmp_path), "defaults": {"cfg": 2.0, "steps": 6},
    })
    prompt = "@file.txt\r\n中文 '$;*'\n"
    request = ImageRequest(
        model_id=profile.id, prompt=prompt, negative_prompt="不要改变原色", seed=-1, reference_asset_ids=["z", "a"],
    )
    effective = profile.resolve(request, seed_generator=lambda bound: bound - 1)
    assert effective.prompt == prompt and effective.negative_prompt == request.negative_prompt
    assert effective.cfg == 2 and effective.steps == 6 and effective.seed == SEED_MAX
    assert request.task_type() == "multi_reference_image" and request.reference_asset_ids == ["z", "a"]
    assert profile.resolve(request.model_copy(update={"seed": 3})).seed == 3
