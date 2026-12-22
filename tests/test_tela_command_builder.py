import asyncio
import sys
from pathlib import Path

import pytest

from app.config.settings import TelaSettings
from app.engines.base import EngineExecutionError, ExecutionContext
from app.engines.tela.command_builder import CommandBuilder, VerifiedOperation, find_executable


async def no_progress(progress, stage):
    return None


def setup_command(tmp_path: Path, *, output_name: str = "result.png"):
    models = tmp_path / "models"
    models.mkdir()
    checkpoint = models / "fixture.weights"
    checkpoint.write_bytes(b"test fixture")
    work = tmp_path / "attempt"
    (work / "input").mkdir(parents=True)
    (work / "output").mkdir()
    staged = work / "input" / "reference.png"
    staged.write_bytes(b"test fixture")
    operation = VerifiedOperation(
        "synthetic fixture only", frozenset({"prompt", "seed"}), (1, 1), output_name,
        lambda params, model, inputs, output: (params.prompt, str(model), str(inputs[0]), str(output)),
    )
    builder = CommandBuilder(
        TelaSettings(enabled=True, executable=sys.executable, model_root=models),
        {"synthetic": operation}, {"fixture": checkpoint},
    )
    context = ExecutionContext(
        "job", "attempt", "fixture", {}, work, [staged],
        {"prompt": '中文\n"a" ; & $(echo literal)', "seed": 0},
        asyncio.Event(), no_progress, gpu_uuid="GPU-test",
    )
    return builder, context, checkpoint


def test_builder_maps_only_validated_structured_arguments(tmp_path: Path) -> None:
    builder, context, checkpoint = setup_command(tmp_path)
    cli = builder.build("synthetic", context)
    assert cli.argv[1] == context.parameters["prompt"]
    assert cli.argv[2] == str(checkpoint)
    assert cli.argv[3] == str(context.input_paths[0])
    assert cli.output_files == (context.working_directory / "output" / "result.png",)
    assert cli.env["CUDA_VISIBLE_DEVICES"] == "GPU-test"
    assert cli.env["TELA_OFFLINE"] == "1"
    assert "DF_API_KEY" not in cli.env
    for invalid in ({"extra_args": ["--foo"]}, {"command": "fixture"}, {"seed": -1}, {"seed": "2"}):
        with pytest.raises(EngineExecutionError) as rejected:
            builder.validate("synthetic", {"prompt": "test", **invalid})
        assert rejected.value.code == "INVALID_PARAMETERS"
    with pytest.raises(EngineExecutionError, match="structured"):
        builder.validate("synthetic", {"prompt": "@fixture.txt"})


@pytest.mark.parametrize("linked", [False, True])
def test_builder_rejects_input_outside_attempt(tmp_path: Path, linked: bool) -> None:
    builder, context, _ = setup_command(tmp_path)
    outside = tmp_path / "private.png"
    outside.write_bytes(b"outside")
    if linked:
        context.input_paths[0].unlink()
        context.input_paths[0].symlink_to(outside)
    else:
        context.input_paths = [outside]
    with pytest.raises(EngineExecutionError) as rejected:
        builder.build("synthetic", context)
    assert rejected.value.code == "TELA_PATH_INVALID"


def test_builder_rejects_output_traversal_and_linked_checkpoint(tmp_path: Path) -> None:
    builder, context, checkpoint = setup_command(tmp_path, output_name="../outside.png")
    with pytest.raises(EngineExecutionError) as traversal:
        builder.build("synthetic", context)
    assert traversal.value.code == "TELA_PATH_INVALID"
    outside = tmp_path / "external.weights"
    outside.write_bytes(b"test fixture")
    checkpoint.unlink()
    checkpoint.symlink_to(outside)
    with pytest.raises(EngineExecutionError) as linked:
        builder.build("synthetic", context)
    assert linked.value.code == "TELA_MODEL_NOT_FOUND"


def test_no_executable_and_unverified_operation_are_distinct(tmp_path: Path) -> None:
    with pytest.raises(EngineExecutionError) as missing:
        find_executable(str(tmp_path / "absent"))
    assert missing.value.code == "TELA_NOT_INSTALLED"
    invalid = tmp_path / "not executable"
    invalid.touch()
    with pytest.raises(EngineExecutionError) as permissions:
        find_executable(str(invalid))
    assert permissions.value.code == "TELA_EXECUTABLE_INVALID"
    builder = CommandBuilder(TelaSettings(), {}, {})
    with pytest.raises(EngineExecutionError) as no_mapping:
        builder.validate("h3_image", {"prompt": "test"})
    assert no_mapping.value.code == "TELA_CAPABILITY_UNVERIFIED"
