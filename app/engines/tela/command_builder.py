from __future__ import annotations

import os
import shutil
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator

from app.config.settings import TelaSettings
from app.engines.base import EngineExecutionError, ExecutionContext


class RenderParameters(BaseModel):
    """DramaForge fields, independent of Tela's flag syntax."""

    model_config = ConfigDict(extra="forbid", strict=True, hide_input_in_errors=True)
    prompt: str = Field(min_length=1, max_length=16384)
    negative_prompt: str | None = Field(default=None, max_length=16384)
    seed: int | None = Field(default=None, ge=0, le=2**63 - 1)
    width: int | None = Field(default=None, ge=1, le=8192)
    height: int | None = Field(default=None, ge=1, le=8192)
    steps: int | None = Field(default=None, ge=1, le=1000)
    duration: float | None = Field(default=None, gt=0, le=600, allow_inf_nan=False)
    fps: int | None = Field(default=None, ge=1, le=240)

    @field_validator("prompt", "negative_prompt")
    @classmethod
    def literal_text(cls, value: str | None) -> str | None:
        if value is not None and ("\x00" in value or value.lstrip().startswith("@")):
            raise ValueError("Only literal prompt text is allowed")
        return value


@dataclass(frozen=True)
class VerifiedOperation:
    """A reviewed server-side mapping, tied to evidence for a CLI version."""

    evidence: str
    allowed_parameters: frozenset[str]
    input_count: tuple[int, int]
    output_name: str
    arguments: Callable[[RenderParameters, Path, tuple[Path, ...], Path], tuple[str, ...]] | None
    parameter_model: type[RenderParameters] = RenderParameters
    context_arguments: Callable[[RenderParameters, ExecutionContext, Path, tuple[Path, ...], Path], tuple[str, ...]] | None = None


@dataclass(frozen=True)
class CliCommand:
    argv: tuple[str, ...]
    cwd: Path
    env: Mapping[str, str]
    output_files: tuple[Path, ...] = ()


def find_executable(configured: str) -> Path:
    path = Path(configured)
    if not path.is_absolute():
        folders = [folder for folder in os.get_exec_path() if Path(folder).is_absolute()]
        located = shutil.which(configured, path=os.pathsep.join(folders))
        if located is None:
            for folder in folders:
                candidate = Path(folder) / configured
                if candidate.exists() or candidate.is_symlink():
                    raise EngineExecutionError("TELA_EXECUTABLE_INVALID", "Tela executable is not runnable")
            raise EngineExecutionError("TELA_NOT_INSTALLED", "Tela executable was not found")
        path = Path(located).absolute()
    if not (path.exists() or path.is_symlink()):
        raise EngineExecutionError("TELA_NOT_INSTALLED", "Tela executable was not found")
    if not path.is_file() or not os.access(path, os.X_OK):
        raise EngineExecutionError("TELA_EXECUTABLE_INVALID", "Tela executable is not runnable")
    # Keep the venv's entry-point path even when it is a symlink.
    return path


def child_environment(executable: Path) -> dict[str, str]:
    env = {
        key: os.environ[key]
        for key in ("HOME", "LANG", "LC_ALL", "LC_CTYPE", "TZ", "LD_LIBRARY_PATH", "DYLD_LIBRARY_PATH")
        if key in os.environ
    }
    path = [str(executable.parent), *(entry for entry in os.get_exec_path() if Path(entry).is_absolute())]
    env["PATH"] = os.pathsep.join(dict.fromkeys(path))
    env.update({"CUDA_VISIBLE_DEVICES": "", "TELA_OFFLINE": "1", "COMFYUI_MODELS": "off"})
    return env


def contained(root: Path, candidate: Path, *, exists: bool = True) -> Path:
    """Reject traversal and symlinks in managed paths, even links within the root."""
    root = root.absolute()
    candidate = candidate.absolute()
    try:
        relative = candidate.relative_to(root)
        if not relative.parts or ".." in relative.parts or root.resolve(strict=True) != root:
            raise ValueError
        current = root
        for part in relative.parts:
            current /= part
            if current.is_symlink():
                raise ValueError
        resolved = candidate.resolve(strict=exists)
        if root not in resolved.parents:
            raise ValueError
    except (ValueError, OSError, RuntimeError) as exc:
        raise EngineExecutionError("TELA_PATH_INVALID", "Tela path is outside the controlled directory") from exc
    return resolved


def model_file(config: TelaSettings, path: Path) -> Path:
    """Resolve trusted model links within operator-configured directories."""
    roots = (config.model_root, *config.model_allowed_roots)
    try:
        if not path.is_absolute():
            if not path.parts or ".." in path.parts:
                raise ValueError
            path = config.model_root / path
        if not path.is_absolute() or ".." in path.parts or not any(root in path.parents for root in roots):
            raise ValueError
        resolved = path.resolve(strict=True)
        if not resolved.is_file() or not any(root.resolve() in resolved.parents for root in roots):
            raise ValueError
        return resolved
    except (ValueError, OSError, RuntimeError) as exc:
        raise EngineExecutionError("TELA_PATH_INVALID", "Model file is outside the configured model roots or unavailable") from exc


class CommandBuilder:
    def __init__(
        self, config: TelaSettings, operations: Mapping[str, VerifiedOperation],
        models: Mapping[str, Path],
    ) -> None:
        self.config = config
        self.operations = dict(operations)
        self.models = dict(models)

    def validate(self, task_type: str, parameters: dict[str, Any]) -> RenderParameters:
        if not self.operations:
            raise EngineExecutionError("TELA_CAPABILITY_UNVERIFIED", "No Tela render mapping has been verified")
        operation = self.operations.get(task_type)
        if operation is None:
            raise EngineExecutionError("TELA_UNSUPPORTED_OPERATION", "This operation has no verified Tela mapping")
        if not operation.evidence.strip():
            raise EngineExecutionError("TELA_CAPABILITY_UNVERIFIED", "The Tela operation lacks CLI evidence")
        if set(parameters) - operation.allowed_parameters:
            raise EngineExecutionError("INVALID_PARAMETERS", "One or more parameters are not enabled for this operation")
        try:
            return operation.parameter_model.model_validate(parameters)
        except ValidationError as exc:
            raise EngineExecutionError("INVALID_PARAMETERS", "Invalid structured Tela parameters") from exc

    def build(self, task_type: str, context: ExecutionContext) -> CliCommand:
        if not self.config.enabled:
            raise EngineExecutionError("TELA_NOT_CONFIGURED", "Tela CLI is disabled")
        parameters = self.validate(task_type, context.parameters)
        operation = self.operations[task_type]
        if not operation.input_count[0] <= len(context.input_paths) <= operation.input_count[1]:
            raise EngineExecutionError("INVALID_PARAMETERS", "Invalid number of Tela input assets")
        executable = find_executable(self.config.executable)
        checkpoint_value = self.models.get(context.model_id)
        if checkpoint_value is None:
            raise EngineExecutionError("TELA_MODEL_NOT_FOUND", "The model ID has no server checkpoint")
        try:
            checkpoint = model_file(self.config, checkpoint_value)
        except (ValueError, EngineExecutionError) as exc:
            raise EngineExecutionError("TELA_MODEL_NOT_FOUND", "No controlled checkpoint is available for the model") from exc
        work = context.working_directory
        input_root = contained(work, work / "input")
        output_root = contained(work, work / "output")
        output = contained(output_root, output_root / operation.output_name, exists=False)
        if output.exists() or not output.parent.is_dir():
            raise EngineExecutionError("TELA_OUTPUT_INVALID", "The output destination is not a fresh controlled path")
        inputs = tuple(contained(input_root, path) for path in context.input_paths)
        if any(not path.is_file() or path.stat().st_nlink != 1 for path in inputs):
            raise EngineExecutionError("TELA_PATH_INVALID", "Tela inputs must be staged regular files")
        env = child_environment(executable)
        env.update({"TELA_MODELS": str(self.config.model_root), "TMPDIR": str(work)})
        if context.gpu_uuid is not None:
            env["CUDA_VISIBLE_DEVICES"] = context.gpu_uuid
        cwd = self.config.working_directory or work
        if not cwd.is_dir():
            raise EngineExecutionError("TELA_NOT_CONFIGURED", "Tela working directory is unavailable")
        if operation.context_arguments is not None:
            arguments = operation.context_arguments(parameters, context, checkpoint, inputs, output)
        elif operation.arguments is not None:
            arguments = operation.arguments(parameters, checkpoint, inputs, output)
        else:
            raise EngineExecutionError("TELA_CAPABILITY_UNVERIFIED", "No arguments are mapped for this Tela operation")
        return CliCommand(
            (str(executable), *arguments),
            cwd, env, (output,),
        )
