"""Prepare missing configuration files without replacing operator settings."""

from __future__ import annotations

import argparse
import json
import os
import platform
import re
import secrets
import subprocess
import tempfile
from pathlib import Path
from typing import Any

import yaml
from sqlalchemy.engine import URL

from app.config.settings import Settings, load_settings
from app.engines.base import EngineExecutionError
from app.engines.tela.command_builder import find_executable
from app.engines.tela.models.catalog import load_model_profiles
from app.ops import OpsError
from app.ops.database import database_path
from app.ops.tela_diagnostics import tool_version

ENV = Path(".env")
MODELS = Path("models.yaml")


def configuration_file() -> Path:
    return Path(os.getenv("DF_CONFIG_FILE") or "config.yaml")


def canonical_executable(value: str) -> str:
    candidate = str(Path(value).absolute()) if "/" in value else value
    try:
        return str(find_executable(candidate))
    except EngineExecutionError:
        # Keep the configured name or path for diagnostics and later installation.
        return candidate


def example_yaml(name: str) -> dict[str, Any]:
    try:
        result = yaml.safe_load(Path("configs", name).read_text(encoding="utf-8"))
    except (OSError, yaml.YAMLError):
        raise OpsError(f"Missing or invalid configuration template configs/{name}. Check the checkout.") from None
    if not isinstance(result, dict):
        raise OpsError(f"Invalid configuration template configs/{name}.")
    return result


def initial_vram_budget() -> str | None:
    """Choose a conservative fixed Tela budget for the smallest visible GPU."""
    try:
        result = subprocess.run(
            ["nvidia-smi", "--query-gpu=memory.total", "--format=csv,noheader,nounits"],
            check=False, capture_output=True, text=True, timeout=5,
        )
    except (OSError, subprocess.TimeoutExpired):
        return None
    if result.returncode != 0:
        return None

    totals_mib: list[int] = []
    for line in result.stdout.splitlines():
        try:
            totals_mib.append(int(line.strip()))
        except ValueError:
            continue
    if not totals_mib:
        return None

    total_gib = round(min(totals_mib) / 1024)
    reserve_gib = 2 if total_gib <= 16 else 4
    return f"{max(2, total_gib - reserve_gib)}gb"


def models_example(vram_budget: str | None = None) -> str:
    source = Path("configs/models.example.yaml")
    template = source.read_text(encoding="utf-8")
    if vram_budget is not None:
        template = re.sub(
            r"(?m)^(\s*vram_budget:\s*)auto\s*$",
            rf"\g<1>{vram_budget}",
            template,
        )
    return template


def sqlite_url(root: Path) -> str:
    return URL.create("sqlite+aiosqlite", database=str(root / "database" / "dramaforge.db")).render_as_string()


def service_example(base: Settings, args: argparse.Namespace) -> str:
    values = example_yaml("config.example.yaml")
    root = (args.storage_root or base.storage_root).resolve()
    mode = "production" if args.gpu and platform.system() == "Linux" else base.environment
    values["server"].update(host=args.host or base.host, port=args.port or base.port, environment=args.environment or mode)
    values["storage"]["root"] = str(root)
    values["database"]["url"] = sqlite_url(root)
    if database_path(Settings.model_construct(database_url=values["database"]["url"])) != root / "database" / "dramaforge.db":
        raise OpsError("The storage path cannot be represented as a SQLite URL. Choose a different path.")
    values["tela"].update(
        executable=canonical_executable(args.tela_bin if args.tela_bin is not None else base.tela.executable),
        model_root=str((args.model_root or base.tela.model_root).resolve()),
        models_file=str(MODELS),
    )
    return str(yaml.safe_dump(values, sort_keys=False))


def new_env(base: Settings, yaml_file: Path, creating_yaml: bool) -> tuple[str, bool]:
    try:
        template = Path(".env.example").read_text(encoding="utf-8")
    except OSError:
        raise OpsError("Missing .env.example. Check that the repository was cloned completely.") from None
    placeholder = "DF_API_KEY=replace-with-local-secret"
    if template.splitlines().count(placeholder) != 1:
        raise OpsError("The .env.example API-key placeholder is missing or duplicated.")

    created_key = False
    try:
        base.model_copy(update={"environment": "production"}).validate_service_key()
    except ValueError:
        if any(name.upper() == "DF_API_KEY" for name in os.environ):
            raise OpsError("Export a valid non-placeholder DF_API_KEY or unset it to generate one.") from None
        line = f"DF_API_KEY={secrets.token_hex(32)}"
        created_key = True
    else:
        line = f"# {placeholder}  # The effective key comes from your environment or YAML."

    result = template.replace(placeholder, line, 1).rstrip() + "\n"
    if not creating_yaml and base.tela.models_file is None:
        result += f"DF_TELA__MODELS_FILE={MODELS}\n"
    if not creating_yaml:
        existing = yaml.safe_load(yaml_file.read_text(encoding="utf-8")) or {}
        if "url" not in (existing.get("database") or {}) and not any(
            name.upper() == "DF_DATABASE_URL" for name in os.environ
        ):
            # JSON double quotes represent paths with spaces and quotes in dotenv.
            result += f"DF_DATABASE_URL={json.dumps(sqlite_url(base.storage_root.resolve()), ensure_ascii=False)}\n"
    return result, created_key


def validate_choices(config: Settings, args: argparse.Namespace) -> None:
    if not config.host or any(character.isspace() or character in "/@?#" for character in config.host):
        raise OpsError("Configure a valid listener hostname or IP address.")
    comparisons = (
        ("--storage-root", args.storage_root.resolve() if args.storage_root else None, config.storage_root.resolve()),
        ("--model-root", args.model_root.resolve() if args.model_root else None, config.tela.model_root.resolve()),
        ("--host", args.host, config.host),
        ("--port", args.port, config.port),
        ("--environment", args.environment, config.environment),
    )
    for flag, requested, effective in comparisons:
        if requested is not None and requested != effective:
            raise OpsError(f"{flag} conflicts with existing DF_* settings or YAML. Edit those settings and retry.")
    try:
        config.model_copy(update={"environment": "production"}).validate_service_key()
    except ValueError:
        raise OpsError("Set a valid non-placeholder DF_API_KEY in the existing configuration and retry.") from None
    database_path(config)
    for label, binary in (("FFmpeg", config.ffmpeg_binary), ("ffprobe", config.ffprobe_binary)):
        if tool_version(binary) is None:
            raise OpsError(
                f"{label} is missing or failed its version check. Install FFmpeg via your package manager "
                "or configure DF_FFMPEG_BINARY and DF_FFPROBE_BINARY."
            )


def initialize(args: argparse.Namespace) -> tuple[Settings, bool]:
    yaml_file = configuration_file()
    if ENV.is_symlink() or (ENV.exists() and not ENV.is_file()):
        raise OpsError(".env must be a regular file. Use the process environment for externally managed secrets.")
    base = load_settings()
    creating_yaml = not yaml_file.exists()
    creating_env = not ENV.exists()
    created_key = False
    staged: dict[Path, Path] = {}

    with tempfile.TemporaryDirectory(prefix=".env.install-", dir=Path.cwd()) as directory:
        draft_dir = Path(directory)

        def stage(target: Path, text: str) -> Path:
            draft = draft_dir / target.name
            draft.write_text(text, encoding="utf-8")
            draft.chmod(0o600)
            staged[target] = draft
            return draft

        planned_yaml = stage(yaml_file, service_example(base, args)) if creating_yaml else yaml_file
        planned_env = ENV
        if creating_env:
            text, created_key = new_env(base, yaml_file, creating_yaml)
            planned_env = stage(ENV, text)
        config = load_settings(yaml_path=planned_yaml, env_file=planned_env)
        validate_choices(config, args)
        default_model_root = Path(__file__).resolve().parents[2] / "model"
        if config.tela.model_root == default_model_root:
            config.tela.model_root.mkdir(parents=True, exist_ok=True)

        planned_models = config.tela.models_file
        if not os.path.lexists(MODELS):
            vram_budget = initial_vram_budget()
            draft = stage(MODELS, models_example(vram_budget))
            if vram_budget is None:
                print("INFO NVIDIA VRAM was not detected; model budgets remain auto.", flush=True)
            else:
                print(
                    f"INFO Set initial model VRAM budgets to {vram_budget} "
                    "from the smallest visible NVIDIA GPU.", flush=True,
                )
            if planned_models is not None and planned_models.resolve() == MODELS.resolve():
                planned_models = draft
        load_model_profiles(planned_models)

        # Publish the model file and service settings before publishing the key.
        # A retry after interruption initializes just the files that are missing.
        for path in (MODELS, yaml_file, ENV):
            if path in staged:
                os.link(staged[path], path)
                print(f"PASS Created {path}", flush=True)
        if not creating_env:
            fd = os.open(ENV, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
            try:
                os.fchmod(fd, 0o600)
            finally:
                os.close(fd)
    return config, created_key
