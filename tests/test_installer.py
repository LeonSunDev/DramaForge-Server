import argparse
import json
import os
import re
import shutil
import sqlite3
import subprocess
from contextlib import closing, nullcontext
from pathlib import Path
from stat import S_IMODE
from types import SimpleNamespace

import pytest
import yaml
from dotenv import dotenv_values

from app.config.settings import Settings
from app.database.revisions import expected_heads
from app.ops import OpsError, install_runtime
from app.ops.install_config import service_example
from app.ops.service import Instance
from app.ops.tela_diagnostics import write_report
from app.storage.maintenance import StorageLock
from tests.test_migrations import ROOT, alembic


@pytest.fixture
def checkout(tmp_path: Path) -> tuple[Path, dict[str, str]]:
    root = tmp_path / "checkout"
    root.mkdir()
    for directory in ["app", "configs", "migrations", "scripts"]:
        shutil.copytree(ROOT / directory, root / directory, ignore=shutil.ignore_patterns("__pycache__"))
    for name in [".env.example", "alembic.ini", "pyproject.toml"]:
        shutil.copy(ROOT / name, root / name)
    (root / ".venv").symlink_to(ROOT / ".venv", target_is_directory=True)

    tools = tmp_path / "tools"
    tools.mkdir()
    (tools / "pynvml.py").write_text("raise ImportError('simulated host without NVML')\n")
    uv = tools / "uv"
    uv.write_text(
        '#!/bin/sh\n'
        'if [ "$1" = "--version" ]; then exit 0; fi\n'
        'printf "%s\\n" "$@" > dependency-args.txt\n'
        '[ -z "${DF_API_KEY+x}" ] || exit 53\n'
        'exit "${TEST_INSTALL_EXIT:-0}"\n'
    )
    uv.chmod(0o700)
    for name in ("ffmpeg", "ffprobe"):
        executable = tools / name
        executable.write_text(f'#!/bin/sh\nprintf "%s\\n" "{name} version 7.1"\n')
        executable.chmod(0o700)
    env = {name: value for name, value in os.environ.items() if not name.upper().startswith("DF_")}
    env.update(
        PATH=f"{tools}{os.pathsep}{env['PATH']}", PYTHONPATH=str(tools), PYTHONDONTWRITEBYTECODE="1",
        DF_TELA__EXECUTABLE=str(tools / "missing-tela"),
    )
    return root, env


def install(checkout, *args: str, success: bool = True) -> subprocess.CompletedProcess[str]:
    root, env = checkout
    result = subprocess.run(
        ["bash", "scripts/install.sh", *args], cwd=root, env=env, stdin=subprocess.DEVNULL,
        text=True, capture_output=True, check=False, timeout=50,
    )
    assert (result.returncode == 0) == success, result.stdout + result.stderr
    return result


def read_report(storage: Path) -> tuple[Path, dict]:
    path, = storage.glob("runtime/diagnostics/install-*/tela-capabilities.json")
    return path, json.loads(path.read_text())


def test_initializes_configuration_and_migrates_without_gpu_or_tela(checkout) -> None:
    root, _ = checkout
    result = install(checkout, "--gpu", "--dev", "--skip-tela", "--non-interactive")
    config = yaml.safe_load((root / "config.yaml").read_text())
    assert config["server"]["host"] == "127.0.0.1"
    assert config["server"]["port"] == 8766
    assert config["tela"]["enabled"] is True
    assert config["tela"]["models_file"] == "models.yaml"
    assert all(item["enabled"] and item.get("verification") is None
               for item in yaml.safe_load((root / "models.yaml").read_text())["models"])
    key = dotenv_values(root / ".env")["DF_API_KEY"]
    assert key is not None and re.fullmatch("[a-f0-9]{64}", key)
    assert S_IMODE((root / ".env").stat().st_mode) == 0o600
    assert (root / ".env").read_text().count("\nDF_API_KEY=") == 1
    storage = root / "data"
    assert all((storage / name).is_dir() for name in ["database", "assets", "temp", "jobs", "logs", "runtime", "backups"])
    assert config["database"]["url"] == f"sqlite+aiosqlite:///{storage / 'database/dramaforge.db'}"
    with closing(sqlite3.connect(storage / "database/dramaforge.db")) as connection:
        assert {row[0] for row in connection.execute("SELECT version_num FROM alembic_version")} == expected_heads()
    report_path, report = read_report(storage)
    assert report["gpu"]["available"] is False
    assert report["version"] is None and report["reason"] == "TELA_NOT_INSTALLED"
    assert report["database"]["installed"] == report["database"]["expected"] == sorted(expected_heads())
    assert S_IMODE(report_path.stat().st_mode) == 0o600
    assert all(key not in text for text in (result.stdout, result.stderr, report_path.read_text()))
    assert "SUCCESS" in result.stdout and "API address (configured)" in result.stdout
    assert "Not Available" in result.stdout and "Not Verified" in result.stdout
    assert "http://127.0.0.1:8766/health" in result.stdout
    assert "Tela Installation" in result.stdout and "Skipped" in result.stdout
    assert "Tela Engine Enabled" in result.stdout
    assert str(report_path) in result.stdout and not (storage / "runtime/server.json").exists()
    assert ".[gpu,dev]" in (root / "dependency-args.txt").read_text()


def test_repeat_preserves_configuration_and_key_even_when_service_holds_storage(checkout) -> None:
    root, _ = checkout
    install(checkout, "--non-interactive")
    models_path = root / "models.yaml"
    models_path.write_text(models_path.read_text().replace("enabled: false", "enabled: true", 1))
    data = {name: (root / name).read_bytes() for name in (".env", "config.yaml", "models.yaml")}
    key = dotenv_values(root / ".env")["DF_API_KEY"]
    lock = StorageLock(root / "data")
    assert lock.acquire()
    try:
        repeated = install(checkout, "--non-interactive")
        assert key not in repeated.stdout
        assert "already at head" in repeated.stdout
    finally:
        lock.release()
    assert {name: (root / name).read_bytes() for name in data} == data
    assert len(list((root / "data/runtime/diagnostics").glob("install-*"))) == 2
    assert not list((root / "data/backups").glob("*.sqlite3"))
    shown = install(checkout, "--non-interactive", "--show-key")
    assert key in shown.stdout


def test_custom_data_models_and_tela_path(checkout, tmp_path: Path) -> None:
    root, env = checkout
    env.pop("DF_TELA__EXECUTABLE")
    storage = tmp_path / "custom store"
    weights = tmp_path / "existing weights"
    weights.mkdir()
    fake_tela = tmp_path / "tools" / "tela"
    token = "environment-bearer-test-secret"
    env["DF_API_KEY"] = token
    fake_tela.write_text(
        '#!/bin/sh\n'
        'case "$*" in\n'
        f'  --help) printf "render example\\n%s\\n" "{token}" ;;\n'
        '  --version) echo "tela v0.5.24" ;;\n'
        '  "render --help") echo "--offline --seed --ref" ;;\n'
        '  *) exit 86 ;;\nesac\n'
    )
    fake_tela.chmod(0o700)
    result = install(
        checkout, "--storage-root", str(storage), "--model-mount", str(weights),
        "--tela-bin", "tela", "--port", "9876", "--environment", "development", "--non-interactive",
    )
    assert (storage / "database/dramaforge.db").is_file()
    assert not (root / "data").exists()
    config = yaml.safe_load((root / "config.yaml").read_text())
    assert config["tela"]["executable"] == str(fake_tela)
    assert config["tela"]["model_root"] == "model"
    assert config["tela"]["enabled"] is True
    assert dotenv_values(root / ".env").get("DF_TELA__EXECUTABLE", config["tela"]["executable"]) == str(fake_tela)
    assert config["server"]["port"] == 9876
    assert all(model["checkpoint"].startswith("diffusion_models/")
               for model in yaml.safe_load((root / "models.yaml").read_text())["models"])
    path, report = read_report(storage)
    assert report["version"] == "0.5.24" and report["resolved_executable_name"] == "tela"
    assert token not in path.read_text() + result.stdout + result.stderr + (root / ".env").read_text()
    assert "http://127.0.0.1:9876/docs" in result.stdout


def test_check_is_read_only_and_does_not_create_a_report(checkout) -> None:
    root, _ = checkout
    install(checkout, "--skip-tela", "--non-interactive")
    selected = [root / name for name in (".env", "config.yaml", "models.yaml", "data/database/dramaforge.db")]
    before = {path: path.read_bytes() for path in selected}
    diagnostics_before = sorted((root / "data/runtime/diagnostics").glob("install-*/tela-capabilities.json"))

    result = install(checkout, "--check", "--gpu")

    assert "Read-only environment diagnostics" in result.stdout
    assert "Tela Installation" in result.stdout
    assert {path: path.read_bytes() for path in selected} == before
    assert sorted((root / "data/runtime/diagnostics").glob("install-*/tela-capabilities.json")) == diagnostics_before
    assert not list(root.glob(".tela-install-*"))


def test_precedence_and_existing_independent_database_are_preserved(checkout, tmp_path: Path) -> None:
    root, env = checkout
    separate = tmp_path / "separate.sqlite3"
    yaml_file = tmp_path / "operator.yaml"
    yaml_file.write_text(
        f"server: {{port: 9500}}\nauth: {{api_key: yaml-secret}}\n"
        f"database: {{url: sqlite+aiosqlite:///{separate}}}\n"
    )
    env_file = root / ".env"
    env_file.write_text("DF_PORT=9600\nDF_API_KEY=existing-key-from-dotenv\n")
    env_file.chmod(0o644)
    env.update(DF_CONFIG_FILE=str(yaml_file), DF_PORT="9700")
    before = (yaml_file.read_bytes(), env_file.read_bytes())
    result = install(checkout, "--non-interactive", "--port", "9700")
    assert (yaml_file.read_bytes(), env_file.read_bytes()) == before
    assert S_IMODE(env_file.stat().st_mode) == 0o600
    assert separate.is_file() and not (root / "data/database/dramaforge.db").exists()
    assert "http://127.0.0.1:9700/docs" in result.stdout
    conflict = install(checkout, "--port", "9999", success=False)
    assert "--port conflicts" in conflict.stderr
    assert (yaml_file.read_bytes(), env_file.read_bytes()) == before


def test_linux_gpu_defaults_to_production(monkeypatch) -> None:
    monkeypatch.setattr("app.ops.install_config.platform.system", lambda: "Linux")
    options = argparse.Namespace(
        gpu=True, environment=None, host=None, port=None, storage_root=None, model_root=None, tela_bin=None,
    )
    config = yaml.safe_load(service_example(Settings(), options))
    assert config["server"]["environment"] == "production"
    assert config["server"]["host"] == "127.0.0.1"


def test_install_rejects_writer_and_reuses_verified_backup_flow(checkout, tmp_path: Path) -> None:
    root, env = checkout
    alembic(tmp_path, "upgrade", "bac813fb4e12")
    original = tmp_path / "migration-test.sqlite3"
    env["DF_DATABASE_URL"] = f"sqlite+aiosqlite:///{original}"
    storage = root / "data"

    lock = StorageLock(storage)
    assert lock.acquire()
    try:
        result = install(checkout, success=False)
        assert "requires exclusive storage access" in result.stderr
    finally:
        lock.release()
    with closing(sqlite3.connect(original)) as writer:
        writer.execute("BEGIN IMMEDIATE")
        result = install(checkout, success=False)
        assert "active writer" in result.stderr
        assert writer.execute("SELECT version_num FROM alembic_version").fetchone() == ("bac813fb4e12",)
        assert not list((storage / "backups").glob("*.sqlite3"))
        writer.rollback()
    install(checkout)
    backup, = (storage / "backups").glob("*.sqlite3")
    with closing(sqlite3.connect(backup)) as connection:
        assert connection.execute("PRAGMA quick_check").fetchone() == ("ok",)
        assert connection.execute("SELECT version_num FROM alembic_version").fetchone() == ("bac813fb4e12",)


@pytest.mark.parametrize(
    ("env_key", "value", "message"),
    [("TEST_INSTALL_EXIT", "42", "Dependency installation failed"),
     ("DF_FFPROBE_BINARY", "nonexistent-ffprobe", "failed its -version check"),
     ("DF_API_KEY", "replace-with-local-secret", "Export a valid non-placeholder DF_API_KEY"),
     ("DF_DATABASE_URL", "invalid-database", "Invalid configuration"),
     ("DF_PORT", "99999", "Invalid configuration")],
)
def test_failure_never_reports_success_or_publishes_key(checkout, env_key, value, message) -> None:
    root, env = checkout
    env[env_key] = value
    result = install(checkout, success=False)
    assert message in result.stderr and "SUCCESS" not in result.stdout
    assert "Traceback" not in result.stderr
    assert not (root / ".env").exists()
    assert not (root / "data/database/dramaforge.db").exists()


def test_check_does_not_create_configuration_or_database(checkout) -> None:
    root, _ = checkout
    result = install(checkout, "--check")
    assert "SQLite / Alembic" in result.stdout
    assert not any((root / name).exists() for name in [".env", "config.yaml", "models.yaml", "data", "dependency-args.txt"])


def test_report_redacts_keys_and_values_before_json_serialization(tmp_path: Path) -> None:
    token = 'secret"with\\escapes'
    path = tmp_path / "report.json"
    write_report(path, {"help": [f"prefix {token}"], token: token}, api_key=token)
    assert json.loads(path.read_text()) == {"help": ["prefix [redacted]"], "[redacted]": "[redacted]"}


@pytest.mark.parametrize("already_running", [False, True])
def test_start_requires_status_to_confirm_health_and_readiness(monkeypatch, already_running) -> None:
    state = Instance(31, "a" * 32, "ready", "127.0.0.1", 8766, True)
    runtime = SimpleNamespace(operation=nullcontext, running=lambda: already_running, read=lambda: state)
    calls = []

    def start_server(_config, _runtime, **kwargs) -> None:
        assert kwargs["background"] and not kwargs["migrate"]
        calls.append("start")

    def status(server) -> int:
        assert server is runtime
        calls.extend(["health", "ready"])
        return 0

    monkeypatch.setattr("app.ops.service.start", start_server)
    monkeypatch.setattr("app.ops.service.status", status)
    assert install_runtime.ensure_ready(Settings(), runtime) == state
    assert calls == (["start"] if not already_running else []) + ["health", "ready"]

    monkeypatch.setattr("app.ops.service.status", lambda _: 1)
    with pytest.raises(OpsError, match="health or readiness"):
        install_runtime.ensure_ready(Settings(), runtime)
