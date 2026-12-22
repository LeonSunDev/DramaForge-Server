import os
import sqlite3
import subprocess
from contextlib import closing
from dataclasses import asdict
from pathlib import Path

import pytest

from app.config.settings import Settings, load_settings
from app.ops.database import OpsError, backup_database, open_readonly, upgrade_database
from app.ops.service import Instance, Runtime, status, stop
from tests.test_migrations import ROOT, alembic


def temporary_config(tmp_path: Path) -> Settings:
    return Settings.model_construct(
        storage_root=tmp_path / "store",
        database_url=f"sqlite+aiosqlite:///{tmp_path / 'migration-test.sqlite3'}",
    )


def test_yaml_service_database_log_and_tela_settings(tmp_path, monkeypatch) -> None:
    path = tmp_path / "config.yaml"
    path.write_text(
        "server:\n  log_level: debug\n  port: 9876\n"
        "database:\n  url: sqlite+aiosqlite:///custom.sqlite3\n"
        "tela:\n  url: http://127.0.0.1:9765\n"
        "auth:\n  api_key: config-test-key\n"
    )
    monkeypatch.setenv("DF_CONFIG_FILE", str(path))
    monkeypatch.setenv("DF_LOG_LEVEL", "warning")
    monkeypatch.setenv("DF_API_KEY", "environment-test-key")
    config = load_settings()
    assert config.log_level == "warning" and config.port == 9876
    assert config.api_key == "environment-test-key"
    assert config.tela_url.endswith(":9765") and config.database_url.endswith("custom.sqlite3")


def test_backup_script_preserves_committed_wal_and_can_read_independent_backup(tmp_path: Path) -> None:
    original = tmp_path / "test.sqlite3"
    env = {
        **os.environ, "DF_STORAGE_ROOT": str(tmp_path / "storage"),
        "DF_DATABASE_URL": f"sqlite+aiosqlite:///{original}",
    }
    with closing(sqlite3.connect(original)) as writer:
        assert writer.execute("PRAGMA journal_mode=WAL").fetchone() == ("wal",)
        writer.execute("PRAGMA wal_autocheckpoint=0")
        writer.execute("CREATE TABLE example(value TEXT)")
        writer.execute("INSERT INTO example VALUES ('committed in WAL')")
        writer.commit()
        assert Path(f"{original}-wal").stat().st_size > 0
        for _ in range(2):
            result = subprocess.run(
                ["bash", "scripts/backup.sh", "--directory", str(tmp_path / "backups")],
                cwd=ROOT, env=env, check=True, capture_output=True, text=True, timeout=10,
            )
            assert "Verified SQLite backup" in result.stdout
        files = list((tmp_path / "backups").glob("*.sqlite3"))
        assert len(files) == 2
        for backup in files:
            with closing(open_readonly(backup)) as connection:
                assert connection.execute("PRAGMA quick_check").fetchone() == ("ok",)
                assert connection.execute("SELECT value FROM example").fetchone() == ("committed in WAL",)


def test_migration_tool_backs_up_before_upgrading(tmp_path: Path) -> None:
    config = temporary_config(tmp_path)
    alembic(tmp_path, "upgrade", "bac813fb4e12")
    result = upgrade_database(config)
    assert result.revisions == {"e56117ac409a"}
    backups = list((config.storage_root / "backups").glob("*.sqlite3"))
    assert len(backups) == 1
    with closing(open_readonly(backups[0])) as connection:
        assert connection.execute("SELECT version_num FROM alembic_version").fetchone() == ("bac813fb4e12",)
    assert upgrade_database(config).revisions == result.revisions
    assert len(list((config.storage_root / "backups").glob("*.sqlite3"))) == 1


def test_unknown_unversioned_database_is_not_modified_or_stamped(tmp_path: Path) -> None:
    config = temporary_config(tmp_path)
    path = tmp_path / "migration-test.sqlite3"
    with closing(sqlite3.connect(path)) as connection:
        connection.execute("CREATE TABLE existing_data(value TEXT)")
    with pytest.raises(OpsError, match="unversioned"):
        upgrade_database(config)
    with closing(open_readonly(path)) as connection:
        assert connection.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall() == [
            ("existing_data",)
        ]


def test_missing_backup_source_does_not_create_database(tmp_path: Path) -> None:
    config = temporary_config(tmp_path)
    with pytest.raises(OpsError, match="No SQLite database"):
        backup_database(config)
    assert not (tmp_path / "migration-test.sqlite3").exists()


def test_stale_service_record_cannot_stop_reused_pid(tmp_path: Path, monkeypatch) -> None:
    runtime = Runtime(temporary_config(tmp_path))
    state = Instance(os.getpid(), "a" * 32, "ready", "127.0.0.1", 8766, True)

    def unexpected_signal(*args) -> None:
        pytest.fail("A stale process record must never cause an OS signal")

    monkeypatch.setattr(os, "kill", unexpected_signal)
    with runtime.operation():
        runtime.write(runtime.record, asdict(state))
        assert status(runtime) == 1
        stop(runtime, timeout=0.1, force=True)
    assert not runtime.control(state).exists()


def test_managed_stop_requests_shutdown_only_from_lock_owner(tmp_path: Path) -> None:
    config = temporary_config(tmp_path)
    runtime = Runtime(config)
    child_code = """
import sys
import time
from pathlib import Path
from app.config.settings import Settings
from app.ops import service

class FakeServer:
    def __init__(self, _config):
        self.started = False
        self.should_exit = False

    def run(self):
        self.started = True
        deadline = time.monotonic() + 8
        while not self.should_exit and time.monotonic() < deadline:
            time.sleep(0.02)
        assert self.should_exit, 'management command did not reach its owner'

service.uvicorn.Server = FakeServer
config = Settings.model_construct(storage_root=Path(sys.argv[1]))
raise SystemExit(service.serve(config, 'b' * 32, True))
"""
    with runtime.operation():
        pass
    with subprocess.Popen(
        [os.fspath(ROOT / ".venv/bin/python"), "-c", child_code, str(config.storage_root)],
        cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
    ) as child:
        try:
            import time

            deadline = time.monotonic() + 4
            while time.monotonic() < deadline:
                record = runtime.read()
                if runtime.running() and record is not None and record.phase == "ready":
                    break
                time.sleep(0.03)
            else:
                pytest.fail("Isolated service controller did not start")
            env = {**os.environ, "DF_STORAGE_ROOT": str(config.storage_root)}
            stopped = subprocess.run(
                ["bash", "scripts/stop.sh", "--timeout", "3"], cwd=ROOT, env=env,
                capture_output=True, text=True, timeout=5, check=False,
            )
            assert stopped.returncode == 0, stopped.stderr
            assert child.wait(timeout=3) == 0
            assert runtime.read().phase == "stopped"
        finally:
            if child.poll() is None:
                child.kill()
