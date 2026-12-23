import os
import sqlite3
import tempfile
from contextlib import closing
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

from alembic import command
from alembic.config import Config
from alembic.util import CommandError
from sqlalchemy import create_engine
from sqlalchemy.engine import URL, make_url
from sqlalchemy.exc import ArgumentError, OperationalError, SQLAlchemyError

from app.config.settings import Settings
from app.database.revisions import ROOT, expected_heads
from app.ops import OpsError
from app.storage.maintenance import StorageLock


def database_path(config: Settings) -> Path:
    try:
        url = make_url(config.database_url)
    except ArgumentError:
        raise OpsError("Configure a valid SQLite database URL") from None
    if url.drivername != "sqlite+aiosqlite" or not url.database or url.database == ":memory:" or url.query:
        raise OpsError("Deployment requires a file URL with driver sqlite+aiosqlite and no query options")
    return Path(url.database).resolve()


def make_storage(config: Settings) -> None:
    root = config.storage_root.resolve()
    for name in ("database", "assets", "temp", "jobs", "logs", "runtime", "backups"):
        path = root / name
        path.mkdir(mode=0o700, parents=True, exist_ok=True)
        if path.is_symlink() or not os.access(path, os.R_OK | os.W_OK | os.X_OK):
            raise OpsError(f"Storage directory {name} must be writable and cannot be a symlink")
    if (root / "assets").stat().st_dev != (root / "temp").stat().st_dev:
        raise OpsError("The assets and temp directories must share a filesystem")
    database = database_path(config)
    database.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    if not os.access(database.parent, os.R_OK | os.W_OK | os.X_OK) or (
        database.exists() and (not database.is_file() or not os.access(database, os.R_OK | os.W_OK))
    ):
        raise OpsError("The SQLite file and its containing directory must be readable and writable")
    gpu_locks = config.gpu.lock_directory or (root / "runtime" / "gpu-locks")
    gpu_locks.mkdir(mode=0o700, parents=True, exist_ok=True)
    if gpu_locks.is_symlink() or not os.access(gpu_locks, os.W_OK | os.X_OK):
        raise OpsError("The GPU lock directory must be writable and cannot be a symlink")


def open_readonly(path: Path) -> sqlite3.Connection:
    return sqlite3.connect(path.as_uri() + "?mode=ro", uri=True, timeout=5)


@dataclass(frozen=True)
class RevisionState:
    exists: bool
    revisions: frozenset[str]
    has_schema: bool

    def describe(self) -> str:
        if not self.exists:
            return "missing"
        return ", ".join(sorted(self.revisions)) or "unversioned"


def current_revision(path: Path) -> RevisionState:
    if not path.exists():
        return RevisionState(False, frozenset(), False)
    with closing(open_readonly(path)) as connection:
        connection.execute("BEGIN")
        tables = {
            name for (name,) in connection.execute("SELECT name FROM sqlite_master WHERE type='table'")
            if not name.startswith("sqlite_")
        }
        revisions = (
            frozenset(row[0] for row in connection.execute("SELECT version_num FROM alembic_version"))
            if "alembic_version" in tables else frozenset()
        )
        return RevisionState(True, revisions, bool(tables - {"alembic_version"}))


def backup_database(config: Settings, destination: Path | None = None) -> Path:
    source = database_path(config)
    if not source.is_file():
        raise OpsError("No SQLite database is available to back up")
    directory = (destination or config.storage_root / "backups").resolve()
    directory.mkdir(mode=0o700, parents=True, exist_ok=True)
    timestamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    fd, name = tempfile.mkstemp(prefix=f".dramaforge-{timestamp}-", suffix=".partial", dir=directory)
    os.close(fd)
    partial = Path(name)
    target = directory / (partial.stem.removeprefix(".") + ".sqlite3")
    try:
        with closing(open_readonly(source)) as original, closing(sqlite3.connect(partial)) as copy:
            original.backup(copy)
            # A WAL source can leave WAL mode in the destination's header.
            # Make the snapshot independently readable without sidecar files.
            if copy.execute("PRAGMA journal_mode=DELETE").fetchone() != ("delete",):
                raise OpsError("Could not create a self-contained SQLite backup")
        with closing(open_readonly(partial)) as check:
            if check.execute("PRAGMA quick_check").fetchall() != [("ok",)]:
                raise OpsError("Backup failed integrity verification")
        os.link(partial, target)
        return target
    finally:
        partial.unlink(missing_ok=True)


def upgrade_database(config: Settings) -> RevisionState:
    make_storage(config)
    path = database_path(config)
    target = expected_heads()
    current = current_revision(path)
    if current.revisions == target:
        print(f"Database is already at head ({current.describe()})", flush=True)
        return current

    lock = StorageLock(config.storage_root.resolve())
    if not lock.acquire():
        raise OpsError("Migration requires exclusive storage access. Stop the service and other writers, then retry")
    try:
        migrate_exclusively(config, path, target)
        current = current_revision(path)
        if current.revisions != target:
            raise OpsError("Database did not reach the expected Alembic head")
        print(f"Current database revision {current.describe()}", flush=True)
        return current
    finally:
        lock.release()


def migrate_exclusively(config: Settings, path: Path, target: set[str]) -> None:
    existed = path.is_file()
    engine = create_engine(URL.create("sqlite", database=str(path)), connect_args={"timeout": 0})
    try:
        with engine.begin() as connection:
            # Hold the SQLite write reservation through backup and Alembic, even
            # when another writer does not participate in the storage lock.
            try:
                connection.exec_driver_sql("BEGIN IMMEDIATE")
            except OperationalError as exc:
                if getattr(exc.orig, "sqlite_errorcode", None) in (sqlite3.SQLITE_BUSY, sqlite3.SQLITE_LOCKED):
                    raise OpsError("SQLite has an active writer. Stop other database writers, then retry") from None
                raise
            previous = current_revision(path)
            if previous.revisions == target:
                return
            if previous.has_schema and not previous.revisions:
                raise OpsError("An unversioned database has existing tables. Review its schema before upgrading")
            if existed or previous.has_schema or previous.revisions:
                backup = backup_database(config)
                print(f"Verified pre-upgrade backup {backup}", flush=True)
            migration_config = Config(str(ROOT / "alembic.ini"))
            migration_config.attributes["connection"] = connection
            command.upgrade(migration_config, "head")
    except (CommandError, SQLAlchemyError):
        raise OpsError(
            "Alembic upgrade failed. Review the revision and any verified backup before retrying"
        ) from None
    finally:
        engine.dispose()
