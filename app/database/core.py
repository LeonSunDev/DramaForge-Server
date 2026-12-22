from datetime import UTC, datetime
from uuid import uuid4

from sqlalchemy import (
    JSON,
    Boolean,
    CheckConstraint,
    DateTime,
    Float,
    ForeignKey,
    Index,
    Integer,
    String,
    Text,
    event,
    text,
)
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, synonym

from app.config.settings import settings


def now():
    return datetime.now(UTC)


class Base(DeclarativeBase):
    pass


class Asset(Base):
    __tablename__ = "assets"
    id: Mapped[str] = mapped_column(String, primary_key=True, default=lambda: str(uuid4()))
    filename: Mapped[str] = mapped_column(String)
    media_type: Mapped[str] = mapped_column(String)
    path: Mapped[str] = mapped_column(String, unique=True)
    sha256: Mapped[str] = mapped_column(String, unique=True, index=True)
    size: Mapped[int] = mapped_column(Integer)
    source_asset_id: Mapped[str | None] = mapped_column(ForeignKey("assets.id", ondelete="RESTRICT"), nullable=True)
    protected: Mapped[bool] = mapped_column(Boolean, default=True)
    metadata_json: Mapped[dict] = mapped_column(JSON, default=dict)
    validation_status: Mapped[str] = mapped_column(String, default="unverified", server_default="unverified")
    validation_level: Mapped[str | None] = mapped_column(String, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=now)


class AssetDerivation(Base):
    __tablename__ = "asset_derivations"
    id: Mapped[str] = mapped_column(String, primary_key=True, default=lambda: str(uuid4()))
    source_asset_id: Mapped[str] = mapped_column(ForeignKey("assets.id", ondelete="RESTRICT"), index=True)
    derived_asset_id: Mapped[str] = mapped_column(ForeignKey("assets.id", ondelete="CASCADE"), unique=True)
    kind: Mapped[str] = mapped_column(String)
    job_id: Mapped[str | None] = mapped_column(ForeignKey("jobs.id", ondelete="SET NULL"), nullable=True)
    parameters: Mapped[dict | None] = mapped_column(JSON, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=now)


class ModelRecord(Base):
    __tablename__ = "model_registry"
    id: Mapped[str] = mapped_column(String, primary_key=True)
    name: Mapped[str] = mapped_column(String)
    engine: Mapped[str] = mapped_column(String)
    tasks: Mapped[list] = mapped_column(JSON, default=list)
    weights_path: Mapped[str | None] = mapped_column(String, nullable=True)
    quantization: Mapped[str | None] = mapped_column(String, nullable=True)
    parameters: Mapped[dict] = mapped_column(JSON, default=dict)
    availability: Mapped[str] = mapped_column(String, default="unverified")


class Job(Base):
    __tablename__ = "jobs"
    id: Mapped[str] = mapped_column(String, primary_key=True, default=lambda: str(uuid4()))
    type: Mapped[str] = mapped_column(String)
    model_id: Mapped[str] = mapped_column(String)
    status: Mapped[str] = mapped_column(String, default="queued", index=True)
    priority: Mapped[int] = mapped_column(Integer, default=0)
    snapshot: Mapped[dict] = mapped_column(JSON)
    parameters: Mapped[dict] = mapped_column(JSON, default=dict, server_default="{}")
    engine_id: Mapped[str] = mapped_column(String, default="mock", server_default="mock")
    progress: Mapped[float | None] = mapped_column(Float, nullable=True)
    current_stage: Mapped[str | None] = mapped_column(String, nullable=True)
    error_code: Mapped[str | None] = mapped_column(String, nullable=True)
    error_message: Mapped[str | None] = mapped_column(Text, nullable=True)
    request_hash: Mapped[str | None] = mapped_column(String, nullable=True)
    idempotency_key: Mapped[str | None] = mapped_column(String, unique=True, nullable=True)
    source_asset_id: Mapped[str | None] = mapped_column(ForeignKey("assets.id", ondelete="RESTRICT"), nullable=True)
    output_asset_id: Mapped[str | None] = mapped_column(ForeignKey("assets.id", ondelete="RESTRICT"), nullable=True)
    error: Mapped[str | None] = mapped_column(Text, nullable=True)
    attempts: Mapped[int] = mapped_column(Integer, default=0)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=now)
    started_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    finished_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    updated_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), default=now, onupdate=now, nullable=True)
    cancel_requested_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)

    job_type = synonym("type")


class JobInputAsset(Base):
    __tablename__ = "job_input_assets"
    job_id: Mapped[str] = mapped_column(ForeignKey("jobs.id", ondelete="CASCADE"), primary_key=True)
    asset_id: Mapped[str] = mapped_column(ForeignKey("assets.id", ondelete="RESTRICT"), primary_key=True)


class JobOutputAsset(Base):
    __tablename__ = "job_output_assets"
    job_id: Mapped[str] = mapped_column(ForeignKey("jobs.id", ondelete="CASCADE"), primary_key=True)
    asset_id: Mapped[str] = mapped_column(ForeignKey("assets.id", ondelete="RESTRICT"), primary_key=True)


class JobAttempt(Base):
    __tablename__ = "job_attempts"
    id: Mapped[str] = mapped_column(String, primary_key=True, default=lambda: str(uuid4()))
    job_id: Mapped[str] = mapped_column(ForeignKey("jobs.id", ondelete="CASCADE"), index=True)
    attempt_number: Mapped[int] = mapped_column(Integer)
    worker_id: Mapped[str] = mapped_column(String)
    claim_token: Mapped[str] = mapped_column(String, unique=True)
    status: Mapped[str] = mapped_column(String, index=True)
    heartbeat_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    started_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=now)
    finished_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    error_code: Mapped[str | None] = mapped_column(String, nullable=True)
    error_message: Mapped[str | None] = mapped_column(Text, nullable=True)
    safe_to_retry: Mapped[bool] = mapped_column(Boolean, default=False, server_default="0")
    output_asset_ids: Mapped[list[str]] = mapped_column(JSON, default=list, server_default="[]")
    result_metadata: Mapped[dict] = mapped_column(JSON, default=dict, server_default="{}")
    __table_args__ = (Index("uq_job_attempt_number", "job_id", "attempt_number", unique=True),)


Index("ix_jobs_priority_created", Job.priority.desc(), Job.created_at)
Index("ix_jobs_model_id", Job.model_id)
Index("ix_assets_source_asset_id", Asset.source_asset_id)
Index("ix_job_input_assets_asset_id", JobInputAsset.asset_id)
Index("ix_job_output_assets_asset_id", JobOutputAsset.asset_id)
Index("ix_job_attempts_status_heartbeat", JobAttempt.status, JobAttempt.heartbeat_at)


class JobEvent(Base):
    __tablename__ = "job_events"
    id: Mapped[str] = mapped_column(String, primary_key=True, default=lambda: str(uuid4()))
    job_id: Mapped[str] = mapped_column(ForeignKey("jobs.id", ondelete="CASCADE"), index=True)
    status: Mapped[str] = mapped_column(String)
    message: Mapped[str] = mapped_column(String)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=now)


class GpuLease(Base):
    __tablename__ = "gpu_leases"
    id: Mapped[str] = mapped_column(String, primary_key=True, default=lambda: str(uuid4()))
    device_id: Mapped[int] = mapped_column(Integer, default=0)
    gpu_uuid: Mapped[str | None] = mapped_column(String, nullable=True)
    job_id: Mapped[str] = mapped_column(ForeignKey("jobs.id", ondelete="RESTRICT"))
    attempt_id: Mapped[str | None] = mapped_column(ForeignKey("job_attempts.id", ondelete="RESTRICT"))
    claim_token: Mapped[str | None] = mapped_column(String)
    lease_token: Mapped[str | None] = mapped_column(String, unique=True)
    owner_instance_id: Mapped[str | None] = mapped_column(String)
    owner_pid: Mapped[int | None] = mapped_column(Integer)
    status: Mapped[str] = mapped_column(String, default="blocked")
    reason: Mapped[str | None] = mapped_column(String)
    acquired_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=now)
    heartbeat_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    expires_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    released_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    __table_args__ = (
        CheckConstraint("status IN ('active', 'released', 'blocked')", name="ck_gpu_lease_status"),
        CheckConstraint(
            "status <> 'active' OR (gpu_uuid IS NOT NULL AND attempt_id IS NOT NULL "
            "AND lease_token IS NOT NULL AND claim_token IS NOT NULL AND owner_instance_id IS NOT NULL "
            "AND owner_pid IS NOT NULL AND heartbeat_at IS NOT NULL AND expires_at IS NOT NULL)",
            name="ck_gpu_lease_active_fields",
        ),
        Index("uq_gpu_leases_device_held", "gpu_uuid", unique=True, sqlite_where=text("status IN ('active', 'blocked')")),
        Index("uq_gpu_leases_attempt_held", "attempt_id", unique=True, sqlite_where=text("status IN ('active', 'blocked')")),
        Index("ix_gpu_leases_job_id", "job_id"),
    )


engine = create_async_engine(settings.database_url)
Session = async_sessionmaker(engine, expire_on_commit=False)

def configure_sqlite_engine(database_engine) -> None:
    if database_engine.url.get_backend_name() == "sqlite" and not getattr(database_engine.sync_engine, "_dramaforge_sqlite_configured", False):
        @event.listens_for(database_engine.sync_engine, "connect")
        def _sqlite_connection_pragmas(connection, _record) -> None:
            cursor = connection.cursor()
            cursor.execute("PRAGMA foreign_keys=ON")
            cursor.execute("PRAGMA busy_timeout=5000")
            cursor.close()
        database_engine.sync_engine._dramaforge_sqlite_configured = True


configure_sqlite_engine(engine)


async def init_db():
    settings.storage_root.joinpath("database").mkdir(parents=True, exist_ok=True)
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)


async def check_database() -> None:
    async with engine.connect() as connection:
        await connection.exec_driver_sql("SELECT 1")
