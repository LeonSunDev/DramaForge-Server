"""Persist fenced GPU leases and retain legacy leases for manual review."""

import sqlalchemy as sa
from alembic import op

revision = "e56117ac409a"
down_revision = "bac813fb4e12"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.rename_table("gpu_leases", "gpu_leases_legacy")
    op.create_table(
        "gpu_leases",
        sa.Column("id", sa.String(), primary_key=True),
        sa.Column("device_id", sa.Integer(), nullable=False),
        sa.Column("gpu_uuid", sa.String()),
        sa.Column("job_id", sa.String(), sa.ForeignKey("jobs.id", ondelete="RESTRICT"), nullable=False),
        sa.Column("attempt_id", sa.String(), sa.ForeignKey("job_attempts.id", ondelete="RESTRICT")),
        sa.Column("claim_token", sa.String()),
        sa.Column("lease_token", sa.String(), unique=True),
        sa.Column("owner_instance_id", sa.String()),
        sa.Column("owner_pid", sa.Integer()),
        sa.Column("status", sa.String(), nullable=False),
        sa.Column("reason", sa.String()),
        sa.Column("acquired_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("heartbeat_at", sa.DateTime(timezone=True)),
        sa.Column("expires_at", sa.DateTime(timezone=True)),
        sa.Column("released_at", sa.DateTime(timezone=True)),
        sa.CheckConstraint("status IN ('active', 'released', 'blocked')", name="ck_gpu_lease_status"),
        sa.CheckConstraint(
            "status <> 'active' OR (gpu_uuid IS NOT NULL AND attempt_id IS NOT NULL "
            "AND lease_token IS NOT NULL AND claim_token IS NOT NULL AND owner_instance_id IS NOT NULL "
            "AND owner_pid IS NOT NULL AND heartbeat_at IS NOT NULL AND expires_at IS NOT NULL)",
            name="ck_gpu_lease_active_fields",
        ),
    )
    for name, column in (
        ("uq_gpu_leases_device_held", "gpu_uuid"),
        ("uq_gpu_leases_attempt_held", "attempt_id"),
    ):
        op.create_index(name, "gpu_leases", [column], unique=True, sqlite_where=sa.text("status IN ('active', 'blocked')"))
    op.create_index("ix_gpu_leases_job_id", "gpu_leases", ["job_id"])
    op.execute(
        "INSERT INTO gpu_leases(id, device_id, job_id, acquired_at, status, reason) "
        "SELECT id, device_id, job_id, acquired_at, 'blocked', 'LEGACY_LEASE_UNCONFIRMED' "
        "FROM gpu_leases_legacy"
    )
    op.drop_table("gpu_leases_legacy")


def downgrade() -> None:
    connection = op.get_bind()
    if connection.scalar(sa.text("SELECT count(*) FROM gpu_leases WHERE gpu_uuid IS NOT NULL")):
        raise RuntimeError("Downgrade would discard GPU lease history. Restore the database backup instead.")
    op.rename_table("gpu_leases", "gpu_leases_current")
    op.create_table(
        "gpu_leases",
        sa.Column("id", sa.String(), primary_key=True),
        sa.Column("device_id", sa.Integer(), nullable=False),
        sa.Column("job_id", sa.String(), sa.ForeignKey("jobs.id", ondelete="CASCADE"), nullable=False, unique=True),
        sa.Column("acquired_at", sa.DateTime(timezone=True), nullable=False),
    )
    op.execute(
        "INSERT INTO gpu_leases(id, device_id, job_id, acquired_at) "
        "SELECT id, device_id, job_id, acquired_at FROM gpu_leases_current"
    )
    op.drop_table("gpu_leases_current")
