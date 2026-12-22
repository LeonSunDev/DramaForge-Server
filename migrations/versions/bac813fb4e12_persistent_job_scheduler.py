"""persistent job scheduler fields and execution attempts

Revision ID: bac813fb4e12
Revises: 6c89db76b265
Create Date: 2026-12-23 03:00:00
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "bac813fb4e12"
down_revision: str | None = "6c89db76b265"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    with op.batch_alter_table("jobs") as batch:
        batch.add_column(sa.Column("parameters", sa.JSON(), server_default=sa.text("'{}'"), nullable=False))
        batch.add_column(sa.Column("engine_id", sa.String(), server_default="mock", nullable=False))
        batch.add_column(sa.Column("progress", sa.Float(), nullable=True))
        batch.add_column(sa.Column("current_stage", sa.String(), nullable=True))
        batch.add_column(sa.Column("error_code", sa.String(), nullable=True))
        batch.add_column(sa.Column("error_message", sa.Text(), nullable=True))
        batch.add_column(sa.Column("request_hash", sa.String(), nullable=True))
        batch.add_column(sa.Column("started_at", sa.DateTime(timezone=True), nullable=True))
        batch.add_column(sa.Column("finished_at", sa.DateTime(timezone=True), nullable=True))
        batch.add_column(sa.Column("updated_at", sa.DateTime(timezone=True), nullable=True))
        batch.add_column(sa.Column("cancel_requested_at", sa.DateTime(timezone=True), nullable=True))

    op.execute("UPDATE jobs SET parameters = snapshot, error_message = error")
    op.execute(
        "UPDATE jobs SET engine_id = COALESCE("
        "(SELECT engine FROM model_registry WHERE model_registry.id = jobs.model_id), "
        "'legacy-unavailable') WHERE type <> 'mock'"
    )
    op.execute("UPDATE jobs SET updated_at = created_at WHERE updated_at IS NULL")

    op.create_table(
        "job_attempts",
        sa.Column("id", sa.String(), nullable=False),
        sa.Column("job_id", sa.String(), nullable=False),
        sa.Column("attempt_number", sa.Integer(), nullable=False),
        sa.Column("worker_id", sa.String(), nullable=False),
        sa.Column("claim_token", sa.String(), nullable=False),
        sa.Column("status", sa.String(), nullable=False),
        sa.Column("heartbeat_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("started_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("finished_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("error_code", sa.String(), nullable=True),
        sa.Column("error_message", sa.Text(), nullable=True),
        sa.Column("safe_to_retry", sa.Boolean(), server_default=sa.text("0"), nullable=False),
        sa.Column("output_asset_ids", sa.JSON(), server_default=sa.text("'[]'"), nullable=False),
        sa.Column("result_metadata", sa.JSON(), server_default=sa.text("'{}'"), nullable=False),
        sa.ForeignKeyConstraint(["job_id"], ["jobs.id"], ondelete="CASCADE"),
        sa.PrimaryKeyConstraint("id"),
        sa.UniqueConstraint("claim_token", name="uq_job_attempts_claim_token"),
        sa.UniqueConstraint("job_id", "attempt_number", name="uq_job_attempt_number"),
    )
    op.create_index("ix_job_attempts_job_id", "job_attempts", ["job_id"])
    op.create_index("ix_job_attempts_status", "job_attempts", ["status"])
    op.create_index("ix_job_attempts_status_heartbeat", "job_attempts", ["status", "heartbeat_at"])

    op.create_table(
        "job_input_assets",
        sa.Column("job_id", sa.String(), nullable=False),
        sa.Column("asset_id", sa.String(), nullable=False),
        sa.ForeignKeyConstraint(["asset_id"], ["assets.id"], ondelete="RESTRICT"),
        sa.ForeignKeyConstraint(["job_id"], ["jobs.id"], ondelete="CASCADE"),
        sa.PrimaryKeyConstraint("job_id", "asset_id"),
    )
    op.create_index("ix_job_input_assets_asset_id", "job_input_assets", ["asset_id"])

    op.create_table(
        "job_output_assets",
        sa.Column("job_id", sa.String(), nullable=False),
        sa.Column("asset_id", sa.String(), nullable=False),
        sa.ForeignKeyConstraint(["asset_id"], ["assets.id"], ondelete="RESTRICT"),
        sa.ForeignKeyConstraint(["job_id"], ["jobs.id"], ondelete="CASCADE"),
        sa.PrimaryKeyConstraint("job_id", "asset_id"),
    )
    op.create_index("ix_job_output_assets_asset_id", "job_output_assets", ["asset_id"])

    op.execute(
        "INSERT OR IGNORE INTO job_input_assets(job_id, asset_id) "
        "SELECT id, source_asset_id FROM jobs WHERE source_asset_id IS NOT NULL"
    )
    op.execute(
        "INSERT OR IGNORE INTO job_output_assets(job_id, asset_id) "
        "SELECT id, output_asset_id FROM jobs WHERE output_asset_id IS NOT NULL"
    )


def downgrade() -> None:
    op.drop_index("ix_job_output_assets_asset_id", table_name="job_output_assets")
    op.drop_table("job_output_assets")
    op.drop_index("ix_job_input_assets_asset_id", table_name="job_input_assets")
    op.drop_table("job_input_assets")
    op.drop_index("ix_job_attempts_status_heartbeat", table_name="job_attempts")
    op.drop_index("ix_job_attempts_status", table_name="job_attempts")
    op.drop_index("ix_job_attempts_job_id", table_name="job_attempts")
    op.drop_table("job_attempts")
    with op.batch_alter_table("jobs") as batch:
        batch.drop_column("cancel_requested_at")
        batch.drop_column("updated_at")
        batch.drop_column("finished_at")
        batch.drop_column("started_at")
        batch.drop_column("request_hash")
        batch.drop_column("error_message")
        batch.drop_column("error_code")
        batch.drop_column("current_stage")
        batch.drop_column("progress")
        batch.drop_column("engine_id")
        batch.drop_column("parameters")
