"""Persist full diagnostic metadata (segmentation, co-infections, OOD) and composite index.

Revision ID: 0003_diagnostic_metadata_and_indexes
Revises: 0002_storage_and_auth_lifecycle
Create Date: 2026-12-03
"""

import sqlalchemy as sa
from alembic import op

revision = "0003_diagnostic_metadata_and_indexes"
down_revision = "0002_storage_and_auth_lifecycle"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.add_column(
        "prediction_records",
        sa.Column("segmentation_method", sa.String(length=40), nullable=True),
    )
    op.add_column(
        "prediction_records",
        sa.Column("segmentation_confidence", sa.Float(), nullable=True),
    )
    op.add_column(
        "prediction_records",
        sa.Column("leaf_coverage_pct", sa.Float(), nullable=True),
    )
    op.add_column(
        "prediction_records",
        sa.Column("co_infections_json", sa.Text(), nullable=False, server_default="[]"),
    )
    op.add_column(
        "prediction_records",
        sa.Column("ood_diagnostics_json", sa.Text(), nullable=True),
    )
    op.create_index(
        "ix_prediction_records_user_created",
        "prediction_records",
        ["user_id", "created_at"],
    )


def downgrade() -> None:
    op.drop_index("ix_prediction_records_user_created", table_name="prediction_records")
    op.drop_column("prediction_records", "ood_diagnostics_json")
    op.drop_column("prediction_records", "co_infections_json")
    op.drop_column("prediction_records", "leaf_coverage_pct")
    op.drop_column("prediction_records", "segmentation_confidence")
    op.drop_column("prediction_records", "segmentation_method")
