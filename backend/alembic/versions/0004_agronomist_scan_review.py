"""Add agronomist scan-review workflow columns to prediction_records.

Revision ID: 0004_agronomist_scan_review
Revises: 0003_diagnostic_metadata_and_indexes
Create Date: 2026-12-03
"""

import sqlalchemy as sa
from alembic import op

revision = "0004_agronomist_scan_review"
down_revision = "0003_diagnostic_metadata_and_indexes"
branch_labels = None
depends_on = None


def upgrade() -> None:
    with op.batch_alter_table("prediction_records") as batch_op:
        batch_op.add_column(
            sa.Column(
                "review_status",
                sa.String(length=32),
                nullable=False,
                server_default="pending_review",
            )
        )
        batch_op.add_column(
            sa.Column("reviewed_by_user_id", sa.Integer(), nullable=True)
        )
        batch_op.add_column(
            sa.Column("reviewed_at", sa.DateTime(timezone=True), nullable=True)
        )
        batch_op.add_column(
            sa.Column("agronomist_diagnosis", sa.String(length=160), nullable=True)
        )
        batch_op.add_column(sa.Column("agronomist_notes", sa.Text(), nullable=True))
        batch_op.create_foreign_key(
            "fk_prediction_records_reviewed_by_user_id",
            "users",
            ["reviewed_by_user_id"],
            ["id"],
            ondelete="SET NULL",
        )
        batch_op.create_index("ix_prediction_records_review_status", ["review_status"])
        batch_op.create_index(
            "ix_prediction_records_reviewed_by_user_id", ["reviewed_by_user_id"]
        )


def downgrade() -> None:
    with op.batch_alter_table("prediction_records") as batch_op:
        batch_op.drop_index("ix_prediction_records_reviewed_by_user_id")
        batch_op.drop_index("ix_prediction_records_review_status")
        batch_op.drop_constraint(
            "fk_prediction_records_reviewed_by_user_id", type_="foreignkey"
        )
        batch_op.drop_column("agronomist_notes")
        batch_op.drop_column("agronomist_diagnosis")
        batch_op.drop_column("reviewed_at")
        batch_op.drop_column("reviewed_by_user_id")
        batch_op.drop_column("review_status")
