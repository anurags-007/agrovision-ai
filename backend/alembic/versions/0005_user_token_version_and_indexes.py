"""Add user.token_version for immediate access-JWT revocation and review queue composite index.

Revision ID: 0005_user_token_version_and_indexes
Revises: 0004_agronomist_scan_review
Create Date: 2026-12-06
"""

import sqlalchemy as sa
from alembic import op

revision = "0005_user_token_version_and_indexes"
down_revision = "0004_agronomist_scan_review"
branch_labels = None
depends_on = None


def upgrade() -> None:
    with op.batch_alter_table("users") as batch_op:
        batch_op.add_column(
            sa.Column(
                "token_version",
                sa.Integer(),
                nullable=False,
                server_default="1",
            )
        )
    op.create_index(
        "ix_prediction_records_review_created",
        "prediction_records",
        ["review_status", "created_at"],
    )


def downgrade() -> None:
    op.drop_index("ix_prediction_records_review_created", table_name="prediction_records")
    with op.batch_alter_table("users") as batch_op:
        batch_op.drop_column("token_version")
