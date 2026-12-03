"""Initial AgroVision AI schema (users and prediction_records).

Revision ID: 0001_initial_schema
Revises:
Create Date: 2026-12-03
"""

import sqlalchemy as sa
from alembic import op

revision = "0001_initial_schema"
down_revision = None
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "users",
        sa.Column("id", sa.Integer(), primary_key=True, nullable=False),
        sa.Column("email", sa.String(length=255), nullable=False),
        sa.Column("full_name", sa.String(length=120), nullable=False),
        sa.Column("hashed_password", sa.String(length=255), nullable=False),
        sa.Column("role", sa.String(length=32), nullable=False),
        sa.Column("is_active", sa.Boolean(), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
    )
    op.create_index("ix_users_id", "users", ["id"])
    op.create_index("ix_users_email", "users", ["email"], unique=True)

    op.create_table(
        "prediction_records",
        sa.Column("id", sa.Integer(), primary_key=True, nullable=False),
        sa.Column(
            "user_id",
            sa.Integer(),
            sa.ForeignKey("users.id", ondelete="CASCADE"),
            nullable=False,
        ),
        sa.Column("filename", sa.String(length=255), nullable=False),
        sa.Column("image_width", sa.Integer(), nullable=False),
        sa.Column("image_height", sa.Integer(), nullable=False),
        sa.Column("status", sa.String(length=40), nullable=False),
        sa.Column("rejection_reason", sa.Text(), nullable=True),
        sa.Column("label", sa.String(length=120), nullable=True),
        sa.Column("crop", sa.String(length=80), nullable=True),
        sa.Column("disease", sa.String(length=120), nullable=True),
        sa.Column("is_healthy", sa.Boolean(), nullable=True),
        sa.Column("confidence_pct", sa.Float(), nullable=False),
        sa.Column("top_predictions_json", sa.Text(), nullable=False),
        sa.Column("severity_category", sa.String(length=40), nullable=True),
        sa.Column("visible_damage_pct", sa.Float(), nullable=True),
        sa.Column("healthy_leaf_area_pct", sa.Float(), nullable=True),
        sa.Column("affected_leaf_area_pct", sa.Float(), nullable=True),
        sa.Column("model_version", sa.String(length=80), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
    )
    op.create_index("ix_prediction_records_id", "prediction_records", ["id"])
    op.create_index("ix_prediction_records_user_id", "prediction_records", ["user_id"])
    op.create_index("ix_prediction_records_status", "prediction_records", ["status"])
    op.create_index("ix_prediction_records_label", "prediction_records", ["label"])
    op.create_index("ix_prediction_records_crop", "prediction_records", ["crop"])
    op.create_index("ix_prediction_records_disease", "prediction_records", ["disease"])
    op.create_index("ix_prediction_records_created_at", "prediction_records", ["created_at"])


def downgrade() -> None:
    op.drop_table("prediction_records")
    op.drop_table("users")
