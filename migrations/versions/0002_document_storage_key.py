"""where the original PDF is stored

Revision ID: 0002
Revises: 0001
"""
import sqlalchemy as sa
from alembic import op

revision = "0002"
down_revision = "0001"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.add_column("documents", sa.Column("storage_key", sa.String(255), nullable=False, server_default=""))
    op.add_column("documents", sa.Column("size_bytes", sa.BigInteger, nullable=False, server_default="0"))
    # the default only fills rows that already exist; new rows must always set a real key
    op.alter_column("documents", "storage_key", server_default=None)


def downgrade() -> None:
    op.drop_column("documents", "size_bytes")
    op.drop_column("documents", "storage_key")