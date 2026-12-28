"""Store model-specific vectors alongside immutable source chunks."""

import sqlalchemy as sa
from pgvector.sqlalchemy import VECTOR

from alembic import op

revision = "0002"
down_revision = "0001"


def upgrade() -> None:
    op.execute("CREATE EXTENSION IF NOT EXISTS vector WITH SCHEMA public")
    op.create_table(
        "chunk_embeddings",
        sa.Column("chunk_id", sa.Uuid(), sa.ForeignKey("chunks.id"), primary_key=True),
        sa.Column("model", sa.String(), primary_key=True),
        sa.Column("model_version", sa.String(), primary_key=True),
        sa.Column("content_hash", sa.String(), nullable=False),
        sa.Column("embedding", VECTOR(384), nullable=False),
    )
    # Avoid duplicating mutable flags across the document and the vector index.
    op.execute("""
        CREATE VIEW retrieval_index AS
        SELECT e.chunk_id, e.model, e.model_version, e.content_hash, e.embedding,
               c.document_version_id, d.platform, d.doc_type, d.id AS document_id,
               (v.is_active AND d.deleted_at IS NULL) AS is_active
        FROM chunk_embeddings e
        JOIN chunks c ON c.id = e.chunk_id
        JOIN document_versions v ON v.id = c.document_version_id
        JOIN documents d ON d.id = v.document_id
        WHERE e.content_hash = c.content_hash
    """)


def downgrade() -> None:
    op.execute("DROP VIEW retrieval_index")
    op.drop_table("chunk_embeddings")
    # The shared vector extension is also used by the readiness probe.
