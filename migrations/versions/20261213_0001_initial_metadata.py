"""Initial knowledge-base metadata, version publication and idempotency tables.

Revision ID: 20261213_0001
Revises: None

Schema is intentionally explicit and independent of future ORM changes.
"""

from alembic import op
import sqlalchemy as sa
from sqlalchemy.dialects import mysql

revision = "20261213_0001"
down_revision = None
branch_labels = None
depends_on = None


def id_type():
    # SQLite is supported solely for isolated migration tests.
    return sa.BigInteger().with_variant(sa.Integer(), "sqlite")


def timestamps():
    return [
        sa.Column("created_at", sa.DateTime(), nullable=False),
        sa.Column("updated_at", sa.DateTime(), nullable=False),
    ]


TABLE_OPTIONS = {"mysql_engine": "InnoDB", "mysql_charset": "utf8mb4"}


def upgrade() -> None:
    op.create_table(
        "knowledge_bases",
        sa.Column("id", id_type(), primary_key=True, autoincrement=True),
        sa.Column("name", sa.String(200), nullable=False),
        sa.Column("owner_id", id_type(), nullable=False),
        *timestamps(),
        **TABLE_OPTIONS,
    )
    op.create_index("ix_knowledge_bases_owner_id", "knowledge_bases", ["owner_id"])

    op.create_table(
        "documents",
        sa.Column("id", id_type(), primary_key=True, autoincrement=True),
        sa.Column("kb_id", id_type(), sa.ForeignKey("knowledge_bases.id"), nullable=False),
        sa.Column("file_name", sa.String(255), nullable=False),
        sa.Column("dedupe_key", sa.String(64), nullable=True),
        sa.Column("active_version_id", id_type(), nullable=True),
        sa.Column("status", sa.String(24), nullable=False),
        *timestamps(),
        sa.UniqueConstraint("kb_id", "dedupe_key", name="uq_document_dedupe"),
        **TABLE_OPTIONS,
    )
    for name in ("kb_id", "active_version_id", "status"):
        op.create_index(f"ix_documents_{name}", "documents", [name])

    op.create_table(
        "document_versions",
        sa.Column("id", id_type(), primary_key=True, autoincrement=True),
        sa.Column("document_id", id_type(), sa.ForeignKey("documents.id"), nullable=False),
        sa.Column("version_no", sa.Integer(), nullable=False),
        sa.Column("file_hash", sa.String(64), nullable=False),
        sa.Column("file_path", sa.String(1024), nullable=True),
        sa.Column("pipeline_fingerprint", sa.String(64), nullable=False),
        sa.Column("embedding_fingerprint", sa.String(64), nullable=False),
        sa.Column("embedding_model", sa.String(512), nullable=False),
        sa.Column("embedding_dimensions", sa.Integer(), nullable=False),
        sa.Column("collection_name", sa.String(255), nullable=False),
        sa.Column("status", sa.String(24), nullable=False),
        sa.Column("stage", sa.String(24), nullable=False),
        sa.Column("raw_chunk_count", sa.Integer(), nullable=False),
        sa.Column("unique_chunk_count", sa.Integer(), nullable=False),
        sa.Column("duplicate_chunk_count", sa.Integer(), nullable=False),
        sa.Column("error_code", sa.String(80), nullable=True),
        *timestamps(),
        sa.UniqueConstraint("document_id", "version_no", name="uq_document_version"),
        **TABLE_OPTIONS,
    )
    op.create_index("ix_document_versions_document_id", "document_versions", ["document_id"])
    op.create_index("ix_document_versions_status", "document_versions", ["status"])

    op.create_table(
        "document_chunks",
        sa.Column("id", id_type(), primary_key=True, autoincrement=True),
        sa.Column("document_version_id", id_type(), sa.ForeignKey("document_versions.id"), nullable=False),
        sa.Column("chunk_key", sa.String(64), nullable=False),
        sa.Column("content_hash", sa.String(64), nullable=False),
        sa.Column("chunk_index", sa.Integer(), nullable=False),
        sa.Column("milvus_id", sa.BigInteger(), nullable=False),
        sa.Column("text", sa.Text().with_variant(mysql.LONGTEXT(), "mysql"), nullable=False),
        sa.Column("unit_count", sa.Integer(), nullable=False),
        sa.UniqueConstraint("chunk_key"),
        sa.UniqueConstraint("document_version_id", "content_hash", name="uq_chunk_content"),
        sa.UniqueConstraint("document_version_id", "chunk_index", name="uq_chunk_index"),
        **TABLE_OPTIONS,
    )
    op.create_index("ix_document_chunks_document_version_id", "document_chunks", ["document_version_id"])

    op.create_table(
        "document_chunk_occurrences",
        sa.Column("id", id_type(), primary_key=True, autoincrement=True),
        sa.Column("chunk_id", id_type(), sa.ForeignKey("document_chunks.id"), nullable=False),
        sa.Column("document_version_id", id_type(), sa.ForeignKey("document_versions.id"), nullable=False),
        sa.Column("occurrence_index", sa.Integer(), nullable=False),
        sa.Column("location_index", sa.Integer(), nullable=False),
        sa.Column("heading", sa.String(2048), nullable=False),
        sa.Column("page_start", sa.Integer(), nullable=False),
        sa.Column("page_end", sa.Integer(), nullable=False),
        sa.Column("source_start", sa.Integer(), nullable=False),
        sa.Column("source_end", sa.Integer(), nullable=False),
        sa.UniqueConstraint(
            "document_version_id", "occurrence_index", "location_index", name="uq_chunk_occurrence"
        ),
        **TABLE_OPTIONS,
    )
    op.create_index("ix_document_chunk_occurrences_chunk_id", "document_chunk_occurrences", ["chunk_id"])
    op.create_index(
        "ix_document_chunk_occurrences_document_version_id",
        "document_chunk_occurrences",
        ["document_version_id"],
    )

    op.create_table(
        "ingestion_requests",
        sa.Column("id", id_type(), primary_key=True, autoincrement=True),
        sa.Column("kb_id", id_type(), sa.ForeignKey("knowledge_bases.id"), nullable=False),
        sa.Column(
            "idempotency_key",
            sa.String(128).with_variant(mysql.VARCHAR(128, collation="utf8mb4_bin"), "mysql"),
            nullable=False,
        ),
        sa.Column("request_fingerprint", sa.String(64), nullable=False),
        sa.Column("document_id", id_type(), sa.ForeignKey("documents.id"), nullable=True),
        sa.Column("document_version_id", id_type(), sa.ForeignKey("document_versions.id"), nullable=True),
        sa.Column("result_status", sa.String(24), nullable=False),
        sa.Column("response_code", sa.Integer(), nullable=True),
        *timestamps(),
        sa.UniqueConstraint("kb_id", "idempotency_key", name="uq_ingestion_key"),
        **TABLE_OPTIONS,
    )


def downgrade() -> None:
    for table in (
        "ingestion_requests",
        "document_chunk_occurrences",
        "document_chunks",
        "document_versions",
        "documents",
        "knowledge_bases",
    ):
        op.drop_table(table)
