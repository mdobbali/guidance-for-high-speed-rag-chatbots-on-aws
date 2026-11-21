"""Aurora PostgreSQL + pgvector store with per-tenant row-level security and
hybrid (vector + full-text) retrieval fused with reciprocal rank fusion."""

from __future__ import annotations

import json
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from importlib import resources
from typing import Protocol

from .chunking import Chunk

RRF_K = 60
CANDIDATES = 40


@dataclass(frozen=True)
class DocumentMeta:
    doc_id: str
    sha256: str
    version: str
    title: str
    source_uri: str | None = None


@dataclass(frozen=True)
class RetrievedChunk:
    chunk_id: str
    doc_id: str
    doc_sha256: str
    title: str
    version: str
    section: str
    page_start: int
    page_end: int
    content: str
    content_hash: str
    score: float


class Store(Protocol):
    def has_document(self, tenant_id: str, doc_id: str, sha256: str) -> bool: ...

    def add_document(
        self,
        tenant_id: str,
        doc: DocumentMeta,
        chunks: list[Chunk],
        embeddings: list[list[float]],
        ingested_by: str,
    ) -> None: ...

    def search(
        self, tenant_id: str, query: str, query_embedding: list[float], k: int
    ) -> list[RetrievedChunk]: ...


def database_url_from_settings(settings) -> str:
    if settings.database_url:
        return settings.database_url
    if not (settings.db_host and settings.db_secret_arn):
        raise RuntimeError("Set RAGBOT_DATABASE_URL, or RAGBOT_DB_HOST and RAGBOT_DB_SECRET_ARN.")
    import boto3
    from psycopg.conninfo import make_conninfo

    secret = boto3.client("secretsmanager", region_name=settings.aws_region).get_secret_value(
        SecretId=settings.db_secret_arn
    )
    creds = json.loads(secret["SecretString"])
    return make_conninfo(
        host=settings.db_host,
        port=settings.db_port,
        dbname=settings.db_name,
        user=creds["username"],
        password=creds["password"],
        sslmode="require",
    )


class PgStore:
    def __init__(self, conninfo: str, embed_dim: int = 1024):
        self._conninfo = conninfo
        self._embed_dim = embed_dim

    @contextmanager
    def _tx(self, tenant_id: str | None) -> Iterator:
        import psycopg
        from pgvector.psycopg import register_vector

        with psycopg.connect(self._conninfo) as conn:
            if tenant_id is not None:
                register_vector(conn)
                conn.execute("SELECT set_config('app.tenant_id', %s, true)", (tenant_id,))
            yield conn

    def init_schema(self) -> None:
        sql = resources.files("ragbot").joinpath("schema.sql").read_text()
        sql = sql.replace("__EMBED_DIM__", str(int(self._embed_dim)))
        with self._tx(None) as conn:
            conn.execute(sql)

    def has_document(self, tenant_id: str, doc_id: str, sha256: str) -> bool:
        with self._tx(tenant_id) as conn:
            row = conn.execute(
                "SELECT 1 FROM documents WHERE tenant_id = %s AND doc_id = %s AND sha256 = %s",
                (tenant_id, doc_id, sha256),
            ).fetchone()
        return row is not None

    def add_document(self, tenant_id, doc, chunks, embeddings, ingested_by) -> None:
        import numpy as np

        with self._tx(tenant_id) as conn:
            # Earlier versions stay in the table (records retention) but stop being retrievable.
            conn.execute(
                "UPDATE documents SET is_current = false, superseded_at = now() "
                "WHERE tenant_id = %s AND doc_id = %s AND is_current",
                (tenant_id, doc.doc_id),
            )
            conn.execute(
                "INSERT INTO documents (tenant_id, doc_id, sha256, version, title, source_uri, ingested_by) "
                "VALUES (%s, %s, %s, %s, %s, %s, %s)",
                (tenant_id, doc.doc_id, doc.sha256, doc.version, doc.title, doc.source_uri, ingested_by),
            )
            with conn.cursor() as cur:
                cur.executemany(
                    "INSERT INTO chunks (tenant_id, chunk_id, doc_id, doc_sha256, ordinal, section, "
                    "page_start, page_end, content, content_hash, embedding) "
                    "VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)",
                    [
                        (
                            tenant_id,
                            c.chunk_id,
                            doc.doc_id,
                            doc.sha256,
                            c.ordinal,
                            c.section,
                            c.page_start,
                            c.page_end,
                            c.content,
                            c.content_hash,
                            np.asarray(e, dtype=np.float32),
                        )
                        for c, e in zip(chunks, embeddings, strict=True)
                    ],
                )

    def search(self, tenant_id, query, query_embedding, k) -> list[RetrievedChunk]:
        import numpy as np

        # Each candidate list is ordered by its own index (HNSW for vectors, GIN for
        # full text) so both stay fast as the corpus grows; superseded document
        # versions are filtered during the scan (pgvector iterative index scans).
        current = (
            "EXISTS (SELECT 1 FROM documents d WHERE d.tenant_id = c.tenant_id "
            "AND d.doc_id = c.doc_id AND d.sha256 = c.doc_sha256 AND d.is_current)"
        )
        sql = f"""
        WITH vec AS (
            SELECT chunk_id, row_number() OVER (ORDER BY dist) AS rnk FROM (
                SELECT c.chunk_id, c.embedding <=> %(emb)s AS dist FROM chunks c
                WHERE c.tenant_id = %(tenant)s AND {current}
                ORDER BY dist LIMIT %(cand)s
            ) v
        ),
        kw AS (
            SELECT chunk_id, row_number() OVER (ORDER BY rank DESC) AS rnk FROM (
                SELECT c.chunk_id, ts_rank_cd(c.tsv, q) AS rank
                FROM chunks c, websearch_to_tsquery('english', %(query)s) q
                WHERE c.tenant_id = %(tenant)s AND c.tsv @@ q AND {current}
                ORDER BY rank DESC LIMIT %(cand)s
            ) t
        ),
        fused AS (
            SELECT chunk_id,
                   COALESCE(1.0 / (%(rrf)s + vec.rnk), 0) + COALESCE(1.0 / (%(rrf)s + kw.rnk), 0) AS score
            FROM vec FULL OUTER JOIN kw USING (chunk_id)
        )
        SELECT c.chunk_id, c.doc_id, c.doc_sha256, d.title, d.version, c.section,
               c.page_start, c.page_end, c.content, c.content_hash, f.score
        FROM fused f
        JOIN chunks c ON c.tenant_id = %(tenant)s AND c.chunk_id = f.chunk_id
        JOIN documents d ON d.tenant_id = c.tenant_id AND d.doc_id = c.doc_id AND d.sha256 = c.doc_sha256
        ORDER BY f.score DESC
        LIMIT %(k)s
        """
        params = {
            "tenant": tenant_id,
            "emb": np.asarray(query_embedding, dtype=np.float32),
            "query": query,
            "cand": CANDIDATES,
            "rrf": RRF_K,
            "k": k,
        }
        with self._tx(tenant_id) as conn:
            conn.execute("SELECT set_config('hnsw.iterative_scan', 'relaxed_order', true)")
            rows = conn.execute(sql, params).fetchall()
        return [RetrievedChunk(*row[:10], score=float(row[10])) for row in rows]
