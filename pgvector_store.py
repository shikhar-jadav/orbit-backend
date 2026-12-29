"""Neon/PostgreSQL pgvector index for Orbit memory and uploaded-file RAG."""

from __future__ import annotations

import json
import logging
from typing import Any, Iterable, Optional

logger = logging.getLogger("orbit.pgvector")


class PgVectorStore:
    """Stores embeddings in Neon; Postgres remains the source of truth.

    Embeddings use Orbit's configured OpenAI-compatible embedding provider pool.
    When no embedding provider is configured, callers can fall back to lexical
    retrieval without blocking chat or file uploads.
    """

    def __init__(self, database: Any):
        self.database = database
        self._embedder = None
        self._embedding_init_attempted = False
        self._schema_ready = False

    def ensure_schema(self) -> None:
        if self._schema_ready:
            return
        with self.database.connection() as conn:
            conn.execute("CREATE EXTENSION IF NOT EXISTS vector")
            conn.execute("""
                CREATE TABLE IF NOT EXISTS orbit_vector_records (
                    id TEXT PRIMARY KEY,
                    user_id TEXT NOT NULL DEFAULT '',
                    namespace TEXT[] NOT NULL DEFAULT ARRAY[]::TEXT[],
                    record_type TEXT NOT NULL,
                    source_id TEXT NOT NULL,
                    chunk_index INTEGER,
                    content TEXT NOT NULL,
                    metadata JSONB NOT NULL DEFAULT '{}'::jsonb,
                    embedding vector(384) NOT NULL,
                    created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
                    UNIQUE (record_type, source_id, chunk_index)
                )
            """)
            conn.execute("CREATE INDEX IF NOT EXISTS idx_orbit_vector_namespace ON orbit_vector_records USING GIN(namespace)")
            conn.execute("CREATE INDEX IF NOT EXISTS idx_orbit_vector_source ON orbit_vector_records(record_type, source_id)")
            conn.execute("CREATE INDEX IF NOT EXISTS idx_orbit_vector_user ON orbit_vector_records(user_id, record_type)")
        self._schema_ready = True

    @property
    def embedder(self):
        if self._embedding_init_attempted:
            return self._embedder
        self._embedding_init_attempted = True
        try:
            from fastembed import TextEmbedding
            self._embedder = TextEmbedding(model_name="sentence-transformers/all-MiniLM-L6-v2")
        except Exception as exc:
            logger.warning("Local FastEmbed model unavailable; lexical RAG fallback active: %s", exc)
        return self._embedder

    def embed(self, text: str) -> Optional[list[float]]:
        embedder = self.embedder
        if embedder is None or not text.strip():
            return None
        try:
            vectors = list(embedder.embed([text]))
            return [float(v) for v in vectors[0].tolist()] if vectors else None
        except Exception:
            logger.exception("Local embedding failed")
            return None

    @staticmethod
    def _vector_literal(vector: Iterable[float]) -> str:
        return "[" + ",".join(str(float(v)) for v in vector) + "]"

    def upsert(
        self, *, record_id: str, user_id: str, namespace: Iterable[str],
        record_type: str, source_id: str, content: str,
        chunk_index: Optional[int] = None, metadata: Optional[dict] = None,
    ) -> bool:
        vector = self.embed(content)
        if vector is None:
            return False
        self.ensure_schema()
        with self.database.connection() as conn:
            conn.execute("""
                INSERT INTO orbit_vector_records
                    (id,user_id,namespace,record_type,source_id,chunk_index,content,metadata,embedding)
                VALUES (%s,%s,%s,%s,%s,%s,%s,%s::jsonb,%s::vector)
                ON CONFLICT (record_type,source_id,chunk_index) DO UPDATE SET
                    user_id=EXCLUDED.user_id, namespace=EXCLUDED.namespace,
                    content=EXCLUDED.content, metadata=EXCLUDED.metadata,
                    embedding=EXCLUDED.embedding, created_at=now()
            """, (record_id, str(user_id or ""), list(namespace or []), record_type,
                  source_id, chunk_index, content, json.dumps(metadata or {}),
                  self._vector_literal(vector)))
        return True

    def upsert_many(self, records: list[dict]) -> int:
        if not records:
            return 0
        embedder = self.embedder
        if embedder is None:
            return 0
        try:
            vectors = list(embedder.embed([str(item["content"]) for item in records]))
        except Exception:
            logger.exception("Batch embedding failed")
            return 0
        if len(vectors) != len(records):
            logger.error("Embedding batch returned %s vectors for %s records", len(vectors), len(records))
            return 0
        self.ensure_schema()
        with self.database.connection() as conn:
            for item, vector in zip(records, vectors):
                conn.execute("""
                    INSERT INTO orbit_vector_records
                        (id,user_id,namespace,record_type,source_id,chunk_index,content,metadata,embedding)
                    VALUES (%s,%s,%s,%s,%s,%s,%s,%s::jsonb,%s::vector)
                    ON CONFLICT (record_type,source_id,chunk_index) DO UPDATE SET
                        user_id=EXCLUDED.user_id, namespace=EXCLUDED.namespace,
                        content=EXCLUDED.content, metadata=EXCLUDED.metadata,
                        embedding=EXCLUDED.embedding, created_at=now()
                """, (item["record_id"], str(item.get("user_id") or ""),
                      list(item.get("namespace") or []), item["record_type"],
                      item["source_id"], item.get("chunk_index"), item["content"],
                      json.dumps(item.get("metadata") or {}),
                      self._vector_literal(vector.tolist())))
        return len(records)

    def search(
        self, *, query: str, record_type: str, limit: int = 8,
        user_id: Optional[str] = None, namespace_prefix: Optional[Iterable[str]] = None,
        source_id: Optional[str] = None,
    ) -> list[dict]:
        vector = self.embed(query)
        if vector is None:
            return []
        self.ensure_schema()
        conditions = ["record_type=%s"]
        params: list[Any] = [record_type, self._vector_literal(vector)]
        if user_id is not None:
            conditions.append("user_id=%s")
            params.append(str(user_id))
        if namespace_prefix:
            prefix = list(namespace_prefix)
            conditions.append("namespace[1:cardinality(%s::text[])]=%s::text[]")
            params.extend([prefix, prefix])
        if source_id is not None:
            conditions.append("source_id=%s")
            params.append(str(source_id))
        params.append(max(1, min(int(limit), 50)))
        with self.database.connection() as conn:
            rows = conn.execute(f"""
                SELECT id,user_id,namespace,record_type,source_id,chunk_index,content,metadata,
                       1-(embedding <=> %s::vector) AS similarity
                FROM orbit_vector_records WHERE {' AND '.join(conditions)}
                ORDER BY embedding <=> %s::vector LIMIT %s
            """, [params[1], *params[:1], *params[2:-1], params[1], params[-1]]).fetchall()
        return [dict(row) for row in rows]

    def delete(self, *, record_type: str, source_id: str, user_id: Optional[str] = None) -> int:
        self.ensure_schema()
        conditions = ["record_type=%s", "source_id=%s"]
        params: list[Any] = [record_type, str(source_id)]
        if user_id is not None:
            conditions.append("user_id=%s")
            params.append(str(user_id))
        with self.database.connection() as conn:
            cur = conn.execute(f"DELETE FROM orbit_vector_records WHERE {' AND '.join(conditions)}", params)
            return cur.rowcount
