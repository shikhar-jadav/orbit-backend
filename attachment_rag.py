"""Chunked semantic + lexical RAG for large uploaded attachments (PDFs, docs, text)."""

from __future__ import annotations

import logging
import math
import re
import uuid
from collections import Counter
from typing import Any, Dict, List, Optional

logger = logging.getLogger("orbit.attachment_rag")

LARGE_ATTACHMENT_RAG_THRESHOLD_CHARS = 20_000
ATTACHMENTS_COLLECTION_NAME = "orbit_attachments"
_TOKEN_RE = re.compile(r"[a-z0-9]+", re.IGNORECASE)

_ATTACHMENTS_COLLECTION_READY = False


def _tokens(text: str) -> List[str]:
    return _TOKEN_RE.findall((text or "").lower())


def _bm25_rank_indices(query: str, chunks: List[str], limit: int) -> List[int]:
    """Rank chunk indices using BM25 lexical scoring as a zero-dependency fallback."""
    if not chunks:
        return []
    q_tokens = _tokens(query)
    if not q_tokens:
        return list(range(min(limit, len(chunks))))

    doc_tokens = [_tokens(c) for c in chunks]
    avg_len = max(1.0, sum(len(d) for d in doc_tokens) / len(doc_tokens))
    df: Counter[str] = Counter()
    for d in doc_tokens:
        df.update(set(d))

    n_docs = len(doc_tokens)
    k1 = 1.5
    b = 0.75
    scores = []
    for idx, d in enumerate(doc_tokens):
        if not d:
            continue
        counts = Counter(d)
        dl = len(d)
        score = 0.0
        for tok in q_tokens:
            tf = counts.get(tok, 0)
            if not tf:
                continue
            idf = math.log(1.0 + (n_docs - df.get(tok, 0) + 0.5) / (df.get(tok, 0) + 0.5))
            denom = tf + k1 * (1.0 - b + b * (dl / avg_len))
            score += idf * (tf * (k1 + 1.0) / denom)
        if score > 0:
            scores.append((score, idx))

    scores.sort(key=lambda item: (item[0], -item[1]), reverse=True)
    selected = [idx for _, idx in scores[:limit]]
    if not selected:
        return list(range(min(limit, len(chunks))))
    return selected


def index_attachment_chunks(
    *, thread_id: str, attachment_id: str, user_id: str, filename: str,
    chunks: List[str], database: Any = None,
) -> int:
    """Index attachment chunks in Neon pgvector. Returns indexed chunk count."""
    if not chunks or database is None:
        return 0
    try:
        from pgvector_store import PgVectorStore
        store = PgVectorStore(database)
        records = []
        for idx, chunk_text in enumerate(chunks):
            records.append({
                "record_id": f"attachment:{thread_id}:{attachment_id}:{idx}",
                "user_id": str(user_id),
                "namespace": [str(user_id), "attachment", str(thread_id), str(attachment_id)],
                "record_type": "attachment",
                "source_id": f"{thread_id}:{attachment_id}",
                "chunk_index": idx,
                "content": chunk_text,
                "metadata": {"filename": str(filename), "total_chunks": len(chunks)},
            })
        return store.upsert_many(records)
    except Exception as exc:
        logger.warning("Failed to index attachment chunks for %s: %s", filename, exc)
        return 0


def retrieve_relevant_chunks(
    *,
    query: str,
    filename: str,
    chunks: List[str],
    thread_id: Optional[str] = None,
    attachment_id: Optional[str] = None,
    limit: int = 8,
    max_chars: int = 24_000,
    database: Any = None,
) -> str:
    """Retrieve relevant chunks from Neon pgvector, with BM25 lexical fallback."""
    if not chunks:
        return ""

    selected_indices: List[int] = []
    used_semantic = False

    if thread_id and attachment_id and query.strip() and database is not None:
        try:
            from pgvector_store import PgVectorStore
            hits = PgVectorStore(database).search(
                query=query, record_type="attachment", source_id=f"{thread_id}:{attachment_id}",
                limit=limit,
            )
            for hit in hits:
                idx = hit.get("chunk_index")
                if isinstance(idx, int) and 0 <= idx < len(chunks) and idx not in selected_indices:
                    selected_indices.append(idx)
            used_semantic = bool(selected_indices)
        except Exception as exc:
            logger.warning("Attachment pgvector retrieval failed, using BM25: %s", exc)


    if not selected_indices:
        selected_indices = _bm25_rank_indices(query, chunks, limit=limit)

    # Always include chunk 0 for document header/context, and sort in reading order
    if 0 not in selected_indices:
        selected_indices.insert(0, 0)
    ordered_indices = sorted(set(selected_indices[:limit]))

    mode_label = "semantic RAG" if used_semantic else "lexical RAG"
    parts: List[str] = [
        f"Attached document: {filename} ({len(chunks)} chunks total; showing {len(ordered_indices)} via {mode_label})"
    ]
    used_chars = len(parts[0])
    for idx in ordered_indices:
        block = f"[Chunk {idx + 1}/{len(chunks)}]\n{chunks[idx]}"
        if used_chars + len(block) + 2 > max_chars:
            remaining = max_chars - used_chars - 2
            if remaining > 200:
                parts.append(block[:remaining])
            break
        parts.append(block)
        used_chars += len(block) + 2

    return "\n\n".join(parts)



def delete_attachment_chunks(
    *, thread_id: str, attachment_id: str, qdrant_store: Optional[Any] = None
) -> bool:
    """Remove all semantic chunks belonging to one uploaded attachment."""
    if not _ensure_attachments_collection(qdrant_store):
        return False
    try:
        from qdrant_client import models

        qdrant_store.client.delete(
            collection_name=ATTACHMENTS_COLLECTION_NAME,
            points_selector=models.FilterSelector(
                filter=models.Filter(
                    must=[
                        models.FieldCondition(
                            key="thread_id",
                            match=models.MatchValue(value=str(thread_id)),
                        ),
                        models.FieldCondition(
                            key="attachment_id",
                            match=models.MatchValue(value=str(attachment_id)),
                        ),
                    ]
                )
            ),
            wait=True,
        )
        return True
    except Exception as exc:
        logger.warning(
            "[AttachmentRAG] Failed to delete chunks for attachment %s: %s",
            attachment_id,
            exc,
        )
        return False
