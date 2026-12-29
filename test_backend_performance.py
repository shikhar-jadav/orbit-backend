import asyncio
from unittest.mock import AsyncMock

import httpx

import mcp_client
from memory_store import MemoryStoreManager
from pgvector_store import PgVectorStore


def test_pgvector_semantics_are_skipped_without_fastembed():
    store = object.__new__(PgVectorStore)
    store.database = object()
    store._embedding_init_attempted = True
    store._embedder = None
    store._schema_ready = False

    assert store.embed("hello") is None
    assert store.search(query="hello", record_type="memory") == []
    assert store.upsert(
        record_id="key",
        user_id="user",
        namespace=("user", "memories"),
        record_type="memory",
        source_id="user/memories::key",
        content="hello",
    ) is False
    assert store.upsert_many([]) == 0


def test_agent_context_cache_is_reused_and_invalidated():
    store = MemoryStoreManager(database=None)
    calls = {"memories": 0, "preferences": 0, "instructions": 0}

    def memories(_user_id, limit=10):
        calls["memories"] += 1
        return [{"value": {"fact": "prefers concise answers"}}]

    def preferences(_user_id):
        calls["preferences"] += 1
        return {"tone": {"value": "concise"}}

    def instructions(_user_id, limit=20):
        calls["instructions"] += 1
        return []

    store.get_user_memories = memories
    store.get_user_preferences = preferences
    store.get_user_instructions = instructions

    first = store.get_agent_context("user-1")
    second = store.get_agent_context("user-1")
    assert first == second
    assert calls == {"memories": 1, "preferences": 1, "instructions": 1}

    store.put(("user-1", "memories"), "memory-1", {"fact": "likes tables"})
    store.get_agent_context("user-1")
    assert calls == {"memories": 2, "preferences": 2, "instructions": 2}
