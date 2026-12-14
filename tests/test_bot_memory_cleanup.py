from __future__ import annotations

from datetime import datetime, timezone

from memory_store import MemoryItem, MemoryStoreManager


def test_delete_namespace_prefix_removes_only_matching_bot_memory():
    store = MemoryStoreManager()
    store._qdrant_init_attempted = True
    now = datetime.now(timezone.utc)
    store._memory = {
        (("user-a:bot:bot-a", "memories"), "m1"): MemoryItem(
            ("user-a:bot:bot-a", "memories"), "m1", {"fact": "private"}, now, now
        ),
        (("user-a:bot:bot-a", "preferences"), "p1"): MemoryItem(
            ("user-a:bot:bot-a", "preferences"), "p1", {"value": "dark"}, now, now
        ),
        (("user-a:bot:bot-b", "memories"), "m2"): MemoryItem(
            ("user-a:bot:bot-b", "memories"), "m2", {"fact": "keep"}, now, now
        ),
        (("user-a", "memories"), "m3"): MemoryItem(
            ("user-a", "memories"), "m3", {"fact": "shared"}, now, now
        ),
    }

    deleted = store.delete_namespace_prefix(("user-a:bot:bot-a",))

    assert deleted == 2
    assert set(store._memory) == {
        (("user-a:bot:bot-b", "memories"), "m2"),
        (("user-a", "memories"), "m3"),
    }
