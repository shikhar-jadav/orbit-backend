"""Python-native persistent and in-memory long-term memory for Orbit."""

from __future__ import annotations

import asyncio
import contextvars
import copy
import json
import logging
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from threading import Lock
from typing import Any, Dict, List, Optional, Tuple
from uuid import uuid4

import psycopg
from psycopg.rows import dict_row

from database import PostgresDatabase

logger = logging.getLogger("orbit.memory_store")

active_user_id_var: contextvars.ContextVar[Optional[str]] = contextvars.ContextVar(
    "active_user_id", default=None
)
active_memory_store_var: contextvars.ContextVar[Optional[Any]] = contextvars.ContextVar(
    "active_memory_store", default=None
)
active_bot_id_var: contextvars.ContextVar[Optional[str]] = contextvars.ContextVar(
    "active_bot_id", default=None
)


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


@dataclass
class MemoryItem:
    namespace: Tuple[str, ...]
    key: str
    value: Any
    created_at: datetime
    updated_at: datetime


class MemoryStoreManager:
    """PostgreSQL-backed memory with a small in-memory fallback and optional Qdrant search."""

    def __init__(
        self,
        database: Optional[PostgresDatabase] = None,
        *,
        index_config: Optional[Any] = None,
    ):
        self.database = database
        self.index_config = index_config
        self.store = self
        self._dedicated_conn: Optional[psycopg.Connection] = None
        self._is_postgres = False
        self._memory: Dict[Tuple[Tuple[str, ...], str], MemoryItem] = {}
        self._memory_lock = Lock()

        self._qdrant_vector = None
        self._qdrant_init_attempted = False
        self._qdrant_init_lock = Lock()
        self._agent_context_cache: Dict[str, Tuple[float, Dict[str, Any]]] = {}
        self._agent_context_cache_lock = Lock()

        if database is not None:
            self._init_postgres(database)

    @property
    def qdrant_vector(self):
        return self.initialize_qdrant()

    @qdrant_vector.setter
    def qdrant_vector(self, value):
        self._qdrant_vector = value
        self._qdrant_init_attempted = True

    def initialize_qdrant(self):
        """Connect to Qdrant lazily so remote startup does not delay API readiness."""
        if self._qdrant_init_attempted:
            return self._qdrant_vector
        with self._qdrant_init_lock:
            if self._qdrant_init_attempted:
                return self._qdrant_vector
            self._qdrant_init_attempted = True
            try:
                from qdrant_vector import QdrantVectorStore

                vector_store = QdrantVectorStore()
                self._qdrant_vector = vector_store if vector_store.is_ready else None
                if self._qdrant_vector is not None:
                    logger.info(
                        "Connected to Qdrant Cloud vector store (%s).",
                        self._qdrant_vector.collection_name,
                    )
            except Exception as exc:
                logger.warning("Qdrant unavailable; using PostgreSQL/keyword memory search: %s", exc)
                self._qdrant_vector = None
        return self._qdrant_vector

    def _init_postgres(self, database: PostgresDatabase) -> None:
        """Create Orbit's own memory table and migrate records from previous store tables."""
        try:
            self._dedicated_conn = database.connect(autocommit=True, row_factory=dict_row)
            self._dedicated_conn.execute(
                """
                CREATE TABLE IF NOT EXISTS orbit_memory_items (
                    namespace TEXT[] NOT NULL,
                    key TEXT NOT NULL,
                    value JSONB NOT NULL,
                    created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
                    updated_at TIMESTAMPTZ NOT NULL DEFAULT now(),
                    PRIMARY KEY (namespace, key)
                )
                """
            )
            self._dedicated_conn.execute(
                """
                CREATE INDEX IF NOT EXISTS idx_orbit_memory_items_namespace
                ON orbit_memory_items USING GIN (namespace)
                """
            )
            self._is_postgres = True
            self._migrate_previous_store_tables()
            logger.info("Initialized Orbit's native PostgreSQL memory store.")
        except Exception as exc:
            logger.exception("Native PostgreSQL memory initialization failed; using in-memory fallback: %s", exc)
            if self._dedicated_conn is not None:
                try:
                    self._dedicated_conn.close()
                except Exception:
                    pass
                self._dedicated_conn = None
            self._is_postgres = False

    def _insert_migrated_memory(self, namespace: Tuple[str, ...], key: str, value: Any) -> None:
        if self._dedicated_conn is None:
            return
        now = datetime.now(timezone.utc)
        self._dedicated_conn.execute(
            """
            INSERT INTO orbit_memory_items (namespace, key, value, created_at, updated_at)
            VALUES (%s, %s, %s::jsonb, %s, %s)
            ON CONFLICT (namespace, key) DO NOTHING
            """,
            (list(namespace), str(key), json.dumps(value, ensure_ascii=False, default=str), now, now),
        )

    def _migrate_previous_store_tables(self) -> None:
        """Copy previous store-table and legacy memory_store rows into Orbit's table."""
        connection = self._dedicated_conn
        if connection is None:
            return

        try:
            columns = {
                row["column_name"]
                for row in connection.execute(
                    """
                    SELECT column_name
                    FROM information_schema.columns
                    WHERE table_schema = current_schema() AND table_name = 'store'
                    """
                ).fetchall()
            }
            if {"prefix", "key", "value"}.issubset(columns):
                rows = connection.execute("SELECT prefix, key, value FROM store").fetchall()
                for row in rows:
                    namespace = row.get("prefix") or []
                    if isinstance(namespace, str):
                        try:
                            namespace = json.loads(namespace)
                        except (TypeError, ValueError):
                            namespace = [namespace]
                    value = row.get("value")
                    if isinstance(value, str):
                        try:
                            value = json.loads(value)
                        except (TypeError, ValueError):
                            value = {"content": value}
                    if isinstance(namespace, (list, tuple)) and isinstance(value, (dict, list, str, int, float, bool)):
                        self._insert_migrated_memory(tuple(str(part) for part in namespace), str(row["key"]), value)
        except Exception as exc:
            logger.warning("Previous store table migration skipped: %s", exc)

        try:
            legacy_columns = {
                row["column_name"]
                for row in connection.execute(
                    """
                    SELECT column_name
                    FROM information_schema.columns
                    WHERE table_schema = current_schema() AND table_name = 'memory_store'
                    """
                ).fetchall()
            }
            if {"namespace", "key", "value"}.issubset(legacy_columns):
                rows = connection.execute("SELECT namespace, key, value FROM memory_store").fetchall()
                for row in rows:
                    try:
                        namespace = row["namespace"]
                        if isinstance(namespace, str):
                            namespace = json.loads(namespace)
                        value = row["value"]
                        if isinstance(value, str):
                            value = json.loads(value)
                        if isinstance(namespace, (list, tuple)) and isinstance(value, dict):
                            self._insert_migrated_memory(tuple(str(part) for part in namespace), str(row["key"]), value)
                    except Exception:
                        continue
        except Exception as exc:
            logger.debug("Legacy memory_store migration skipped: %s", exc)

    def close(self) -> None:
        if self._dedicated_conn is not None:
            try:
                self._dedicated_conn.close()
            except Exception:
                pass
            self._dedicated_conn = None

    @staticmethod
    def _normalize_namespace(namespace: Tuple[str, ...]) -> Tuple[str, ...]:
        return tuple(str(part) for part in namespace)

    @staticmethod
    def _item_from_row(row: Dict[str, Any]) -> MemoryItem:
        created = row.get("created_at") or datetime.now(timezone.utc)
        updated = row.get("updated_at") or created
        if isinstance(created, str):
            created = datetime.fromisoformat(created)
        if isinstance(updated, str):
            updated = datetime.fromisoformat(updated)
        return MemoryItem(
            namespace=tuple(row.get("namespace") or ()),
            key=str(row["key"]),
            value=row.get("value"),
            created_at=created,
            updated_at=updated,
        )

    def put(
        self,
        namespace: Tuple[str, ...],
        key: str,
        value: Dict[str, Any],
        index: Optional[Any] = None,
    ) -> None:
        namespace = self._normalize_namespace(namespace)
        memory_key = str(key)
        now = datetime.now(timezone.utc)
        if self._is_postgres and self._dedicated_conn is not None:
            self._dedicated_conn.execute(
                """
                INSERT INTO orbit_memory_items (namespace, key, value, created_at, updated_at)
                VALUES (%s, %s, %s::jsonb, %s, %s)
                ON CONFLICT (namespace, key) DO UPDATE
                SET value = EXCLUDED.value, updated_at = EXCLUDED.updated_at
                """,
                (list(namespace), memory_key, json.dumps(value, ensure_ascii=False, default=str), now, now),
            )
        else:
            with self._memory_lock:
                existing = self._memory.get((namespace, memory_key))
                self._memory[(namespace, memory_key)] = MemoryItem(
                    namespace=namespace,
                    key=memory_key,
                    value=copy.deepcopy(value),
                    created_at=existing.created_at if existing else now,
                    updated_at=now,
                )
        self._invalidate_agent_context_cache(namespace)
        try:
            vector = self.qdrant_vector
            if vector and vector.supports_semantic_search and value:
                mem_type = namespace[1] if len(namespace) > 1 else "fact"
                text_value = (
                    value.get("fact")
                    or value.get("rule")
                    or value.get("task")
                    or value.get("content")
                    or value.get("solution_steps")
                    or value.get("value")
                    or json.dumps(value, ensure_ascii=False)
                ) if isinstance(value, dict) else str(value)
                if text_value:
                    vector.upsert_memory(
                        key=memory_key,
                        text=str(text_value),
                        user_id=namespace[0] if namespace else "default_user",
                        namespace=namespace,
                        memory_type=mem_type,
                        category=value.get("category", "general") if isinstance(value, dict) else "general",
                        extra_metadata=value if isinstance(value, dict) else {},
                    )
        except Exception as exc:
            logger.debug("Qdrant sync put skipped: %s", exc)

    def get_item(self, namespace: Tuple[str, ...], key: str) -> Optional[MemoryItem]:
        namespace = self._normalize_namespace(namespace)
        if self._is_postgres and self._dedicated_conn is not None:
            row = self._dedicated_conn.execute(
                "SELECT namespace, key, value, created_at, updated_at FROM orbit_memory_items WHERE namespace = %s AND key = %s",
                (list(namespace), str(key)),
            ).fetchone()
            return self._item_from_row(row) if row else None
        with self._memory_lock:
            item = self._memory.get((namespace, str(key)))
            return copy.deepcopy(item) if item else None

    def get(self, namespace: Tuple[str, ...], key: str) -> Optional[Dict[str, Any]]:
        item = self.get_item(namespace, key)
        return item.value if item else None

    def delete(self, namespace: Tuple[str, ...], key: str) -> None:
        namespace = self._normalize_namespace(namespace)
        if self._is_postgres and self._dedicated_conn is not None:
            self._dedicated_conn.execute(
                "DELETE FROM orbit_memory_items WHERE namespace = %s AND key = %s",
                (list(namespace), str(key)),
            )
        else:
            with self._memory_lock:
                self._memory.pop((namespace, str(key)), None)
        self._invalidate_agent_context_cache(namespace)
        try:
            vector = self.qdrant_vector
            if vector and vector.is_ready:
                vector.delete_memory(str(key), namespace[0] if namespace else "default_user", namespace)
        except Exception as exc:
            logger.debug("Qdrant sync delete skipped: %s", exc)

    def delete_namespace_prefix(self, namespace_prefix: Tuple[str, ...]) -> int:
        """Delete all memory items beneath a namespace prefix, including vector copies."""
        prefix = self._normalize_namespace(namespace_prefix)
        if not prefix:
            raise ValueError("A non-empty memory namespace prefix is required.")

        if self._is_postgres and self._dedicated_conn is not None:
            rows = self._dedicated_conn.execute(
                """SELECT namespace, key FROM orbit_memory_items
                   WHERE namespace[1:cardinality(%s::text[])] = %s::text[]""",
                (list(prefix), list(prefix)),
            ).fetchall()
            self._dedicated_conn.execute(
                """DELETE FROM orbit_memory_items
                   WHERE namespace[1:cardinality(%s::text[])] = %s::text[]""",
                (list(prefix), list(prefix)),
            )
            items = [(tuple(row["namespace"] or ()), str(row["key"])) for row in rows]
        else:
            with self._memory_lock:
                items = [
                    (namespace, key)
                    for namespace, key in self._memory
                    if namespace[:len(prefix)] == prefix
                ]
                for namespace, key in items:
                    self._memory.pop((namespace, key), None)

        with self._agent_context_cache_lock:
            for namespace, _ in items:
                if namespace:
                    self._agent_context_cache.pop(namespace[0], None)

        vector = self._qdrant_vector
        if vector and getattr(vector, "is_ready", False):
            for namespace, key in items:
                try:
                    vector.delete_memory(key, namespace[0] if namespace else "default_user", namespace)
                except Exception as exc:
                    logger.warning("Could not remove deleted Bot memory %s from Qdrant: %s", key, exc)
        return len(items)

    @staticmethod
    def _value_matches_filter(value: Any, filter_data: Dict[str, Any]) -> bool:
        if not isinstance(value, dict):
            return False
        return all(value.get(key) == expected for key, expected in filter_data.items())

    def search(
        self,
        namespace_prefix: Tuple[str, ...],
        query: Optional[str] = None,
        filter: Optional[Dict[str, Any]] = None,
        limit: int = 10,
        offset: int = 0,
    ) -> List[MemoryItem]:
        namespace_prefix = self._normalize_namespace(namespace_prefix)
        safe_limit = max(1, min(int(limit), 500))
        safe_offset = max(0, int(offset))

        if query:
            try:
                vector = self.qdrant_vector
                if vector and vector.supports_semantic_search:
                    hits = vector.search_memories(
                        query=query,
                        user_id=namespace_prefix[0] if namespace_prefix else None,
                        namespace=namespace_prefix,
                        memory_type=namespace_prefix[1] if len(namespace_prefix) > 1 else None,
                        limit=safe_limit,
                    )
                    matched = []
                    for hit in hits or []:
                        hit_key = hit.get("key")
                        item = self.get_item(namespace_prefix, str(hit_key)) if hit_key else None
                        if item:
                            matched.append(item)
                    if matched:
                        return matched[:safe_limit]
            except Exception as exc:
                logger.warning("Qdrant search fallback: %s", exc)

        if self._is_postgres and self._dedicated_conn is not None:
            conditions = []
            params: List[Any] = []
            if namespace_prefix:
                conditions.append("namespace[1:cardinality(%s::text[])] = %s::text[]")
                params.extend([list(namespace_prefix), list(namespace_prefix)])
            if filter:
                conditions.append("value @> %s::jsonb")
                params.append(json.dumps(filter, ensure_ascii=False))
            if query:
                terms = [term for term in query.lower().split() if len(term) > 1]
                patterns = [f"%{query.strip()}%"] + [f"%{term}%" for term in terms]
                conditions.append("(" + " OR ".join("value::text ILIKE %s" for _ in patterns) + ")")
                params.extend(patterns)
            where_sql = " WHERE " + " AND ".join(conditions) if conditions else ""
            params.extend([safe_limit, safe_offset])
            rows = self._dedicated_conn.execute(
                f"""
                SELECT namespace, key, value, created_at, updated_at
                FROM orbit_memory_items
                {where_sql}
                ORDER BY updated_at DESC
                LIMIT %s OFFSET %s
                """,
                params,
            ).fetchall()
            return [self._item_from_row(row) for row in rows]

        with self._memory_lock:
            items = [
                copy.deepcopy(item)
                for (namespace, _), item in self._memory.items()
                if namespace[:len(namespace_prefix)] == namespace_prefix
            ]
        if filter:
            items = [item for item in items if self._value_matches_filter(item.value, filter)]
        if query:
            q_lower = query.lower().strip()
            tokens = [token for token in q_lower.split() if len(token) > 1]
            items = [
                item for item in items
                if q_lower in json.dumps(item.value, ensure_ascii=False, default=str).lower()
                or any(token in json.dumps(item.value, ensure_ascii=False, default=str).lower() for token in tokens)
            ]
        items.sort(key=lambda item: item.updated_at, reverse=True)
        return items[safe_offset:safe_offset + safe_limit]

    def list_namespaces(
        self,
        prefix: Optional[Tuple[str, ...]] = None,
        max_depth: Optional[int] = None,
    ) -> List[Tuple[str, ...]]:
        normalized = self._normalize_namespace(prefix or ())
        if self._is_postgres and self._dedicated_conn is not None:
            rows = self._dedicated_conn.execute(
                "SELECT DISTINCT namespace FROM orbit_memory_items"
            ).fetchall()
            namespaces = [tuple(row["namespace"]) for row in rows]
        else:
            with self._memory_lock:
                namespaces = list({ns for ns, _ in self._memory})
        results = [
            ns for ns in namespaces
            if ns[:len(normalized)] == normalized
            and (max_depth is None or len(ns) <= max_depth)
        ]
        return sorted(results)

    async def aput(self, namespace: Tuple[str, ...], key: str, value: Dict[str, Any], index: Optional[Any] = None) -> None:
        await asyncio.to_thread(self.put, namespace, key, value, index)

    async def aget(self, namespace: Tuple[str, ...], key: str) -> Optional[Dict[str, Any]]:
        return await asyncio.to_thread(self.get, namespace, key)

    async def adelete(self, namespace: Tuple[str, ...], key: str) -> None:
        await asyncio.to_thread(self.delete, namespace, key)

    async def asearch(
        self,
        namespace_prefix: Tuple[str, ...],
        *,
        query: Optional[str] = None,
        filter: Optional[Dict[str, Any]] = None,
        limit: int = 10,
        offset: int = 0,
    ) -> List[MemoryItem]:
        return await asyncio.to_thread(self.search, namespace_prefix, query, filter, limit, offset)

    async def alist_namespaces(
        self,
        *,
        prefix: Optional[Tuple[str, ...]] = None,
        suffix: Optional[Tuple[str, ...]] = None,
        max_depth: Optional[int] = None,
        limit: int = 100,
        offset: int = 0,
    ) -> List[Tuple[str, ...]]:
        namespaces = await asyncio.to_thread(self.list_namespaces, prefix, max_depth)
        if suffix:
            normalized_suffix = self._normalize_namespace(suffix)
            namespaces = [ns for ns in namespaces if ns[-len(normalized_suffix):] == normalized_suffix]
        return namespaces[max(0, offset):max(0, offset) + max(1, min(limit, 500))]

    def get_user_memories(self, user_id: str, limit: int = 20) -> List[Dict[str, Any]]:
        items = self.search((user_id, "memories"), limit=limit)
        return [
            {
                "key": item.key,
                "value": item.value,
                "namespace": list(item.namespace),
                "created_at": item.created_at.isoformat(),
                "updated_at": item.updated_at.isoformat(),
            }
            for item in items
        ]

    def save_user_memory(self, user_id: str, memory_data: Dict[str, Any], key: Optional[str] = None) -> str:
        memory_key = key or str(uuid4())
        self.put((user_id, "memories"), memory_key, memory_data)
        return memory_key

    def delete_user_memory(self, user_id: str, key: str) -> None:
        self.delete((user_id, "memories"), key)

    def get_user_preferences(self, user_id: str) -> Dict[str, Any]:
        return {item.key: item.value for item in self.search((user_id, "preferences"), limit=100)}

    def save_user_preference(self, user_id: str, pref_key: str, pref_value: Any) -> None:
        self.put((user_id, "preferences"), pref_key, {"value": pref_value})

    def get_shared_knowledge(self, topic: str, limit: int = 10) -> List[MemoryItem]:
        return self.search(("shared", topic), limit=limit)

    def save_shared_knowledge(self, topic: str, data: Dict[str, Any], key: Optional[str] = None) -> str:
        knowledge_key = key or str(uuid4())
        self.put(("shared", topic), knowledge_key, data)
        return knowledge_key

    def save_user_instruction(
        self, user_id: str, rule: str, category: str = "general", key: Optional[str] = None
    ) -> str:
        rule_key = key or f"rule_{uuid4().hex[:8]}"
        self.put(
            (user_id, "instructions"),
            rule_key,
            {"rule": rule, "category": category, "updated_at": _utc_now()},
        )
        return rule_key

    def get_agent_context(self, user_id: str, ttl_seconds: float = 30.0) -> Dict[str, Any]:
        now = time.monotonic()
        with self._agent_context_cache_lock:
            cached = self._agent_context_cache.get(user_id)
            if cached and now < cached[0]:
                return copy.deepcopy(cached[1])
        context = {
            "memories": self.get_user_memories(user_id, limit=10),
            "preferences": self.get_user_preferences(user_id),
            "instructions": self.get_user_instructions(user_id, limit=20),
        }
        with self._agent_context_cache_lock:
            self._agent_context_cache[user_id] = (time.monotonic() + ttl_seconds, context)
        return copy.deepcopy(context)

    def _invalidate_agent_context_cache(self, namespace: Tuple[str, ...]) -> None:
        if len(namespace) >= 2 and namespace[1] in {"memories", "preferences", "instructions"}:
            with self._agent_context_cache_lock:
                self._agent_context_cache.pop(namespace[0], None)

    def get_user_instructions(self, user_id: str, limit: int = 50) -> List[Dict[str, Any]]:
        items = self.search((user_id, "instructions"), limit=limit)
        return [
            {
                "key": item.key,
                "rule": item.value.get("rule", "") if isinstance(item.value, dict) else str(item.value),
                "category": item.value.get("category", "general") if isinstance(item.value, dict) else "general",
                "namespace": list(item.namespace),
                "created_at": item.created_at.isoformat(),
                "updated_at": item.updated_at.isoformat(),
            }
            for item in items
        ]

    def delete_user_instruction(self, user_id: str, key: str) -> None:
        self.delete((user_id, "instructions"), key)

    def save_episode(
        self,
        user_id: str,
        task: str,
        solution_steps: Any,
        outcome: str = "success",
        tools_used: Optional[List[str]] = None,
        key: Optional[str] = None,
    ) -> str:
        episode_key = key or f"ep_{uuid4().hex[:8]}"
        self.put(
            (user_id, "episodes"),
            episode_key,
            {
                "task": task,
                "solution_steps": solution_steps,
                "outcome": outcome,
                "tools_used": tools_used or [],
                "saved_at": _utc_now(),
            },
        )
        return episode_key

    def get_relevant_episodes(self, user_id: str, query: str = "", limit: int = 3) -> List[Dict[str, Any]]:
        items = self.search((user_id, "episodes"), query=query or None, limit=limit)
        return [
            {
                "key": item.key,
                "value": item.value,
                "namespace": list(item.namespace),
                "created_at": item.created_at.isoformat(),
                "updated_at": item.updated_at.isoformat(),
            }
            for item in items
        ]

    def delete_episode(self, user_id: str, key: str) -> None:
        self.delete((user_id, "episodes"), key)

    def update_memory_item(
        self, namespace: Tuple[str, ...], key: str, patch_data: Dict[str, Any]
    ) -> Dict[str, Any]:
        existing = self.get(namespace, key) or {}
        updated = {**existing, **patch_data, "updated_at": _utc_now()} if isinstance(existing, dict) else patch_data
        self.put(namespace, key, updated)
        return updated


def create_memory_store(database: Optional[PostgresDatabase] = None) -> MemoryStoreManager:
    return MemoryStoreManager(database=database, index_config=None)
