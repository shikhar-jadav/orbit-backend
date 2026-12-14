"""Persistent per-user named bot profiles and bot-owned chat threads."""
from __future__ import annotations

import secrets
import json
from datetime import datetime, timezone
from typing import Any, Optional
from uuid import uuid4

from database import PostgresDatabase


class BotStore:
    def __init__(self, database: PostgresDatabase):
        self.database = database

    @staticmethod
    def _profile(row: Any) -> Optional[dict[str, Any]]:
        return dict(row) if row else None

    def create_bot(self, user_id: str, name: str, instructions: str, *,
                   description: str = "", personality: str = "", capabilities: Optional[dict[str, Any]] = None) -> dict[str, Any]:
        bot_id = f"bot_{uuid4().hex}"
        now = datetime.now(timezone.utc)
        with self.database.connection() as connection:
            row = connection.execute(
                """INSERT INTO bots
                       (id, user_id, name, instructions, description, personality, capabilities, created_at, updated_at)
                   VALUES (%s, %s, %s, %s, %s, %s, %s::jsonb, %s, %s)
                   RETURNING id, user_id, name, instructions, description, personality, capabilities, created_at, updated_at""",
                (bot_id, user_id, name.strip(), instructions.strip(),
                 description.strip(), personality.strip(), json.dumps(capabilities or {}), now, now),
            ).fetchone()
            if row is None:
                raise RuntimeError("Bot creation did not return the inserted profile.")
            connection.execute(
                """INSERT INTO user_bot_settings (user_id, primary_bot_id)
                   VALUES (%s, %s)
                   ON CONFLICT (user_id) DO UPDATE
                   SET primary_bot_id = EXCLUDED.primary_bot_id,
                       updated_at = NOW()
                   WHERE user_bot_settings.primary_bot_id IS NULL""",
                (user_id, bot_id),
            )
            # Create the permanent DM in the same transaction as the Bot
            # profile. A failed thread insert rolls back the entire creation.
            while True:
                thread_id = str(secrets.randbelow(900_000_000_000) + 100_000_000_000)
                inserted_thread = connection.execute(
                    """INSERT INTO threads (thread_id, title, created_at, updated_at, user_id)
                       VALUES (%s, %s, %s, %s, %s)
                       ON CONFLICT (thread_id) DO NOTHING RETURNING thread_id""",
                    (thread_id, name.strip(), now, now, user_id),
                ).fetchone()
                if inserted_thread:
                    break
            connection.execute(
                """INSERT INTO bot_threads (thread_id, bot_id, user_id, created_at, is_primary)
                   VALUES (%s, %s, %s, %s, TRUE)""",
                (thread_id, bot_id, user_id, now),
            )
        return dict(row)

    def list_bots(self, user_id: str) -> list[dict[str, Any]]:
        with self.database.connection() as connection:
            rows = connection.execute(
                """SELECT id, user_id, name, instructions, description, personality, capabilities, created_at, updated_at
                   FROM bots WHERE user_id = %s ORDER BY created_at ASC""",
                (user_id,),
            ).fetchall()
        return [dict(row) for row in rows]

    def get_bot(self, user_id: str, bot_id: str) -> Optional[dict[str, Any]]:
        with self.database.connection() as connection:
            row = connection.execute(
                """SELECT id, user_id, name, instructions, description, personality, capabilities, created_at, updated_at
                   FROM bots WHERE user_id = %s AND id = %s""",
                (user_id, bot_id),
            ).fetchone()
        return self._profile(row)

    def update_bot(self, user_id: str, bot_id: str, *, name: Optional[str] = None,
                   instructions: Optional[str] = None, description: Optional[str] = None,
                   personality: Optional[str] = None,
                   capabilities: Optional[dict[str, Any]] = None) -> Optional[dict[str, Any]]:
        if all(value is None for value in (name, instructions, description, personality, capabilities)):
            return self.get_bot(user_id, bot_id)
        with self.database.connection() as connection:
            row = connection.execute(
                """UPDATE bots
                   SET name = COALESCE(%s, name),
                       instructions = COALESCE(%s, instructions),
                       description = COALESCE(%s, description),
                       personality = COALESCE(%s, personality),
                       capabilities = COALESCE(%s::jsonb, capabilities),
                       updated_at = NOW()
                   WHERE user_id = %s AND id = %s
                   RETURNING id, user_id, name, instructions, description, personality, capabilities, created_at, updated_at""",
                (name.strip() if name is not None else None,
                 instructions.strip() if instructions is not None else None,
                 description.strip() if description is not None else None,
                 personality.strip() if personality is not None else None,
                 json.dumps(capabilities) if capabilities is not None else None,
                 user_id, bot_id),
            ).fetchone()
        return self._profile(row)

    def get_bot_cleanup_thread_ids(self, user_id: str, bot_id: str) -> list[str]:
        """Return Bot DMs and groups that become invalid when this Bot is removed."""
        with self.database.connection() as connection:
            rows = connection.execute(
                """SELECT thread_id FROM bot_threads
                   WHERE user_id = %s AND bot_id = %s
                   UNION
                   SELECT member.thread_id
                   FROM bot_group_members member
                   WHERE member.user_id = %s AND member.bot_id = %s
                     AND (
                         SELECT COUNT(*) FROM bot_group_members remaining
                         WHERE remaining.user_id = member.user_id
                           AND remaining.thread_id = member.thread_id
                           AND remaining.bot_id <> %s
                     ) < 2""",
                (user_id, bot_id, user_id, bot_id, bot_id),
            ).fetchall()
        return [str(row["thread_id"]) for row in rows]

    def delete_bot(self, user_id: str, bot_id: str) -> bool:
        """Delete a Bot, its DMs, and invalid groups; repair coordinators atomically."""
        with self.database.connection() as connection:
            bot = connection.execute(
                "SELECT id FROM bots WHERE user_id = %s AND id = %s FOR UPDATE",
                (user_id, bot_id),
            ).fetchone()
            if not bot:
                return False

            dm_rows = connection.execute(
                "SELECT thread_id FROM bot_threads WHERE user_id = %s AND bot_id = %s",
                (user_id, bot_id),
            ).fetchall()
            dm_thread_ids = [str(row["thread_id"]) for row in dm_rows]

            # Deleting the Bot cascades its group-member rows. Preserve valid
            # groups, but choose a remaining participant if it was coordinator.
            connection.execute(
                "DELETE FROM bots WHERE user_id = %s AND id = %s",
                (user_id, bot_id),
            )

            invalid_groups = connection.execute(
                """SELECT bg.thread_id
                   FROM bot_groups bg
                   LEFT JOIN bot_group_members member
                     ON member.thread_id = bg.thread_id AND member.user_id = bg.user_id
                   WHERE bg.user_id = %s
                   GROUP BY bg.thread_id
                   HAVING COUNT(member.bot_id) < 2""",
                (user_id,),
            ).fetchall()
            invalid_group_ids = [str(row["thread_id"]) for row in invalid_groups]

            if invalid_group_ids:
                connection.execute(
                    "DELETE FROM threads WHERE user_id = %s AND thread_id = ANY(%s)",
                    (user_id, invalid_group_ids),
                )
            if dm_thread_ids:
                connection.execute(
                    "DELETE FROM threads WHERE user_id = %s AND thread_id = ANY(%s)",
                    (user_id, dm_thread_ids),
                )

            connection.execute(
                """UPDATE bot_groups bg
                   SET coordinator_bot_id = (
                       SELECT member.bot_id FROM bot_group_members member
                       WHERE member.user_id = bg.user_id
                         AND member.thread_id = bg.thread_id
                       ORDER BY member.position ASC, member.bot_id ASC
                       LIMIT 1
                   ),
                   updated_at = NOW()
                   WHERE bg.user_id = %s
                     AND (bg.coordinator_bot_id IS NULL OR NOT EXISTS (
                         SELECT 1 FROM bot_group_members member
                         WHERE member.user_id = bg.user_id
                           AND member.thread_id = bg.thread_id
                           AND member.bot_id = bg.coordinator_bot_id
                     ))""",
                (user_id,),
            )

            connection.execute(
                """UPDATE user_bot_settings
                   SET primary_bot_id = (
                       SELECT id FROM bots WHERE user_id = %s
                       ORDER BY created_at ASC, id ASC LIMIT 1
                   ),
                   updated_at = NOW()
                   WHERE user_id = %s AND primary_bot_id IS NULL""",
                (user_id, user_id),
            )
            connection.execute(
                """DELETE FROM user_bot_settings
                   WHERE user_id = %s AND primary_bot_id IS NULL
                     AND NOT EXISTS (SELECT 1 FROM bots WHERE user_id = %s)""",
                (user_id, user_id),
            )
        return True

    @staticmethod
    def _thread_summary(connection: Any, user_id: str, bot_id: str, thread_id: str) -> Optional[dict[str, Any]]:
        row = connection.execute(
            """SELECT t.thread_id, t.title, t.created_at, t.updated_at, t.user_id,
                      COALESCE((SELECT LEFT(m.content, 180) FROM messages m
                                WHERE m.thread_id = t.thread_id AND m.role = 'user'
                                ORDER BY m.id DESC LIMIT 1), '') AS preview,
                      (SELECT COUNT(*) FROM messages m
                       WHERE m.thread_id = t.thread_id) AS message_count,
                      bt.bot_id
               FROM bot_threads bt
               JOIN threads t ON t.thread_id = bt.thread_id
               WHERE bt.user_id = %s AND bt.bot_id = %s
                 AND bt.thread_id = %s AND bt.is_primary = TRUE""",
            (user_id, bot_id, thread_id),
        ).fetchone()
        return dict(row) if row else None

    def get_or_create_bot_thread(self, user_id: str, bot_id: str) -> Optional[dict[str, Any]]:
        """Return the one permanent DM for this user/bot pair.

        Locking the owning bot row serializes first-open requests across workers.
        The migration promotes the latest legacy thread to primary; if no thread
        exists yet, this method creates exactly one canonical conversation.
        """
        now = datetime.now(timezone.utc)
        with self.database.connection() as connection:
            bot = connection.execute(
                """SELECT id, name FROM bots
                   WHERE user_id = %s AND id = %s
                   FOR UPDATE""",
                (user_id, bot_id),
            ).fetchone()
            if not bot:
                return None

            primary = connection.execute(
                """SELECT thread_id FROM bot_threads
                   WHERE user_id = %s AND bot_id = %s AND is_primary = TRUE
                   LIMIT 1""",
                (user_id, bot_id),
            ).fetchone()

            if primary:
                thread_id = str(primary["thread_id"])
            else:
                # Defensive legacy adoption for installations where this method
                # runs before the migration has marked an existing conversation.
                legacy = connection.execute(
                    """SELECT bt.thread_id
                       FROM bot_threads bt
                       JOIN threads t ON t.thread_id = bt.thread_id
                       WHERE bt.user_id = %s AND bt.bot_id = %s
                       ORDER BY t.updated_at DESC NULLS LAST,
                                t.created_at ASC, bt.created_at ASC, bt.thread_id ASC
                       LIMIT 1
                       FOR UPDATE OF bt""",
                    (user_id, bot_id),
                ).fetchone()

                if legacy:
                    thread_id = str(legacy["thread_id"])
                    connection.execute(
                        """UPDATE bot_threads SET is_primary = FALSE
                           WHERE user_id = %s AND bot_id = %s AND is_primary = TRUE""",
                        (user_id, bot_id),
                    )
                    connection.execute(
                        """UPDATE bot_threads SET is_primary = TRUE
                           WHERE user_id = %s AND bot_id = %s AND thread_id = %s""",
                        (user_id, bot_id, thread_id),
                    )
                else:
                    while True:
                        thread_id = str(secrets.randbelow(900_000_000_000) + 100_000_000_000)
                        inserted = connection.execute(
                            """INSERT INTO threads (thread_id, title, created_at, updated_at, user_id)
                               VALUES (%s, %s, %s, %s, %s)
                               ON CONFLICT (thread_id) DO NOTHING RETURNING thread_id""",
                            (thread_id, bot["name"], now, now, user_id),
                        ).fetchone()
                        if inserted:
                            break
                    connection.execute(
                        """INSERT INTO bot_threads (thread_id, bot_id, user_id, created_at, is_primary)
                           VALUES (%s, %s, %s, %s, TRUE)""",
                        (thread_id, bot_id, user_id, now),
                    )

            return self._thread_summary(connection, user_id, bot_id, thread_id)

    def create_bot_thread(self, user_id: str, bot_id: str) -> Optional[dict[str, Any]]:
        """Backward-compatible alias: creating a bot thread opens its permanent DM."""
        return self.get_or_create_bot_thread(user_id, bot_id)

    def list_bot_threads(
        self, user_id: str, bot_id: str, *, limit: int = 50, offset: int = 0
    ) -> list[dict[str, Any]]:
        """Expose only the canonical DM; legacy sessions remain archived."""
        if max(0, int(offset)) > 0:
            return []
        thread = self.get_latest_thread(user_id, bot_id)
        return [thread] if thread else []

    def get_latest_thread(self, user_id: str, bot_id: str) -> Optional[dict[str, Any]]:
        """Return the current permanent bot DM, without creating on a GET request."""
        with self.database.connection() as connection:
            row = connection.execute(
                """SELECT t.thread_id, t.title, t.created_at, t.updated_at, t.user_id,
                          COALESCE((SELECT LEFT(m.content, 180) FROM messages m
                                    WHERE m.thread_id = t.thread_id AND m.role = 'user'
                                    ORDER BY m.id DESC LIMIT 1), '') AS preview,
                          (SELECT COUNT(*) FROM messages m
                           WHERE m.thread_id = t.thread_id) AS message_count,
                          bt.bot_id
                   FROM bot_threads bt
                   JOIN threads t ON t.thread_id = bt.thread_id
                   WHERE bt.user_id = %s AND bt.bot_id = %s AND bt.is_primary = TRUE
                   LIMIT 1""",
                (user_id, bot_id),
            ).fetchone()
        return dict(row) if row else None

    def is_primary_thread(self, user_id: str, thread_id: str) -> bool:
        with self.database.connection() as connection:
            row = connection.execute(
                """SELECT 1 FROM bot_threads
                   WHERE user_id = %s AND thread_id = %s AND is_primary = TRUE
                   LIMIT 1""",
                (user_id, thread_id),
            ).fetchone()
        return bool(row)

    def get_bot_for_thread(self, user_id: str, thread_id: str) -> Optional[dict[str, Any]]:
        with self.database.connection() as connection:
            row = connection.execute(
                """SELECT b.id, b.user_id, b.name, b.instructions, b.description, b.personality,
                          b.capabilities, b.created_at, b.updated_at
                   FROM bot_threads bt JOIN bots b ON b.id = bt.bot_id
                   WHERE bt.user_id = %s AND bt.thread_id = %s""",
                (user_id, thread_id),
            ).fetchone()
        return self._profile(row)


    def get_primary_bot(self, user_id: str) -> Optional[dict[str, Any]]:
        with self.database.connection() as connection:
            row = connection.execute(
                """SELECT b.id, b.user_id, b.name, b.instructions, b.description,
                          b.personality, b.capabilities, b.created_at, b.updated_at
                   FROM user_bot_settings s
                   JOIN bots b ON b.id = s.primary_bot_id
                   WHERE s.user_id = %s AND b.user_id = %s""",
                (user_id, user_id),
            ).fetchone()
        return self._profile(row)

    def set_primary_bot(self, user_id: str, bot_id: str) -> Optional[dict[str, Any]]:
        with self.database.connection() as connection:
            bot = connection.execute(
                "SELECT id FROM bots WHERE user_id = %s AND id = %s",
                (user_id, bot_id),
            ).fetchone()
            if not bot:
                return None
            connection.execute(
                """INSERT INTO user_bot_settings (user_id, primary_bot_id)
                   VALUES (%s, %s)
                   ON CONFLICT (user_id) DO UPDATE
                   SET primary_bot_id = EXCLUDED.primary_bot_id,
                       updated_at = NOW()""",
                (user_id, bot_id),
            )
        return self.get_primary_bot(user_id)

    @staticmethod
    def _group_members(connection: Any, user_id: str, thread_id: str) -> list[dict[str, Any]]:
        rows = connection.execute(
            """SELECT b.id, b.user_id, b.name, b.instructions, b.description,
                      b.personality, b.capabilities, b.created_at, b.updated_at,
                      bgm.position, (bg.coordinator_bot_id = b.id) AS is_coordinator
               FROM bot_group_members bgm
               JOIN bot_groups bg ON bg.thread_id = bgm.thread_id
               JOIN bots b ON b.id = bgm.bot_id
               WHERE bgm.user_id = %s AND bgm.thread_id = %s AND b.user_id = %s
               ORDER BY bgm.position ASC, b.name ASC""",
            (user_id, thread_id, user_id),
        ).fetchall()
        return [dict(row) for row in rows]

    def _group_summary(self, connection: Any, user_id: str, thread_id: str) -> Optional[dict[str, Any]]:
        row = connection.execute(
            """SELECT bg.thread_id, bg.user_id, bg.coordinator_bot_id,
                      t.title, t.created_at, t.updated_at,
                      (SELECT LEFT(m.content, 180) FROM messages m
                       WHERE m.thread_id = t.thread_id AND m.role = 'user'
                       ORDER BY m.id DESC LIMIT 1) AS preview,
                      (SELECT COUNT(*) FROM messages m
                       WHERE m.thread_id = t.thread_id AND m.is_active = 1) AS message_count
               FROM bot_groups bg
               JOIN threads t ON t.thread_id = bg.thread_id
               WHERE bg.user_id = %s AND bg.thread_id = %s""",
            (user_id, thread_id),
        ).fetchone()
        if not row:
            return None
        result = dict(row)
        result["members"] = self._group_members(connection, user_id, thread_id)
        result["is_group"] = True
        return result

    def create_group(
        self,
        user_id: str,
        bot_ids: list[str],
        *,
        title: str = "New group",
        coordinator_bot_id: Optional[str] = None,
    ) -> Optional[dict[str, Any]]:
        members = list(dict.fromkeys(str(item).strip() for item in bot_ids if str(item).strip()))
        if len(members) < 2:
            raise ValueError("Choose at least two Bots for a group conversation.")
        if len(members) > 6:
            raise ValueError("A group conversation can contain up to six Bots.")
        group_title = " ".join(str(title or "New group").split())[:72] or "New group"
        coordinator = str(coordinator_bot_id or "").strip()
        now = datetime.now(timezone.utc)
        with self.database.connection() as connection:
            rows = connection.execute(
                "SELECT id FROM bots WHERE user_id = %s AND id = ANY(%s)",
                (user_id, members),
            ).fetchall()
            owned_ids = {str(row["id"]) for row in rows}
            if owned_ids != set(members):
                raise ValueError("One or more selected Bots do not belong to this account.")
            if not coordinator:
                primary = connection.execute(
                    """SELECT primary_bot_id FROM user_bot_settings
                       WHERE user_id = %s""",
                    (user_id,),
                ).fetchone()
                preferred = str(primary["primary_bot_id"]) if primary and primary.get("primary_bot_id") else ""
                coordinator = preferred if preferred in members else members[0]
            if coordinator not in members:
                raise ValueError("The coordinator must be one of the group participants.")
            while True:
                thread_id = str(secrets.randbelow(900_000_000_000) + 100_000_000_000)
                inserted = connection.execute(
                    """INSERT INTO threads (thread_id, title, created_at, updated_at, user_id)
                       VALUES (%s, %s, %s, %s, %s)
                       ON CONFLICT (thread_id) DO NOTHING RETURNING thread_id""",
                    (thread_id, group_title, now, now, user_id),
                ).fetchone()
                if inserted:
                    break
            connection.execute(
                """INSERT INTO bot_groups (thread_id, user_id, coordinator_bot_id)
                   VALUES (%s, %s, %s)""",
                (thread_id, user_id, coordinator),
            )
            connection.executemany(
                """INSERT INTO bot_group_members
                   (thread_id, user_id, bot_id, position, created_at)
                   VALUES (%s, %s, %s, %s, %s)""",
                [(thread_id, user_id, bot_id, index, now) for index, bot_id in enumerate(members)],
            )
            return self._group_summary(connection, user_id, thread_id)

    def get_group(self, user_id: str, thread_id: str) -> Optional[dict[str, Any]]:
        with self.database.connection() as connection:
            return self._group_summary(connection, user_id, thread_id)

    def get_group_by_thread(self, user_id: str, thread_id: str) -> Optional[dict[str, Any]]:
        return self.get_group(user_id, thread_id)

    def list_groups(self, user_id: str, *, limit: int = 50) -> list[dict[str, Any]]:
        safe_limit = max(1, min(int(limit), 100))
        with self.database.connection() as connection:
            rows = connection.execute(
                """SELECT bg.thread_id FROM bot_groups bg
                   JOIN threads t ON t.thread_id = bg.thread_id
                   WHERE bg.user_id = %s
                   ORDER BY t.updated_at DESC, t.id DESC LIMIT %s""",
                (user_id, safe_limit),
            ).fetchall()
            groups = [
                self._group_summary(connection, user_id, str(row["thread_id"]))
                for row in rows
            ]
        return [group for group in groups if group]

    def update_group(
        self,
        user_id: str,
        thread_id: str,
        bot_ids: list[str],
        *,
        coordinator_bot_id: Optional[str] = None,
    ) -> Optional[dict[str, Any]]:
        members = list(dict.fromkeys(str(item).strip() for item in bot_ids if str(item).strip()))
        if len(members) < 2:
            raise ValueError("A group conversation must have at least two Bots.")
        if len(members) > 6:
            raise ValueError("A group conversation can contain up to six Bots.")
        with self.database.connection() as connection:
            group = connection.execute(
                "SELECT coordinator_bot_id FROM bot_groups WHERE user_id = %s AND thread_id = %s FOR UPDATE",
                (user_id, thread_id),
            ).fetchone()
            if not group:
                return None
            rows = connection.execute(
                "SELECT id FROM bots WHERE user_id = %s AND id = ANY(%s)",
                (user_id, members),
            ).fetchall()
            if {str(row["id"]) for row in rows} != set(members):
                raise ValueError("One or more selected Bots do not belong to this account.")
            current_coordinator = str(group["coordinator_bot_id"] or "")
            coordinator = str(coordinator_bot_id or current_coordinator)
            if coordinator not in members:
                raise ValueError("The coordinator must be one of the group participants.")
            connection.execute(
                "DELETE FROM bot_group_members WHERE user_id = %s AND thread_id = %s",
                (user_id, thread_id),
            )
            connection.executemany(
                """INSERT INTO bot_group_members
                   (thread_id, user_id, bot_id, position, created_at)
                   VALUES (%s, %s, %s, %s, %s)""",
                [(thread_id, user_id, bot_id, index, datetime.now(timezone.utc))
                 for index, bot_id in enumerate(members)],
            )
            connection.execute(
                "UPDATE bot_groups SET coordinator_bot_id = %s, updated_at = NOW() WHERE user_id = %s AND thread_id = %s",
                (coordinator, user_id, thread_id),
            )
            return self._group_summary(connection, user_id, thread_id)
