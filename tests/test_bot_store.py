from __future__ import annotations

from contextlib import contextmanager
from unittest.mock import MagicMock

import pytest

from bot_store import BotStore


class _Database:
    def __init__(self, connection):
        self._connection = connection

    @contextmanager
    def connection(self):
        yield self._connection


def test_create_bot_thread_is_idempotent_and_uses_one_primary_dm():
    connection = MagicMock()
    bot = {"id": "bot-a", "name": "Research"}
    thread_id = "123456789012"
    summary = {
        "thread_id": thread_id,
        "title": "Research",
        "user_id": "user-a",
        "bot_id": "bot-a",
        "preview": "",
        "message_count": 0,
    }
    inserted_thread = {"thread_id": thread_id}
    connection.execute.side_effect = [
        MagicMock(fetchone=MagicMock(return_value=bot)),
        MagicMock(fetchone=MagicMock(return_value=None)),
        MagicMock(fetchone=MagicMock(return_value=None)),
        MagicMock(fetchone=MagicMock(return_value=inserted_thread)),
        MagicMock(),
        MagicMock(fetchone=MagicMock(return_value=summary)),
        MagicMock(fetchone=MagicMock(return_value=bot)),
        MagicMock(fetchone=MagicMock(return_value={"thread_id": thread_id})),
        MagicMock(fetchone=MagicMock(return_value=summary)),
    ]
    store = BotStore(_Database(connection))

    first = store.create_bot_thread("user-a", "bot-a")
    second = store.create_bot_thread("user-a", "bot-a")

    assert first["thread_id"] == thread_id
    assert second["thread_id"] == thread_id
    insert_thread_calls = [
        call for call in connection.execute.call_args_list
        if "INSERT INTO threads" in call.args[0]
    ]
    assert len(insert_thread_calls) == 1


def test_existing_bot_thread_is_adopted_as_primary_without_new_thread():
    connection = MagicMock()
    bot = {"id": "bot-a", "name": "Research"}
    legacy_id = "123456789012"
    summary = {"thread_id": legacy_id, "bot_id": "bot-a", "user_id": "user-a"}
    connection.execute.side_effect = [
        MagicMock(fetchone=MagicMock(return_value=bot)),
        MagicMock(fetchone=MagicMock(return_value=None)),
        MagicMock(fetchone=MagicMock(return_value={"thread_id": legacy_id})),
        MagicMock(),
        MagicMock(),
        MagicMock(fetchone=MagicMock(return_value=summary)),
    ]
    store = BotStore(_Database(connection))

    result = store.get_or_create_bot_thread("user-a", "bot-a")

    assert result["thread_id"] == legacy_id
    assert any(
        "UPDATE bot_threads SET is_primary = TRUE" in call.args[0]
        for call in connection.execute.call_args_list
    )
    assert not any(
        "INSERT INTO threads" in call.args[0]
        for call in connection.execute.call_args_list
    )


def test_missing_bot_does_not_create_a_conversation():
    connection = MagicMock()
    connection.execute.return_value.fetchone.return_value = None
    store = BotStore(_Database(connection))

    assert store.get_or_create_bot_thread("user-a", "missing") is None
    assert connection.execute.call_count == 1


def test_group_requires_two_to_six_bots():
    store = BotStore(_Database(MagicMock()))
    with pytest.raises(ValueError, match="at least two"):
        store.create_group("user-a", ["bot-a"])
    with pytest.raises(ValueError, match="up to six"):
        store.create_group("user-a", [f"bot-{i}" for i in range(7)])



def test_create_bot_and_primary_dm_share_one_transaction():
    connection = MagicMock()
    profile = {
        "id": "bot-a",
        "user_id": "user-a",
        "name": "Research",
        "instructions": "Research carefully",
    }
    inserted_thread = {"thread_id": "123456789012"}
    connection.execute.side_effect = [
        MagicMock(fetchone=MagicMock(return_value=profile)),
        MagicMock(),
        MagicMock(fetchone=MagicMock(return_value=inserted_thread)),
        MagicMock(),
    ]
    store = BotStore(_Database(connection))

    result = store.create_bot("user-a", "Research", "Research carefully")

    assert result["id"] == "bot-a"
    assert connection.execute.call_count == 4
    sql = [call.args[0] for call in connection.execute.call_args_list]
    assert "INSERT INTO bots" in sql[0]
    assert "INSERT INTO user_bot_settings" in sql[1]
    assert "INSERT INTO threads" in sql[2]
    assert "INSERT INTO bot_threads" in sql[3]
    assert "is_primary" in sql[3]


def test_get_bot_cleanup_thread_ids_includes_only_bot_dms_and_invalid_groups():
    connection = MagicMock()
    connection.execute.return_value.fetchall.return_value = [
        {"thread_id": "bot-dm"},
        {"thread_id": "group-that-will-have-one-member"},
    ]
    store = BotStore(_Database(connection))

    result = store.get_bot_cleanup_thread_ids("user-a", "bot-a")

    assert set(result) == {"bot-dm", "group-that-will-have-one-member"}
    assert "UNION" in connection.execute.call_args.args[0]
