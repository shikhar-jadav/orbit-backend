from __future__ import annotations

from contextlib import contextmanager
from unittest.mock import MagicMock

from bot_store import BotStore


class _Database:
    def __init__(self, connection):
        self._connection = connection

    @contextmanager
    def connection(self):
        yield self._connection


def _result(*, one=None, many=None, rowcount=1):
    result = MagicMock()
    result.fetchone.return_value = one
    result.fetchall.return_value = many or []
    result.rowcount = rowcount
    return result


def test_delete_bot_removes_dms_and_repairs_or_deletes_groups():
    connection = MagicMock()
    connection.execute.side_effect = [
        _result(one={"id": "bot-a"}),                         # lock Bot
        _result(many=[{"thread_id": "dm-a"}]),                # Bot DMs
        _result(rowcount=1),                                  # delete Bot
        _result(many=[{"thread_id": "group-invalid"}]),       # groups with <2 members
        _result(rowcount=1),                                  # delete invalid group thread
        _result(rowcount=1),                                  # delete Bot DM thread
        _result(rowcount=1),                                  # repair coordinator
        _result(rowcount=1),                                  # promote replacement primary
        _result(rowcount=0),                                  # remove empty settings
    ]
    store = BotStore(_Database(connection))

    assert store.delete_bot("user-a", "bot-a") is True

    sql = [call.args[0] for call in connection.execute.call_args_list]
    assert any("DELETE FROM bots" in statement for statement in sql)
    assert any("DELETE FROM threads" in statement for statement in sql)
    assert any("UPDATE bot_groups" in statement for statement in sql)
    assert any("UPDATE user_bot_settings" in statement for statement in sql)


def test_delete_missing_bot_is_idempotent():
    connection = MagicMock()
    connection.execute.return_value = _result(one=None, rowcount=0)
    store = BotStore(_Database(connection))

    assert store.delete_bot("user-a", "missing") is False
    assert connection.execute.call_count == 1
