from agent import _resolve_connector_tool_permission


def test_bot_allow_does_not_widen_unspecified_account_permission():
    assert _resolve_connector_tool_permission(
        account_permission=None,
        bot_override="allow",
        is_read_only=False,
        tool_name="send_email",
    ) == "approval"


def test_default_low_risk_read_only_tool_remains_available():
    assert _resolve_connector_tool_permission(
        account_permission=None,
        bot_override=None,
        is_read_only=True,
        tool_name="search_docs",
    ) == "allow"


def test_account_block_cannot_be_overridden_by_session_approval():
    assert _resolve_connector_tool_permission(
        account_permission="block",
        bot_override="allow",
        is_read_only=False,
        tool_name="delete_record",
        approved_in_session=True,
    ) == "block"


def test_bot_approval_can_narrow_account_allow():
    assert _resolve_connector_tool_permission(
        account_permission="allow",
        bot_override="approval",
        is_read_only=False,
        tool_name="send_email",
    ) == "approval"


def test_bot_block_wins_over_account_allow():
    assert _resolve_connector_tool_permission(
        account_permission="allow",
        bot_override="block",
        is_read_only=False,
        tool_name="send_email",
    ) == "block"


def test_bot_allow_cannot_narrow_account_approval():
    assert _resolve_connector_tool_permission(
        account_permission="approval",
        bot_override="allow",
        is_read_only=False,
        tool_name="send_email",
    ) == "approval"
