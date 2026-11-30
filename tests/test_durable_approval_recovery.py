import pytest
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage, message_to_dict

from agent import _restore_checkpoint_tool_call


def test_resume_restores_original_assistant_call_after_completed_sibling_tool():
    assistant = AIMessage(
        content="",
        tool_calls=[
            {"name": "lookup_issue", "args": {"number": 17}, "id": "call-read", "type": "tool_call"},
            {"name": "create_comment", "args": {"body": "Approved"}, "id": "call-write", "type": "tool_call"},
        ],
    )
    messages = [
        HumanMessage(content="Review the issue and comment"),
        assistant,
        ToolMessage(content="Issue #17 found", tool_call_id="call-read", name="lookup_issue"),
    ]

    restored, pending_assistant = _restore_checkpoint_tool_call(
        [message_to_dict(message) for message in messages],
        "call-write",
        "create_comment",
    )

    assert restored[-1].tool_call_id == "call-read"
    assert restored[1].tool_calls[1]["id"] == "call-write"
    assert pending_assistant is restored[1]
    assert len(restored) == 3


def test_resume_rejects_checkpoint_with_missing_or_changed_tool_call():
    assistant = AIMessage(
        content="",
        tool_calls=[
            {"name": "create_comment", "args": {"body": "Approved"}, "id": "call-write", "type": "tool_call"},
        ],
    )
    serialized = [message_to_dict(assistant)]

    with pytest.raises(RuntimeError, match="tool name"):
        _restore_checkpoint_tool_call(serialized, "call-write", "delete_issue")

    with pytest.raises(RuntimeError, match="tool-call ID"):
        _restore_checkpoint_tool_call(serialized, "missing-call", "create_comment")

