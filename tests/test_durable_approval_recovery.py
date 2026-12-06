import asyncio
from types import SimpleNamespace

import pytest
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage, message_to_dict

from agent import (
    ReActAgent,
    _await_action_approval,
    _complete_checkpoint_tool_or_raise,
    _require_checkpoint_tool_started,
    _restore_checkpoint_tool_call,
    _start_action_approval,
    CheckpointOutcomeUncertainError,
)


def test_restore_original_tool_call_after_completed_sibling_tool():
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


def test_restore_rejects_missing_or_changed_tool_call():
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


def test_approved_checkpoint_dispatch_fails_closed_when_claim_fails():
    class CheckpointStore:
        def __init__(self):
            self.calls = []

        def mark_execution_checkpoint_tool_started(self, approval_id, user_id):
            self.calls.append((approval_id, user_id))
            return False

    store = CheckpointStore()
    with pytest.raises(RuntimeError, match="Could not safely claim"):
        _require_checkpoint_tool_started(store, "approval-1", "user-1")
    assert store.calls == [("approval-1", "user-1")]


def test_approved_checkpoint_dispatch_accepts_successful_claim():
    class CheckpointStore:
        def mark_execution_checkpoint_tool_started(self, approval_id, user_id):
            return approval_id == "approval-1" and user_id == "user-1"

    _require_checkpoint_tool_started(CheckpointStore(), "approval-1", "user-1")


def test_checkpoint_completion_failure_is_not_reported_as_success():
    class CheckpointStore:
        def complete_execution_checkpoint_tool(self, approval_id, tool_result, user_id):
            return False

    with pytest.raises(CheckpointOutcomeUncertainError) as error:
        _complete_checkpoint_tool_or_raise(
            CheckpointStore(), "approval-2", '{"ok": true}', "user-2", "send_message"
        )
    assert error.value.approval_id == "approval-2"
    assert error.value.outcome_uncertain is True


def test_checkpoint_completion_requires_durable_persistence():
    class CheckpointStore:
        def complete_execution_checkpoint_tool(self, approval_id, tool_result, user_id):
            return True

    _complete_checkpoint_tool_or_raise(
        CheckpointStore(), "approval-3", '{"ok": true}', "user-3", "send_message"
    )


@pytest.mark.asyncio
async def test_python_approval_gate_persists_owner_bound_approval_and_live_future():
    class ApprovalStore:
        def __init__(self):
            self.approvals = {}
            self.checkpoints = {}

        def create_approval(self, **kwargs):
            self.approvals[kwargs["approval_id"]] = kwargs

        def save_execution_checkpoint(self, **kwargs):
            self.checkpoints[kwargs["approval_id"]] = kwargs

        def update_approval(self, *args, **kwargs):
            return None

    store = ApprovalStore()
    interrupts = {}
    owners = {}
    decision = SimpleNamespace(
        action_summary="Post a comment",
        risk_level="medium",
        details={"issue": 17},
        options=["Allow once", "Decline"],
        policy_rule="write_requires_approval",
        reason="This action changes an external service.",
    )

    started = await _start_action_approval(
        tool_name="create_comment",
        tool_args={"issue": 17, "body": "Approved"},
        tool_id="tool-call-1",
        decision=decision,
        target_user_id="user-1",
        chat_store=store,
        active_interrupts=interrupts,
        active_interrupt_owners=owners,
        approval_thread_id="thread-1",
        approval_context={"background_run": True, "routine_id": "routine-1", "run_id": "run-1"},
        execution_checkpoint={"messages": [], "pending_tool": {"name": "create_comment"}},
    )
    assert started is not None
    approval_id, future, events = started
    assert store.approvals[approval_id]["user_id"] == "user-1"
    assert store.approvals[approval_id]["thread_id"] == "thread-1"
    assert store.checkpoints[approval_id]["payload"]["approval_engine"] == "python_agent_loop_v1"
    assert interrupts[approval_id] is future
    assert interrupts["tool-call-1"] is future
    assert owners[approval_id] == "user-1"
    assert [event["type"] for event in events] == ["interrupt", "ask_question"]

    future.set_result({"action": "approve", "selected_titles": ["Allow once"]})
    resolved = await _await_action_approval(
        approval_id, future, "tool-call-1", interrupts, owners, timeout_seconds=5
    )
    assert resolved["action"] == "approve"
    assert approval_id not in interrupts
    assert "tool-call-1" not in interrupts
    assert approval_id not in owners


@pytest.mark.asyncio
async def test_python_approval_gate_fails_closed_when_persistence_is_unavailable():
    started = await _start_action_approval(
        tool_name="send_message",
        tool_args={"to": "person@example.com"},
        tool_id="tool-call-2",
        decision=SimpleNamespace(
            action_summary="Send a message",
            risk_level="high",
            details={},
            options=["Allow once", "Decline"],
            policy_rule="external_write",
            reason="Explicit approval is required.",
        ),
        target_user_id="user-1",
        chat_store=None,
        active_interrupts={},
        active_interrupt_owners={},
    )
    assert started is None


@pytest.mark.asyncio
async def test_python_approval_gate_declines_invalid_response_and_cleans_live_state():
    future = asyncio.get_running_loop().create_future()
    interrupts = {"approval-3": future, "tool-call-3": future}
    owners = {"approval-3": "user-1"}
    future.set_result("not-a-dictionary")

    result = await _await_action_approval(
        "approval-3", future, "tool-call-3", interrupts, owners, timeout_seconds=5
    )
    assert result["action"] == "decline"
    assert "invalid" in result["reason"].lower()
    assert interrupts == {}
    assert owners == {}


def test_agent_uses_python_runtime_without_graph_objects():
    class ProviderManager:
        pass

    agent = ReActAgent(provider_manager=ProviderManager(), tools=[])
    assert not hasattr(agent, "graph")
    assert not hasattr(agent, "approval_graph")
