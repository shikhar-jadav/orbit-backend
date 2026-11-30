import os
from uuid import uuid4

import psycopg
import pytest
from psycopg.rows import dict_row
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage, message_to_dict

from agent import ReActAgent, _approval_graph_config, _restore_checkpoint_tool_call
from langgraph.checkpoint.memory import MemorySaver
from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver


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


def test_approved_checkpoint_dispatch_fails_closed_when_claim_fails():
    from agent import _require_checkpoint_tool_started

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
    from agent import _require_checkpoint_tool_started

    class CheckpointStore:
        def mark_execution_checkpoint_tool_started(self, approval_id, user_id):
            return approval_id == "approval-1" and user_id == "user-1"

    _require_checkpoint_tool_started(CheckpointStore(), "approval-1", "user-1")

def test_checkpoint_completion_failure_is_not_reported_as_success():
    from agent import _complete_checkpoint_tool_or_raise, CheckpointOutcomeUncertainError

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
    from agent import _complete_checkpoint_tool_or_raise

    class CheckpointStore:
        def complete_execution_checkpoint_tool(self, approval_id, tool_result, user_id):
            return True

    _complete_checkpoint_tool_or_raise(
        CheckpointStore(), "approval-3", '{"ok": true}', "user-3", "send_message"
    )



@pytest.mark.asyncio
async def test_langgraph_approval_interrupt_is_persisted_and_resumes_exact_thread():
    class ProviderManager:
        def get_provider_count(self):
            return 1

    agent = ReActAgent(
        provider_manager=ProviderManager(),
        tools=[],
        approval_checkpointer=MemorySaver(),
    )
    approval_id = "approval-langgraph-native-test"
    config = _approval_graph_config(approval_id)
    payload = {
        "request_id": approval_id,
        "is_approval": True,
        "tool_name": "send_message",
        "args": {"to": "person@example.com"},
    }

    interrupted = await agent.approval_graph.ainvoke(
        {"approval_payload": payload},
        config=config,
    )
    assert interrupted.get("__interrupt__")
    snapshot = agent.approval_graph.get_state(config)
    assert snapshot.tasks
    assert snapshot.tasks[0].interrupts

    decision = {"action": "approve", "selected_titles": ["Allow once"]}
    resumed = await agent.resume_approval_gate(approval_id, decision)
    assert resumed == decision

    final_snapshot = agent.approval_graph.get_state(config)
    assert final_snapshot.values["decision"] == decision



@pytest.mark.asyncio
async def test_langgraph_approval_interrupt_survives_async_postgres_reconnect():
    database_url = os.getenv("TEST_DATABASE_URL")
    if not database_url:
        pytest.skip("TEST_DATABASE_URL is required for the PostgreSQL checkpointer integration test.")

    class ProviderManager:
        def get_provider_count(self):
            return 1

    approval_id = f"approval-postgres-{uuid4().hex}"
    config = _approval_graph_config(approval_id)
    thread_id = config["configurable"]["thread_id"]
    payload = {
        "request_id": approval_id,
        "is_approval": True,
        "tool_name": "send_message",
        "args": {"to": "person@example.com"},
    }

    first_connection = await psycopg.AsyncConnection.connect(
        database_url,
        autocommit=True,
        prepare_threshold=0,
        row_factory=dict_row,
    )
    try:
        first_saver = AsyncPostgresSaver(first_connection)
        await first_saver.setup()
        first_agent = ReActAgent(
            provider_manager=ProviderManager(),
            tools=[],
            approval_checkpointer=first_saver,
        )
        paused = await first_agent.approval_graph.ainvoke(
            {"approval_payload": payload},
            config=config,
            durability="sync",
        )
        assert paused.get("__interrupt__")
    finally:
        await first_connection.close()

    second_connection = await psycopg.AsyncConnection.connect(
        database_url,
        autocommit=True,
        prepare_threshold=0,
        row_factory=dict_row,
    )
    second_saver = AsyncPostgresSaver(second_connection)
    try:
        await second_saver.setup()
        restored_agent = ReActAgent(
            provider_manager=ProviderManager(),
            tools=[],
            approval_checkpointer=second_saver,
        )

        decision = {"action": "approve", "selected_titles": ["Allow once"]}
        resumed = await restored_agent.resume_approval_gate(approval_id, decision)
        assert resumed == decision

        snapshot = await second_saver.aget_tuple(config)
        assert snapshot is not None
        assert snapshot.checkpoint["channel_values"]["decision"] == decision
    finally:
        await second_saver.adelete_thread(thread_id)
        await second_connection.close()
