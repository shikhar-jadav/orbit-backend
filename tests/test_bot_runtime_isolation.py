"""Comprehensive unit & integration tests for Orbit Independent Bot Runtime isolation."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, List, Optional
from unittest.mock import AsyncMock, MagicMock

import pytest
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage

BACKEND_DIR = Path(__file__).resolve().parent.parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

import agent as agent_mod  # noqa: E402
import bot_runtime as br  # noqa: E402
import memory_store as ms_mod  # noqa: E402
import server as server_mod  # noqa: E402
import tools as tools_mod  # noqa: E402
import workspace as ws_mod  # noqa: E402
from task_engine import DurableExecutionEngine  # noqa: E402


# ---------------------------------------------------------------------------
# Helpers & Fakes
# ---------------------------------------------------------------------------

class _FakeLLM:
    def __init__(self, responses: Optional[List[AIMessage]] = None, bound_tools_log: Optional[List[List[Any]]] = None, recorded_messages: Optional[List[List[Any]]] = None) -> None:
        self.model_name = "fake-model"
        self.bound_tools_log: List[List[Any]] = bound_tools_log if bound_tools_log is not None else []
        self.recorded_messages: List[List[Any]] = recorded_messages if recorded_messages is not None else []
        self._responses = list(responses or [AIMessage(content="ok")])

    def bind_tools(self, tools: List[Any]) -> "_FakeLLM":
        self.bound_tools_log.append(list(tools))
        return _FakeLLM(self._responses, bound_tools_log=self.bound_tools_log, recorded_messages=self.recorded_messages)

    async def astream(self, messages: List[Any]):
        self.recorded_messages.append(list(messages))
        msg = self._responses.pop(0) if self._responses else AIMessage(content="ok")
        yield msg


class _FakeProviderManager:
    def __init__(self, llm: _FakeLLM) -> None:
        self.llm = llm
        self.provider = SimpleNamespace(
            name="FakeProvider",
            base_url="https://fake.local/v1",
            masked_key=lambda: "sk-****",
            to_dict=lambda: {"name": "FakeProvider", "base_url": "https://fake.local/v1"},
        )

    def get_provider_count(self) -> int:
        return 1

    def get_next_llm(self, model_name=None, streaming=True):
        return self.llm, self.provider, 1

    def get_provider_by_index(self, idx, model_name=None, streaming=True):
        return self.llm, self.provider, 1


class _FakeBotStore:
    def __init__(self, thread_to_bot: Dict[tuple[str, str], Dict[str, Any]]) -> None:
        self._map = thread_to_bot

    def get_bot_for_thread(self, user_id: str, thread_id: str) -> Optional[Dict[str, Any]]:
        return self._map.get((str(user_id), str(thread_id)))


class _FakeChatStore:
    def __init__(self, personal_connectors: Optional[List[Dict[str, Any]]] = None) -> None:
        self._personal_connectors = personal_connectors or []

    def get_personal_connectors(self, user_id: str, include_secrets: bool = False) -> List[Dict[str, Any]]:
        return list(self._personal_connectors)

    def get_personal_skills(self, user_id: str) -> List[Dict[str, Any]]:
        return []

    def get_setting(self, key: str, default: Any = None, user_id: Optional[str] = None) -> Any:
        return default


# ---------------------------------------------------------------------------
# 1. Identity & Prompt Separation Tests
# ---------------------------------------------------------------------------

def test_bot_identity_and_separated_system_messages():
    researcher = br.BotRuntime.from_fields(
        bot_id="bot-res",
        name="Researcher",
        description="Investigates public sources and produces evidence-backed reports.",
        instructions="Always cite sources and separate verified facts from assumptions.",
        personality="Analytical, thorough, and concise.",
        user_id="user-1",
    )
    coding = br.BotRuntime.from_fields(
        bot_id="bot-code",
        name="Coding Assistant",
        description="Software engineering specialist.",
        instructions="Inspect files before editing and run tests.",
        personality="Pragmatic and direct.",
        user_id="user-1",
    )

    platform = br.build_platform_context(agent_mod.SYSTEM_PROMPT, is_bot=True)
    assert "not the identity of a custom bot" in platform
    assert "always take precedence" in platform

    res_msgs = br.assemble_agent_messages(
        platform_context=platform,
        bot_runtime=researcher,
        runtime_context=["### Bot Workspace (bot_bot-res)\n- report.md"],
        chat_history=[],
        user_query="Research AI safety",
    )
    # Single leading SystemMessage (compatible with Mistral/vLLM) with ordered logical sections
    sys_msgs = [m for m in res_msgs if isinstance(m, SystemMessage)]
    assert len(sys_msgs) == 1
    assert isinstance(res_msgs[0], SystemMessage)
    sys_content = sys_msgs[0].content
    p_idx = sys_content.index("<orbit_platform_policies>")
    i_idx = sys_content.index("<bot_identity>")
    inst_idx = sys_content.index("<bot_standing_instructions>")
    pers_idx = sys_content.index("<bot_personality>")
    ctx_idx = sys_content.index("<bot_context>")
    assert p_idx < i_idx < inst_idx < pers_idx < ctx_idx
    assert "Orbit is the host platform" in sys_content
    assert "You are Researcher" in sys_content
    assert "Investigates public sources" in sys_content
    assert "Never identify yourself as Orbit" in sys_content
    assert "Always cite sources" in sys_content
    assert "Analytical, thorough" in sys_content
    assert "bot_bot-res" in sys_content
    assert "Coding Assistant" not in sys_content

    code_msgs = br.assemble_agent_messages(
        platform_context=platform,
        bot_runtime=coding,
        runtime_context=[],
        chat_history=[],
        user_query="Fix tests",
    )
    code_text = "\n".join(m.content for m in code_msgs if isinstance(m, SystemMessage))
    assert "You are Coding Assistant" in code_text
    assert "Researcher" not in code_text


def test_default_orbit_identifies_as_orbit():
    platform = br.build_platform_context(agent_mod.SYSTEM_PROMPT, is_bot=False)
    msgs = br.assemble_agent_messages(
        platform_context=platform,
        bot_runtime=None,
        runtime_context=[],
        chat_history=[],
        user_query="Hello",
    )
    sys_msgs = [m for m in msgs if isinstance(m, SystemMessage)]
    assert len(sys_msgs) == 1
    assert "You are Orbit" in sys_msgs[0].content


# ---------------------------------------------------------------------------
# 2. Memory Isolation Tests
# ---------------------------------------------------------------------------

def test_bot_memory_isolation_and_shared_preferences_boundary():
    store = ms_mod.MemoryStoreManager(database=None)
    store._qdrant_init_attempted = True
    store._qdrant_vector = None
    store._qdrant_init_attempted = True
    store._qdrant_vector = None
    bot_a = br.BotRuntime.from_fields(bot_id="bot-a", name="Bot A", user_id="user-1")
    bot_b = br.BotRuntime.from_fields(bot_id="bot-b", name="Bot B", user_id="user-1")

    # Account-level preference (must NOT leak to bot_a by default)
    store.save_user_preference("user-1", "theme", "dark")

    # Bot A saves fact, rule, preference, episode via manage_memory tool
    ctx_a = br.BotExecutionContext.create(user_id="user-1", bot_runtime=bot_a, thread_id="t-a1")
    tok_store = ms_mod.active_memory_store_var.set(store)
    try:
        with br.activate_execution_context(ctx_a):
            tools_mod.manage_memory.invoke({"action": "save", "memory_type": "fact", "content": "Bot A secret project is Apollo"})
            tools_mod.manage_memory.invoke({"action": "save", "memory_type": "rule", "content": "Always output YAML", "category": "formatting"})
            tools_mod.manage_memory.invoke({"action": "save", "memory_type": "preference", "key": "depth", "content": "deep"})
            tools_mod.manage_memory.invoke({"action": "save", "memory_type": "episode", "task": "Analyze Apollo", "solution_steps": "Checked telemetry"})

        # Bot A retrieves its memories in a separate session (t-a2)
        ctx_a2 = br.BotExecutionContext.create(user_id="user-1", bot_runtime=bot_a, thread_id="t-a2")
        with br.activate_execution_context(ctx_a2):
            searched = json.loads(tools_mod.manage_memory.invoke({"action": "search", "memory_type": "all", "query": ""}))
            assert "Apollo" in json.dumps(searched)
            assert "YAML" in json.dumps(searched)
            assert "Analyze Apollo" in json.dumps(searched)

        # Bot B cannot see Bot A's memories
        ctx_b = br.BotExecutionContext.create(user_id="user-1", bot_runtime=bot_b, thread_id="t-b1")
        with br.activate_execution_context(ctx_b):
            b_listed = json.loads(tools_mod.manage_memory.invoke({"action": "search", "memory_type": "all", "query": ""}))
            assert b_listed["memories"] == []
            assert b_listed["rules"] == []
            assert b_listed["episodes"] == []

        # Default Orbit cannot see Bot A's private memories
        ctx_orbit = br.BotExecutionContext.create(user_id="user-1", bot_runtime=None, thread_id="t-orbit")
        with br.activate_execution_context(ctx_orbit):
            o_listed = json.loads(tools_mod.manage_memory.invoke({"action": "search", "memory_type": "all", "query": ""}))
            assert o_listed["memories"] == []
            assert o_listed["rules"] == []

        # Shared user preferences disabled by default, enabled only when opted in
        blocks_default = br.load_bot_memory_context(
            store, user_id="user-1", bot_runtime=bot_a, user_query="Analyze Apollo"
        )
        assert not any("Shared Account Preferences" in b for b in blocks_default)
        assert any("Apollo" in b for b in blocks_default)

        bot_a_shared = br.BotRuntime.from_fields(
            bot_id="bot-a",
            name="Bot A",
            user_id="user-1",
            capabilities={"share_user_preferences": True},
        )
        blocks_shared = br.load_bot_memory_context(
            store, user_id="user-1", bot_runtime=bot_a_shared, user_query="Analyze Apollo"
        )
        assert any("Shared Account Preferences" in b and "dark" in b for b in blocks_shared)
    finally:
        ms_mod.active_memory_store_var.reset(tok_store)


# ---------------------------------------------------------------------------
# 3. Workspace Isolation Tests
# ---------------------------------------------------------------------------

def test_bot_workspace_isolation(tmp_path, monkeypatch):
    monkeypatch.setattr(ws_mod, "WORKSPACE_ROOT", tmp_path)
    bot_a = br.BotRuntime.from_fields(bot_id="bot-wa", name="Bot WA", user_id="user-1")
    bot_b = br.BotRuntime.from_fields(bot_id="bot-wb", name="Bot WB", user_id="user-1")

    # Bot A creates a file in session t-a1
    ctx_a1 = br.BotExecutionContext.create(user_id="user-1", bot_runtime=bot_a, thread_id="t-a1")
    with br.activate_execution_context(ctx_a1):
        res = json.loads(tools_mod.workspace_files.invoke({
            "action": "create",
            "file_path": "notes/plan.md",
            "content": "Bot A private plan",
        }))
        assert "error" not in res

    # Bot A reads the same file in session t-a2
    ctx_a2 = br.BotExecutionContext.create(user_id="user-1", bot_runtime=bot_a, thread_id="t-a2")
    with br.activate_execution_context(ctx_a2):
        read_a = json.loads(tools_mod.workspace_files.invoke({"action": "read", "file_path": "notes/plan.md"}))
        assert "Bot A private plan" in read_a["content"]

    # Bot B cannot read Bot A's file
    ctx_b = br.BotExecutionContext.create(user_id="user-1", bot_runtime=bot_b, thread_id="t-b1")
    with br.activate_execution_context(ctx_b):
        read_b = json.loads(tools_mod.workspace_files.invoke({"action": "read", "file_path": "notes/plan.md"}))
        assert "error" in read_b

    # Default Orbit cannot read Bot A's file
    ctx_orbit = br.BotExecutionContext.create(user_id="user-1", bot_runtime=None, thread_id="t-orbit")
    with br.activate_execution_context(ctx_orbit):
        read_o = json.loads(tools_mod.workspace_files.invoke({"action": "read", "file_path": "notes/plan.md"}))
        assert "error" in read_o


# ---------------------------------------------------------------------------
# 4. Tools, Tavily & MCP Capability Enforcement Tests
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_bot_capability_enforcement_and_tavily_direct():
    llm = _FakeLLM([AIMessage(content="Done")])
    pm = _FakeProviderManager(llm)
    store = ms_mod.MemoryStoreManager(database=None)
    store._qdrant_init_attempted = True
    store._qdrant_vector = None
    react_agent = agent_mod.ReActAgent(provider_manager=pm, memory_store=store, enable_failover=False)

    chat_store = _FakeChatStore(
        personal_connectors=[
            {
                "id": "conn-allowed",
                "name": "AllowedMCP",
                "mcp_url": "https://allowed.local/mcp",
                "is_connected": True,
                "reconnect_required": False,
                "tools": [{"name": "allowed_tool", "description": "Allowed", "inputSchema": {}, "readOnlyHint": True}],
            },
            {
                "id": "conn-blocked",
                "name": "BlockedMCP",
                "mcp_url": "https://blocked.local/mcp",
                "is_connected": True,
                "reconnect_required": False,
                "tools": [{"name": "blocked_tool", "description": "Blocked", "inputSchema": {}, "readOnlyHint": True}],
            },
        ]
    )

    events = []
    async for ev in react_agent.astream_run(
        user_query="Search latest news and check files",
        target_user_id="user-1",
        chat_store=chat_store,
        bot_id="bot-cap",
        bot_name="Researcher",
        bot_description="Research specialist",
        bot_instructions="Research carefully.",
        bot_capabilities={
            "builtin_tools": ["workspace_files"],
            "connector_ids": ["conn-allowed"],
            "skill_ids": [],
        },
        thread_id="t-cap-1",
    ):
        events.append(ev)

    assert any(e["type"] == "done" for e in events)
    bound_names = {
        getattr(t, "name", None) or t.get("function", {}).get("name")
        for t in llm.bound_tools_log[-1]
    }
    assert "workspace_files" in bound_names
    assert "tavily_search" in bound_names
    assert "manage_memory" in bound_names
    assert "search_available_tools" in bound_names
    # Disallowed builtin tools must not be bound
    assert "run_workspace_code" not in bound_names
    assert "manage_routine" not in bound_names

    # Unassigned MCP connector must not appear in directory
    sys_text = "\n".join(
        m.content for m in llm.recorded_messages[0] if isinstance(m, SystemMessage)
    )
    assert "AllowedMCP" in sys_text
    assert "BlockedMCP" not in sys_text or "not_assigned" in sys_text


# ---------------------------------------------------------------------------
# 5. Endpoint & Worker Bot Resolution Tests
# ---------------------------------------------------------------------------

def test_server_bot_execution_context_and_workspace_routing(monkeypatch):
    fake_bot = {
        "id": "bot-srv-1",
        "user_id": "user-1",
        "name": "Coding Assistant",
        "description": "Writes clean code",
        "instructions": "Run pytest",
        "personality": "Concise",
        "capabilities": {"builtin_tools": ["workspace_files", "run_workspace_code"]},
    }
    fake_bot_store = _FakeBotStore({("user-1", "thread-bot-1"): fake_bot})
    monkeypatch.setattr(server_mod, "bot_store", fake_bot_store)

    # Bot thread resolves bot_srv-1
    bot_rt, ctx = server_mod._resolve_bot_execution_context("user-1", "thread-bot-1")
    assert bot_rt is not None
    assert bot_rt.name == "Coding Assistant"
    assert ctx.workspace_id == "bot_bot-srv-1"
    assert ctx.memory_namespace == "user-1:bot:bot-srv-1"
    assert server_mod._workspace_id_for_thread("thread-bot-1", {"user_id": "user-1"}) == "bot_bot-srv-1"

    kwargs = server_mod._bot_run_kwargs(bot_rt, "thread-bot-1")
    assert kwargs["bot_description"] == "Writes clean code"
    assert kwargs["bot_runtime"] is bot_rt

    # Normal Orbit thread resolves no bot
    normal_rt, normal_ctx = server_mod._resolve_bot_execution_context("user-1", "thread-normal-1")
    assert normal_rt is None
    assert normal_ctx.workspace_id == "thread-normal-1"
    assert normal_ctx.memory_namespace == "user-1"


@pytest.mark.asyncio
async def test_task_engine_preserves_bot_runtime():
    fake_bot = {
        "id": "bot-task-1",
        "user_id": "user-1",
        "name": "Researcher",
        "description": "Research bot",
        "instructions": "Verify facts",
        "personality": "Calm",
        "capabilities": {},
    }
    fake_bot_store = _FakeBotStore({("user-1", "thread-task-1"): fake_bot})

    captured_kwargs: Dict[str, Any] = {}

    class _MockAgent:
        async def astream_run(self, **kwargs):
            captured_kwargs.update(kwargs)
            yield {"type": "done", "data": {"content": "complete"}}

    fake_task_store = MagicMock()
    engine = DurableExecutionEngine(task_store=fake_task_store, agent=_MockAgent(), bot_store=fake_bot_store)
    await engine._execute_task({
        "id": "task-1",
        "user_id": "user-1",
        "thread_id": "thread-task-1",
        "input": {"message": "Run research"},
    })
    assert captured_kwargs["bot_id"] == "bot-task-1"
    assert captured_kwargs["bot_name"] == "Researcher"
    assert captured_kwargs["bot_description"] == "Research bot"
    assert captured_kwargs["thread_id"] == "thread-task-1"
