from __future__ import annotations

import json
from typing import Any

import pytest

from bot_group_runtime import stream_bot_group


class FakeAgent:
    def __init__(self):
        self.calls: list[dict[str, Any]] = []
        self.checkpoints: list[tuple[str, str]] = []

    def save_user_checkpoint(self, thread_id: str, content: str) -> None:
        self.checkpoints.append((thread_id, content))

    def save_assistant_checkpoint(self, thread_id: str, content: str) -> None:
        self.checkpoints.append((thread_id, content))

    async def astream_run(self, **kwargs):
        self.calls.append(kwargs)
        bot_name = kwargs["bot_name"]
        content = f"{bot_name} contribution"
        yield {"type": "token", "data": {"token": content}}
        yield {"type": "done", "data": {"content": content}}


class FakeChatStore:
    def __init__(self):
        self.messages: list[dict[str, Any]] = []
        self.turn_versions: list[tuple[Any, ...]] = []

    def add_message(self, thread_id, role, content, **kwargs):
        item = {
            "thread_id": thread_id,
            "role": role,
            "content": content,
            **kwargs,
        }
        self.messages.append(item)
        return {"id": len(self.messages), **item}

    def add_turn_version(self, *args, **kwargs):
        self.turn_versions.append((*args, kwargs))


def make_bot(bot_id: str, name: str, connector_ids: list[str]) -> dict[str, Any]:
    return {
        "id": bot_id,
        "user_id": "user-a",
        "name": name,
        "instructions": f"You are the {name} specialist.",
        "description": f"{name} work",
        "personality": "",
        "capabilities": {
            "builtin_tools": ["manage_memory"],
            "connector_ids": connector_ids,
            "skill_ids": [],
            "tool_permissions": {},
        },
    }


@pytest.mark.asyncio
async def test_group_handoff_runs_only_mentioned_bot_with_isolated_runtime():
    coordinator = make_bot("bot-primary", "Primary Bot", ["gmail"])
    specialist = make_bot("bot-research", "Research Bot", ["github"])
    agent = FakeAgent()
    store = FakeChatStore()

    events = [
        event async for event in stream_bot_group(
            agent=agent,
            chat_store=store,
            group={
                "title": "Launch team",
                "coordinator_bot_id": coordinator["id"],
                "members": [coordinator, specialist],
            },
            coordinator=coordinator,
            model_input="Ask @Research Bot to inspect the API design.",
            original_message="Ask @Research Bot to inspect the API design.",
            history_dicts=[],
            thread_id="group-1",
            user_id="user-a",
            user_message_record={"id": 101},
            target_model="test-model",
            target_provider_index=0,
            active_interrupts={},
            active_interrupt_owners={},
        )
    ]

    assert [call["bot_id"] for call in agent.calls] == [
        "bot-primary",
        "bot-research",
        "bot-primary",
    ]
    assert len({call["thread_id"] for call in agent.calls}) == 2
    assert agent.calls[0]["bot_runtime"].assigned_connector_ids == ("gmail",)
    assert agent.calls[1]["bot_runtime"].assigned_connector_ids == ("github",)
    assert [message["sender_bot_id"] for message in store.messages] == [
        "bot-primary",
        "bot-research",
        "bot-primary",
    ]
    assert len(store.turn_versions) == 1
    parsed = [json.loads(item[6:]) for item in events if item.startswith("data:")]
    starts = [item["data"]["bot_id"] for item in parsed if item["type"] == "bot_start"]
    assert starts == ["bot-primary", "bot-research", "bot-primary"]
    assert any(item["type"] == "group_done" for item in parsed)


@pytest.mark.asyncio
async def test_group_without_mentions_uses_only_coordinator():
    coordinator = make_bot("bot-primary", "Primary Bot", ["gmail"])
    specialist = make_bot("bot-research", "Research Bot", ["github"])
    agent = FakeAgent()
    store = FakeChatStore()

    _ = [
        event async for event in stream_bot_group(
            agent=agent,
            chat_store=store,
            group={
                "title": "Launch team",
                "coordinator_bot_id": coordinator["id"],
                "members": [coordinator, specialist],
            },
            coordinator=coordinator,
            model_input="Summarize our plan.",
            original_message="Summarize our plan.",
            history_dicts=[],
            thread_id="group-2",
            user_id="user-a",
            user_message_record={"id": 102},
            target_model="test-model",
            target_provider_index=0,
            active_interrupts={},
            active_interrupt_owners={},
        )
    ]

    assert [call["bot_id"] for call in agent.calls] == ["bot-primary"]
    assert [message["sender_bot_id"] for message in store.messages] == ["bot-primary"]
