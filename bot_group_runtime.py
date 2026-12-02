"""Sequential multi-Bot group orchestration on top of the isolated Bot runtime."""
from __future__ import annotations

import asyncio
import json
from typing import Any, AsyncGenerator, Dict, List, Optional
from uuid import uuid4

from bot_runtime import BotRuntime


def _sse(event: Dict[str, Any]) -> str:
    return f"data: {json.dumps(event, ensure_ascii=False)}\\n\\n"


async def stream_bot_group(
    *,
    agent: Any,
    chat_store: Any,
    group: Dict[str, Any],
    coordinator: Dict[str, Any],
    model_input: str,
    original_message: str,
    history_dicts: List[Dict[str, Any]],
    thread_id: str,
    user_id: str,
    user_message_record: Optional[Dict[str, Any]],
    target_model: Optional[str],
    target_provider_index: Optional[int],
    active_interrupts: Dict[str, Any],
    active_interrupt_owners: Dict[str, str],
) -> AsyncGenerator[str, None]:
    """Stream one shared group turn while isolating each Bot's execution state."""
    members = [
        item for item in (group.get("members") or [])
        if isinstance(item, dict)
        and item.get("id")
        and str(item.get("user_id") or "") == user_id
        and item.get("instructions") is not None
    ]
    if not members:
        yield _sse({"type": "error", "data": {"error": "This group has no available Bot participants."}})
        return

    coordinator_id = str(coordinator.get("id") or "")
    coordinator_member = next((item for item in members if str(item.get("id")) == coordinator_id), None)
    if not coordinator_member:
        yield _sse({"type": "error", "data": {"error": "The group coordinator is no longer a participant."}})
        return

    message_lower = original_message.casefold()
    mentioned = [
        item for item in members
        if str(item.get("id")) != coordinator_id
        and f"@{str(item.get('name') or '').casefold()}" in message_lower
    ]
    has_handoffs = bool(mentioned)
    specs: List[Dict[str, Any]] = (
        [{"bot": coordinator_member, "phase": "plan"}]
        + [{"bot": item, "phase": "delegate"} for item in mentioned]
        + [{"bot": coordinator_member, "phase": "synthesis"}]
        if has_handoffs
        else [{"bot": coordinator_member, "phase": "answer"}]
    )

    plan_text = ""
    contributions: List[Dict[str, str]] = []
    final_content = ""
    for spec in specs:
        record = spec["bot"]
        bot_id = str(record["id"])
        bot_name = str(record.get("name") or "Orbit Bot")
        phase = str(spec["phase"])
        runtime = BotRuntime.from_bot_record(record, user_id=user_id)
        checkpoint_thread_id = f"group-{thread_id}-{bot_id}"
        run_history = list(history_dicts)

        if phase == "plan":
            specialist_names = ", ".join(str(item.get("name") or "") for item in mentioned)
            query = (
                f"You are the coordinator for the group '{group.get('title') or 'Bot group'}'. "
                f"The user explicitly addressed these specialist Bots: {specialist_names}. "
                "Create a short, actionable handoff plan. Do not impersonate the specialists "
                "or provide the final answer yet.\n\n"
                f"Original user request:\\n{model_input}"
            )
        elif phase == "delegate":
            run_history.extend([
                {"role": "user", "content": model_input},
                {"role": "assistant", "content": plan_text},
            ])
            query = (
                f"You are {bot_name}, a specialist in the group '{group.get('title') or 'Bot group'}'. "
                "Complete the work assigned to your specialty. Use only your own Bot identity, "
                "memory, workspace and assigned capabilities. Do not claim to be another Bot. "
                "Give a concrete contribution the coordinator can synthesize.\n\n"
                f"Original user request:\\n{model_input}\\n\\n"
                f"Coordinator handoff:\\n{plan_text}"
            )
        elif phase == "synthesis":
            run_history.extend([
                {"role": "user", "content": model_input},
                {"role": "assistant", "content": plan_text},
            ])
            for contribution in contributions:
                run_history.append({
                    "role": "assistant",
                    "content": f"{contribution['bot_name']} contribution:\\n{contribution['content']}",
                })
            contributions_text = "\\n\\n".join(
                f"{item['bot_name']}:\\n{item['content']}" for item in contributions
            )
            query = (
                "You are the group's coordinator. Synthesize the specialist contributions into "
                "one complete answer. Resolve inconsistencies, clearly state any gaps, and do not "
                "claim that work was done unless the specialist output confirms it.\n\n"
                f"Original user request:\\n{model_input}\\n\\n"
                f"Coordinator plan:\\n{plan_text}\\n\\n"
                f"Specialist contributions:\\n{contributions_text}"
            )
        else:
            query = model_input

        yield _sse({"type": "bot_start", "data": {"bot_id": bot_id, "bot_name": bot_name, "phase": phase}})
        try:
            await asyncio.to_thread(agent.save_user_checkpoint, checkpoint_thread_id, query)
            tools: List[Dict[str, Any]] = []
            parts: List[Dict[str, Any]] = []
            async for event in agent.astream_run(
                user_query=query,
                chat_history=run_history,
                target_provider_index=target_provider_index,
                target_model=target_model,
                target_user_id=user_id,
                chat_store=chat_store,
                active_interrupts=active_interrupts,
                active_interrupt_owners=active_interrupt_owners,
                bot_id=runtime.bot_id,
                bot_name=runtime.name,
                bot_description=runtime.description,
                bot_instructions=runtime.instructions,
                bot_personality=runtime.personality,
                bot_capabilities=runtime.capabilities,
                bot_runtime=runtime,
                thread_id=checkpoint_thread_id,
            ):
                event_type = str(event.get("type") or "")
                data = event.get("data") if isinstance(event.get("data"), dict) else {}

                if event_type == "token":
                    token = str(data.get("token") or "")
                    if token:
                        if parts and parts[-1].get("type") == "text":
                            parts[-1]["text"] += token
                        else:
                            parts.append({"type": "text", "text": token})
                elif event_type == "tool_start":
                    item = {
                        "id": str(data.get("tool_call_id") or uuid4().hex),
                        "name": str(data.get("tool") or "tool"),
                        "args": data.get("args") if isinstance(data.get("args"), dict) else {},
                        "status": "running",
                    }
                    tools.append(item)
                    parts.append({"type": "tool", "tool": item})
                elif event_type == "tool_end":
                    tool_id = str(data.get("tool_call_id") or "")
                    tool_name = str(data.get("tool") or "")
                    output = str(data.get("output") or "")
                    for item in tools:
                        if item["id"] == tool_id or (not item.get("output") and item["name"] == tool_name):
                            item["output"] = output
                            item["status"] = "done"
                    for part in parts:
                        if part.get("type") == "tool":
                            item = part.get("tool") or {}
                            if item.get("id") == tool_id or (not item.get("output") and item.get("name") == tool_name):
                                item["output"] = output
                                item["status"] = "done"

                    if data.get("tool") == "render_a2ui_canvas":
                        try:
                            parsed = json.loads(output)
                            canvas = chat_store.add_canvas(
                                thread_id, parsed.get("title", "A2UI Canvas"), parsed.get("spec", {})
                            )
                            yield _sse({"type": "a2ui_canvas", "data": canvas})
                        except Exception:
                            pass
                    elif data.get("tool") == "create_artifact":
                        try:
                            parsed = json.loads(output)
                            artifact = chat_store.add_artifact(
                                thread_id,
                                parsed.get("title", "Artifact"),
                                parsed.get("artifact_type", "code"),
                                parsed.get("content", ""),
                                language=parsed.get("language", ""),
                                turn_id=user_message_record["id"] if user_message_record else None,
                            )
                            yield _sse({"type": "artifact_created", "data": artifact})
                        except Exception:
                            pass

                elif event_type == "done":
                    content = str(data.get("content") or "")
                    final_parts = list(parts)
                    has_text = any(
                        part.get("type") == "text" and str(part.get("text") or "").strip()
                        for part in final_parts
                    )
                    if content.strip() and not has_text:
                        final_parts.append({"type": "text", "text": content.strip()})
                    message_record = chat_store.add_message(
                        thread_id,
                        "assistant",
                        content,
                        tools=tools,
                        parts=final_parts,
                        sender_bot_id=bot_id,
                    )
                    await asyncio.to_thread(
                        agent.save_assistant_checkpoint, checkpoint_thread_id, content
                    )
                    if phase == "plan":
                        plan_text = content
                    elif phase == "delegate":
                        contributions.append({
                            "bot_id": bot_id, "bot_name": bot_name, "content": content
                        })
                    elif phase in {"answer", "synthesis"}:
                        final_content = content
                        if user_message_record:
                            chat_store.add_turn_version(
                                user_message_record["id"],
                                message_record["id"],
                                original_message,
                                content,
                                tools=tools,
                                parts=final_parts,
                            )

                elif event_type == "error":
                    yield _sse({
                        "type": "error",
                        "data": {
                            "error": str(data.get("error") or f"{bot_name} encountered an error."),
                            "bot_id": bot_id,
                            "bot_name": bot_name,
                        },
                    })
                    return

                forwarded = dict(event)
                forwarded_data = dict(data)
                forwarded_data.update({"bot_id": bot_id, "bot_name": bot_name, "phase": phase})
                forwarded["data"] = forwarded_data
                yield _sse(forwarded)

        except Exception as exc:
            yield _sse({
                "type": "error",
                "data": {"error": str(exc), "bot_id": bot_id, "bot_name": bot_name},
            })
            return

    if final_content:
        yield _sse({
            "type": "group_done",
            "data": {"thread_id": thread_id, "coordinator_bot_id": str(coordinator.get("id") or "")},
        })
