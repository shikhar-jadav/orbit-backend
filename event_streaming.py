"""Python-native helpers for forwarding Orbit agent events and formatting SSE."""

from __future__ import annotations

import json
from typing import Any, AsyncGenerator, Dict


async def stream_raw_events(stream) -> AsyncGenerator[Dict[str, Any], None]:
    """Forward events from either a synchronous or asynchronous Python iterable."""
    try:
        if hasattr(stream, "__aiter__"):
            async for event in stream:
                if isinstance(event, dict):
                    yield event
        else:
            for event in stream:
                if isinstance(event, dict):
                    yield event
    except Exception as exc:
        yield {"type": "error", "data": {"error": str(exc)}}


def format_sse_event(event_type: str, data: Any) -> str:
    """Format a JSON payload as a Server-Sent Event."""
    json_data = json.dumps(data, ensure_ascii=False, default=str)
    return f"event: {event_type}\ndata: {json_data}\n\n"


class StreamEventAdapter:
    """Pass through native Python agent events while tracking final streamed text."""

    def __init__(self, stream):
        self.stream = stream
        self._final_text = ""

    async def to_orbit_events(self) -> AsyncGenerator[Dict[str, Any], None]:
        completed = False
        async for event in stream_raw_events(self.stream):
            event_type = event.get("type")
            data = event.get("data") or {}
            if event_type == "token":
                self._final_text += str(data.get("token") or "")
            elif event_type == "done":
                completed = True
                content = data.get("content")
                if isinstance(content, str):
                    self._final_text = content
            yield event

        if not completed:
            yield {"type": "done", "data": {"content": self._final_text.strip()}}
