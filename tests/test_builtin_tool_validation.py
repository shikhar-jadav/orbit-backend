"""Regression tests for built-in tool input validation and memory semantics."""

from __future__ import annotations

import json
import sys
from pathlib import Path

BACKEND_DIR = Path(__file__).resolve().parent.parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

import tools


def test_a2ui_invalid_json_reports_error():
    result = json.loads(tools.render_a2ui_canvas.invoke({"title": "Test", "spec": "{bad json"}))
    assert result["status"] == "error"
    assert "Invalid A2UI JSON" in result["message"]


def test_ask_question_rejects_empty_or_malformed_questions():
    empty = json.loads(tools.ask_question.invoke({"questions": []}))
    malformed = json.loads(tools.ask_question.invoke({
        "questions": [{"question": "Choose", "options": ["Only one"]}]
    }))
    assert empty["status"] == "error"
    assert malformed["status"] == "error"


def test_ask_question_normalizes_valid_options():
    result = json.loads(tools.ask_question.invoke({
        "questions": [{
            "question": "Choose a language?",
            "options": ["Python", {"title": "TypeScript", "description": "Web"}],
        }]
    }))
    assert result["status"] == "question_asked"
    assert result["questions"][0]["options"][1]["title"] == "TypeScript"
    assert result["questions"][0]["allow_custom"] is True


def test_workspace_edit_requires_find_and_replacement():
    result = json.loads(tools.workspace_files.invoke({
        "action": "edit", "file_path": "notes.txt", "content": "new"
    }))
    assert "find_text and replacement are required" in result["error"]


class _MemoryStore:
    def __init__(self):
        self.items = {
            ("user-1", "memories", "same"): {"fact": "fact"},
            ("user-1", "instructions", "same"): {"rule": "rule"},
            ("user-1", "episodes", "same"): {"task": "episode"},
            ("user-1", "preferences", "same"): {"value": "preference"},
        }
        self.deleted = []

    def get(self, namespace, key):
        return self.items.get((*namespace, key))

    def delete_user_memory(self, owner, key):
        self.delete((owner, "memories"), key)

    def delete_user_instruction(self, owner, key):
        self.delete((owner, "instructions"), key)

    def delete_episode(self, owner, key):
        self.delete((owner, "episodes"), key)

    def delete(self, namespace, key):
        self.deleted.append((tuple(namespace), key))
        self.items.pop((*namespace, key), None)


def test_manage_memory_delete_all_deletes_matching_key_in_each_type(monkeypatch):
    import memory_store

    store = _MemoryStore()
    store_token = memory_store.active_memory_store_var.set(store)
    user_token = memory_store.active_user_id_var.set("user-1")
    bot_token = memory_store.active_bot_id_var.set(None)
    try:
        result = json.loads(tools.manage_memory.invoke({
            "action": "delete", "memory_type": "all", "key": "same"
        }))
    finally:
        memory_store.active_memory_store_var.reset(store_token)
        memory_store.active_user_id_var.reset(user_token)
        memory_store.active_bot_id_var.reset(bot_token)

    assert set(result["deleted_types"]) == {"fact", "rule", "episode", "preference"}
    assert len(store.deleted) == 4
