"""Tests for the built-in tavily_search tool."""

from __future__ import annotations

import sys
from pathlib import Path

import httpx
import pytest

BACKEND_DIR = Path(__file__).resolve().parent.parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

import policy_engine  # noqa: E402
import tools  # noqa: E402


def test_tavily_search_registered_in_builtins_and_safe_read():
    assert tools.tavily_search in tools.WORKSPACE_TOOLS
    assert tools.tavily_search in tools.WORKSPACE_AGENT_TOOLS
    assert "tavily_search" in policy_engine.SAFE_READ_TOOLS


def test_tavily_search_missing_api_key(monkeypatch):
    monkeypatch.delenv("TAVILY_API_KEY", raising=False)
    out = tools.tavily_search.invoke({"query": "latest python release"})
    assert "TAVILY_API_KEY" in out


def test_tavily_search_empty_query(monkeypatch):
    monkeypatch.setenv("TAVILY_API_KEY", "tvly-test-key")
    out = tools.tavily_search.invoke({"query": "   "})
    assert "empty" in out.lower()


def test_tavily_search_success(monkeypatch):
    monkeypatch.setenv("TAVILY_API_KEY", "tvly-test-key")
    captured = {}

    def fake_post(url, json=None, timeout=None):
        captured["url"] = url
        captured["json"] = json
        captured["timeout"] = timeout
        req = httpx.Request("POST", url)
        return httpx.Response(
            200,
            request=req,
            json={
                "answer": "Python 3.13 is the latest stable release.",
                "results": [
                    {
                        "title": "Python Releases",
                        "url": "https://www.python.org/downloads/",
                        "content": "Download the latest version of Python.",
                    }
                ],
            },
        )

    monkeypatch.setattr(httpx, "post", fake_post)
    out = tools.tavily_search.invoke({
        "query": "latest python release",
        "search_depth": "advanced",
        "max_results": 25,
        "topic": "general",
    })
    assert captured["url"] == "https://api.tavily.com/search"
    assert captured["json"]["api_key"] == "tvly-test-key"
    assert captured["json"]["max_results"] == 10
    assert captured["json"]["search_depth"] == "advanced"
    assert "Answer: Python 3.13 is the latest stable release." in out
    assert "Python Releases" in out
    assert "https://www.python.org/downloads/" in out


def test_tavily_search_http_error(monkeypatch):
    monkeypatch.setenv("TAVILY_API_KEY", "tvly-bad-key")

    def fake_post(url, json=None, timeout=None):
        req = httpx.Request("POST", url)
        return httpx.Response(401, request=req, text="Invalid API key")

    monkeypatch.setattr(httpx, "post", fake_post)
    out = tools.tavily_search.invoke({"query": "test"})
    assert "HTTP 401" in out
