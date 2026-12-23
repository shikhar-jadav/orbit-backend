import os
import sys
import json
import asyncio
import base64
import html
import hashlib
import httpx
import math
import logging
import mimetypes
import queue
import re
import secrets
import shutil
import subprocess
import tempfile
import time
import urllib.parse
import zipfile
from datetime import datetime, timedelta, timezone
from io import BytesIO
from uuid import uuid4
from pathlib import Path
from typing import List, Optional, Dict, Any
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError
from xml.etree import ElementTree
from pydantic import BaseModel, Field, ValidationError

# Reconfigure stdout/stderr for Unicode safety on Windows
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace", line_buffering=True)
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8", errors="replace", line_buffering=True)

from contextlib import asynccontextmanager
from fastapi import Depends, FastAPI, File, Form, HTTPException, Request, Response, UploadFile
from fastapi.responses import FileResponse, HTMLResponse, StreamingResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from fastapi.middleware.cors import CORSMiddleware
from fastapi.middleware.gzip import GZipMiddleware
from starlette.concurrency import run_in_threadpool
from dotenv import load_dotenv
import yaml
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
import uvicorn
from ag_ui.core import (
    CustomEvent,
    RunAgentInput,
    RunErrorEvent,
    RunFinishedEvent,
    RunStartedEvent,
    TextMessageContentEvent,
    TextMessageEndEvent,
    TextMessageStartEvent,
    ToolCallArgsEvent,
    ToolCallEndEvent,
    ToolCallResultEvent,
    ToolCallStartEvent,
)
from ag_ui.encoder import EventEncoder
from psycopg.errors import UniqueViolation

import auth
from bot_store import BotStore
import marketplace
import mcp_client
import connector_registry
import oauth_providers
from attachment_rag import (
    LARGE_ATTACHMENT_RAG_THRESHOLD_CHARS,
    index_attachment_chunks,
    retrieve_relevant_chunks,
)
from mcp_tool_search import invalidate_mcp_tool_cache
import skill_security
from config_manager import RoundRobinProviderManager
from embedding_manager import RoundRobinEmbeddingManager, RotatingEmbeddings
from agent import ReActAgent
from chat_store import PostgresChatStore
from database import PostgresDatabase
from memory_store import (
    MemoryStoreManager,
    create_memory_store,
    active_user_id_var,
    active_memory_store_var,
    active_bot_id_var,
)
from bot_group_runtime import stream_bot_group
from bot_runtime import (
    BotExecutionContext,
    BotRuntime,
    active_bot_execution_context_var,
    resolve_bot_runtime,
)
from proactive_engine import (
    ProactiveStore,
    ProactiveEngine,
    active_proactive_store_var,
    TriggerCompiler,
)
from credential_vault import (
    CredentialReconnectRequiredError,
    CredentialVaultNotConfiguredError,
)
from proactive_integrations import (
    ProviderIntegrationStore,
    create_github_webhook,
    delete_github_webhook,
    normalize_gmail_message,
    normalize_github_event,
    normalize_slack_event,
    resolve_slack_channel_id,
    verify_github_signature,
    verify_slack_signature,
)
from task_engine import (
    TaskStore,
    TaskStatus,
    TaskEventType,
    DurableExecutionEngine,
)
from tools import AGENT_TOOLS, ALL_AGENT_TOOLS, WORKSPACE_AGENT_TOOLS
from workspace import (
    active_thread_id_var,
    WORKSPACE_ROOT,
    list_files as list_workspace_files_fn,
    read_file as read_workspace_file_fn,
    write_file as write_workspace_file_fn,
    run_code as run_workspace_code_fn,
    resolve_safe_path,
    get_file_preview_data,
    list_workspace_artifacts,
    start_workspace_watcher,
    stop_workspace_watcher,
    subscribe_workspace_changes,
    unsubscribe_workspace_changes,
    configure_workspace_storage,
    delete_workspace,
)
from object_storage import S3ObjectStorage


# ------------------------------------------------------------------------------
# App Initialization & State
# ------------------------------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent
load_dotenv(BASE_DIR / ".env", override=True)
STATIC_DIR = BASE_DIR / "static"
INDEX_FILE = STATIC_DIR / "index.html"
FRONTEND_DIST_DIR = BASE_DIR / "frontend" / "dist"
UPLOADS_DIR = BASE_DIR / "data" / "uploads"
MAX_ATTACHMENT_BYTES = 25 * 1024 * 1024
MAX_ATTACHMENT_COUNT = 10
MAX_THREAD_ATTACHMENT_BYTES = 25 * 1024 * 1024
MAX_THREAD_ATTACHMENT_COUNT = 10
MAX_ATTACHMENT_CONTEXT_CHARS = 30_000
MAX_TOTAL_ATTACHMENT_CONTEXT_CHARS = 60_000
DOCUMENT_TEXT_SPLITTER = RecursiveCharacterTextSplitter(
    chunk_size=1200,
    chunk_overlap=120,
)
MEDIA_TYPES_BY_EXTENSION = {
    ".png": "image/png",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".gif": "image/gif",
    ".webp": "image/webp",
    ".bmp": "image/bmp",
    ".tif": "image/tiff",
    ".tiff": "image/tiff",
    ".heic": "image/heic",
    ".heif": "image/heif",
    ".avif": "image/avif",
    ".wav": "audio/wav",
    ".mp3": "audio/mpeg",
    ".aiff": "audio/aiff",
    ".aac": "audio/aac",
    ".ogg": "audio/ogg",
    ".flac": "audio/flac",
    ".m4a": "audio/mp4",
    ".wma": "audio/x-ms-wma",
    ".mp4": "video/mp4",
    ".mpeg": "video/mpeg",
    ".mov": "video/quicktime",
    ".avi": "video/x-msvideo",
    ".flv": "video/x-flv",
    ".mpg": "video/mpeg",
    ".webm": "video/webm",
    ".wmv": "video/x-ms-wmv",
    ".3gpp": "video/3gpp",
    ".m4v": "video/mp4",
    ".mkv": "video/x-matroska",
}
database: Optional[PostgresDatabase] = None
object_storage: Optional[S3ObjectStorage] = None
chat_store: Optional[PostgresChatStore] = None
memory_store: Optional[MemoryStoreManager] = None
provider_manager: Optional[RoundRobinProviderManager] = None
embedding_manager: Optional[RoundRobinEmbeddingManager] = None
agent: Optional[ReActAgent] = None
task_store: Optional[TaskStore] = None
task_engine: Optional[DurableExecutionEngine] = None
proactive_store: Optional[ProactiveStore] = None
provider_integration_store: Optional[ProviderIntegrationStore] = None
bot_store: Optional[BotStore] = None
proactive_engine: Optional[ProactiveEngine] = None

app = FastAPI(
    title="Orbit • ReAct Agent Server",
    description="Chat workspace with a Python ReAct agent, PostgreSQL memory, and token streaming.",
    version="3.0.0",
)


@app.get("/health", include_in_schema=False)
async def health_check():
    """Lightweight liveness endpoint for deployment health checks."""
    return {"status": "ok"}


@app.exception_handler(CredentialReconnectRequiredError)
async def _credential_reconnect_exception_handler(_request: Request, exc: CredentialReconnectRequiredError):
    return JSONResponse(status_code=409, content={"detail": str(exc)})


@app.exception_handler(CredentialVaultNotConfiguredError)
async def _credential_vault_exception_handler(_request: Request, exc: CredentialVaultNotConfiguredError):
    return JSONResponse(status_code=503, content={"detail": str(exc)})

# Enable CORS (explicit origins required alongside allow_credentials=True)
_default_origins = [
    "http://localhost:5173",
    "http://127.0.0.1:5173",
    "http://localhost:8000",
    "http://127.0.0.1:8000",
    "https://orbit-frontend-smoky.vercel.app",
    "https://orbit-frontend-shikhar-fbd9.vercel.app",
    "https://orbit-frontend.vercel.app",
    "https://orbit-frontend-git-main-shikhar-fbd9.vercel.app",
]
_cors_env = os.getenv("ALLOWED_ORIGINS", "").strip()
_allow_origins = (
    [origin.strip() for origin in _cors_env.split(",") if origin.strip()]
    if _cors_env
    else _default_origins
)

_allow_origin_regex = os.getenv("ALLOWED_ORIGIN_REGEX", "").strip() or None

app.add_middleware(
    CORSMiddleware,
    allow_origins=_allow_origins,
    allow_origin_regex=_allow_origin_regex,
    allow_credentials=True,
    allow_methods=["GET", "HEAD", "POST", "PUT", "PATCH", "DELETE", "OPTIONS"],
    allow_headers=["Authorization", "Content-Type", "X-Requested-With", "X-CSRF-Token"],
)
app.add_middleware(GZipMiddleware, minimum_size=1000)


@app.middleware("http")
async def cookie_auth_origin_guard(request: Request, call_next):
    """Reject cross-site cookie-authenticated writes from untrusted browser origins."""
    if (
        request.method.upper() in {"POST", "PUT", "PATCH", "DELETE"}
        and request.cookies.get(auth.COOKIE_NAME)
        and not request.headers.get("authorization", "").lower().startswith("bearer ")
    ):
        origin = request.headers.get("origin")
        if origin and origin not in _allow_origins:
            if not _allow_origin_regex or not re.fullmatch(_allow_origin_regex, origin):
                return JSONResponse(
                    status_code=403,
                    content={"detail": "Untrusted request origin."},
                )
    return await call_next(request)

_performance_logger = logging.getLogger("orbit.performance")


@app.middleware("http")
async def request_performance_middleware(request: Request, call_next):
    """Expose backend request setup latency without logging query strings or user data."""
    started_at = time.perf_counter()
    try:
        response = await call_next(request)
    except Exception:
        elapsed_ms = (time.perf_counter() - started_at) * 1000
        route = request.scope.get("route")
        route_path = getattr(route, "path", request.url.path)
        _performance_logger.exception(
            "request_failed method=%s route=%s elapsed_ms=%.1f",
            request.method,
            route_path,
            elapsed_ms,
        )
        raise

    elapsed_ms = (time.perf_counter() - started_at) * 1000
    route = request.scope.get("route")
    route_path = getattr(route, "path", request.url.path)
    response.headers["Server-Timing"] = f"app;dur={elapsed_ms:.1f}"
    if elapsed_ms >= 300:
        _performance_logger.warning(
            "slow_request method=%s route=%s status=%s elapsed_ms=%.1f streaming=%s",
            request.method,
            route_path,
            response.status_code,
            elapsed_ms,
            response.headers.get("content-type", "").startswith("text/event-stream"),
        )
    return response


login_rate_limiter = auth.LoginRateLimiter(max_attempts=5, window_seconds=900)
discover_rate_limiter = auth.LoginRateLimiter(max_attempts=30, window_seconds=300)
otp_cooldown_limiter = auth.LoginRateLimiter(
    max_attempts=1, window_seconds=auth.OTP_RESEND_COOLDOWN_SECONDS
)
otp_burst_limiter = auth.LoginRateLimiter(max_attempts=10, window_seconds=900)
get_current_user_optional, require_user, require_admin = auth.make_auth_dependencies(
    lambda: chat_store
)


def _get_owned_thread_or_404(thread_id: str, current_user: Dict[str, Any]) -> Dict[str, Any]:
    if chat_store is None:
        raise RuntimeError("The PostgreSQL application stores are not initialized.")
    thread = chat_store.get_thread(thread_id, user_id=current_user["user_id"])
    if thread is None:
        raise HTTPException(status_code=404, detail="Conversation not found.")
    return thread


def _workspace_id_for_thread(thread_id: str, current_user: Dict[str, Any]) -> str:
    """Bot conversations share that bot's private workspace across its threads."""
    if bot_store is not None:
        bot = bot_store.get_bot_for_thread(str(current_user["user_id"]), str(thread_id))
        if bot:
            return f"bot_{bot['id']}"
    return str(thread_id)


def _resolve_bot_execution_context(
    user_id: str,
    thread_id: Optional[str],
) -> tuple[Optional[BotRuntime], BotExecutionContext]:
    """Resolve bot runtime, workspace, and memory namespace for an agent execution path."""
    bot_runtime = resolve_bot_runtime(bot_store, str(user_id), str(thread_id) if thread_id else None)
    exec_ctx = BotExecutionContext.create(
        user_id=str(user_id),
        bot_runtime=bot_runtime,
        thread_id=str(thread_id) if thread_id else None,
    )
    active_user_id_var.set(exec_ctx.user_id)
    active_memory_store_var.set(memory_store)
    active_proactive_store_var.set(proactive_store)
    active_bot_id_var.set(exec_ctx.bot_id)
    active_thread_id_var.set(exec_ctx.workspace_id)
    active_bot_execution_context_var.set(exec_ctx)
    return bot_runtime, exec_ctx


def _bot_run_kwargs(
    bot_runtime: Optional[BotRuntime],
    thread_id: Optional[str],
) -> Dict[str, Any]:
    """Return consistent bot runtime arguments for agent.astream_run callers."""
    if bot_runtime is None:
        return {"thread_id": str(thread_id) if thread_id else None}
    return {
        "bot_id": bot_runtime.bot_id,
        "bot_name": bot_runtime.name,
        "bot_description": bot_runtime.description,
        "bot_instructions": bot_runtime.instructions,
        "bot_personality": bot_runtime.personality,
        "bot_capabilities": bot_runtime.capabilities,
        "bot_system_prompt": bot_runtime.system_prompt,
        "thread_id": str(thread_id) if thread_id else None,
        "bot_runtime": bot_runtime,
    }


def _require_owned_thread(thread_id: str, current_user: Dict[str, Any]) -> None:
    if chat_store is None:
        raise RuntimeError("The PostgreSQL application stores are not initialized.")
    if not chat_store.thread_exists(thread_id, user_id=current_user["user_id"]):
        raise HTTPException(status_code=404, detail="Conversation not found.")


def _cleanup_thread_assets(thread_ids: List[str], storage_names: List[str]) -> None:
    if object_storage is None:
        raise RuntimeError("Object storage is not initialized.")
    for storage_name in storage_names:
        if storage_name:
            object_storage.delete(storage_name)
    ws_root = WORKSPACE_ROOT.resolve()
    for tid in thread_ids:
        safe_tid = "".join(c for c in tid if c.isalnum() or c in ("-", "_"))
        if not safe_tid:
            continue
        object_storage.delete_prefix(f"workspaces/{safe_tid}")
        target_dir = (ws_root / safe_tid).resolve()
        if target_dir.parent == ws_root and target_dir.is_dir():
            shutil.rmtree(target_dir, ignore_errors=True)

