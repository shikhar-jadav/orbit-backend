"""Async HTTP / Streamable-MCP & HTTP+SSE client helpers for personal user MCP connectors."""

from __future__ import annotations

import asyncio
import base64
import hashlib
import ipaddress
import json
import os
import re
import socket
import time
from threading import Lock
from typing import Any, Dict, List, Optional, Tuple
from datetime import timedelta
from urllib.parse import urljoin, urlparse, urlunparse

import httpx
from langchain_mcp_adapters.client import MultiServerMCPClient
from langchain_mcp_adapters.tools import load_mcp_tools


async def close_shared_mcp_http_client() -> None:
    """No-op shutdown hook; langchain-mcp-adapters manages per-session HTTP clients."""
    return None


READ_ONLY_TOOL_PREFIXES = (
    "get_",
    "list_",
    "read_",
    "search_",
    "query_",
    "fetch_",
    "find_",
    "lookup_",
    "describe_",
    "inspect_",
    "explain_",
    "view_",
    "show_",
)

DESTRUCTIVE_TOOL_TOKENS = {
    "create",
    "add",
    "new",
    "insert",
    "update",
    "modify",
    "patch",
    "edit",
    "delete",
    "remove",
    "drop",
    "destroy",
    "purge",
    "clear",
    "write",
    "send",
    "post",
    "publish",
    "trigger",
    "execute",
    "run",
    "mutate",
    "set",
    "move",
    "restore",
    "cancel",
    "stop",
    "spawn",
    "duplicate",
}

READ_ONLY_TOOL_TOKENS = {
    "get",
    "list",
    "read",
    "search",
    "query",
    "fetch",
    "find",
    "lookup",
    "describe",
    "inspect",
    "explain",
    "view",
    "show",
    "check",
}


def is_mcp_tool_read_only(name: str, annotations: Optional[Dict[str, Any]] = None) -> bool:
    """Determine whether an MCP tool is read-only (safe to execute without mutation)."""
    if isinstance(annotations, dict) and "readOnlyHint" in annotations:
        return bool(annotations["readOnlyHint"])

    clean = (name or "").lower().strip()
    if clean.startswith(READ_ONLY_TOOL_PREFIXES):
        return True

    tokens = [t for t in re.split(r"[-_]", clean) if t]
    if any(t in DESTRUCTIVE_TOOL_TOKENS for t in tokens):
        return False
    return any(t in READ_ONLY_TOOL_TOKENS for t in tokens)

UNSUPPORTED_SCHEMA_KEYS = {
    "$schema",
    "$id",
    "$comment",
    "$anchor",
    "$dynamicRef",
    "$dynamicAnchor",
    "examples",
    "default",
    "readOnly",
    "writeOnly",
    "deprecated",
}


MAX_MCP_RESPONSE_BYTES = 4 * 1024 * 1024  # 4 MB response size guard

_SSRF_BLOCKED_NETWORKS = (
    ipaddress.ip_network("10.0.0.0/8"),
    ipaddress.ip_network("172.16.0.0/12"),
    ipaddress.ip_network("192.168.0.0/16"),
    ipaddress.ip_network("127.0.0.0/8"),
    ipaddress.ip_network("169.254.0.0/16"),
    ipaddress.ip_network("100.64.0.0/10"),
    ipaddress.ip_network("0.0.0.0/8"),
    ipaddress.ip_network("::1/128"),
    ipaddress.ip_network("fc00::/7"),
    ipaddress.ip_network("fe80::/10"),
)

_CLOUD_METADATA_HOSTS = frozenset({
    "metadata.google.internal",
    "metadata.goog",
    "169.254.169.254",
    "fd00:ec2::254",
})

_LOCALHOST_HOSTNAMES = frozenset({
    "localhost",
    "localhost.localdomain",
    "ip6-localhost",
    "ip6-loopback",
})


def _check_ip_allowed(ip: ipaddress._BaseAddress, *, allow_private: bool = False) -> None:
    if ip.is_link_local or ip.is_multicast:
        raise ValueError("Link-local and multicast addresses are not allowed.")
    if not allow_private:
        for net in _SSRF_BLOCKED_NETWORKS:
            if ip in net:
                raise ValueError(
                    f"Connections to private, loopback, link-local, or reserved IP addresses are not allowed ({ip})."
                )
        if ip.is_private or ip.is_loopback or ip.is_reserved or ip.is_unspecified:
            raise ValueError(
                f"Connections to private, loopback, link-local, or reserved IP addresses are not allowed ({ip})."
            )


def validate_mcp_url(
    raw_url: str,
    *,
    allow_private: bool = False,
    require_https: bool = False,
) -> str:
    """Validate and normalize a user-supplied HTTP(S) MCP server URL with SSRF protection."""
    trimmed = (raw_url or "").strip()
    if not trimmed:
        raise ValueError("MCP server URL is required.")
    parsed = urlparse(trimmed)
    allowed_schemes = {"https"} if require_https else {"http", "https"}
    if parsed.scheme not in allowed_schemes or not parsed.netloc or not parsed.hostname:
        if require_https:
            raise ValueError("MCP server URL must use https://.")
        raise ValueError("Enter a valid http:// or https:// MCP server URL.")
    if parsed.username is not None or parsed.password is not None:
        raise ValueError("Do not embed usernames or passwords in an MCP URL; use secure connector credentials.")
    if parsed.fragment:
        raise ValueError("MCP server URL must not include a fragment.")
    try:
        parsed.port  # Validate that any explicit port is in the allowed numeric range.
    except ValueError as exc:
        raise ValueError("MCP server URL contains an invalid port.") from exc

    hostname = parsed.hostname.lower().rstrip(".")
    if hostname in _CLOUD_METADATA_HOSTS:
        raise ValueError("Access to cloud metadata hosts is blocked.")
    if not allow_private and hostname in _LOCALHOST_HOSTNAMES:
        raise ValueError("Connections to loopback/localhost addresses are not allowed.")

    ip_obj: Optional[ipaddress._BaseAddress] = None
    try:
        ip_obj = ipaddress.ip_address(hostname)
    except ValueError:
        ip_obj = None

    if ip_obj is not None:
        _check_ip_allowed(ip_obj, allow_private=allow_private)

    return trimmed


async def _validate_mcp_url_target(
    raw_url: str,
    *,
    allow_private: bool = False,
    require_https: bool = False,
    dns_timeout: float = 3.0,
) -> str:
    """Validate URL syntax and reject hostnames resolving to non-public IPs."""
    url = validate_mcp_url(
        raw_url,
        allow_private=allow_private,
        require_https=require_https,
    )
    parsed = urlparse(url)
    hostname = (parsed.hostname or "").lower().rstrip(".")
    try:
        ipaddress.ip_address(hostname)
        return url  # Literal addresses were already checked by validate_mcp_url.
    except ValueError:
        pass

    if allow_private:
        return url

    port = parsed.port or (443 if parsed.scheme == "https" else 80)
    try:
        records = await asyncio.wait_for(
            asyncio.to_thread(
                socket.getaddrinfo,
                hostname,
                port,
                0,
                socket.SOCK_STREAM,
            ),
            timeout=max(0.1, min(float(dns_timeout), 10.0)),
        )
    except asyncio.TimeoutError as exc:
        raise ValueError("MCP hostname DNS lookup timed out.") from exc
    except OSError as exc:
        raise ValueError("MCP hostname could not be resolved.") from exc

    addresses = {
        str(record[4][0]).split("%", 1)[0]
        for record in records
        if len(record) > 4 and record[4]
    }
    if not addresses:
        raise ValueError("MCP hostname did not resolve to an IP address.")
    for address in addresses:
        try:
            ip = ipaddress.ip_address(address)
        except ValueError as exc:
            raise ValueError("MCP hostname returned an invalid IP address.") from exc
        _check_ip_allowed(ip, allow_private=False)
    return url


async def _validate_mcp_oauth_redirect_uri(raw_url: str) -> str:
    """Permit HTTPS callbacks, or HTTP loopback callbacks for local development only."""
    parsed = urlparse((raw_url or "").strip())
    hostname = (parsed.hostname or "").lower().rstrip(".")
    if parsed.username is not None or parsed.password is not None or parsed.fragment or parsed.query:
        raise ValueError("OAuth redirect URI must not contain credentials, query strings, or fragments.")
    if parsed.scheme == "https":
        return await _validate_mcp_url_target(raw_url, require_https=True)
    if parsed.scheme == "http" and hostname in {"localhost", "127.0.0.1", "::1"}:
        return await _validate_mcp_url_target(raw_url, allow_private=True)
    raise ValueError("OAuth redirect URI must use HTTPS, except for localhost development callbacks.")


def _mcp_httpx_client_factory(
    headers: Optional[Dict[str, str]] = None,
    timeout: Optional[httpx.Timeout] = None,
    auth: Optional[httpx.Auth] = None,
) -> httpx.AsyncClient:
    """Create an MCP HTTP client without environment proxies or redirect following."""
    return httpx.AsyncClient(
        headers=headers,
        timeout=timeout,
        auth=auth,
        follow_redirects=False,
        trust_env=False,
    )


def _base_mcp_headers(custom_headers: Optional[Dict[str, str]] = None) -> Dict[str, str]:
    headers: Dict[str, str] = {
        "Accept": "application/json, text/event-stream",
        "Content-Type": "application/json",
        "User-Agent": "OrbitAgentStudio-MCP/1.0",
    }
    if custom_headers:
        for k, v in custom_headers.items():
            key = str(k).strip()
            if key and key.lower() not in {"host", "content-length"}:
                headers[key] = str(v)
    return headers


def parse_mcp_text(text: str, content_type: str = "") -> Optional[Dict[str, Any]]:
    """Extract a JSON-RPC payload from buffered JSON or SSE response text."""
    stripped_body = (text or "").strip()
    if not stripped_body:
        return None
    ctype = (content_type or "").lower()
    if "application/json" in ctype or stripped_body.startswith("{"):
        try:
            parsed = json.loads(stripped_body)
            return parsed if isinstance(parsed, dict) else None
        except json.JSONDecodeError:
            pass

    last_obj: Optional[Dict[str, Any]] = None
    for line in stripped_body.splitlines():
        stripped = line.strip()
        if not stripped.startswith("data:"):
            continue
        raw_data = stripped[5:].strip()
        if not raw_data or raw_data == "[DONE]":
            continue
        try:
            obj = json.loads(raw_data)
            if isinstance(obj, dict):
                if "result" in obj or "error" in obj:
                    return obj
                last_obj = obj
        except json.JSONDecodeError:
            continue
    return last_obj


def parse_mcp_payload(response: httpx.Response) -> Optional[Dict[str, Any]]:
    """Extract a JSON-RPC payload from an httpx.Response."""
    return parse_mcp_text(response.text, response.headers.get("content-type", ""))


def sanitize_tool_schema(schema: Any) -> Dict[str, Any]:
    """Normalize an MCP JSON Schema for OpenAI/Groq/Gemini-compatible tool binding."""

    def _clean(node: Any) -> Any:
        if not isinstance(node, dict):
            return node
        cleaned: Dict[str, Any] = {}
        for k, v in node.items():
            if k in UNSUPPORTED_SCHEMA_KEYS:
                continue
            if k == "properties" and isinstance(v, dict):
                cleaned["properties"] = {str(pk): _clean(pv) for pk, pv in v.items()}
            elif k == "items":
                if isinstance(v, dict):
                    cleaned["items"] = _clean(v)
                elif isinstance(v, list):
                    cleaned["items"] = [_clean(item) for item in v]
            elif k in {"anyOf", "oneOf", "allOf"} and isinstance(v, list):
                cleaned[k] = [_clean(item) for item in v]
            elif k == "required" and isinstance(v, list):
                cleaned["required"] = [str(r) for r in v if r is not None]
            elif k == "enum" and isinstance(v, list) and len(v) > 0:
                cleaned["enum"] = v
            else:
                cleaned[k] = v

        if cleaned.get("type") == "object" and "properties" not in cleaned:
            cleaned["properties"] = {}
        return cleaned

    normalized = _clean(schema) if isinstance(schema, dict) else {}
    if not isinstance(normalized, dict):
        normalized = {}
    if normalized.get("type") != "object":
        normalized["type"] = "object"
    if not isinstance(normalized.get("properties"), dict):
        normalized["properties"] = {}
    return normalized


def normalize_mcp_tool(raw_tool: Dict[str, Any]) -> Dict[str, Any]:
    """Normalize an MCP tools/list tool definition cleanly for UI & runtime."""
    name = str(raw_tool.get("name", "")).strip()
    description = str(raw_tool.get("description", "") or "").strip()
    input_schema = raw_tool.get("inputSchema")
    if not isinstance(input_schema, dict):
        input_schema = {"type": "object", "properties": {}}
    annotations = raw_tool.get("annotations")
    read_only = is_mcp_tool_read_only(name, annotations if isinstance(annotations, dict) else None)
    return {
        "name": name,
        "description": description,
        "inputSchema": input_schema,
        "readOnlyHint": read_only,
    }


def _protected_resource_url(mcp_url: str) -> str:
    parsed = urlparse(mcp_url)
    return urlunparse((parsed.scheme, parsed.netloc, "/.well-known/oauth-protected-resource", "", "", ""))


def _parse_www_authenticate(header: str) -> Dict[str, str]:
    """Parse WWW-Authenticate header parameters according to RFC 9728 / RFC 6750."""
    out: Dict[str, str] = {}
    if not header:
        return out
    parts = header.strip().split(None, 1)
    if parts:
        out["scheme"] = parts[0]
        if len(parts) > 1:
            matches = re.findall(r'([a-zA-Z0-9_-]+)\s*=\s*(?:"([^"]*)"|([^,\s]+))', parts[1])
            for k, v1, v2 in matches:
                out[k.lower()] = v1 if v1 != "" else v2
    return out


_DYN_REG_CACHE: Dict[Tuple[str, str, str], Tuple[str, Optional[str]]] = {}


async def register_mcp_oauth_client(
    client: httpx.AsyncClient,
    registration_endpoint: str,
    redirect_uri: str,
    *,
    client_name: str = "Orbit",
    user_id: str,
) -> Tuple[Optional[str], Optional[str]]:
    """Register one OAuth client per user/registration endpoint/redirect URI."""
    owner = str(user_id or "").strip()
    if not owner:
        raise ValueError("A user id is required to isolate OAuth client registration.")
    endpoint = await _validate_mcp_url_target(registration_endpoint, require_https=True)
    safe_redirect_uri = await _validate_mcp_oauth_redirect_uri(redirect_uri)
    cache_key = (owner, endpoint, safe_redirect_uri)
    cached = _DYN_REG_CACHE.get(cache_key)
    if cached:
        return cached

    payload = {
        "client_name": str(client_name or "Orbit")[:120],
        "redirect_uris": [safe_redirect_uri],
        "grant_types": ["authorization_code", "refresh_token"],
        "response_types": ["code"],
        "token_endpoint_auth_method": "none",
        "application_type": "web",
    }
    response = await client.post(
        endpoint,
        json=payload,
        timeout=10.0,
        follow_redirects=False,
    )
    response.raise_for_status()
    try:
        data = response.json()
    except (ValueError, json.JSONDecodeError) as exc:
        raise RuntimeError("OAuth registration endpoint returned invalid JSON.") from exc
    if not isinstance(data, dict):
        raise RuntimeError("OAuth registration endpoint returned an invalid response.")
    client_id = str(data.get("client_id") or "").strip()
    client_secret_value = data.get("client_secret")
    client_secret = str(client_secret_value).strip() if client_secret_value else None
    if not client_id:
        raise RuntimeError("OAuth registration response did not contain a client_id.")
    result = (client_id, client_secret)
    _DYN_REG_CACHE[cache_key] = result
    return result


def _oauth_token_request_auth(
    payload: Dict[str, str],
    client_id: str,
    client_secret: Optional[str],
    method: Optional[str],
) -> Tuple[Dict[str, str], Optional[httpx.BasicAuth]]:
    """Apply the OAuth client's advertised token-endpoint authentication method."""
    selected = (method or ("client_secret_basic" if client_secret else "none")).strip().lower()
    if selected == "client_secret_basic":
        if not client_secret:
            raise ValueError("OAuth provider requires a client secret for client_secret_basic.")
        # RFC 6749 client authentication uses HTTP Basic; do not send a second
        # client identifier in the form body.
        body = dict(payload)
        body.pop("client_id", None)
        return body, httpx.BasicAuth(str(client_id), str(client_secret))
    if selected == "client_secret_post":
        if not client_secret:
            raise ValueError("OAuth provider requires a client secret for client_secret_post.")
        return {**payload, "client_secret": str(client_secret)}, None
    if selected == "none":
        return payload, None
    raise ValueError(f"Unsupported OAuth token endpoint authentication method: {selected}")


async def exchange_mcp_oauth_code(
    client: httpx.AsyncClient,
    *,
    token_endpoint: str,
    code: str,
    redirect_uri: str,
    code_verifier: str,
    client_id: str,
    client_secret: Optional[str] = None,
    token_endpoint_auth_method: Optional[str] = None,
    resource: Optional[str] = None,
) -> Dict[str, Any]:
    """Exchange an authorization code using PKCE and the provider's token auth method."""
    endpoint = await _validate_mcp_url_target(token_endpoint, require_https=True)
    safe_redirect_uri = await _validate_mcp_oauth_redirect_uri(redirect_uri)
    payload = {
        "grant_type": "authorization_code",
        "code": str(code),
        "redirect_uri": safe_redirect_uri,
        "code_verifier": str(code_verifier),
        "client_id": str(client_id),
    }
    if resource:
        payload["resource"] = str(resource)
    payload, auth = _oauth_token_request_auth(
        payload, client_id, client_secret, token_endpoint_auth_method
    )
    response = await client.post(
        endpoint,
        data=payload,
        auth=auth,
        timeout=15.0,
        follow_redirects=False,
    )
    response.raise_for_status()
    try:
        data = response.json()
    except (ValueError, json.JSONDecodeError) as exc:
        raise RuntimeError("OAuth token endpoint returned invalid JSON.") from exc
    if not isinstance(data, dict) or not data.get("access_token"):
        raise RuntimeError("OAuth token endpoint did not return an access_token.")
    return data


async def refresh_mcp_oauth_token(
    client: httpx.AsyncClient,
    token_endpoint: str,
    refresh_token: str,
    client_id: str,
    client_secret: Optional[str] = None,
    *,
    token_endpoint_auth_method: Optional[str] = None,
    resource: Optional[str] = None,
) -> Dict[str, Any]:
    """Rotate OAuth tokens using the provider's token-endpoint authentication method."""
    endpoint = await _validate_mcp_url_target(token_endpoint, require_https=True)
    payload = {
        "grant_type": "refresh_token",
        "refresh_token": str(refresh_token),
        "client_id": str(client_id),
    }
    if resource:
        payload["resource"] = str(resource)
    payload, auth = _oauth_token_request_auth(
        payload, client_id, client_secret, token_endpoint_auth_method
    )
    response = await client.post(
        endpoint,
        data=payload,
        auth=auth,
        timeout=15.0,
        follow_redirects=False,
    )
    response.raise_for_status()
    try:
        data = response.json()
    except (ValueError, json.JSONDecodeError) as exc:
        raise RuntimeError("OAuth refresh endpoint returned invalid JSON.") from exc
    if not isinstance(data, dict) or not data.get("access_token"):
        raise RuntimeError("OAuth token endpoint did not return an access_token.")
    return data


async def revoke_mcp_oauth_token(
    client: httpx.AsyncClient,
    revocation_endpoint: str,
    token: str,
    *,
    client_id: Optional[str] = None,
    client_secret: Optional[str] = None,
    token_type_hint: str = "access_token",
    token_endpoint_auth_method: Optional[str] = None,
) -> None:
    """Revoke an access or refresh token using the provider's advertised auth method."""
    endpoint = await _validate_mcp_url_target(revocation_endpoint, require_https=True)
    payload = {
        "token": str(token),
        "token_type_hint": str(token_type_hint or "access_token"),
    }
    if client_id:
        payload, auth = _oauth_token_request_auth(
            payload, client_id, client_secret, token_endpoint_auth_method
        )
    else:
        auth = None
    response = await client.post(
        endpoint,
        data=payload,
        auth=auth,
        timeout=10.0,
        follow_redirects=False,
    )
    response.raise_for_status()


def generate_pkce_pair() -> Tuple[str, str]:
    """Generate PKCE verifier and S256 challenge pair."""
    verifier = base64.urlsafe_b64encode(os.urandom(32)).decode("utf-8").rstrip("=")
    challenge = base64.urlsafe_b64encode(
        hashlib.sha256(verifier.encode("utf-8")).digest()
    ).decode("utf-8").rstrip("=")
    return verifier, challenge


async def discover_mcp_oauth_metadata(
    client: httpx.AsyncClient,
    mcp_url: str,
    www_auth_header: str = "",
) -> Optional[Dict[str, Any]]:
    """Discover OAuth metadata without following redirects or contacting private hosts."""
    try:
        safe_mcp_url = await _validate_mcp_url_target(mcp_url)
    except ValueError:
        return None

    parsed_auth = _parse_www_authenticate(www_auth_header)
    parsed_url = urlparse(safe_mcp_url)
    require_https = parsed_url.scheme == "https"
    meta_url = parsed_auth.get("resource_metadata")
    origin = f"{parsed_url.scheme}://{parsed_url.netloc}"
    if not meta_url:
        meta_url = f"{origin}/.well-known/oauth-protected-resource"

    try:
        meta_url = await _validate_mcp_url_target(
            str(meta_url), require_https=require_https
        )
        r_meta = await client.get(meta_url, timeout=5.0, follow_redirects=False)
        resource_meta = r_meta.json() if r_meta.status_code == 200 else None
        if not isinstance(resource_meta, dict):
            resource_meta = None
    except Exception:
        resource_meta = None

    auth_servers: List[str] = []
    resource_name = ""
    scopes: List[str] = []
    resource_url = safe_mcp_url
    if resource_meta:
        raw_servers = resource_meta.get("authorization_servers")
        if isinstance(raw_servers, list):
            for candidate in raw_servers[:4]:
                if not isinstance(candidate, str):
                    continue
                try:
                    auth_servers.append(
                        await _validate_mcp_url_target(
                            candidate, require_https=require_https
                        )
                    )
                except ValueError:
                    continue
        resource_name = str(resource_meta.get("resource_name") or "")[:160]
        raw_scopes = resource_meta.get("scopes_supported")
        if isinstance(raw_scopes, list):
            scopes = [str(scope)[:120] for scope in raw_scopes[:30] if scope]
        raw_resource = resource_meta.get("resource")
        if isinstance(raw_resource, str) and raw_resource.strip():
            try:
                resource_url = await _validate_mcp_url_target(
                    raw_resource, require_https=require_https
                )
            except ValueError:
                return None

    if not auth_servers:
        auth_servers = [origin]

    for auth_server in auth_servers[:2]:
        base_as = auth_server.rstrip("/")
        for as_path in [
            "/.well-known/oauth-authorization-server",
            "/.well-known/openid-configuration",
        ]:
            try:
                r_as = await client.get(
                    f"{base_as}{as_path}",
                    timeout=5.0,
                    follow_redirects=False,
                )
                if r_as.status_code != 200:
                    continue
                as_meta = r_as.json()
                if not isinstance(as_meta, dict):
                    continue
                raw_authorization_endpoint = as_meta.get("authorization_endpoint")
                raw_token_endpoint = as_meta.get("token_endpoint")
                if not isinstance(raw_authorization_endpoint, str) or not isinstance(raw_token_endpoint, str):
                    continue
                authorization_endpoint = await _validate_mcp_url_target(
                    raw_authorization_endpoint, require_https=require_https
                )
                token_endpoint = await _validate_mcp_url_target(
                    raw_token_endpoint, require_https=require_https
                )
                registration_endpoint = as_meta.get("registration_endpoint")
                revocation_endpoint = as_meta.get("revocation_endpoint")
                if isinstance(registration_endpoint, str):
                    try:
                        registration_endpoint = await _validate_mcp_url_target(
                            registration_endpoint, require_https=require_https
                        )
                    except ValueError:
                        registration_endpoint = None
                else:
                    registration_endpoint = None
                if isinstance(revocation_endpoint, str):
                    try:
                        revocation_endpoint = await _validate_mcp_url_target(
                            revocation_endpoint, require_https=require_https
                        )
                    except ValueError:
                        revocation_endpoint = None
                else:
                    revocation_endpoint = None

                if not resource_name:
                    resource_name = str(as_meta.get("client_name") or "")[:160] or (
                        "Notion MCP" if "notion" in safe_mcp_url.lower() else "MCP Service"
                    )
                return {
                    "requires_oauth": True,
                    "resource": resource_url,
                    "resource_name": resource_name,
                    "authorization_server": auth_server,
                    "authorization_endpoint": authorization_endpoint,
                    "token_endpoint": token_endpoint,
                    "registration_endpoint": registration_endpoint,
                    "revocation_endpoint": revocation_endpoint,
                    "scopes": scopes or as_meta.get("scopes_supported") or ["default"],
                    "code_challenge_methods_supported": as_meta.get(
                        "code_challenge_methods_supported", ["S256"]
                    ),
                }
            except Exception:
                continue
    return None


def _unwrap_mcp_exception(exc: BaseException) -> Tuple[Optional[int], str, Optional[httpx.Response]]:
    """Extract HTTP status code, message, and response from nested ExceptionGroups."""
    stack: List[BaseException] = [exc]
    seen: set[int] = set()
    while stack:
        cur = stack.pop(0)
        if id(cur) in seen:
            continue
        seen.add(id(cur))
        if isinstance(cur, BaseExceptionGroup):
            stack.extend(cur.exceptions)
            continue
        if isinstance(cur, httpx.HTTPStatusError):
            resp = cur.response
            return resp.status_code, str(cur), resp
        if isinstance(cur, httpx.TimeoutException):
            return None, "Timed out while connecting to the MCP server.", None
        if isinstance(cur, httpx.RequestError):
            cause = getattr(cur, "__cause__", None) or getattr(cur, "__context__", None)
            if cause is not None:
                stack.append(cause)
            # Continue walking nested causes: MCP adapters sometimes wrap HTTP
            # status failures in a RequestError/ExceptionGroup.
            continue

        # MCP adapter versions do not all wrap transport errors in
        # httpx.HTTPStatusError. Preserve status attributes and common message forms.
        status_value = getattr(cur, "status_code", None)
        if isinstance(status_value, int) and 100 <= status_value <= 599:
            return status_value, str(cur), getattr(cur, "response", None)
        message = str(cur)
        match = re.search(r"(?:HTTP(?:\s+status)?\s*|\b)(4\d\d|5\d\d)(?:\s+[A-Za-z][A-Za-z ]*)?", message, re.IGNORECASE)
        if match:
            response = getattr(cur, "response", None)
            return int(match.group(1)), message, response
        cause = getattr(cur, "__cause__", None) or getattr(cur, "__context__", None)
        if cause is not None:
            stack.append(cause)
    # ExceptionGroup.__str__ omits its children. Preserve concise nested
    # diagnostics so transport incompatibilities are actionable instead of
    # collapsing every failure into "unhandled errors in a TaskGroup".
    details: List[str] = []
    stack = [exc]
    seen.clear()
    while stack and len(details) < 8:
        cur = stack.pop(0)
        if id(cur) in seen:
            continue
        seen.add(id(cur))
        if isinstance(cur, BaseExceptionGroup):
            stack.extend(cur.exceptions)
            continue
        detail = f"{type(cur).__name__}: {cur}".strip()
        if detail and detail not in details:
            details.append(detail[:500])
        cause = getattr(cur, "__cause__", None) or getattr(cur, "__context__", None)
        if cause is not None:
            stack.append(cause)
    return None, " | ".join(details) or str(exc), None


def _build_mcp_connection(
    url: str,
    headers: Dict[str, str],
    transport: str,
    timeout: float,
) -> Dict[str, Any]:
    if transport == "sse":
        return {
            "transport": "sse",
            "url": url,
            "headers": headers,
            "timeout": float(timeout),
            "sse_read_timeout": max(float(timeout), 30.0),
            "httpx_client_factory": _mcp_httpx_client_factory,
        }
    return {
        "transport": "streamable_http",
        "url": url,
        "headers": headers,
        "timeout": timedelta(seconds=float(timeout)),
        "sse_read_timeout": timedelta(seconds=max(float(timeout), 30.0)),
        "httpx_client_factory": _mcp_httpx_client_factory,
    }


def _langchain_tool_to_dict(tool: Any) -> Dict[str, Any]:
    """Convert a LangChain BaseTool from langchain-mcp-adapters into Orbit's tool dict."""
    raw_schema = getattr(tool, "args_schema", None)
    if not isinstance(raw_schema, dict):
        raw_schema = {}
    meta = getattr(tool, "metadata", None)
    annotations = meta.get("annotations") if isinstance(meta, dict) else None
    name = str(getattr(tool, "name", "")).strip()
    read_only = is_mcp_tool_read_only(name, annotations if isinstance(annotations, dict) else None)
    return {
        "name": name,
        "description": str(getattr(tool, "description", "") or "").strip(),
        "inputSchema": sanitize_tool_schema(raw_schema),
        "readOnlyHint": read_only,
    }


def _format_call_tool_result(res: Any) -> str:
    """Format an MCP CallToolResult returned by ClientSession.call_tool."""
    content_list = getattr(res, "content", None)
    is_error = bool(getattr(res, "isError", False))
    if isinstance(content_list, list) and content_list:
        parts: List[str] = []
        for item in content_list:
            text = getattr(item, "text", None)
            if text is not None:
                parts.append(str(text))
            elif isinstance(item, dict) and item.get("type") == "text":
                parts.append(str(item.get("text", "")))
            elif hasattr(item, "model_dump"):
                parts.append(json.dumps(item.model_dump(), ensure_ascii=False))
            else:
                parts.append(str(item))
        text_out = "\n".join(p for p in parts if p).strip()
        if is_error:
            return f"MCP tool error: {text_out or 'Tool reported an error.'}"
        if text_out:
            return text_out
    structured = getattr(res, "structuredContent", None)
    if structured is not None:
        return json.dumps(structured, ensure_ascii=False)
    if is_error:
        return "MCP tool error: Tool reported an error."
    return ""


async def probe_mcp_server(
    mcp_url: str,
    custom_headers: Optional[Dict[str, str]] = None,
    timeout: float = 10.0,
    *,
    allow_private: bool = False,
) -> Dict[str, Any]:
    """Probe an MCP endpoint using langchain-mcp-adapters and discover tools/auth."""
    url = await _validate_mcp_url_target(mcp_url, allow_private=allow_private)
    headers = _base_mcp_headers(custom_headers)

    result: Dict[str, Any] = {
        "url": url,
        "reachable": False,
        "status_code": None,
        "connect_status": "error",
        "connect_detail": "Unreachable",
        "signin_settings_status": "Skipped",
        "signin_provider_status": "Skipped",
        "detected_auth": "none",
        "can_continue_manually": True,
        "handshake_ok": False,
        "transport": None,
        "server_info": None,
        "tools": [],
        "oauth_metadata": None,
        "error": None,
    }

    last_exc: Optional[BaseException] = None
    for transport in ("streamable_http", "sse"):
        try:
            client = MultiServerMCPClient({"server": _build_mcp_connection(url, headers, transport, timeout)})
            async with client.session("server", auto_initialize=False) as session:
                init_res = await session.initialize()
                lc_tools = await load_mcp_tools(session)
                server_info = None
                if getattr(init_res, "serverInfo", None) is not None:
                    si = init_res.serverInfo
                    server_info = si.model_dump() if hasattr(si, "model_dump") else dict(si)

                result["reachable"] = True
                result["status_code"] = 200
                result["connect_status"] = "done"
                result["connect_detail"] = "Done"
                result["handshake_ok"] = True
                result["transport"] = transport
                result["server_info"] = server_info
                result["tools"] = [_langchain_tool_to_dict(t) for t in lc_tools if getattr(t, "name", None)]

                try:
                    async with httpx.AsyncClient(timeout=3.0, follow_redirects=False, trust_env=False) as http_client:
                        oauth_resp = await http_client.get(_protected_resource_url(url), timeout=3.0)
                        if oauth_resp.status_code == 200 and "authorization_servers" in oauth_resp.text:
                            result["signin_settings_status"] = "Available"
                            result["signin_provider_status"] = "OAuth optional"
                            result["detected_auth"] = "later"
                except Exception:
                    pass
                return result
        except BaseException as exc:
            last_exc = exc
            status, msg, resp = _unwrap_mcp_exception(exc)
            # MCP adapter releases sometimes wrap/drop HTTPStatusError details in an
            # ExceptionGroup. Only when the normal handshake fails, make one direct
            # non-following POST to recover the endpoint status. Successful sessions
            # are not probed twice, avoiding interference with streaming transports.
            if status is None and transport == "streamable_http":
                try:
                    initialize_probe = {
                        "jsonrpc": "2.0",
                        "id": 1,
                        "method": "initialize",
                        "params": {
                            "protocolVersion": "2024-11-05",
                            "capabilities": {},
                            "clientInfo": {"name": "Orbit", "version": "1.0"},
                        },
                    }
                    async with httpx.AsyncClient(
                        timeout=timeout, follow_redirects=False, trust_env=False
                    ) as status_client:
                        status_response = await status_client.post(
                            url, headers=headers, json=initialize_probe
                        )
                    recovered_status = int(status_response.status_code)
                    if recovered_status >= 400:
                        status = recovered_status
                        resp = status_response
                        msg = f"Server returned HTTP {recovered_status}."
                except Exception:
                    pass
            if status == 405 and transport == "streamable_http":
                continue
            if status in (401, 403):
                result["status_code"] = status
                result["reachable"] = True
                result["connect_status"] = "done"
                result["connect_detail"] = "Done"
                www_auth = resp.headers.get("www-authenticate", "") if resp is not None else ""
                result["detected_auth"] = "now"
                result["signin_settings_status"] = "Detected"
                try:
                    async with httpx.AsyncClient(timeout=timeout, follow_redirects=False, trust_env=False) as http_client:
                        oauth_meta = await discover_mcp_oauth_metadata(http_client, url, www_auth)
                except Exception:
                    oauth_meta = None
                if oauth_meta:
                    result["oauth_metadata"] = oauth_meta
                    res_name = oauth_meta.get("resource_name") or ("Notion" if "notion" in url.lower() else "")
                    result["signin_provider_status"] = f"OAuth bearer ({res_name})" if res_name else "OAuth bearer"
                else:
                    result["signin_provider_status"] = "OAuth bearer" if "bearer" in www_auth.lower() else "Auth required"
                return result
            if status is not None:
                result["status_code"] = status
                reason = resp.reason_phrase if resp is not None else str(status)
                result["connect_detail"] = reason
                result["error"] = f"Server returned HTTP {status} ({reason})."
                return result
            if "Timed out" in msg:
                result["connect_detail"] = "Timed out"
                result["error"] = msg
                return result
            if transport == "streamable_http":
                continue
            result["connect_detail"] = "Connection failed"
            result["error"] = msg
            return result

    if last_exc is not None:
        _, msg, _ = _unwrap_mcp_exception(last_exc)
        result["connect_detail"] = "Connection failed"
        result["error"] = msg
    return result


async def connect_and_list_mcp_tools(
    mcp_url: str,
    custom_headers: Optional[Dict[str, str]] = None,
    timeout: float = 12.0,
    *,
    allow_private: bool = False,
) -> Dict[str, Any]:
    """Connect to a remote MCP server via langchain-mcp-adapters and list tools."""
    url = await _validate_mcp_url_target(mcp_url, allow_private=allow_private)
    headers = _base_mcp_headers(custom_headers)

    for transport in ("streamable_http", "sse"):
        try:
            client = MultiServerMCPClient({"server": _build_mcp_connection(url, headers, transport, timeout)})
            lc_tools = await client.get_tools()
            tools = [_langchain_tool_to_dict(t) for t in lc_tools if getattr(t, "name", None)]
            return {"ok": True, "status_code": 200, "tools": tools, "error": None}
        except BaseException as exc:
            status, msg, resp = _unwrap_mcp_exception(exc)
            if status == 405 and transport == "streamable_http":
                continue
            if status in (401, 403):
                return {
                    "ok": False,
                    "status_code": status,
                    "tools": [],
                    "error": "Authentication rejected by MCP server. Configure credentials or request headers.",
                }
            if status is not None:
                reason = resp.reason_phrase if resp is not None else str(status)
                return {
                    "ok": False,
                    "status_code": status,
                    "tools": [],
                    "error": f"Unable to connect ({status} {reason}).",
                }
            if transport == "streamable_http":
                continue
            return {"ok": False, "status_code": None, "tools": [], "error": msg}

    return {"ok": False, "status_code": None, "tools": [], "error": "Unable to connect to MCP server."}


async def call_mcp_tool(
    mcp_url: str,
    tool_name: str,
    arguments: Dict[str, Any],
    custom_headers: Optional[Dict[str, str]] = None,
    timeout: float = 25.0,
    *,
    allow_private: bool = False,
) -> str:
    """Invoke a remote MCP tool via langchain-mcp-adapters."""
    url = await _validate_mcp_url_target(mcp_url, allow_private=allow_private)
    headers = _base_mcp_headers(custom_headers)

    last_exc: Optional[BaseException] = None
    for transport in ("streamable_http", "sse"):
        try:
            client = MultiServerMCPClient({"server": _build_mcp_connection(url, headers, transport, timeout)})
            async with client.session("server") as session:
                res = await session.call_tool(tool_name, arguments)
                return _format_call_tool_result(res)
        except BaseException as exc:
            last_exc = exc
            status, msg, resp = _unwrap_mcp_exception(exc)
            if status == 405 and transport == "streamable_http":
                continue
            if status is not None:
                reason = resp.reason_phrase if resp is not None else str(status)
                raise RuntimeError(f"MCP tool call failed with HTTP {status} ({reason})") from exc
            if transport == "streamable_http":
                continue
            raise RuntimeError(msg) from exc

    raise RuntimeError(str(last_exc) if last_exc else "MCP tool call failed.")
