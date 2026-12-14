import base64
import hashlib
import hmac
import json
import time

from qstash_client import QStashClient


def _token(body: bytes, key: str, *, path: str = "/api/proactive/routines/webhook/qstash", exp=None):
    def encode(value: bytes) -> str:
        return base64.urlsafe_b64encode(value).decode("ascii").rstrip("=")

    header = encode(json.dumps({"alg": "HS256", "typ": "JWT"}, separators=(",", ":")).encode())
    claims = {
        "iss": "Upstash",
        "sub": f"https://orbit.example{path}",
        "exp": exp if exp is not None else int(time.time()) + 120,
        "nbf": int(time.time()) - 5,
        "body": base64.urlsafe_b64encode(hashlib.sha256(body).digest()).decode("ascii"),
    }
    payload = encode(json.dumps(claims, separators=(",", ":")).encode())
    signing_input = f"{header}.{payload}".encode("ascii")
    signature = encode(hmac.new(key.encode(), signing_input, hashlib.sha256).digest())
    return f"{header}.{payload}.{signature}"


def test_qstash_signature_accepts_current_signing_key():
    body = b'{"routine_id":"routine_1"}'
    client = QStashClient(token="token", signing_key="current", next_signing_key="next")

    assert client.verify_signature(
        body, _token(body, "current"), expected_path="/api/proactive/routines/webhook/qstash"
    )


def test_qstash_signature_accepts_next_signing_key_during_rotation():
    body = b'{"routine_id":"routine_1"}'
    client = QStashClient(token="token", signing_key="current", next_signing_key="next")

    assert client.verify_signature(
        body, _token(body, "next"), expected_path="/api/proactive/routines/webhook/qstash"
    )


def test_qstash_signature_rejects_body_or_endpoint_tampering():
    body = b'{"routine_id":"routine_1"}'
    client = QStashClient(token="token", signing_key="current")
    signature = _token(body, "current")

    assert not client.verify_signature(
        body + b" ", signature, expected_path="/api/proactive/routines/webhook/qstash"
    )
    assert not client.verify_signature(
        body, signature, expected_path="/api/other"
    )


def test_qstash_signature_rejects_expired_or_invalid_tokens():
    body = b'{"routine_id":"routine_1"}'
    client = QStashClient(token="token", signing_key="current")

    assert not client.verify_signature(
        body, _token(body, "current", exp=int(time.time()) - 1),
        expected_path="/api/proactive/routines/webhook/qstash"
    )
    assert not client.verify_signature(
        body, "not-a-jwt", expected_path="/api/proactive/routines/webhook/qstash"
    )


def test_qstash_signature_fails_closed_without_signing_keys():
    body = b'{"routine_id":"routine_1"}'
    client = QStashClient(token="token", signing_key="", next_signing_key="")

    assert not client.verify_signature(
        body, _token(body, "current"), expected_path="/api/proactive/routines/webhook/qstash"
    )
