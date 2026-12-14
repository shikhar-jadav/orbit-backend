-- Durable, one-time MCP OAuth state. The payload is encrypted by CredentialVault
-- using a per-user, per-state derived key; only a SHA-256 state digest is indexed.
CREATE TABLE IF NOT EXISTS mcp_oauth_sessions (
    state_hash TEXT PRIMARY KEY,
    user_id TEXT NOT NULL,
    payload_ciphertext TEXT NOT NULL,
    expires_at TIMESTAMPTZ NOT NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE INDEX IF NOT EXISTS idx_mcp_oauth_sessions_expires_at
    ON mcp_oauth_sessions (expires_at);
