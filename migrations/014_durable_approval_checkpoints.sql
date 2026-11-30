-- Durable, encrypted execution snapshots for background approvals.
-- Approval decisions can be resumed after a Render restart without rebuilding an action from a new LLM response.
CREATE TABLE IF NOT EXISTS agent_execution_checkpoints (
    approval_id TEXT PRIMARY KEY REFERENCES approvals(id) ON DELETE CASCADE,
    user_id TEXT NOT NULL,
    routine_id TEXT,
    run_id TEXT,
    state TEXT NOT NULL CHECK (
        state IN (
            'waiting_approval', 'approved', 'rejected', 'resuming',
            'tool_executing', 'tool_completed', 'completed',
            'failed', 'outcome_uncertain', 'expired', 'superseded'
        )
    ),
    payload_ciphertext TEXT NOT NULL,
    error TEXT,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_agent_execution_checkpoints_recovery
    ON agent_execution_checkpoints(state, updated_at);

CREATE INDEX IF NOT EXISTS idx_agent_execution_checkpoints_run
    ON agent_execution_checkpoints(run_id, state);
