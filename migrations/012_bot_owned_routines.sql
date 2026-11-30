-- Give each routine an optional bot owner. NULL remains an Orbit-owned routine.
ALTER TABLE proactive_routines
    ADD COLUMN IF NOT EXISTS bot_id TEXT;

CREATE INDEX IF NOT EXISTS idx_routines_user_bot_created
    ON proactive_routines(user_id, bot_id, created_at DESC);

CREATE INDEX IF NOT EXISTS idx_routines_bot_scheduler
    ON proactive_routines(enabled, next_run_at)
    WHERE bot_id IS NOT NULL;
