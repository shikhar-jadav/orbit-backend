-- Every named bot has exactly one user-facing DM per user.
-- Keep prior sessions as archived records, preserving their messages and checkpoints.
ALTER TABLE bot_threads
    ADD COLUMN IF NOT EXISTS is_primary BOOLEAN NOT NULL DEFAULT FALSE;

WITH ranked_bot_threads AS (
    SELECT
        bt.thread_id,
        ROW_NUMBER() OVER (
            PARTITION BY bt.user_id, bt.bot_id
            ORDER BY t.updated_at DESC NULLS LAST,
                     t.created_at ASC,
                     bt.created_at ASC,
                     bt.thread_id ASC
        ) AS position
    FROM bot_threads bt
    JOIN threads t ON t.thread_id = bt.thread_id
)
UPDATE bot_threads bt
SET is_primary = (ranked_bot_threads.position = 1)
FROM ranked_bot_threads
WHERE ranked_bot_threads.thread_id = bt.thread_id;

CREATE UNIQUE INDEX IF NOT EXISTS bot_threads_one_primary_per_bot_idx
    ON bot_threads (user_id, bot_id)
    WHERE is_primary = TRUE;
