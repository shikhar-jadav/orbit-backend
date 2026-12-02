-- Persistent multi-Bot group conversations, coordinator selection and transcript identity.
CREATE TABLE IF NOT EXISTS user_bot_settings (
    user_id TEXT PRIMARY KEY,
    primary_bot_id TEXT REFERENCES bots(id) ON DELETE SET NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

INSERT INTO user_bot_settings (user_id, primary_bot_id)
SELECT DISTINCT ON (user_id) user_id, id
FROM bots
ORDER BY user_id, created_at ASC
ON CONFLICT (user_id) DO NOTHING;

CREATE TABLE IF NOT EXISTS bot_groups (
    thread_id TEXT PRIMARY KEY REFERENCES threads(thread_id) ON DELETE CASCADE,
    user_id TEXT NOT NULL,
    coordinator_bot_id TEXT REFERENCES bots(id) ON DELETE SET NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);
CREATE INDEX IF NOT EXISTS bot_groups_user_updated_idx
    ON bot_groups (user_id, updated_at DESC);

CREATE TABLE IF NOT EXISTS bot_group_members (
    thread_id TEXT NOT NULL REFERENCES bot_groups(thread_id) ON DELETE CASCADE,
    user_id TEXT NOT NULL,
    bot_id TEXT NOT NULL REFERENCES bots(id) ON DELETE CASCADE,
    position SMALLINT NOT NULL DEFAULT 0,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    PRIMARY KEY (thread_id, bot_id)
);
CREATE INDEX IF NOT EXISTS bot_group_members_user_bot_idx
    ON bot_group_members (user_id, bot_id, thread_id);

ALTER TABLE messages
    ADD COLUMN IF NOT EXISTS sender_bot_id TEXT REFERENCES bots(id) ON DELETE SET NULL;
CREATE INDEX IF NOT EXISTS messages_sender_bot_idx
    ON messages (thread_id, sender_bot_id, id)
    WHERE sender_bot_id IS NOT NULL;
