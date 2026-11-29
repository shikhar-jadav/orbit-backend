-- Extend named bot profiles while preserving existing bot IDs and conversations.
ALTER TABLE bots
    ADD COLUMN IF NOT EXISTS description TEXT NOT NULL DEFAULT '',
    ADD COLUMN IF NOT EXISTS personality TEXT NOT NULL DEFAULT '';
