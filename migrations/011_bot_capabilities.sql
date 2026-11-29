-- Per-bot capability assignments. Empty legacy profiles retain built-in tools but receive no external connector access.
ALTER TABLE bots
    ADD COLUMN IF NOT EXISTS capabilities JSONB NOT NULL DEFAULT '{}'::jsonb;
