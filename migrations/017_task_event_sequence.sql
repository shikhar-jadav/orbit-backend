-- PostgreSQL event sequence for durable task event ordering.
-- SQLite's implicit rowid does not exist in PostgreSQL. Use an explicit sequence
-- so same-timestamp events retain the order in which they were appended.
ALTER TABLE task_events
    ADD COLUMN IF NOT EXISTS event_seq BIGSERIAL;

CREATE UNIQUE INDEX IF NOT EXISTS idx_task_events_event_seq
    ON task_events(event_seq);

CREATE INDEX IF NOT EXISTS idx_task_events_task_seq
    ON task_events(task_id, event_seq);
