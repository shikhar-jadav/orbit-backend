-- Approval cards are part of the persisted routine execution transcript.
-- The application already emits entry_type='approval'; allow it in PostgreSQL too.
ALTER TABLE proactive_run_messages
    DROP CONSTRAINT IF EXISTS proactive_run_messages_entry_type_check;

ALTER TABLE proactive_run_messages
    ADD CONSTRAINT proactive_run_messages_entry_type_check
    CHECK (
        entry_type IN ('prompt', 'trigger', 'status', 'tool', 'assistant', 'error', 'approval')
    );
