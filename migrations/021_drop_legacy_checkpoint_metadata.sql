-- Remove obsolete LangGraph checkpoint storage after its data was cleared.
-- Orbit's active durable execution state lives in agent_execution_checkpoints.
DROP TABLE IF EXISTS checkpoints CASCADE;
DROP TABLE IF EXISTS checkpoint_blobs CASCADE;
DROP TABLE IF EXISTS checkpoint_writes CASCADE;
DROP TABLE IF EXISTS checkpoint_migrations CASCADE;
