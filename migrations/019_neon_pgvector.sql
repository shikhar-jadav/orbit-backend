-- Neon-native semantic index for memory and attachment RAG.
CREATE EXTENSION IF NOT EXISTS vector;
CREATE TABLE IF NOT EXISTS orbit_vector_records (
    id TEXT PRIMARY KEY,
    user_id TEXT NOT NULL DEFAULT '',
    namespace TEXT[] NOT NULL DEFAULT ARRAY[]::TEXT[],
    record_type TEXT NOT NULL,
    source_id TEXT NOT NULL,
    chunk_index INTEGER,
    content TEXT NOT NULL,
    metadata JSONB NOT NULL DEFAULT '{}'::jsonb,
    embedding vector(384) NOT NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    UNIQUE (record_type, source_id, chunk_index)
);
CREATE INDEX IF NOT EXISTS idx_orbit_vector_namespace ON orbit_vector_records USING GIN(namespace);
CREATE INDEX IF NOT EXISTS idx_orbit_vector_source ON orbit_vector_records(record_type, source_id);
CREATE INDEX IF NOT EXISTS idx_orbit_vector_user ON orbit_vector_records(user_id, record_type);

CREATE INDEX IF NOT EXISTS idx_orbit_vector_embedding_hnsw
    ON orbit_vector_records USING hnsw (embedding vector_cosine_ops);
