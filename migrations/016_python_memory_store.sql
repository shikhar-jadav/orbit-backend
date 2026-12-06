-- Native Python memory persistence, replacing the framework-owned Store table.
CREATE TABLE IF NOT EXISTS orbit_memory_items (
    namespace TEXT[] NOT NULL,
    key TEXT NOT NULL,
    value JSONB NOT NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    PRIMARY KEY (namespace, key)
);

CREATE INDEX IF NOT EXISTS idx_orbit_memory_items_namespace
    ON orbit_memory_items USING GIN (namespace);

CREATE INDEX IF NOT EXISTS idx_orbit_memory_items_updated
    ON orbit_memory_items (updated_at DESC);
