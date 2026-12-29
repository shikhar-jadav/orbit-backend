-- Remove legacy LangGraph/framework Store and pre-native-memory tables.
-- Orbit uses orbit_memory_items and checkpoint tables for active persistence.
DROP TABLE IF EXISTS store CASCADE;
DROP TABLE IF EXISTS store_migrations CASCADE;
DROP TABLE IF EXISTS memory_store CASCADE;
