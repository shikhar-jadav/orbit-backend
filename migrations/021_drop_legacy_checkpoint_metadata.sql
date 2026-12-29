-- Remove LangGraph checkpoint migration metadata after its checkpoint tables were cleared.
DROP TABLE IF EXISTS public.checkpoint_migrations CASCADE;
