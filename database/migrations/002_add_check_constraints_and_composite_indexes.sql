-- DubSync AI - Additive Production Migration (002)
-- Adds ONLY the four missing schema objects to Neon PostgreSQL public schema:
--   1. CHECK constraint: ck_dubbing_jobs_target_language (target_language IN ('hi', 'kn'))
--   2. CHECK constraint: ck_custom_dictionary_target_language (target_language IN ('all', 'hi', 'kn'))
--   3. Composite index:  ix_dubbing_jobs_user_created ON public.dubbing_jobs (user_id, created_at DESC)
--   4. Composite index:  ix_job_step_logs_job_ts ON public.job_step_logs (job_id, timestamp ASC)
--
-- Safety:
--   * Idempotent and strictly additive.
--   * NO DROP, TRUNCATE, DELETE, or table recreation.
--   * Does NOT touch neon_auth schema.
--   * Execute using DATABASE_URL_UNPOOLED (direct connection).

BEGIN;

DO $$
BEGIN
    IF NOT EXISTS (
        SELECT 1
        FROM pg_constraint
        WHERE conname = 'ck_dubbing_jobs_target_language'
          AND conrelid = 'public.dubbing_jobs'::regclass
    ) THEN
        ALTER TABLE public.dubbing_jobs
            ADD CONSTRAINT ck_dubbing_jobs_target_language
            CHECK (target_language IN ('hi', 'kn'));
    END IF;
END $$;

DO $$
BEGIN
    IF NOT EXISTS (
        SELECT 1
        FROM pg_constraint
        WHERE conname = 'ck_custom_dictionary_target_language'
          AND conrelid = 'public.custom_dictionary_entries'::regclass
    ) THEN
        ALTER TABLE public.custom_dictionary_entries
            ADD CONSTRAINT ck_custom_dictionary_target_language
            CHECK (target_language IN ('all', 'hi', 'kn'));
    END IF;
END $$;

CREATE INDEX IF NOT EXISTS ix_dubbing_jobs_user_created
    ON public.dubbing_jobs (user_id, created_at DESC);

CREATE INDEX IF NOT EXISTS ix_job_step_logs_job_ts
    ON public.job_step_logs (job_id, timestamp ASC);

COMMIT;
