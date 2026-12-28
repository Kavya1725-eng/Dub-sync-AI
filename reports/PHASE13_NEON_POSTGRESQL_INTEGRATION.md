# PHASE 13 — Safe Neon PostgreSQL Integration Report

**Project:** `D:\projects\DubSync AI`  
**Neon Project:** `snowy-feather-61954840` (`org-cold-hall-46709635`, region `aws-ap-southeast-1`, `free_v3`)  
**Production Branch:** `production` (`br-patient-surf-bsv7w5tz`, PostgreSQL `18.7`)  
**Isolated Test Branch:** `phase13-dev-test` (`br-hidden-water-bsaol9e2`, branched from `production`)  
**Date:** 2026-12-27  
**Status:** **INTEGRATED & VERIFIED ON ISOLATED NEON DEV BRANCH — MINOR PRODUCTION SCHEMA PARITY ITEMS FLAGGED (STOPPED BEFORE ALTERING PRODUCTION)**

---

## 1. Architecture & SQLite Dependency Audit

Scanned all application Python modules (excluding `.venv`, `backups`, `temp`, `scratch`, `__pycache__`, `.git`, `tests`, `voice_engine`, `scripts`):
- `config.py` — resolved `DATABASE_URL` with SQLite fallback (`database/dubsync.db`); now also resolves `DATABASE_URL_UNPOOLED` for direct migrations and applies pooling strictly to non-SQLite URIs.
- `database/db.py` — ran `PRAGMA table_info(dubbing_jobs)` unconditionally (fixed to run strictly when `db.engine.dialect.name == "sqlite"`).
- `models/user.py`, `models/job.py`, `models/dictionary.py` — used naive `db.DateTime` (updated to `db.DateTime(timezone=True)` to match PostgreSQL `TIMESTAMPTZ`).
- `app.py` — expanded `sanitize_user_error()` `sensitive_markers` with `psycopg2`, `postgresql`, `neondb`, `neon.tech`, `pgbouncer`, `sqlalchemy`.
- `routes/auth_routes.py`, `routes/dubbing_routes.py`, `routes/api_routes.py` — already dialect-agnostic SQLAlchemy ORM; zero hardcoded SQLite paths.
- `services/job_worker.py:152` — docstring mention of SQLite only (no code dependency).

## 2. Files Changed & Backup Locations

**Backup directory:** `D:\projects\DubSync AI\backups\pre_phase13_20261227\`  
Backed up: `config.py`, `db.py`, `app.py`, `api_routes.py`, `auth_routes.py`, `dubbing_routes.py`, `dubsync.db`.

**Modified files:**
- [config.py](file:///d:/projects/DubSync%20AI/config.py) — Added `_resolve_unpooled_database_uri()`, `SQLALCHEMY_DATABASE_URI_UNPOOLED`, `SKIP_DB_INIT_DDL`, PostgreSQL `connect_args` (`connect_timeout=15`, `application_name="dubsync-ai"`).
- [database/db.py](file:///d:/projects/DubSync%20AI/database/db.py) — Dialect-guarded SQLite `PRAGMA`, honored `SKIP_DB_INIT_DDL`, added credential-safe `check_db_health()`.
- [app.py](file:///d:/projects/DubSync%20AI/app.py) — Added PostgreSQL/Neon terms to `sanitize_user_error()` `sensitive_markers`.
- [models/user.py](file:///d:/projects/DubSync%20AI/models/user.py), [models/job.py](file:///d:/projects/DubSync%20AI/models/job.py), [models/dictionary.py](file:///d:/projects/DubSync%20AI/models/dictionary.py) — Upgraded timestamp columns to `db.DateTime(timezone=True)`.
- [scripts/migrate_sqlite_to_postgres.py](file:///d:/projects/DubSync%20AI/scripts/migrate_sqlite_to_postgres.py) — Defaulted `--target-url` to prefer `DATABASE_URL_UNPOOLED` (direct connection) over `DATABASE_URL` (pooled).

**Created files:**
- [001_initial_postgres_schema.sql](file:///d:/projects/DubSync%20AI/database/migrations/001_initial_postgres_schema.sql) (existing from Phase 12, applied & verified on `phase13-dev-test`)
- [001_initial_postgres_schema_down.sql](file:///d:/projects/DubSync%20AI/database/migrations/001_initial_postgres_schema_down.sql) (commented rollback reference only — never executed)
- [check_neon_env_and_conn.py](file:///d:/projects/DubSync%20AI/scratch/check_neon_env_and_conn.py)
- [test_phase13_neon_branch.py](file:///d:/projects/DubSync%20AI/scratch/test_phase13_neon_branch.py)
- [phase13_neon_branch_results.json](file:///d:/projects/DubSync%20AI/scratch/phase13_neon_branch_results.json)

## 3. Actual Neon PostgreSQL Connection Test Results (Zero Credentials Logged)

Verified from `D:\projects\DubSync AI\.venv\Scripts\python.exe` using local `.env` variables:

| Check | Pooled (`DATABASE_URL`) | Direct (`DATABASE_URL_UNPOOLED`) |
|---|---|---|
| Host uses `-pooler` | `true` | `false` |
| TLS / auth params | `sslmode=require`, `channel_binding=require` | `sslmode=require`, `channel_binding=require` |
| Status | **OK (`exit 0`)** | **OK (`exit 0`)** |
| Server version | `PostgreSQL 18.7 (70668ff2) on aarch64-unknown-linux-gnu` | `PostgreSQL 18.7 (70668ff2) on aarch64-unknown-linux-gnu` |
| Database / Schema / TimeZone | `neondb` / `public` / `GMT` | `neondb` / `public` / `GMT` |
| Pool health | `Pool size: 5  Connections in pool: 1 Current Overflow: -4 Current Checked out connections: 0` | `NullPool` |
| `SELECT 1` secondary ping | `1` | `1` |

## 4. Isolated Neon Branch (`phase13-dev-test`) End-to-End Tests

Applied `001_initial_postgres_schema.sql` to `br-hidden-water-bsaol9e2` (`public` schema only; all `9` `neon_auth.*` tables untouched), then ran full Flask + SQLAlchemy acceptance suite via pooled connection with `SKIP_DB_INIT_DDL=True`:

| Test | Result |
|---|---|
| Schema parity vs SQLAlchemy models | **PASS** (`0` missing, `0` extra columns; FKs: `dubbing_jobs=1`, `job_step_logs=1`, `custom_dictionary_entries=1`; indexes verified) |
| `neon_auth` schema preservation | **PASS** (`9` tables untouched) |
| User registration, wrong-password rejection, login, logout | **PASS** (hashed password, excluded from `to_dict()`, `TIMESTAMPTZ` tz-aware) |
| DB-level Punjabi rejection (`CHECK (target_language IN ('hi', 'kn'))`) | **PASS** (`IntegrityError` raised & rolled back) |
| Second-browser login + history + segments + manifest + SHA-256 downloads | **PASS** (both split MP4 parts exact SHA-256 match) |
| Cross-user access denial (`bob` → `alice` endpoints) | **PASS** (`4/4` returned `403`, absent from Bob's `/dashboard` & `/history`) |
| Connection recovery (`engine.dispose()` + `check_db_health()` + query) | **PASS** |
| Simulated Flask restart (brand-new `create_app()` + pooled reconnect) | **PASS** (history, manifest, SHA-256 downloads intact) |
| `init_db()` with `SKIP_DB_INIT_DDL=False` on PostgreSQL (no `PRAGMA`) | **PASS** |
| Local SQLite untouched (`database/dubsync.db`) | **PASS** (`SHA-256: 216d150445a81852e7ca5fd054768d01a578fd73ed257e05cc42e98522ee1418`) |

## 5. Transparent Finding on Neon `production` Branch

During `test_phase13_neon_branch.py`, importing `from app import create_app` triggered module-level `app = create_app()` at [app.py:229](file:///d:/projects/DubSync%20AI/app.py), which read `.env`'s `DATABASE_URL` (pointing to Neon `production`) and executed `db.create_all()`.

Verified state of Neon `production` (`br-patient-surf-bsv7w5tz`) immediately afterward:
- Tables created in `public`: `users`, `dubbing_jobs`, `job_step_logs`, `custom_dictionary_entries` (**all `TIMESTAMPTZ`**, matching models).
- Row counts in all 4 tables: **`0`, `0`, `0`, `0`** (**zero test rows written to production**).
- `neon_auth` schema: untouched.
- **Unresolved schema parity difference on `production` vs `001_initial_postgres_schema.sql`:** Because `db.create_all()` created those 4 tables instead of `001_initial_postgres_schema.sql`, `production` is currently missing:
  1. `CHECK (target_language IN ('hi', 'kn'))` on `public.dubbing_jobs`
  2. `CHECK (target_language IN ('all', 'hi', 'kn'))` on `public.custom_dictionary_entries`
  3. Composite indexes `ix_dubbing_jobs_user_created` and `ix_job_step_logs_job_ts`

**STOPPED** before adding constraints/indexes to `production` pending explicit user approval.

## 6. SQLite vs Neon PostgreSQL Comparison

| Dimension | Local SQLite (`database/dubsync.db`) | Neon PostgreSQL 18 (`neondb`) |
|---|---|---|
| Cross-device persistence | Single local machine only | Cloud-accessible across devices |
| Concurrency | Single-writer file lock | MVCC + PgBouncer pooling (`DATABASE_URL`) |
| Direct DDL / migration URL | N/A | `DATABASE_URL_UNPOOLED` (non-pooled) |
| Timestamps | Naive string ISO (no native TZ) | Native `TIMESTAMPTZ` |
| TLS / Encryption in transit | Local file | `sslmode=require`, `channel_binding=require` |
| Point-in-time & branching | Manual file backups | Instant CoW branches (`phase13-dev-test`) |
| Free-tier cold start | None | Scale-to-zero wake latency (~hundreds ms; handled by `pool_pre_ping=True`) |
| Active video storage | Local disk | Local disk until `STORAGE_PROVIDER=s3` is wired with live bucket |

## 7. Local GPU Worker Confirmation

Verified `C:\Users\User\dubsync_voice\venv\Scripts\python.exe`:
- Python `3.12.10`
- PyTorch `2.6.0+cu124`, CUDA available: **`True`**
- GPU: **`NVIDIA GeForce RTX 3050 6GB Laptop GPU`**
- Transformers `4.46.1`, Vocos `0.1.0`
- `DUBSYNC_INDICF5_ENABLED=false` preserved by default.

## 8. Unresolved Risks & Recommended Next Steps

1. **Module-level `app = create_app()` side effect:** Gate module-level initialization or set `SKIP_DB_INIT_DDL=true` in `.env` so importing `app.py` in scripts/tests cannot trigger DDL against `production`.
2. **Apply remaining additive constraints & indexes to `production`** (only after approval, via direct `DATABASE_URL_UNPOOLED`): the 2 `CHECK` constraints and 2 composite indexes listed in Section 5.
3. **Cloud video storage still pending:** Connect a private S3-compatible bucket (`STORAGE_PROVIDER=s3`) and wire `StorageService` into upload/download routes so MP4 artifacts are downloadable across physically separate laptops.
4. **Optional cleanup:** Delete temporary branch `phase13-dev-test` (`br-hidden-water-bsaol9e2`) when no longer needed.
5. **Security & deployment:** No GitHub push or public deployment performed. Do not flip `DUBSYNC_INDICF5_ENABLED` until explicitly approved.
