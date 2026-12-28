"""
DubSync AI - Safe Idempotent SQLite to PostgreSQL Migration Script
Module: scripts/migrate_sqlite_to_postgres.py

Copies rows from the local SQLite database into a PostgreSQL target database
while preserving the source SQLite database untouched.

Safety guarantees:
  * Never calls drop_all() or TRUNCATE.
  * Creates a timestamped backup of the source SQLite file before reading.
  * Runs PRAGMA integrity_check on the source SQLite file.
  * Uses transactional, idempotent inserts (skips existing primary keys).
  * Never prints password hashes or database credentials.
  * Supports --dry-run to inspect and validate without writing to any target DB.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import sqlite3
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

# Dependency-ordered tables (parents before children)
TABLE_ORDER: List[Tuple[str, str, bool]] = [
    # (table_name, pk_col, has_integer_sequence)
    ("users", "id", True),
    ("dubbing_jobs", "id", False),
    ("custom_dictionary_entries", "id", True),
    ("job_step_logs", "id", True),
]

BOOLEAN_COLUMNS = {
    "users": {"is_active", "is_admin"},
    "dubbing_jobs": {"is_segmented", "save_to_history", "is_fallback", "final_audio_verified"},
    "custom_dictionary_entries": {"case_sensitive", "enabled"},
    "job_step_logs": set(),
}

SENSITIVE_COLUMNS = {"password_hash"}


def _mask_db_url(url: str) -> str:
    """Mask password in a database URL for safe logging."""
    if "://" not in url or "@" not in url:
        return url
    scheme, rest = url.split("://", 1)
    creds, host = rest.rsplit("@", 1)
    if ":" in creds:
        user, _ = creds.split(":", 1)
        return f"{scheme}://{user}:***@{host}"
    return f"{scheme}://***@{host}"


def _normalize_target_url(url: str) -> str:
    if url.startswith("postgres://"):
        return url.replace("postgres://", "postgresql://", 1)
    return url


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _row_digest(columns: List[str], rows: List[Dict[str, Any]]) -> str:
    """Deterministic digest of table rows (for source vs target parity verification)."""
    h = hashlib.sha256()
    for row in rows:
        canonical = json.dumps(
            {c: _json_safe(row.get(c)) for c in sorted(columns)},
            sort_keys=True,
            ensure_ascii=False,
        )
        h.update(canonical.encode("utf-8"))
        h.update(b"\n")
    return h.hexdigest()


def _json_safe(val: Any) -> Any:
    if isinstance(val, datetime):
        if val.tzinfo is None:
            val = val.replace(tzinfo=timezone.utc)
        return val.astimezone(timezone.utc).isoformat()
    if isinstance(val, bytes):
        return val.hex()
    return val


def _coerce_row(table: str, row: Dict[str, Any], target_is_postgres: bool) -> Dict[str, Any]:
    out = dict(row)
    for col in BOOLEAN_COLUMNS.get(table, set()):
        if col in out and out[col] is not None:
            out[col] = bool(out[col])
    # SQLAlchemy DateTime columns expect Python datetime objects on both SQLite and PostgreSQL
    for col, val in list(out.items()):
        if isinstance(val, str) and (col.endswith("_at") or col == "timestamp"):
            try:
                dt = datetime.fromisoformat(val.replace("Z", "+00:00"))
                if dt.tzinfo is None:
                    dt = dt.replace(tzinfo=timezone.utc)
                out[col] = dt if target_is_postgres else dt.replace(tzinfo=None)
            except ValueError:
                pass
    return out


def verify_and_backup_sqlite(source_path: Path, backup_dir: Optional[Path]) -> Dict[str, Any]:
    if not source_path.exists():
        raise FileNotFoundError(f"Source SQLite database not found: {source_path}")

    conn = sqlite3.connect(f"file:{source_path.as_posix()}?mode=ro", uri=True)
    try:
        integrity = conn.execute("PRAGMA integrity_check").fetchone()[0]
        if integrity != "ok":
            raise RuntimeError(f"Source SQLite integrity check failed: {integrity}")
        tables = {
            r[0]
            for r in conn.execute(
                "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%'"
            ).fetchall()
        }
    finally:
        conn.close()

    pre_hash = _sha256_file(source_path)
    backup_path: Optional[Path] = None
    if backup_dir is not None:
        backup_dir.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        backup_path = backup_dir / f"{source_path.stem}_pre_pg_migration_{stamp}.db"
        shutil.copy2(source_path, backup_path)

    return {
        "source_path": str(source_path),
        "source_size_bytes": source_path.stat().st_size,
        "source_sha256": pre_hash,
        "integrity_check": integrity,
        "tables_found": sorted(tables),
        "backup_path": str(backup_path) if backup_path else None,
    }


def read_sqlite_table(conn: sqlite3.Connection, table: str, pk_col: str) -> Tuple[List[str], List[Dict[str, Any]]]:
    conn.row_factory = sqlite3.Row
    exists = conn.execute(
        "SELECT 1 FROM sqlite_master WHERE type='table' AND name=?", (table,)
    ).fetchone()
    if not exists:
        return [], []
    cols = [r[1] for r in conn.execute(f"PRAGMA table_info({table})").fetchall()]
    rows = [dict(r) for r in conn.execute(f"SELECT * FROM {table} ORDER BY {pk_col} ASC").fetchall()]
    return cols, rows


def run_migration(
    source_sqlite: Path,
    target_url: Optional[str],
    dry_run: bool = False,
    allow_sqlite_target: bool = False,
    backup_dir: Optional[Path] = None,
    apply_schema_sql: bool = False,
) -> Dict[str, Any]:
    report: Dict[str, Any] = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "dry_run": dry_run,
        "status": "started",
        "source": {},
        "target_url_masked": _mask_db_url(target_url) if target_url else None,
        "tables": {},
    }

    report["source"] = verify_and_backup_sqlite(source_sqlite, None if dry_run else backup_dir)

    src_conn = sqlite3.connect(f"file:{source_sqlite.as_posix()}?mode=ro", uri=True)
    source_snapshot: Dict[str, Tuple[List[str], List[Dict[str, Any]]]] = {}
    try:
        for table, pk_col, _ in TABLE_ORDER:
            cols, rows = read_sqlite_table(src_conn, table, pk_col)
            source_snapshot[table] = (cols, rows)
            report["tables"][table] = {
                "source_rows": len(rows),
                "source_columns": len(cols),
                "inserted": 0,
                "skipped_existing": 0,
                "target_rows_after": None,
                "sequence_reset": False,
                "parity_ok": None,
                "has_sensitive_cols": sorted(set(cols) & SENSITIVE_COLUMNS),
            }
    finally:
        src_conn.close()

    if dry_run:
        report["status"] = "dry_run_ok"
        report["source_sha256_after"] = _sha256_file(source_sqlite)
        report["source_unchanged"] = report["source"]["source_sha256"] == report["source_sha256_after"]
        return report

    if not target_url:
        raise ValueError("--target-url (or DATABASE_URL) is required when --dry-run is not set.")

    norm_url = _normalize_target_url(target_url)
    report["target_url_masked"] = _mask_db_url(norm_url)
    is_postgres = norm_url.startswith("postgresql")
    if not is_postgres and not allow_sqlite_target:
        raise ValueError(
            "Target URL must be a postgresql:// URI (pass --allow-sqlite-target only for local migration tests)."
        )

    from sqlalchemy import MetaData, Table, create_engine, select, text
    from sqlalchemy.pool import NullPool

    engine = create_engine(
        norm_url,
        poolclass=NullPool,
        future=True,
    )

    try:
        if apply_schema_sql and is_postgres:
            sql_file = PROJECT_ROOT / "database" / "migrations" / "001_initial_postgres_schema.sql"
            if sql_file.exists():
                ddl = sql_file.read_text(encoding="utf-8")
                with engine.begin() as conn:
                    for stmt in ddl.split(";"):
                        clean = stmt.strip()
                        if clean and clean.upper() not in ("BEGIN", "COMMIT"):
                            conn.execute(text(clean))
        else:
            # Ensure tables exist via SQLAlchemy metadata (non-destructive create_all)
            from models import User, DubbingJob, JobStepLog, CustomDictionaryEntry  # noqa: F401
            from database.db import db

            db.metadata.create_all(bind=engine)

        metadata = MetaData()
        metadata.reflect(bind=engine)

        with engine.begin() as conn:
            for table_name, pk_col, has_seq in TABLE_ORDER:
                cols, rows = source_snapshot[table_name]
                if table_name not in metadata.tables:
                    raise RuntimeError(f"Target table missing: {table_name}")

                tbl = Table(table_name, metadata, autoload_with=engine)
                target_cols = {c.name for c in tbl.columns}

                existing_pks = set(
                    r[0] for r in conn.execute(select(tbl.c[pk_col])).fetchall()
                )

                inserted = 0
                skipped = 0
                for raw_row in rows:
                    if raw_row[pk_col] in existing_pks:
                        skipped += 1
                        continue
                    filtered = {
                        k: v
                        for k, v in _coerce_row(table_name, raw_row, is_postgres).items()
                        if k in target_cols
                    }
                    conn.execute(tbl.insert().values(**filtered))
                    inserted += 1

                if has_seq and is_postgres:
                    max_id = conn.execute(text(f"SELECT COALESCE(MAX({pk_col}), 0) FROM {table_name}")).scalar() or 0
                    if max_id > 0:
                        conn.execute(
                            text(
                                "SELECT setval(pg_get_serial_sequence(:tbl, :pk), :val, true)"
                            ),
                            {"tbl": table_name, "pk": pk_col, "val": int(max_id)},
                        )
                        report["tables"][table_name]["sequence_reset"] = True

                target_count = conn.execute(text(f"SELECT COUNT(*) FROM {table_name}")).scalar() or 0
                report["tables"][table_name]["inserted"] = inserted
                report["tables"][table_name]["skipped_existing"] = skipped
                report["tables"][table_name]["target_rows_after"] = int(target_count)
                report["tables"][table_name]["parity_ok"] = int(target_count) >= len(rows)

        report["source_sha256_after"] = _sha256_file(source_sqlite)
        report["source_unchanged"] = report["source"]["source_sha256"] == report["source_sha256_after"]
        report["status"] = "completed_ok"
    finally:
        engine.dispose()

    return report


def main() -> int:
    parser = argparse.ArgumentParser(description="Safe idempotent SQLite -> PostgreSQL migrator for DubSync AI")
    parser.add_argument(
        "--source-sqlite",
        default=str(PROJECT_ROOT / "database" / "dubsync.db"),
        help="Path to source SQLite database file.",
    )
    parser.add_argument(
        "--target-url",
        default=os.getenv("DATABASE_URL_UNPOOLED") or os.getenv("DATABASE_URL"),
        help="Target direct PostgreSQL connection URL (prefers DATABASE_URL_UNPOOLED, falls back to DATABASE_URL).",
    )
    parser.add_argument("--dry-run", action="store_true", help="Inspect and verify source without writing to target.")
    parser.add_argument(
        "--allow-sqlite-target",
        action="store_true",
        help="Allow migrating to a SQLite target (for local automated testing only).",
    )
    parser.add_argument(
        "--apply-schema-sql",
        action="store_true",
        help="Apply database/migrations/001_initial_postgres_schema.sql before copying data.",
    )
    parser.add_argument(
        "--backup-dir",
        default=str(PROJECT_ROOT / "backups" / "sqlite_migration_backups"),
        help="Directory for pre-migration SQLite backup.",
    )
    parser.add_argument("--report-json", default=None, help="Optional path to save JSON migration report.")
    args = parser.parse_args()

    result = run_migration(
        source_sqlite=Path(args.source_sqlite),
        target_url=args.target_url,
        dry_run=args.dry_run,
        allow_sqlite_target=args.allow_sqlite_target,
        backup_dir=Path(args.backup_dir) if args.backup_dir else None,
        apply_schema_sql=args.apply_schema_sql,
    )

    if args.report_json:
        Path(args.report_json).parent.mkdir(parents=True, exist_ok=True)
        Path(args.report_json).write_text(json.dumps(result, indent=2), encoding="utf-8")

    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
