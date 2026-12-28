"""Permanent regression guard ensuring pytest suites NEVER touch database/dubsync.db.

Verifies two invariants:
  1. Static check: No test file in `tests/` calls bare `create_app()` or imports the
     production-bound global `from app import app`.
  2. Dynamic check: Running representative DB-using test suites leaves
     `database/dubsync.db` byte-for-byte identical (SHA-256 + table row counts).
"""

from __future__ import annotations

import hashlib
import re
import sqlite3
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PROD_DB = ROOT / "database" / "dubsync.db"
TESTS_DIR = ROOT / "tests"


def _db_snapshot(db_path: Path) -> tuple[str, dict[str, int]]:
    sha = hashlib.sha256(db_path.read_bytes()).hexdigest()
    conn = sqlite3.connect(str(db_path))
    try:
        tables = [
            r[0]
            for r in conn.execute(
                "SELECT name FROM sqlite_master WHERE type='table' ORDER BY name"
            ).fetchall()
        ]
        counts = {t: int(conn.execute(f"SELECT COUNT(*) FROM {t}").fetchone()[0]) for t in tables}
    finally:
        conn.close()
    return sha, counts


def test_no_test_file_binds_to_production_app_or_bare_create_app():
    """Fail if any test imports global `app` or invokes `create_app()` with no config."""
    bad_imports = []
    bad_calls = []
    for p in sorted(TESTS_DIR.glob("test_*.py")):
        if p.name == Path(__file__).name:
            continue
        txt = p.read_text(encoding="utf-8", errors="ignore")
        if re.search(r"^\s*from\s+app\s+import\s+.*\bapp\b", txt, flags=re.MULTILINE):
            bad_imports.append(p.name)
        if re.search(r"\bcreate_app\(\s*\)", txt):
            bad_calls.append(p.name)
    assert not bad_imports, f"Test files importing production global `app`: {bad_imports}"
    assert not bad_calls, f"Test files calling bare `create_app()`: {bad_calls}"


def test_representative_suites_leave_production_db_unchanged():
    """Run isolated DB test suites and assert database/dubsync.db SHA-256 & counts never change."""
    assert PROD_DB.exists(), f"Missing production database: {PROD_DB}"
    sha_before, counts_before = _db_snapshot(PROD_DB)

    suites = [
        "tests/test_long_video_segmentation.py",
        "tests/test_custom_dictionary.py",
        "tests/test_models.py",
        "tests/test_url_video_service.py",
    ]
    res = subprocess.run(
        [sys.executable, "-m", "pytest", *suites, "-q", "--tb=short"],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
        timeout=180,
    )
    assert res.returncode == 0, f"Isolated suites failed:\n{res.stdout}\n{res.stderr}"

    sha_after, counts_after = _db_snapshot(PROD_DB)
    assert sha_after == sha_before, (
        f"PRODUCTION DB MODIFIED! SHA before={sha_before} after={sha_after}"
    )
    assert counts_after == counts_before, (
        f"PRODUCTION DB ROW COUNTS CHANGED! before={counts_before} after={counts_after}"
    )
