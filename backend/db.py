"""SQLite MVP storage for Agri-Cure pilot."""
from __future__ import annotations

import json
import sqlite3
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

DB_PATH = Path(__file__).resolve().parent / "agri_cure.db"


def get_conn(db_path: Path = DB_PATH) -> sqlite3.Connection:
    conn = sqlite3.connect(str(db_path), timeout=15)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys=ON")
    conn.execute("PRAGMA busy_timeout=15000")
    return conn


def init_db(db_path: Path = DB_PATH) -> None:
    conn = get_conn(db_path)
    cur = conn.cursor()
    cur.execute("PRAGMA journal_mode=WAL")
    cur.executescript(
        """
        CREATE TABLE IF NOT EXISTS scans (
            id TEXT PRIMARY KEY,
            device_id TEXT,
            image_path TEXT,
            captured_at TEXT,
            gps_lat REAL, gps_lng REAL,
            crop_hint TEXT, part_hint TEXT,
            consent_pilot INTEGER DEFAULT 0,
            status TEXT,
            model_versions TEXT
        );
        CREATE TABLE IF NOT EXISTS trees (
            id TEXT PRIMARY KEY,
            device_id TEXT,
            label TEXT,
            crop TEXT,
            gps_lat REAL, gps_lng REAL,
            notes TEXT,
            created_at TEXT
        );
        CREATE TABLE IF NOT EXISTS diagnoses (
            id TEXT PRIMARY KEY,
            scan_id TEXT,
            tree_id TEXT,
            crop_pred TEXT, crop_conf REAL,
            part_pred TEXT, part_conf REAL,
            condition_id TEXT, condition_name TEXT, condition_conf REAL,
            severity TEXT, affected_area_pct REAL,
            yellowing_pct REAL, lesion_pct REAL,
            texture_notes TEXT,
            alternatives TEXT,
            context_answers TEXT,
            needs_review INTEGER DEFAULT 0,
            review_reason TEXT,
            created_at TEXT
        );
        CREATE TABLE IF NOT EXISTS followups (
            id TEXT PRIMARY KEY,
            tree_id TEXT,
            baseline_diagnosis_id TEXT,
            followup_diagnosis_id TEXT,
            baseline_scan_id TEXT,
            followup_scan_id TEXT,
            baseline_severity TEXT,
            followup_severity TEXT,
            baseline_affected_area_pct REAL,
            followup_affected_area_pct REAL,
            severity_delta INTEGER,
            yellowing_delta REAL,
            lesion_delta REAL,
            outcome TEXT,
            notes TEXT,
            created_at TEXT
        );
        CREATE TABLE IF NOT EXISTS casecards (
            id TEXT PRIMARY KEY,
            diagnosis_id TEXT,
            tree_id TEXT,
            followup_id TEXT,
            language TEXT,
            summary TEXT,
            image_refs TEXT,
            treatment_step_ids TEXT,
            share_text TEXT,
            created_at TEXT
        );
        CREATE TABLE IF NOT EXISTS review_queue (
            id TEXT PRIMARY KEY,
            scan_id TEXT,
            diagnosis_id TEXT,
            reason TEXT,
            consent_pilot INTEGER DEFAULT 0,
            status TEXT DEFAULT 'pending',
            created_at TEXT
        );
        CREATE INDEX IF NOT EXISTS idx_scans_device_created ON scans(device_id, captured_at);
        CREATE INDEX IF NOT EXISTS idx_diagnoses_scan ON diagnoses(scan_id);
        CREATE INDEX IF NOT EXISTS idx_diagnoses_tree ON diagnoses(tree_id);
        CREATE INDEX IF NOT EXISTS idx_followups_tree ON followups(tree_id);
        CREATE INDEX IF NOT EXISTS idx_casecards_diag ON casecards(diagnosis_id);
        CREATE INDEX IF NOT EXISTS idx_review_queue_status ON review_queue(status, created_at);
        """
    )
    # lightweight migrations for existing DBs
    existing_cols = {row[1] for row in cur.execute("PRAGMA table_info(diagnoses)").fetchall()}
    for col, ddl in {
        "top_candidates": "ALTER TABLE diagnoses ADD COLUMN top_candidates TEXT",
        "model_mode": "ALTER TABLE diagnoses ADD COLUMN model_mode TEXT",
        "visual_evidence": "ALTER TABLE diagnoses ADD COLUMN visual_evidence TEXT",
    }.items():
        if col not in existing_cols:
            cur.execute(ddl)
    conn.commit()
    conn.close()


def _now() -> str:
    return datetime.utcnow().isoformat() + "Z"


def _coerce_sql(v: Any) -> Any:
    # Convert numpy scalars / Path etc. to sqlite-safe Python types.
    if isinstance(v, Path):
        return str(v)
    if isinstance(v, (dict, list)):
        return json.dumps(v, ensure_ascii=False)
    t = type(v)
    if t.__module__ == "numpy":
        if hasattr(v, "item"):
            return v.item()
        return str(v)
    return v


def insert(conn: sqlite3.Connection, table: str, data: Dict[str, Any]) -> None:
    cols = list(data.keys())
    vals = [_coerce_sql(v) for v in data.values()]
    q = f"INSERT INTO {table} ({','.join(cols)}) VALUES ({','.join(['?']*len(cols))})"
    conn.execute(q, vals)
    conn.commit()


def fetch_one(conn: sqlite3.Connection, table: str, id: str) -> Optional[Dict[str, Any]]:
    row = conn.execute(f"SELECT * FROM {table} WHERE id=?", (id,)).fetchone()
    return dict(row) if row else None


def list_by(conn: sqlite3.Connection, table: str, where: str, args: List[Any]) -> List[Dict[str, Any]]:
    rows = conn.execute(f"SELECT * FROM {table} WHERE {where} ORDER BY rowid DESC", args).fetchall()
    return [dict(r) for r in rows]