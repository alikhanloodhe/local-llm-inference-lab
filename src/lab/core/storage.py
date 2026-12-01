"""Storage (docs/DESIGN.md §5.1.2): JSONL is the source of truth, SQLite is a rebuildable index.

    results/runs/<run_id>/
        config.yaml        resolved config (models with full revisions) + config hash
        environment.json   hardware, versions, power, thermal state, model load info
        records.jsonl      one self-describing JSON object per generation; append-only
        summary.json       written when the run finishes

`results/lab.db` holds a flat `records` table for querying. It is never edited: it is rebuilt
from the JSONL files (`lab db rebuild`), so deleting it loses nothing.
"""

from __future__ import annotations

import json
import os
import sqlite3
from datetime import datetime
from pathlib import Path
from typing import Any, Iterator

import yaml

from lab.core.config import ROOT


def results_root() -> Path:
    return Path(os.environ.get("LAB_RESULTS_DIR", ROOT / "results"))


class RunStore:
    def __init__(self, run_dir: Path) -> None:
        self.run_dir = run_dir
        self.records_path = run_dir / "records.jsonl"

    @property
    def run_id(self) -> str:
        return self.run_dir.name

    @classmethod
    def create(cls, experiment: str, root: Path | None = None) -> "RunStore":
        runs = (root or results_root()) / "runs"
        stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
        run_dir = runs / f"{stamp}-{experiment}"
        n = 1
        while run_dir.exists():          # two runs in the same second
            n += 1
            run_dir = runs / f"{stamp}-{experiment}-{n}"
        run_dir.mkdir(parents=True)
        return cls(run_dir)

    def write_json(self, name: str, data: Any) -> None:
        (self.run_dir / name).write_text(json.dumps(data, indent=2, default=str) + "\n", encoding="utf-8")

    def write_config(self, resolved: dict, config_hash: str) -> None:
        text = yaml.safe_dump({"config_hash": config_hash, **resolved}, sort_keys=False, allow_unicode=True)
        (self.run_dir / "config.yaml").write_text(text, encoding="utf-8")

    def append(self, record: dict[str, Any]) -> None:
        with self.records_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(record, default=str, ensure_ascii=False) + "\n")
            f.flush()
            os.fsync(f.fileno())     # a crash mid-run keeps every completed record

    def records(self) -> Iterator[dict[str, Any]]:
        if self.records_path.exists():
            with self.records_path.open(encoding="utf-8") as f:
                for line in f:
                    if line.strip():
                        yield json.loads(line)


# --- SQLite index -------------------------------------------------------------------------------

# Flat columns for querying; the full record is kept in `record_json`.
COLUMNS = {
    "run_id": "TEXT", "record_id": "TEXT", "experiment": "TEXT", "config_hash": "TEXT", "runtime": "TEXT",
    "runtime_version": "TEXT", "model_id": "TEXT", "model_repo": "TEXT", "model_revision": "TEXT", "quant": "TEXT",
    "prompt_id": "TEXT", "block": "INTEGER", "repetition": "INTEGER", "is_warmup": "INTEGER", "cold_request": "INTEGER",
    "seed": "INTEGER", "temperature": "REAL",
    "prompt_tokens": "INTEGER", "output_tokens": "INTEGER", "finish_reason": "TEXT", "ttft_s": "REAL",
    "prefill_tps": "REAL", "decode_tps": "REAL", "t_last_token": "REAL", "peak_memory_bytes": "INTEGER", "active_memory_bytes": "INTEGER", "rss_bytes": "INTEGER",
    "created_at": "TEXT",
}

SCHEMA = f"""
CREATE TABLE IF NOT EXISTS runs (
    run_id TEXT PRIMARY KEY, experiment TEXT, config_hash TEXT, path TEXT, n_records INTEGER, summary_json TEXT
);
CREATE TABLE IF NOT EXISTS records (
    {", ".join(f"{k} {v}" for k, v in COLUMNS.items())}, record_json TEXT,
    PRIMARY KEY (run_id, record_id)
);
"""


def db_path() -> Path:
    return results_root() / "lab.db"


def connect(path: Path | None = None) -> sqlite3.Connection:
    """Open the index. If its schema is stale (columns added since it was built), rebuild it from the
    JSONL runs next to it: the index holds nothing that the JSONL files do not."""

    path = path or db_path()
    if path.exists():
        con = sqlite3.connect(path)
        cols = [row[1] for row in con.execute("PRAGMA table_info(records)")]
        con.close()
        if cols and cols != [*COLUMNS, "record_json"]:
            rebuild(path.parent)
    con = sqlite3.connect(path)
    con.executescript(SCHEMA)
    return con


def index_run(con: sqlite3.Connection, run_dir: Path) -> int:
    """(Re)index one run directory. Idempotent: existing rows of that run are replaced."""

    store = RunStore(run_dir)
    rows = [tuple(r.get(k) for k in COLUMNS) + (json.dumps(r, ensure_ascii=False),) for r in store.records()]
    summary_file = run_dir / "summary.json"
    summary = summary_file.read_text() if summary_file.exists() else None
    first = rows[0] if rows else None
    with con:
        con.execute("DELETE FROM records WHERE run_id = ?", (store.run_id,))
        con.executemany(f"INSERT INTO records VALUES ({', '.join('?' * (len(COLUMNS) + 1))})", rows)
        con.execute("INSERT OR REPLACE INTO runs VALUES (?, ?, ?, ?, ?, ?)",
                    (store.run_id, first[2] if first else None, first[3] if first else None,
                     str(run_dir), len(rows), summary))
    return len(rows)


def rebuild(root: Path | None = None) -> dict[str, int]:
    root = root or results_root()
    path = root / "lab.db"
    path.unlink(missing_ok=True)
    con = connect(path)
    counts = {d.name: index_run(con, d) for d in sorted((root / "runs").glob("*")) if (d / "records.jsonl").exists()}
    con.close()
    return counts
