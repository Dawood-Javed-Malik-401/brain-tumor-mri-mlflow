"""Rewrite Colab artifact URIs inside mlflow.db to match your local Windows repo path.

Run once after extracting artifacts.zip on Windows:
    python scripts/fix_mlflow_paths.py
"""

from __future__ import annotations

import re
import sqlite3
from pathlib import Path


def main() -> None:
    repo_root = Path(__file__).resolve().parent.parent
    db_path = repo_root / "mlflow.db"
    artifacts_dir = (repo_root / "mlartifacts").resolve()

    if not db_path.exists():
        print(f"No mlflow.db found at {db_path}. Extract artifacts.zip first.")
        return

    local_uri = artifacts_dir.as_uri().rstrip("/")
    pattern = re.compile(r"file://[^'\"]*?/mlartifacts")

    conn = sqlite3.connect(str(db_path))
    cur = conn.cursor()

    updated = 0
    for table, col in [("experiments", "artifact_location"), ("runs", "artifact_uri")]:
        rows = cur.execute(f"SELECT rowid, {col} FROM {table} WHERE {col} IS NOT NULL").fetchall()
        for rowid, val in rows:
            new_val = pattern.sub(local_uri, val)
            if new_val != val:
                cur.execute(f"UPDATE {table} SET {col} = ? WHERE rowid = ?", (new_val, rowid))
                updated += 1

    conn.commit()
    conn.close()
    print(f"Updated {updated} artifact URIs in {db_path.name} -> {local_uri}")


if __name__ == "__main__":
    main()
