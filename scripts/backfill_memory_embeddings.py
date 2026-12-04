#!/usr/bin/env python3
"""Backfill embeddings for memory rows that lack vectors.

Uses the configured memory embedder (config.memory -> OpenAIEmbedder against
any OpenAI-compatible server, e.g. omlx at localhost:8000). Rows with an
existing embedding whose length does not match the configured dimension are
re-embedded too (stale-dimension cleanup).

Usage:
    uv run python scripts/backfill_memory_embeddings.py [--dry-run] [--db PATH]
"""

from __future__ import annotations

import argparse
import sqlite3
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from dendrophis.config.loader import ConfigLoader
from dendrophis.memory.embedder import create_embedder
from dendrophis.memory.memory import _blob_to_vector, _vector_to_blob

DEFAULT_DB = "~/.config/dendrophis/memory.db"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="Count rows to re-embed without writing")
    parser.add_argument("--db", default=DEFAULT_DB, help="Memory database path (default: %(default)s)")
    args = parser.parse_args()

    config = ConfigLoader.load().config
    expected_dim = config.memory.dimension

    db_path = Path(args.db).expanduser()
    if not db_path.exists():
        print(f"Database not found: {db_path}")
        return 1

    conn = sqlite3.connect(str(db_path), timeout=30.0)
    conn.row_factory = sqlite3.Row
    rows = conn.execute(
        "SELECT id, content, embedding FROM memories ORDER BY created_at",
    ).fetchall()

    needs_backfill = []
    for row in rows:
        blob = row["embedding"]
        if blob is None:
            needs_backfill.append(row)
            continue
        existing_dim = len(_blob_to_vector(blob))
        if existing_dim != expected_dim:
            needs_backfill.append(row)

    print(f"Total rows: {len(rows)} | needing backfill: {len(needs_backfill)} (expected dim {expected_dim})")
    if not needs_backfill:
        conn.close()
        return 0
    if args.dry_run:
        conn.close()
        return 0

    embedder = create_embedder(
        "openai",
        base_url=config.memory.base_url,
        api_key=config.memory.api_key or config.llm.api_key,
        openai_model=config.memory.model,
        dimension=expected_dim,
    )
    assert embedder.dimension == expected_dim

    updated = 0
    failed = 0
    started_at = time.monotonic()
    try:
        for index, row in enumerate(needs_backfill, start=1):
            vector = embedder.embed(row["content"])
            if vector is None or vector.shape != (expected_dim,):
                failed += 1
                print(f"  [{index}/{len(needs_backfill)}] FAILED id={row['id']}", file=sys.stderr)
                continue
            conn.execute(
                "UPDATE memories SET embedding = ? WHERE id = ?",
                (_vector_to_blob(vector), row["id"]),
            )
            conn.commit()
            updated += 1
            if index % 25 == 0 or index == len(needs_backfill):
                elapsed = time.monotonic() - started_at
                print(f"  [{index}/{len(needs_backfill)}] embedded ({elapsed:.1f}s elapsed)")
    finally:
        conn.close()
        embedder.close()

    print(f"Done: {updated} updated, {failed} failed out of {len(needs_backfill)}")
    return 0 if failed == 0 else 2


if __name__ == "__main__":
    raise SystemExit(main())
