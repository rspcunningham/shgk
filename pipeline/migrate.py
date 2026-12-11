"""One-off: freeze the staged SQLite corpus into the single DuckDB table.

    uv run --with numpy --with pyarrow migrate.py

Keeps canonical questions that are plain text and self-contained: kind
``normal``, with no handout, host note or media. Refuses to run over an
existing corpus. Delete this script once the corpus exists.
"""

from __future__ import annotations

import sqlite3
import sys
from pathlib import Path

import numpy as np
import pyarrow as pa

from shgk import store

SOURCE = store.DEFAULT_PATH.with_name("shgk.sqlite3")
DIMENSIONS = 1536
BATCH = 20_000

# An English field exists only where its Russian source does, and never for an
# untranslatable question; the notes are whichever account the status calls for.
SELECT = """
SELECT q.id,
       q.package_id,
       q.question,
       q.answer,
       NULLIF(q.explanation, '')         AS explanation,
       NULLIF(q.acceptance_criteria, '') AS acceptance_criteria,
       NULLIF(t.question_en, '')         AS question_en,
       NULLIF(t.answer_en, '')           AS answer_en,
       CASE WHEN q.explanation <> '' THEN NULLIF(t.explanation_en, '') END
                                         AS explanation_en,
       CASE WHEN q.acceptance_criteria <> '' THEN NULLIF(t.acceptance_criteria_en, '') END
                                         AS acceptance_criteria_en,
       COALESCE(t.status, 'untranslated') AS translation_status,
       NULLIF(CASE WHEN t.status = 'untranslatable' THEN t.untranslatable_reason
                   ELSE t.changes_description END, '')
                                         AS translation_notes,
       NULLIF(q.playings, 0)             AS playings,
       NULLIF(CAST(ROUND(q.total_teams) AS INTEGER), 0) AS total_teams,
       q.solve_rate,
       e.vector
FROM questions_canonical AS q
JOIN embeddings AS e
  ON e.question_id = q.id AND e.model = 'text-embedding-3-small' AND e.dimensions = 1536
LEFT JOIN translations AS t ON t.question_id = q.id
WHERE q.kind = 'normal' AND q.handout_text = '' AND q.host_note = '' AND q.has_media = 0
ORDER BY q.id
"""

TEXT = pa.string()
COLUMNS = {
    "id": pa.int64(),
    "package_id": pa.int64(),
    "question": TEXT,
    "answer": TEXT,
    "explanation": TEXT,
    "acceptance_criteria": TEXT,
    "question_en": TEXT,
    "answer_en": TEXT,
    "explanation_en": TEXT,
    "acceptance_criteria_en": TEXT,
    "translation_status": TEXT,
    "translation_notes": TEXT,
    "playings": pa.int32(),
    "total_teams": pa.int32(),
    "solve_rate": pa.float64(),
}


def to_arrow(rows: list[tuple]) -> pa.Table:
    *columns, vectors = zip(*rows, strict=True)
    arrays = [
        pa.array(values, type=kind)
        for values, kind in zip(columns, COLUMNS.values(), strict=True)
    ]
    flat = np.frombuffer(b"".join(vectors), dtype="<f4")
    if flat.size != len(rows) * DIMENSIONS:
        raise ValueError("an embedding is not 1,536 float32 values")
    arrays.append(pa.FixedSizeListArray.from_arrays(pa.array(flat), DIMENSIONS))
    return pa.Table.from_arrays(arrays, names=[*COLUMNS, "embedding"])


def main() -> int:
    if store.DEFAULT_PATH.exists():
        print(f"{store.DEFAULT_PATH} already exists; refusing to overwrite it", file=sys.stderr)
        return 1
    source = sqlite3.connect(f"file:{SOURCE.as_posix()}?mode=ro", uri=True)
    corpus = store.connect()
    cursor = source.execute(SELECT)
    total = 0
    while rows := cursor.fetchmany(BATCH):
        batch = to_arrow(rows)  # noqa: F841 -- DuckDB reads it by name
        corpus.execute("INSERT INTO questions SELECT * FROM batch")
        total += len(rows)
        print(f"\r{total:,} questions", end="", file=sys.stderr, flush=True)
    corpus.execute("CHECKPOINT")
    print(file=sys.stderr)
    print(store.counts(corpus))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
