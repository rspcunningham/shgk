"""The corpus: one table, one row per question, in exactly the published shape.

The corpus is frozen. Its rows, Russian text, play data and embeddings were
fixed when it was assembled, and the only thing that still changes is the
translation columns, which fill in as translation runs. Publishing is therefore
a plain export of this table.
"""

from __future__ import annotations

from pathlib import Path

import duckdb

from .translator import Source, Translation

DEFAULT_PATH = Path(__file__).resolve().parents[3] / "data" / "shgk.duckdb"

# The id is unique but not declared a primary key. Rows are stored in id order,
# so finding one is already a millisecond without an index to maintain.
SCHEMA = """
CREATE TABLE IF NOT EXISTS questions (
    id                     BIGINT  NOT NULL,
    package_id             BIGINT  NOT NULL,
    question               VARCHAR NOT NULL,
    answer                 VARCHAR NOT NULL,
    explanation            VARCHAR,
    acceptance_criteria    VARCHAR,
    question_en            VARCHAR,
    answer_en              VARCHAR,
    explanation_en         VARCHAR,
    acceptance_criteria_en VARCHAR,
    translation_status     VARCHAR NOT NULL DEFAULT 'untranslated'
                           CHECK (translation_status IN
                                  ('translated', 'adapted', 'untranslatable', 'untranslated')),
    translation_notes      VARCHAR,
    playings               INTEGER,
    total_teams            INTEGER,
    solve_rate             DOUBLE,
    embedding              FLOAT[1536] NOT NULL
)
"""


def connect(
    path: str | Path = DEFAULT_PATH, *, read_only: bool = False
) -> duckdb.DuckDBPyConnection:
    """Open the corpus, creating an empty one if the file is new."""
    path = Path(path)
    if read_only:
        return duckdb.connect(path, read_only=True)
    path.parent.mkdir(parents=True, exist_ok=True)
    connection = duckdb.connect(path)
    connection.execute(SCHEMA)
    return connection


def untranslated(
    connection: duckdb.DuckDBPyConnection, limit: int, *, retry_untranslatable: bool = False
) -> list[tuple[int, Source]]:
    """Draw questions awaiting translation, at random.

    Ids follow the packages the questions came in, so taking them in order
    would translate the corpus oldest-first, and anything measured part-way
    through would describe the oldest packages rather than the corpus.
    """
    status = "untranslatable" if retry_untranslatable else "untranslated"
    rows = connection.execute(
        """
        SELECT id, question, answer, explanation, acceptance_criteria
        FROM questions
        WHERE translation_status = ?
        ORDER BY random()
        LIMIT ?
        """,
        (status, limit),
    ).fetchall()
    return [(row[0], Source(*row[1:])) for row in rows]


def save(
    connection: duckdb.DuckDBPyConnection, question_id: int, translation: Translation
) -> None:
    connection.execute(
        """
        UPDATE questions
        SET question_en = ?, answer_en = ?, explanation_en = ?,
            acceptance_criteria_en = ?, translation_status = ?, translation_notes = ?
        WHERE id = ?
        """,
        (
            translation.question,
            translation.answer,
            translation.explanation,
            translation.acceptance_criteria,
            translation.status,
            translation.notes,
            question_id,
        ),
    )


def counts(connection: duckdb.DuckDBPyConnection) -> dict[str, int]:
    """How many questions are in each translation status."""
    return dict(
        connection.execute(
            "SELECT translation_status, count(*) FROM questions GROUP BY ALL ORDER BY ALL"
        ).fetchall()
    )


def export(connection: duckdb.DuckDBPyConnection, path: str | Path) -> None:
    """Write the whole table to one Parquet file, ordered by id.

    Small row groups keep a lookup by id from decoding more than a few thousand
    rows, and keep each group well under the size dataset viewers will page in.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    connection.execute(
        f"""
        COPY (SELECT * FROM questions ORDER BY id)
        TO '{path.as_posix()}' (FORMAT parquet, COMPRESSION zstd, ROW_GROUP_SIZE 4096)
        """
    )
