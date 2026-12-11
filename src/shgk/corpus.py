"""Build the corpus: fetch packages, then rebuild the curated stages.

Stages 2 and 3 are pure functions of stored text and rebuild in seconds, so
they run unconditionally. Translation is not here: it costs money per question
and is driven separately. Embedding also runs separately, directly from the
canonical table. The build drops translations and embeddings whose source no
longer matches, keeping both outputs derived from current canonical records.
"""

from __future__ import annotations

import sqlite3
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

from . import db
from .curation import rebuild_canonical, rebuild_exclusions
from .embeddings import prune_embeddings
from .http import Fetcher
from .ingest import ingest
from .progress import Reporter
from .translation.pipeline import prune_translations

PENDING_TRANSLATION = """
SELECT COUNT(*) FROM questions_canonical AS q
WHERE NOT EXISTS (SELECT 1 FROM translations AS t WHERE t.question_id = q.id)
"""


@dataclass(slots=True)
class CorpusStats:
    """How many questions survive each stage."""

    questions: int = 0
    clean: int = 0
    canonical: int = 0
    translated: int = 0
    awaiting_translation: int = 0


@dataclass(slots=True)
class BuildReport:
    fetched: Counter[str] = field(default_factory=Counter)
    exclusions: dict[str, int] = field(default_factory=dict)
    canonical: dict[str, int] = field(default_factory=dict)
    translations_dropped: int = 0
    embeddings_dropped: int = 0
    stats: CorpusStats = field(default_factory=CorpusStats)


def stats(connection: sqlite3.Connection) -> CorpusStats:
    def count(source: str) -> int:
        return connection.execute(f"SELECT COUNT(*) FROM {source}").fetchone()[0]

    return CorpusStats(
        questions=count("questions"),
        clean=count("questions_clean"),
        canonical=count("questions_canonical"),
        translated=count("questions_translated"),
        awaiting_translation=connection.execute(PENDING_TRANSLATION).fetchone()[0],
    )


def build(
    client: Fetcher,
    *,
    database: str | Path = db.DEFAULT_PATH,
    pages: int | None = None,
    refresh: bool = False,
    workers: int = 8,
    progress: Reporter | None = None,
) -> BuildReport:
    db.initialize(database)
    with db.connect(database) as connection:
        report = BuildReport(
            fetched=ingest(
                connection,
                client,
                pages=pages,
                refresh=refresh,
                workers=workers,
                progress=progress,
            )
        )
        report.exclusions = rebuild_exclusions(connection)
        report.canonical = rebuild_canonical(connection)
        report.translations_dropped = prune_translations(connection)
        report.embeddings_dropped = prune_embeddings(connection)
        connection.commit()
        report.stats = stats(connection)
    return report
