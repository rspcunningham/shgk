"""Translate questions that are waiting, saving each result as it arrives."""

from __future__ import annotations

import asyncio
from collections import Counter
from dataclasses import dataclass, field

import duckdb

from . import store
from .progress import Reporter
from .translator import Source, Translator


@dataclass(slots=True)
class RunResult:
    """What a translation run selected and what became of it."""

    selected: int = 0
    errors: int = 0
    statuses: Counter[str] = field(default_factory=Counter)

    @property
    def completed(self) -> int:
        return self.statuses.total()


async def translate_pending(
    connection: duckdb.DuckDBPyConnection,
    translator: Translator,
    *,
    limit: int,
    concurrency: int,
    retry_untranslatable: bool = False,
    fail_fast: bool = False,
    progress: Reporter | None = None,
) -> RunResult:
    """Translate up to ``limit`` waiting questions, ``concurrency`` at a time.

    A question whose translation raises is left as it was, to be drawn again by
    a later run. Each result is saved the moment it arrives, so an interrupted
    run keeps everything it finished.
    """
    pending = store.untranslated(connection, limit, retry_untranslatable=retry_untranslatable)
    result = RunResult(selected=len(pending))
    semaphore = asyncio.Semaphore(max(1, concurrency))

    def report(note: str) -> None:
        if progress:
            progress(result.completed + result.errors, len(pending), note)

    async def translate_one(question_id: int, source: Source) -> None:
        async with semaphore:
            try:
                translation = await translator.translate(source)
            except Exception as error:
                result.errors += 1
                report(f"error: {error}")
                if fail_fast:
                    raise
                return
            store.save(connection, question_id, translation)
            result.statuses[translation.status] += 1
            report(translation.status)

    async with asyncio.TaskGroup() as group:
        for question_id, source in pending:
            group.create_task(translate_one(question_id, source))
    return result
