from __future__ import annotations

import asyncio
import time

import pytest

from shgk import store
from shgk.batch import translate_pending
from shgk.translator import Source, Translation


def _translation(status="translated") -> Translation:
    if status == "untranslatable":
        return Translation(status, None, None, None, None, "The answer is a Russian pun.")
    return Translation(status, "Question", "Answer", "Explanation", None, "Nothing changed.")


class FakeTranslator:
    """Answers at once, failing for any question whose text is in ``failing``."""

    def __init__(self, status="translated", *, failing: tuple[str, ...] = ()):
        self.status = status
        self.failing = failing
        self.seen: list[str] = []

    async def translate(self, source: Source) -> Translation:
        self.seen.append(source.question)
        if source.question in self.failing:
            raise RuntimeError("the model refused")
        return _translation(self.status)


class SlowTranslator:
    """Takes measurable time and records how much work overlapped."""

    def __init__(self, latency: float = 0.05):
        self.latency = latency
        self.in_flight = 0
        self.peak_in_flight = 0

    async def translate(self, source: Source) -> Translation:
        self.in_flight += 1
        self.peak_in_flight = max(self.peak_in_flight, self.in_flight)
        await asyncio.sleep(self.latency)
        self.in_flight -= 1
        return _translation()


def _run(connection, translator, *, limit, concurrency=8, **options):
    return asyncio.run(
        translate_pending(connection, translator, limit=limit, concurrency=concurrency, **options)
    )


def _waiting(connection) -> list[int]:
    return sorted(question_id for question_id, _ in store.untranslated(connection, 1000))


def test_a_run_translates_waiting_questions_and_the_next_resumes(corpus) -> None:
    connection = corpus(3)

    first = _run(connection, FakeTranslator(), limit=2)
    assert first.selected == 2 and first.completed == 2 and first.errors == 0
    assert len(_waiting(connection)) == 1

    # Whichever two were drawn, a rerun must pick up only the one left over.
    second = _run(connection, FakeTranslator(), limit=2)
    assert second.selected == 1
    assert store.counts(connection) == {"translated": 3}

    third = _run(connection, FakeTranslator(), limit=2)
    assert third.selected == 0 and third.completed == 0


def test_translating_in_batches_covers_each_question_exactly_once(corpus) -> None:
    """Random order must not cause a question to be redrawn or missed."""
    connection = corpus(25)
    translator = FakeTranslator()
    while _run(connection, translator, limit=4).selected:
        pass

    assert sorted(translator.seen) == sorted(f"Вопрос {i}" for i in range(1, 26))
    assert store.counts(connection) == {"translated": 25}


def test_the_result_counts_each_verdict(corpus) -> None:
    connection = corpus(3)
    result = _run(connection, FakeTranslator("untranslatable"), limit=3)
    assert result.statuses == {"untranslatable": 3}
    assert store.counts(connection) == {"untranslatable": 3}


def test_a_failed_translation_leaves_the_question_waiting(corpus) -> None:
    connection = corpus(3)
    result = _run(connection, FakeTranslator(failing=("Вопрос 2",)), limit=3)

    assert result.selected == 3 and result.completed == 2 and result.errors == 1
    assert _waiting(connection) == [2]


def test_fail_fast_stops_the_run_at_the_first_error(corpus) -> None:
    connection = corpus(1)
    with pytest.RaisesGroup(RuntimeError):
        _run(connection, FakeTranslator(failing=("Вопрос 1",)), limit=1, fail_fast=True)
    assert _waiting(connection) == [1]


def test_untranslatable_questions_are_retried_only_on_request(corpus) -> None:
    connection = corpus(2)
    _run(connection, FakeTranslator("untranslatable"), limit=2)

    assert _run(connection, FakeTranslator(), limit=2).selected == 0
    retried = _run(connection, FakeTranslator(), limit=2, retry_untranslatable=True)
    assert retried.completed == 2
    assert store.counts(connection) == {"translated": 2}


def test_progress_is_reported_for_every_question(corpus) -> None:
    connection = corpus(3)
    reports: list[tuple[int, int, str]] = []
    _run(
        connection,
        FakeTranslator(failing=("Вопрос 3",)),
        limit=3,
        progress=lambda done, total, note="": reports.append((done, total, note)),
    )
    assert [done for done, _, _ in reports] == [1, 2, 3]
    assert {total for _, total, _ in reports} == {3}
    assert sorted(note for _, _, note in reports) == [
        "error: the model refused",
        "translated",
        "translated",
    ]


def test_concurrency_bounds_translations_in_flight(corpus) -> None:
    """Translation runs on one event loop, so the limit is the only throttle."""
    translator = SlowTranslator()
    _run(corpus(12), translator, limit=12, concurrency=4)
    assert translator.peak_in_flight == 4


def test_raising_concurrency_overlaps_more_work(corpus) -> None:
    translator = SlowTranslator()
    _run(corpus(12), translator, limit=12, concurrency=12)
    assert translator.peak_in_flight == 12


def test_concurrency_of_one_serialises(corpus) -> None:
    translator = SlowTranslator()
    _run(corpus(4), translator, limit=4, concurrency=1)
    assert translator.peak_in_flight == 1


def test_saving_does_not_stall_the_event_loop(corpus) -> None:
    """The write is synchronous; it must stay far below call latency."""
    connection = corpus(20)
    latency = 0.05
    started = time.perf_counter()
    _run(connection, SlowTranslator(latency=latency), limit=20, concurrency=20)
    elapsed = time.perf_counter() - started
    # All twenty overlap, so anything much beyond one round means saving blocks.
    assert elapsed < latency * 4
