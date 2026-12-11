from __future__ import annotations

import duckdb

from shgk import store
from shgk.translator import Source, Translation

TRANSLATED = Translation(
    status="translated",
    question="Question",
    answer="Answer",
    explanation="Explanation",
    acceptance_criteria=None,
    notes="No adaptation beyond ordinary translation.",
)
UNTRANSLATABLE = Translation(
    status="untranslatable",
    question=None,
    answer=None,
    explanation=None,
    acceptance_criteria=None,
    notes="The answer is a Russian pun.",
)


def _ids(pending: list[tuple[int, Source]]) -> list[int]:
    return [question_id for question_id, _ in pending]


def test_a_new_corpus_holds_nothing(corpus) -> None:
    assert store.counts(corpus(0)) == {}


def test_every_question_starts_untranslated(corpus) -> None:
    connection = corpus(3)
    assert store.counts(connection) == {"untranslated": 3}
    assert sorted(_ids(store.untranslated(connection, 10))) == [1, 2, 3]


def test_a_source_carries_the_russian_text_and_none_for_what_is_absent(corpus) -> None:
    ((question_id, source),) = store.untranslated(corpus(1), 10)
    assert question_id == 1
    assert source == Source(
        question="Вопрос 1", answer="Ответ", explanation="Объяснение", acceptance_criteria=None
    )


def test_selection_is_a_random_sample_not_the_lowest_ids(corpus) -> None:
    """Ids follow packages, so taking them in order translates oldest-first."""
    connection = corpus(40)
    draws = [tuple(_ids(store.untranslated(connection, 5))) for _ in range(8)]
    assert len(set(draws)) > 1, "every draw returned the same questions"
    assert set(draws[0]) != {1, 2, 3, 4, 5}


def test_a_draw_never_offers_the_same_question_twice(corpus) -> None:
    ids = _ids(store.untranslated(corpus(30), 30))
    assert len(ids) == len(set(ids)) == 30


def test_a_saved_translation_is_stored_and_no_longer_waiting(corpus) -> None:
    connection = corpus(2)
    store.save(connection, 1, TRANSLATED)

    assert connection.execute(
        """
        SELECT question_en, answer_en, explanation_en, acceptance_criteria_en,
               translation_status, translation_notes
        FROM questions WHERE id = 1
        """
    ).fetchone() == (
        "Question",
        "Answer",
        "Explanation",
        None,
        "translated",
        "No adaptation beyond ordinary translation.",
    )
    assert _ids(store.untranslated(connection, 10)) == [2]
    assert store.counts(connection) == {"translated": 1, "untranslated": 1}


def test_untranslatable_questions_wait_only_for_a_run_that_asks_for_them(corpus) -> None:
    connection = corpus(2)
    store.save(connection, 1, UNTRANSLATABLE)

    assert _ids(store.untranslated(connection, 10)) == [2]
    assert _ids(store.untranslated(connection, 10, retry_untranslatable=True)) == [1]


def test_saving_a_translation_leaves_the_rest_of_the_row_alone(corpus) -> None:
    connection = corpus(1)
    before = connection.execute(
        "SELECT question, answer, explanation, embedding FROM questions"
    ).fetchone()
    store.save(connection, 1, TRANSLATED)
    after = connection.execute(
        "SELECT question, answer, explanation, embedding FROM questions"
    ).fetchone()
    assert after == before


def test_export_writes_the_whole_table_in_id_order(corpus, tmp_path) -> None:
    connection = corpus(5)
    store.save(connection, 3, TRANSLATED)
    path = tmp_path / "out" / "questions.parquet"
    store.export(connection, path)

    rows = duckdb.execute(
        f"SELECT id, translation_status, question_en, len(embedding) FROM '{path}'"
    ).fetchall()
    assert [row[0] for row in rows] == [1, 2, 3, 4, 5]
    assert rows[2] == (3, "translated", "Question", 1536)
    columns = [
        column[0] for column in duckdb.execute(f"DESCRIBE SELECT * FROM '{path}'").fetchall()
    ]
    assert columns == [column[0] for column in connection.execute("DESCRIBE questions").fetchall()]
