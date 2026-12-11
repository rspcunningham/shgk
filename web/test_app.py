from __future__ import annotations

from collections.abc import Iterator

import duckdb
import pytest
from fastapi.testclient import TestClient

from app import create_app


@pytest.fixture
def client(tmp_path) -> Iterator[TestClient]:
    """An app serving a two-question dataset in the published shape."""
    path = tmp_path / "questions.parquet"
    duckdb.sql(
        f"""
        COPY (
            SELECT * FROM (VALUES
                (7::BIGINT, 3::BIGINT, 'Вопрос', 'Ответ', 'Комментарий', NULL,
                 'Question', 'Answer', 'Explanation', NULL, 'translated', 'Notes',
                 2::INTEGER, 80::INTEGER, 0.25::DOUBLE, [0.5::FLOAT, 0.25]),
                (9, 3, 'Другой вопрос', 'Другой ответ', NULL, NULL,
                 NULL, NULL, NULL, NULL, 'untranslated', NULL,
                 NULL, NULL, NULL, [0.0, 1.0])
            ) AS t(id, package_id, question, answer, explanation, acceptance_criteria,
                   question_en, answer_en, explanation_en, acceptance_criteria_en,
                   translation_status, translation_notes,
                   playings, total_teams, solve_rate, embedding)
        ) TO '{path}' (FORMAT parquet)
        """
    )
    with TestClient(create_app(path)) as client:
        yield client


def test_health_reports_what_is_being_served(client) -> None:
    assert client.get("/health").json() == {
        "repository": "rspcunningham/shgk",
        "revision": "local",
        "questions": 2,
    }


def test_a_question_comes_back_whole_but_without_its_embedding(client) -> None:
    assert client.get("/questions/7").json() == {
        "id": 7,
        "package_id": 3,
        "question": "Вопрос",
        "answer": "Ответ",
        "explanation": "Комментарий",
        "acceptance_criteria": None,
        "question_en": "Question",
        "answer_en": "Answer",
        "explanation_en": "Explanation",
        "acceptance_criteria_en": None,
        "translation_status": "translated",
        "translation_notes": "Notes",
        "playings": 2,
        "total_teams": 80,
        "solve_rate": 0.25,
    }


def test_an_untranslated_question_has_no_english(client) -> None:
    body = client.get("/questions/9").json()
    assert body["translation_status"] == "untranslated"
    assert body["question_en"] is None and body["solve_rate"] is None


def test_an_unknown_id_is_not_found(client) -> None:
    assert client.get("/questions/8").status_code == 404
