from __future__ import annotations

from collections.abc import Callable, Iterator

import duckdb
import pytest

from shgk import store


@pytest.fixture
def corpus(tmp_path) -> Iterator[Callable[[int], duckdb.DuckDBPyConnection]]:
    """Build a corpus of ``count`` untranslated questions, with ids from 1."""
    connections: list[duckdb.DuckDBPyConnection] = []

    def build(count: int) -> duckdb.DuckDBPyConnection:
        connection = store.connect(tmp_path / f"shgk-{len(connections)}.duckdb")
        connection.execute(
            """
            INSERT INTO questions (id, package_id, question, answer, explanation, embedding)
            SELECT i, 1, 'Вопрос ' || i, 'Ответ', 'Объяснение',
                   list_resize([]::FLOAT[], 1536, 0)::FLOAT[1536]
            FROM range(1, ? + 1) AS t(i)
            """,
            [count],
        )
        connections.append(connection)
        return connection

    yield build
    for connection in connections:
        connection.close()
