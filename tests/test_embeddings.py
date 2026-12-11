from __future__ import annotations

import base64
import struct
from types import SimpleNamespace

import pytest

from shgk import corpus, db
from shgk.embeddings import (
    DIMENSIONS,
    MODEL,
    EmbeddingBatch,
    EmbeddingPipeline,
    OpenAIEmbeddingClient,
    decode_vector,
    input_text,
)
from test_ingest import _site


class FakeClient:
    def __init__(self):
        self.calls = []

    def embed(self, texts):
        self.calls.append(texts)
        return EmbeddingBatch(
            [struct.pack(f"<{DIMENSIONS}f", 1.0, *([0.0] * (DIMENSIONS - 1))) for _ in texts],
            len(texts) * 10,
        )


@pytest.fixture
def database(tmp_path):
    path = tmp_path / "corpus.sqlite3"
    corpus.build(_site([1], questions=3), database=path, workers=1)
    return path


def test_embeds_canonical_and_resumes(database):
    pipeline = EmbeddingPipeline(database)
    client = FakeClient()
    first = pipeline.run(client, limit=2, batch_size=1)
    assert first.completed == 2
    assert first.input_tokens == 20
    assert pipeline.run(client).completed == 1
    assert pipeline.run(client).completed == 0
    assert len(client.calls) == 3
    with db.connect(database) as c:
        rows = c.execute("SELECT * FROM embeddings").fetchall()
        assert len(rows) == 3
        assert all(len(decode_vector(row["vector"])) == DIMENSIONS for row in rows)
        source = c.execute(
            "SELECT question, answer, explanation FROM questions_canonical ORDER BY id LIMIT 1"
        ).fetchone()
        assert client.calls[0][0] == input_text(*source)


def test_build_prunes_only_changes_to_embedded_fields(database):
    pipeline = EmbeddingPipeline(database)
    pipeline.run(FakeClient())
    with db.connect(database) as c:
        ids = [r[0] for r in c.execute("SELECT id FROM questions ORDER BY id")]
        c.execute("UPDATE questions SET explanation = 'Changed explanation' WHERE id=?", (ids[0],))
        c.execute("UPDATE questions SET handout_text = 'New handout' WHERE id=?", (ids[1],))
    result = corpus.build(_site([1], questions=3), database=database, workers=1)
    assert result.embeddings_dropped == 1
    assert pipeline.pending_count() == 1
    assert pipeline.run(FakeClient()).completed == 1


def test_stale_rows_are_replaced_even_without_build(database):
    pipeline = EmbeddingPipeline(database)
    pipeline.run(FakeClient())
    with db.connect(database) as c:
        c.execute(
            "UPDATE questions_canonical SET answer='Changed' WHERE id = "
            "(SELECT MIN(id) FROM questions_canonical)"
        )
    assert pipeline.pending_count() == 1
    assert pipeline.run(FakeClient()).completed == 1
    assert pipeline.pending_count() == 0


def test_removed_canonical_rows_drop_embeddings(database):
    pipeline = EmbeddingPipeline(database)
    pipeline.run(FakeClient())
    with db.connect(database) as c:
        c.execute("UPDATE questions SET answer='' WHERE id = (SELECT MIN(id) FROM questions)")
    result = corpus.build(_site([1], questions=3), database=database, workers=1)
    assert result.embeddings_dropped == 1
    assert result.stats.canonical == 2
    assert pipeline.pending_count() == 0


def test_failure_preserves_successful_batches_and_can_resume(database):
    class FailsOnce(FakeClient):
        def embed(self, texts):
            if not self.calls:
                self.calls.append(texts)
                raise RuntimeError("temporary failure")
            return super().embed(texts)

    pipeline = EmbeddingPipeline(database)
    with pytest.raises(RuntimeError):
        pipeline.run(FailsOnce(), batch_size=1, workers=3)
    assert pipeline.pending_count() == 1
    assert pipeline.run(FakeClient()).completed == 1


def test_invalid_vector_leaves_batch_unsaved(database):
    class Invalid(FakeClient):
        def embed(self, texts):
            result = super().embed(texts)
            result.vectors[-1] = b"bad"
            return result

    with pytest.raises(ValueError, match="dimensions"):
        EmbeddingPipeline(database).run(Invalid())
    assert EmbeddingPipeline(database).pending_count() == 3


def test_batch_limits_and_oversized_input(database, monkeypatch):
    import shgk.embeddings as module

    pipeline = EmbeddingPipeline(database)
    inputs = list(pipeline._inputs(None))
    maximum = max(i.tokens for i in inputs)
    monkeypatch.setattr(module, "MAX_BATCH_TOKENS", maximum)
    batches = list(pipeline._batches(None, 512))
    assert sum(map(len, batches)) == 3
    assert all(sum(i.tokens for i in batch) <= maximum for batch in batches)
    monkeypatch.setattr(module, "MAX_INPUT_TOKENS", 1)
    with pytest.raises(ValueError, match="exceeds"):
        pipeline.run(FakeClient())
    assert pipeline.pending_count() == 3


def test_source_changed_during_request_is_not_saved(database):
    class ChangesSource(FakeClient):
        def embed(self, texts):
            with db.connect(database) as c:
                c.execute("UPDATE questions_canonical SET explanation='Changed during request'")
            return super().embed(texts)

    with pytest.raises(ValueError, match="changed during embedding"):
        EmbeddingPipeline(database).run(ChangesSource())
    assert EmbeddingPipeline(database).pending_count() == 3


def test_openai_client_matches_response_indices(monkeypatch):
    import openai

    payloads = [b"a", b"b"]
    response = SimpleNamespace(
        model=MODEL,
        usage=SimpleNamespace(prompt_tokens=42),
        data=[
            SimpleNamespace(index=i, embedding=base64.b64encode(payloads[i]).decode())
            for i in [1, 0]
        ],
    )

    def create(**kwargs):
        assert kwargs["model"] == MODEL
        assert kwargs["dimensions"] == DIMENSIONS
        assert kwargs["encoding_format"] == "base64"
        assert kwargs["input"] == ["first", "second"]
        return response

    monkeypatch.setattr(
        openai,
        "OpenAI",
        lambda **kwargs: SimpleNamespace(embeddings=SimpleNamespace(create=create)),
    )
    client = OpenAIEmbeddingClient()
    assert client.embed(["first", "second"]).vectors == payloads
    response.data[0].index = 0
    with pytest.raises(ValueError, match="indices"):
        client.embed(["first", "second"])
