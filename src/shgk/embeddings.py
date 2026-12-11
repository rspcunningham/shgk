"""Resumable Russian embeddings derived directly from canonical questions.

The hash covers the exact labeled input, independently of translation hashes.
SQLite stores little-endian float32 vectors; use decode_vector for later UMAP.
Network calls run concurrently, while one thread commits each completed batch.
"""

from __future__ import annotations

import base64
import math
import sqlite3
import struct
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import closing
from dataclasses import dataclass
from datetime import UTC, datetime
from hashlib import sha256
from itertools import islice
from pathlib import Path
from typing import Protocol

from . import db
from .progress import Reporter

MODEL = "text-embedding-3-small"
DIMENSIONS = 1536
MAX_INPUT_TOKENS = 8192
MAX_BATCH_TOKENS = 300_000


def input_text(question: str, answer: str, explanation: str) -> str:
    return f"Вопрос: {question}\n\nОтвет: {answer}\n\nКомментарий: {explanation}"


def source_hash(question: str, answer: str, explanation: str) -> str:
    return sha256(input_text(question, answer, explanation).encode("utf-8")).hexdigest()


def register_hash(connection: sqlite3.Connection) -> None:
    connection.create_function("embedding_hash", 3, source_hash, deterministic=True)


def prune_embeddings(connection: sqlite3.Connection) -> int:
    """Run inside the same transaction as a canonical rebuild."""
    register_hash(connection)
    return connection.execute("""
        DELETE FROM embeddings WHERE NOT EXISTS (
            SELECT 1 FROM questions_canonical q WHERE q.id = embeddings.question_id
            AND embedding_hash(q.question, q.answer, q.explanation) = embeddings.content_hash
        )
    """).rowcount


def decode_vector(blob: bytes) -> tuple[float, ...]:
    return struct.unpack(f"<{len(blob) // 4}f", blob)


@dataclass(frozen=True)
class EmbeddingInput:
    question_id: int
    content_hash: str
    text: str
    tokens: int


@dataclass
class EmbeddingBatch:
    vectors: list[bytes]
    input_tokens: int


class EmbeddingClient(Protocol):
    def embed(self, texts: list[str]) -> EmbeddingBatch: ...


class OpenAIEmbeddingClient:
    def __init__(self) -> None:
        from openai import OpenAI

        self.client = OpenAI(max_retries=8, timeout=120)

    def close(self) -> None:
        self.client.close()

    def embed(self, texts: list[str]) -> EmbeddingBatch:
        response = self.client.embeddings.create(
            model=MODEL, dimensions=DIMENSIONS, input=texts, encoding_format="base64"
        )
        # Validate indices before associating any vector with a question.
        ordered = sorted(response.data, key=lambda item: item.index)
        if [item.index for item in ordered] != list(range(len(texts))):
            raise ValueError("Embedding response has missing or duplicate indices")
        if response.model != MODEL:
            raise ValueError("Embedding response model differs from requested model")
        vectors = []
        for item in ordered:
            if not isinstance(item.embedding, str):
                raise ValueError("Expected base64 embedding response")
            vectors.append(base64.b64decode(item.embedding, validate=True))
        return EmbeddingBatch(vectors, response.usage.prompt_tokens)


@dataclass
class EmbeddingReport:
    selected: int = 0
    completed: int = 0
    requests: int = 0
    input_tokens: int = 0


class EmbeddingPipeline:
    def __init__(self, database: str | Path = db.DEFAULT_PATH):
        self.database = Path(database)

    def pending_count(self) -> int:
        with closing(db.connect(self.database, read_only=True)) as connection:
            register_hash(connection)
            return connection.execute(
                """
                SELECT COUNT(*) FROM questions_canonical q
                LEFT JOIN embeddings e ON e.question_id = q.id
                    AND e.model = ? AND e.dimensions = ?
                WHERE e.content_hash IS NULL OR
                    e.content_hash != embedding_hash(q.question, q.answer, q.explanation)
            """,
                (MODEL, DIMENSIONS),
            ).fetchone()[0]

    def _inputs(self, limit: int | None) -> Iterator[EmbeddingInput]:
        import tiktoken

        encoding = tiktoken.encoding_for_model(MODEL)
        after = -1
        emitted = 0
        while limit is None or emitted < limit:
            # Keyset pagination keeps memory bounded and avoids a read transaction
            # spanning the run (which would prevent WAL checkpoints).
            with closing(db.connect(self.database, read_only=True)) as connection:
                register_hash(connection)
                rows = connection.execute(
                    """
                    SELECT q.id, q.question, q.answer, q.explanation
                    FROM questions_canonical q
                    LEFT JOIN embeddings e ON e.question_id = q.id
                        AND e.model = ? AND e.dimensions = ?
                    WHERE q.id > ? AND (e.content_hash IS NULL OR
                        e.content_hash != embedding_hash(q.question, q.answer, q.explanation))
                    ORDER BY q.id LIMIT ?
                """,
                    (
                        MODEL,
                        DIMENSIONS,
                        after,
                        min(4096, limit - emitted) if limit is not None else 4096,
                    ),
                ).fetchall()
            if not rows:
                return
            for row in rows:
                after = row["id"]
                text = input_text(row["question"], row["answer"], row["explanation"])
                tokens = len(encoding.encode_ordinary(text))
                if tokens > MAX_INPUT_TOKENS:
                    raise ValueError(
                        f"Question {after} exceeds {MAX_INPUT_TOKENS} tokens: {tokens}"
                    )
                emitted += 1
                yield EmbeddingInput(
                    after,
                    source_hash(row["question"], row["answer"], row["explanation"]),
                    text,
                    tokens,
                )

    def _batches(self, limit: int | None, batch_size: int) -> Iterator[list[EmbeddingInput]]:
        batch: list[EmbeddingInput] = []
        tokens = 0
        for item in self._inputs(limit):
            if batch and (len(batch) >= batch_size or tokens + item.tokens > MAX_BATCH_TOKENS):
                yield batch
                batch, tokens = [], 0
            batch.append(item)
            tokens += item.tokens
        if batch:
            yield batch

    def _save(self, inputs: list[EmbeddingInput], result: EmbeddingBatch) -> None:
        if len(result.vectors) != len(inputs):
            raise ValueError("Embedding response count differs from input count")
        for vector in result.vectors:
            if len(vector) != DIMENSIONS * 4:
                raise ValueError("Embedding vector has wrong dimensions")
            values = decode_vector(vector)
            if not all(map(math.isfinite, values)) or not any(values):
                raise ValueError("Embedding vector is non-finite or zero")
        with closing(db.connect(self.database)) as connection, connection:
            # Reserve the writer before checking freshness to avoid a concurrent
            # rebuild slipping between validation and insertion.
            connection.execute("BEGIN IMMEDIATE")
            now = datetime.now(UTC).isoformat()
            for item, vector in zip(inputs, result.vectors, strict=True):
                current = connection.execute(
                    "SELECT question, answer, explanation FROM questions_canonical WHERE id = ?",
                    (item.question_id,),
                ).fetchone()
                if current is None or source_hash(*current) != item.content_hash:
                    raise ValueError(
                        f"Canonical question {item.question_id} changed during embedding"
                    )
                connection.execute(
                    """
                    INSERT INTO embeddings VALUES (?, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT(question_id, model, dimensions) DO UPDATE SET
                        content_hash = excluded.content_hash, vector = excluded.vector,
                        input_tokens = excluded.input_tokens, completed_at = excluded.completed_at
                """,
                    (
                        item.question_id,
                        MODEL,
                        DIMENSIONS,
                        item.content_hash,
                        vector,
                        item.tokens,
                        now,
                    ),
                )

    def run(
        self,
        client: EmbeddingClient,
        *,
        limit: int | None = None,
        batch_size: int = 512,
        workers: int = 4,
        progress: Reporter | None = None,
    ) -> EmbeddingReport:
        if limit is not None and limit < 1:
            raise ValueError("limit must be positive")
        if not 1 <= batch_size <= 2048 or workers < 1:
            raise ValueError("batch_size must be 1..2048 and workers must be positive")
        report = EmbeddingReport(selected=self.pending_count())
        if limit is not None:
            report.selected = min(report.selected, limit)
        if progress:
            progress(0, report.selected, MODEL)
        batches = self._batches(limit, batch_size)
        with ThreadPoolExecutor(max_workers=workers) as executor:
            while window := list(islice(batches, workers)):
                futures = {
                    executor.submit(client.embed, [x.text for x in batch]): batch
                    for batch in window
                }
                errors: list[Exception] = []
                for future in as_completed(futures):
                    try:
                        result = future.result()
                        self._save(futures[future], result)
                    except Exception as error:
                        errors.append(error)
                        continue
                    report.completed += len(futures[future])
                    report.requests += 1
                    report.input_tokens += result.input_tokens
                    if progress:
                        progress(
                            report.completed, report.selected, f"{report.input_tokens:,} tokens"
                        )
                # Commit successful in-flight batches before stopping. Re-running
                # retries only missing/stale rows, including the failed batch.
                if errors:
                    raise errors[0]
        return report
