"""JSON API over the published ЧГК question dataset.

The dataset is one 1.5 GB Parquet file, nearly all of it embeddings that no
endpoint returns. Parquet stores each column separately, so at startup the app
copies only the columns it serves, about 85 MB, and DuckDB then queries that
copy in place. Nothing is kept between runs and nothing large is held in
memory. ``HF_TOKEN`` supplies the credentials for a private repository.
"""

from __future__ import annotations

import multiprocessing
import os
import tempfile
from collections.abc import AsyncGenerator
from concurrent.futures import ProcessPoolExecutor
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal

import duckdb
from fastapi import FastAPI, HTTPException, Request
from huggingface_hub import HfApi, get_token
from pydantic import BaseModel

REPOSITORY = os.environ.get("DATASET_REPOSITORY", "rspcunningham/shgk")
REVISION = os.environ.get("DATASET_REVISION", "main")
FILENAME = "questions.parquet"

# DuckDB settings. Memory is capped so that a mistake shows up as a failed query
# rather than as a bill, and threads are fixed so that the footprint does not
# depend on how many cores the host happens to have.
SERVING: dict[str, str | bool | int | float | list[str]] = {
    "memory_limit": "256MB",
    "threads": 2,
}
# The copy waits on the network, so threads buy speed with memory: four finish in
# about nine seconds within about 260 MB. Row groups are written in whatever
# order they arrive, which lookups do not mind, since each still covers a narrow
# range of ids.
FETCHING: dict[str, str | bool | int | float | list[str]] = {
    "memory_limit": "256MB",
    "threads": 4,
    "preserve_insertion_order": False,
}


class Question(BaseModel):
    id: int
    package_id: int
    question: str
    answer: str
    explanation: str | None
    acceptance_criteria: str | None
    question_en: str | None
    answer_en: str | None
    explanation_en: str | None
    acceptance_criteria_en: str | None
    translation_status: Literal["translated", "adapted", "untranslatable", "untranslated"]
    translation_notes: str | None
    playings: int | None
    total_teams: int | None
    solve_rate: float | None


class Health(BaseModel):
    repository: str
    revision: str
    questions: int


# The columns the app serves are exactly the fields of a question.
COLUMNS = ", ".join(Question.model_fields)


def fetch(path: Path, commit: str) -> None:
    """Copy the served columns of one commit of the dataset to ``path``."""
    with duckdb.connect(config=FETCHING) as database:
        database.execute("INSTALL httpfs")
        database.execute("LOAD httpfs")
        if token := get_token():
            database.execute(f"CREATE SECRET (TYPE huggingface, TOKEN '{token}')")
        database.execute(
            f"""
            COPY (SELECT {COLUMNS} FROM 'hf://datasets/{REPOSITORY}@{commit}/{FILENAME}')
            TO '{path.as_posix()}' (FORMAT parquet, COMPRESSION zstd, ROW_GROUP_SIZE 4096)
            """
        )


def published(directory: Path) -> tuple[Path, str]:
    """Fetch the configured revision into ``directory``.

    Returns the copy and the commit the revision resolved to.
    """
    commit = HfApi().dataset_info(REPOSITORY, revision=REVISION).sha
    if commit is None:
        raise RuntimeError(f"{REPOSITORY} has no revision {REVISION}")
    path = directory / FILENAME
    # In a process of its own, because a process that has once used memory
    # rarely hands it back: the copy's few hundred megabytes would otherwise
    # stay with the app for as long as it runs.
    spawn = multiprocessing.get_context("spawn")
    with ProcessPoolExecutor(max_workers=1, mp_context=spawn) as pool:
        pool.submit(fetch, path, commit).result()
    return path, commit


def create_app(dataset: Path | None = None) -> FastAPI:
    """Serve ``dataset`` if given, otherwise the published one."""

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncGenerator[None]:
        with (
            tempfile.TemporaryDirectory() as directory,
            duckdb.connect(config=SERVING) as database,
        ):
            path, revision = (dataset, "local") if dataset else published(Path(directory))
            database.execute(
                f"CREATE VIEW questions AS SELECT {COLUMNS} FROM read_parquet('{path.as_posix()}')"
            )
            questions = database.execute("SELECT count(*) FROM questions").fetchall()[0][0]
            app.state.database = database
            app.state.health = Health(repository=REPOSITORY, revision=revision, questions=questions)
            yield

    app = FastAPI(title="ЧГК questions", lifespan=lifespan)

    @app.get("/health")
    def health(request: Request) -> Health:
        return request.app.state.health

    @app.get("/questions/{question_id}")
    def question(question_id: int, request: Request) -> Question:
        # A connection is not safe to share between threads; a cursor is its own.
        cursor = request.app.state.database.cursor()
        row = cursor.execute("SELECT * FROM questions WHERE id = ?", [question_id]).fetchone()
        if row is None:
            raise HTTPException(status_code=404, detail="No such question")
        return Question(**dict(zip((column[0] for column in cursor.description), row, strict=True)))

    return app


app = create_app()
