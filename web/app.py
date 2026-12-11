"""JSON API over the published ЧГК question dataset.

At startup the app fetches one revision of the dataset from Hugging Face, and
DuckDB then queries the Parquet file in place, so nothing large is held in
memory. ``HF_TOKEN`` supplies the credentials for a private repository.
"""

from __future__ import annotations

import os
from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal

import duckdb
from fastapi import FastAPI, HTTPException, Request
from huggingface_hub import HfApi, hf_hub_download
from pydantic import BaseModel

REPOSITORY = os.environ.get("DATASET_REPOSITORY", "rspcunningham/shgk")
REVISION = os.environ.get("DATASET_REVISION", "main")
FILENAME = "questions.parquet"
# Where to keep the one copy of the dataset, replaced when the revision moves.
# Left unset, Hugging Face's own cache is used, which keeps every revision.
DATA_DIR = os.environ.get("DATA_DIR")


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


def download() -> tuple[Path, str]:
    """Fetch the configured revision; return the file and the commit it resolved to."""
    commit = HfApi().dataset_info(REPOSITORY, revision=REVISION).sha
    if commit is None:
        raise RuntimeError(f"{REPOSITORY} has no revision {REVISION}")
    path = hf_hub_download(
        REPOSITORY, FILENAME, repo_type="dataset", revision=commit, local_dir=DATA_DIR
    )
    return Path(path), commit


def create_app(dataset: Path | None = None) -> FastAPI:
    """Serve ``dataset`` if given, otherwise the published one."""

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncGenerator[None]:
        path, revision = (dataset, "local") if dataset else download()
        database = duckdb.connect()
        # The embedding is most of the file and no endpoint returns it.
        database.execute(
            "CREATE VIEW questions AS "
            f"SELECT * EXCLUDE (embedding) FROM read_parquet('{path.as_posix()}')"
        )
        questions = database.execute("SELECT count(*) FROM questions").fetchall()[0][0]
        app.state.database = database
        app.state.health = Health(repository=REPOSITORY, revision=revision, questions=questions)
        yield
        database.close()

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
