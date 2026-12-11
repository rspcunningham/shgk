"""Publish the corpus: export it to Parquet and upload it to Hugging Face.

    uv run publish.py

Each run is one commit on the dataset repository, so a published version can be
pinned by its revision. The repository is created private if it does not exist.
"""

from __future__ import annotations

from pathlib import Path

from huggingface_hub import CommitOperationAdd, HfApi

from shgk import store

REPOSITORY = "rspcunningham/shgk"
PARQUET = store.DEFAULT_PATH.with_name("questions.parquet")
CARD = Path(__file__).with_name("dataset_card.md")


def main() -> int:
    with store.connect(read_only=True) as corpus:
        counts = store.counts(corpus)
        store.export(corpus, PARQUET)
    total = sum(counts.values())
    english = counts.get("translated", 0) + counts.get("adapted", 0)

    api = HfApi()
    api.create_repo(REPOSITORY, repo_type="dataset", private=True, exist_ok=True)
    commit = api.create_commit(
        REPOSITORY,
        repo_type="dataset",
        operations=[
            CommitOperationAdd("README.md", CARD),
            CommitOperationAdd("questions.parquet", PARQUET),
        ],
        commit_message=f"{english:,} of {total:,} questions in English",
    )
    print(f"{total:,} questions, {english:,} in English")
    print(commit.commit_url)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
