"""Embed all pending canonical Russian questions with text-embedding-3-small.

uv run python embed.py
uv run python embed.py --limit 100
"""

from __future__ import annotations

import argparse
import sys
from contextlib import closing

from dotenv import load_dotenv

from shgk import db
from shgk.embeddings import EmbeddingPipeline, OpenAIEmbeddingClient
from shgk.progress import Progress


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--database", default=str(db.DEFAULT_PATH))
    parser.add_argument("--limit", type=int, help="maximum questions (default: all pending)")
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    if args.limit is not None and args.limit < 1:
        parser.error("limit must be positive")
    if not 1 <= args.batch_size <= 2048 or args.workers < 1:
        parser.error("batch-size must be 1..2048 and workers must be positive")
    load_dotenv(".env.local", override=False)
    load_dotenv(".env", override=False)
    # Add the embedding table to existing databases without rebuilding the corpus.
    db.initialize(args.database)
    try:
        with closing(OpenAIEmbeddingClient()) as client, Progress("embeddings") as progress:
            result = EmbeddingPipeline(args.database).run(
                client,
                limit=args.limit,
                batch_size=args.batch_size,
                workers=args.workers,
                progress=progress,
            )
    except Exception as error:
        # API exception messages may contain credentials or submitted text.
        print(
            f"embed: {type(error).__name__}; completed batches are saved. Re-run to resume.",
            file=sys.stderr,
        )
        if isinstance(error, ValueError):
            print(str(error), file=sys.stderr)
        return 1
    print(
        f"selected={result.selected:,} completed={result.completed:,} "
        f"requests={result.requests:,} input_tokens={result.input_tokens:,}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
