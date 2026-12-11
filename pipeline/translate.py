"""Translate a random sample of the questions that have no translation yet.

    uv run translate.py 100

Results go straight into the local corpus; publish.py sends them out.
"""

from __future__ import annotations

import argparse
import asyncio
from pathlib import Path

from dotenv import load_dotenv

from shgk import store
from shgk.agents import MAX_IN_FLIGHT, AgentsTranslator
from shgk.batch import translate_pending
from shgk.progress import Progress

ROOT = Path(__file__).resolve().parent.parent


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("count", type=int, help="how many questions to translate")
    parser.add_argument(
        "--retry-untranslatable",
        action="store_true",
        help="draw from questions already judged untranslatable instead",
    )
    parser.add_argument("--fail-fast", action="store_true", help="stop at the first error")
    args = parser.parse_args()
    if args.count < 1:
        parser.error("count must be at least 1")
    return args


def main() -> int:
    args = parse_args()
    load_dotenv(ROOT / ".env.local", override=False)
    load_dotenv(ROOT / ".env", override=False)

    with store.connect() as corpus:
        with Progress("questions") as progress:
            result = asyncio.run(
                translate_pending(
                    corpus,
                    AgentsTranslator(),
                    limit=args.count,
                    concurrency=MAX_IN_FLIGHT,
                    retry_untranslatable=args.retry_untranslatable,
                    fail_fast=args.fail_fast,
                    progress=progress,
                )
            )
        counts = store.counts(corpus)

    statuses = ", ".join(f"{count:,} {status}" for status, count in sorted(result.statuses.items()))
    print(f"selected={result.selected} completed={result.completed} errors={result.errors}")
    if statuses:
        print(f"this run: {statuses}")
    print("corpus:   " + ", ".join(f"{count:,} {status}" for status, count in counts.items()))
    return 1 if result.errors else 0


if __name__ == "__main__":
    raise SystemExit(main())
