"""Name each concept in the dictionary by showing a model its strongest questions.

    uv run label.py

Needs OPENAI_API_KEY, from the environment or .env.local.
"""

from __future__ import annotations

import asyncio
from typing import Literal

import numpy as np
from dotenv import load_dotenv
from openai import AsyncOpenAI
from pydantic import BaseModel, Field

from shgk_analysis import corpus, outputs

MODEL = "gpt-5.6-luna"
REASONING_EFFORT = "low"
# How many of a concept's strongest questions the model reads.
SHOWN = 24
# How many of them are kept as the concept's examples.
EXAMPLES = 5
IN_FLIGHT = 32

INSTRUCTIONS = """\
You are naming one concept from a dictionary learned over questions from the \
Russian quiz game «Что? Где? Когда?». You are shown the questions on which the \
concept is strongest. Work out what they share and name it.

The shared thing is one of three kinds:
- topic: what the questions are about, such as football, opera or the Bible.
- format: how the question is posed, such as a placeholder word standing in \
for the answer, a gap to fill in, or a request to continue a quotation.
- wording: the questions share words that are spelled or sound alike, or the \
same personal name, without sharing a subject.

Answer in English. The name is at most four words, in sentence case, specific \
enough to tell this concept from its neighbours. The description is one \
sentence saying what the questions have in common.\
"""


class Label(BaseModel):
    name: str = Field(description="At most four words, in English.")
    kind: Literal["topic", "format", "wording"]
    description: str = Field(description="One sentence, in English.")


def shown(row: dict) -> str:
    parts = [f"Вопрос: {row['question']}", f"Ответ: {row['answer']}"]
    if row["explanation"]:
        parts.append(f"Комментарий: {row['explanation']}")
    return "\n".join(parts)


async def label(client: AsyncOpenAI, limit: asyncio.Semaphore, questions: list[str]) -> Label:
    async with limit:
        response = await client.responses.parse(
            model=MODEL,
            reasoning={"effort": REASONING_EFFORT},
            instructions=INSTRUCTIONS,
            input="\n\n---\n\n".join(questions),
            text_format=Label,
            store=False,
        )
    return response.output_parsed


async def main() -> int:
    load_dotenv(outputs.ROOT / ".env.local", override=False)
    load_dotenv(outputs.ROOT / ".env", override=False)

    concepts, strengths = outputs.read_activations()
    count = int(concepts.max()) + 1
    strength = np.zeros((len(concepts), count), dtype=np.float32)
    np.put_along_axis(strength, concepts.astype(np.int64), strengths, axis=1)
    strongest = np.argsort(-strength, axis=0)[:SHOWN].T
    # A concept on fewer questions than the model reads cannot be named from
    # them, and at this size training leaves a few that respond to nothing.
    questions = (strength > 0).sum(axis=0)
    named = np.flatnonzero(questions >= SHOWN)
    text = corpus.columns("id", "question", "answer", "explanation")

    client = AsyncOpenAI(max_retries=8)
    limit = asyncio.Semaphore(IN_FLIGHT)
    labels = await asyncio.gather(
        *(
            label(client, limit, [shown(row) for row in text.take(rows).to_pylist()])
            for rows in strongest[named]
        )
    )

    ids = text.column("id").to_numpy()
    outputs.write_concepts(
        [
            {
                "id": int(concept),
                "name": found.name,
                "kind": found.kind,
                "description": found.description,
                "questions": int(questions[concept]),
                "examples": ids[strongest[concept, :EXAMPLES]].tolist(),
            }
            for concept, found in zip(named, labels, strict=True)
        ]
    )
    kinds = [found.kind for found in labels]
    print(", ".join(f"{kinds.count(kind)} {kind}" for kind in sorted(set(kinds))))
    print(f"{count - len(named)} concepts left out as unused")
    print(outputs.CONCEPTS)
    return 0


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
