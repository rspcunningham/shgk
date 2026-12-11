"""The boundary between the corpus and whatever does the translating.

Everything outside an implementation sees only this: Russian text in, English
text and a verdict out. How the English is produced -- one model call or a
panel of agents -- is the implementation's business.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, Protocol

Status = Literal["translated", "adapted", "untranslatable"]


@dataclass(frozen=True, slots=True)
class Source:
    """The Russian text of one question."""

    question: str
    answer: str
    explanation: str | None
    acceptance_criteria: str | None


@dataclass(frozen=True, slots=True)
class Translation:
    """The English text of one question, or the reason there is none.

    The English fields are None when the question is untranslatable; the two
    optional ones are also None when the source has nothing to translate.
    ``notes`` says what was adapted, or why the question cannot be translated.
    """

    status: Status
    question: str | None
    answer: str | None
    explanation: str | None
    acceptance_criteria: str | None
    notes: str


class Translator(Protocol):
    """Raises if it cannot reach a verdict; the question then stays untranslated."""

    async def translate(self, source: Source) -> Translation: ...
