"""Structured results the three agents exchange."""

from __future__ import annotations

from typing import Literal, Protocol

from pydantic import BaseModel, Field

from ..translator import Source, Status

# The English payload of a translation. Named once because the workflow copies,
# compares and validates these fields in several places.
ENGLISH_FIELDS = ("question_en", "answer_en", "explanation_en", "acceptance_criteria_en")


class TranslationCandidate(BaseModel):
    status: Status
    question_en: str = Field(description="English question, or empty if untranslatable")
    answer_en: str = Field(description="English answer, or empty if untranslatable")
    explanation_en: str = Field(
        description="English explanation/comment; empty if absent or untranslatable"
    )
    acceptance_criteria_en: str = Field(
        description="English accepted-answer criteria; empty if absent"
    )
    changes_description: str = Field(
        description="Concise account of adaptations, or that none were needed"
    )
    untranslatable_reason: str = Field(
        description="Concrete reason if untranslatable; otherwise empty"
    )


class TranslationCritique(BaseModel):
    decision: Literal["accept", "revise"]
    accepted_status: Status
    summary: str
    issues: list[str]
    revision_instructions: str


class EnglishEdit(BaseModel):
    decision: Literal["unchanged", "edited", "needs_rework"]
    question_en: str
    answer_en: str
    explanation_en: str
    acceptance_criteria_en: str
    edit_summary: str = Field(
        description="Concise description of copy edits, or why none were needed"
    )
    needs_rework_reason: str = Field(
        description="Why safe copy editing is impossible; otherwise empty"
    )


class TranslationClient(Protocol):
    """One call to each agent. The workflow decides what to call and when."""

    async def propose(
        self,
        source: Source,
        *,
        previous: TranslationCandidate | None = None,
        feedback: TranslationCritique | None = None,
    ) -> TranslationCandidate: ...

    async def critique(
        self, source: Source, candidate: TranslationCandidate
    ) -> TranslationCritique: ...

    async def edit(self, source: Source, candidate: TranslationCandidate) -> EnglishEdit: ...
