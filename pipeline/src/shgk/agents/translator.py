"""The writer, critic and copy editor, behind the one-call Translator interface."""

from __future__ import annotations

from ..translator import Source, Translation
from .client import AgentsTranslationClient
from .models import TranslationClient
from .workflow import run_translation_workflow


class AgentsTranslator:
    def __init__(self, client: TranslationClient | None = None, *, max_revisions: int = 2):
        self.client = client if client is not None else AgentsTranslationClient()
        self.max_revisions = max_revisions

    async def translate(self, source: Source) -> Translation:
        candidate = await run_translation_workflow(
            self.client, source, max_revisions=self.max_revisions
        )
        if candidate.status == "untranslatable":
            return Translation(
                status="untranslatable",
                question=None,
                answer=None,
                explanation=None,
                acceptance_criteria=None,
                notes=candidate.untranslatable_reason,
            )
        # The agents sometimes write an explanation the source never had; a
        # translation carries only what there was to translate.
        return Translation(
            status=candidate.status,
            question=candidate.question_en,
            answer=candidate.answer_en,
            explanation=(candidate.explanation_en or None) if source.explanation else None,
            acceptance_criteria=(
                (candidate.acceptance_criteria_en or None) if source.acceptance_criteria else None
            ),
            notes=candidate.changes_description,
        )
