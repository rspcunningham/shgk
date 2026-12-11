from __future__ import annotations

import asyncio
from typing import Literal

from shgk.agents import AgentsTranslator
from shgk.agents.client import (
    CRITIC_MODEL,
    EDITOR_MODEL,
    REASONING_EFFORT,
    TRANSLATOR_MODEL,
    AgentsTranslationClient,
)
from shgk.agents.models import (
    ENGLISH_FIELDS,
    EnglishEdit,
    TranslationCandidate,
    TranslationCritique,
)
from shgk.agents.workflow import run_translation_workflow
from shgk.translator import Source, Translation

SOURCE = Source(
    question="Вопрос", answer="Ответ", explanation="Объяснение", acceptance_criteria=None
)
BARE_SOURCE = Source(question="Вопрос", answer="Ответ", explanation=None, acceptance_criteria=None)


def _candidate(
    *,
    status: Literal["translated", "adapted", "untranslatable"] = "translated",
    question: str = "Question",
    explanation: str = "Explanation",
    acceptance_criteria: str = "",
) -> TranslationCandidate:
    return TranslationCandidate(
        status=status,
        question_en=question,
        answer_en="Answer",
        explanation_en=explanation,
        acceptance_criteria_en=acceptance_criteria,
        changes_description="No adaptation beyond ordinary translation.",
        untranslatable_reason="",
    )


def _untranslatable(reason: str = "The answer is a Russian pun.") -> TranslationCandidate:
    return TranslationCandidate(
        status="untranslatable",
        question_en="",
        answer_en="",
        explanation_en="",
        acceptance_criteria_en="",
        changes_description="",
        untranslatable_reason=reason,
    )


def _critique(
    *,
    decision: Literal["accept", "revise"] = "accept",
    status: Literal["translated", "adapted", "untranslatable"] = "translated",
) -> TranslationCritique:
    return TranslationCritique(
        decision=decision,
        accepted_status=status,
        summary="The clue path is preserved.",
        issues=[] if decision == "accept" else ["The word count is wrong."],
        revision_instructions="" if decision == "accept" else "Fix the word count.",
    )


def _edit(
    *,
    decision: Literal["unchanged", "edited", "needs_rework"] = "unchanged",
    question: str = "Question",
    reason: str = "",
) -> EnglishEdit:
    return EnglishEdit(
        decision=decision,
        question_en=question,
        answer_en="Answer",
        explanation_en="Explanation",
        acceptance_criteria_en="",
        edit_summary="Polished the wording." if decision == "edited" else "No edit needed.",
        needs_rework_reason=reason,
    )


class FakeClient:
    """Replays scripted agent outputs; the editor changes nothing unless scripted."""

    def __init__(
        self,
        candidates: list[TranslationCandidate],
        critiques: list[TranslationCritique],
        edits: list[EnglishEdit] | None = None,
    ):
        self.candidates = iter(candidates)
        self.critiques = iter(critiques)
        self.edits = iter(edits or [])
        self.feedback_seen: list[TranslationCritique | None] = []
        self.editor_inputs: list[TranslationCandidate] = []

    async def propose(self, source, *, previous=None, feedback=None) -> TranslationCandidate:
        self.feedback_seen.append(feedback)
        return next(self.candidates)

    async def critique(self, source, candidate) -> TranslationCritique:
        return next(self.critiques)

    async def edit(self, source, candidate) -> EnglishEdit:
        self.editor_inputs.append(candidate)
        try:
            return next(self.edits)
        except StopIteration:
            return EnglishEdit(
                decision="unchanged",
                **{name: getattr(candidate, name) for name in ENGLISH_FIELDS},
                edit_summary="No edit needed.",
                needs_rework_reason="",
            )


def _workflow(client: FakeClient, source: Source = SOURCE, **options) -> TranslationCandidate:
    return asyncio.run(run_translation_workflow(client, source, **options))


def _translate(client: FakeClient, source: Source = SOURCE) -> Translation:
    return asyncio.run(AgentsTranslator(client).translate(source))


def test_workflow_passes_critic_feedback_to_one_revision() -> None:
    client = FakeClient(
        [_candidate(question="Bad question"), _candidate(status="adapted")],
        [_critique(decision="revise"), _critique(status="adapted")],
    )

    result = _workflow(client, max_revisions=2)

    assert result.status == "adapted"
    assert client.feedback_seen[0] is None
    feedback = client.feedback_seen[1]
    assert feedback is not None
    assert feedback.revision_instructions == "Fix the word count."


def test_workflow_takes_the_critic_s_status_for_an_accepted_candidate() -> None:
    client = FakeClient([_candidate(status="translated")], [_critique(status="adapted")])
    assert _workflow(client).status == "adapted"


def test_workflow_becomes_untranslatable_when_revision_limit_is_exhausted() -> None:
    client = FakeClient(
        [_candidate(), _candidate()],
        [
            _critique(decision="revise", status="untranslatable"),
            _critique(decision="revise", status="untranslatable"),
        ],
    )

    result = _workflow(client, max_revisions=1)

    assert result.status == "untranslatable"
    assert result.question_en == ""
    assert "revision limit" in result.changes_description
    assert result.untranslatable_reason == "The clue path is preserved."
    assert client.editor_inputs == [], "an untranslatable result has nothing to copy-edit"


def test_workflow_keeps_playable_candidate_when_only_polish_hits_limit() -> None:
    client = FakeClient(
        [_candidate(), _candidate(question="Polished question")],
        [
            _critique(decision="revise", status="adapted"),
            _critique(decision="revise", status="adapted"),
        ],
    )

    result = _workflow(client, max_revisions=1)

    assert result.status == "adapted"
    assert result.question_en == "Polished question"
    assert len(client.feedback_seen) == 2


def test_workflow_sends_back_a_candidate_missing_a_required_field() -> None:
    client = FakeClient(
        [_candidate(explanation=""), _candidate()],
        [_critique(), _critique()],
    )

    result = _workflow(client)

    assert result.explanation_en == "Explanation"
    feedback = client.feedback_seen[1]
    assert feedback is not None
    assert "explanation_en" in feedback.revision_instructions


def test_workflow_asks_for_no_explanation_when_the_source_has_none() -> None:
    client = FakeClient([_candidate(explanation="")], [_critique()])

    result = _workflow(client, BARE_SOURCE)

    assert result.explanation_en == ""
    assert len(client.feedback_seen) == 1, "the first candidate should have been accepted"


def test_workflow_revises_when_writer_and_critic_disagree_on_feasibility() -> None:
    client = FakeClient(
        [_untranslatable(), _candidate()],
        [_critique(status="translated"), _critique()],
    )

    result = _workflow(client)

    assert result.status == "translated"
    feedback = client.feedback_seen[1]
    assert feedback is not None
    assert "disagree" in feedback.revision_instructions


def test_workflow_applies_the_final_english_edit_and_records_it() -> None:
    client = FakeClient(
        [_candidate(question="The population grows only through unnatural means.")],
        [_critique(status="adapted")],
        [
            _edit(
                decision="edited",
                question="Where can the citizenry grow only through administrative means?",
            )
        ],
    )

    result = _workflow(client)

    assert result.question_en.startswith("Where can the citizenry")
    assert client.editor_inputs[0].question_en.startswith("The population")
    assert result.changes_description == (
        "No adaptation beyond ordinary translation. English copy edit: Polished the wording."
    )


def test_workflow_keeps_candidate_when_editor_flags_needs_rework() -> None:
    original = _candidate(question="Awkward but playable question")
    client = FakeClient(
        [original],
        [_critique(status="adapted")],
        [
            _edit(
                decision="needs_rework",
                question="Changed question that must be ignored",
                reason="Natural wording would reveal the clue.",
            )
        ],
    )

    result = _workflow(client)

    assert result.question_en == original.question_en
    assert result.changes_description == original.changes_description


def test_workflow_keeps_candidate_when_editor_changes_nothing() -> None:
    client = FakeClient([_candidate()], [_critique()], [_edit(decision="edited")])
    assert _workflow(client).changes_description == "No adaptation beyond ordinary translation."


def test_translator_returns_the_english_text_and_what_changed() -> None:
    client = FakeClient([_candidate()], [_critique(status="adapted")])

    assert _translate(client) == Translation(
        status="adapted",
        question="Question",
        answer="Answer",
        explanation="Explanation",
        acceptance_criteria=None,
        notes="No adaptation beyond ordinary translation.",
    )


def test_translator_gives_the_reason_and_no_english_when_untranslatable() -> None:
    client = FakeClient([_untranslatable()], [_critique(status="untranslatable")])

    assert _translate(client) == Translation(
        status="untranslatable",
        question=None,
        answer=None,
        explanation=None,
        acceptance_criteria=None,
        notes="The answer is a Russian pun.",
    )


def test_translator_drops_english_written_for_fields_the_source_lacks() -> None:
    client = FakeClient(
        [_candidate(explanation="An invented explanation.", acceptance_criteria="Invented.")],
        [_critique()],
    )

    result = _translate(client, BARE_SOURCE)

    assert result.explanation is None and result.acceptance_criteria is None
    assert result.question == "Question"


def test_translator_keeps_translated_acceptance_criteria() -> None:
    source = Source("Вопрос", "Ответ", "Объяснение", "Зачёт: по смыслу.")
    client = FakeClient([_candidate(acceptance_criteria="Accept: by meaning.")], [_critique()])
    assert _translate(client, source).acceptance_criteria == "Accept: by meaning."


def test_client_constructs_its_three_agents(monkeypatch) -> None:
    """The unit tests all use a fake client, so nothing else builds the real one."""
    monkeypatch.setenv("OPENAI_API_KEY", "test-key-not-used-for-any-request")
    client = AgentsTranslationClient()
    assert client.translator.model == TRANSLATOR_MODEL
    assert client.critic.model == CRITIC_MODEL
    assert client.editor.model == EDITOR_MODEL
    assert client.reasoning_effort == REASONING_EFFORT
    for agent in (client.translator, client.critic, client.editor):
        assert (agent.model_settings.max_tokens or 0) > 0
        assert agent.output_type is not None
