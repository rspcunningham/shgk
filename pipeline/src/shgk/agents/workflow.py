"""Propose, critique, revise, then copy-edit -- orchestrated by us, not the SDK."""

from __future__ import annotations

from ..translator import Source
from .models import (
    ENGLISH_FIELDS,
    EnglishEdit,
    TranslationCandidate,
    TranslationClient,
    TranslationCritique,
)


def _english_fields(result: TranslationCandidate | EnglishEdit) -> dict[str, str]:
    return {name: getattr(result, name) for name in ENGLISH_FIELDS}


def _missing_required(source: Source, fields: dict[str, str]) -> list[str]:
    """English fields a usable translation must have, whatever the agents claim.

    An explanation is required only where the source has one to translate.
    """
    required = ["question_en", "answer_en"]
    if source.explanation:
        required.append("explanation_en")
    return [name for name in required if not fields[name].strip()]


def _local_issues(source: Source, candidate: TranslationCandidate) -> list[str]:
    if candidate.status == "untranslatable":
        return (
            []
            if candidate.untranslatable_reason.strip()
            else ["The untranslatable result has no concrete reason."]
        )
    missing = _missing_required(source, _english_fields(candidate))
    if not candidate.changes_description.strip():
        missing.append("changes_description")
    return [f"Required translated fields are empty: {', '.join(missing)}."] if missing else []


async def _copy_edit(
    client: TranslationClient, source: Source, candidate: TranslationCandidate
) -> TranslationCandidate:
    """Polish an accepted candidate, keeping it as it was unless the edit is safe."""
    if candidate.status == "untranslatable":
        return candidate
    edit = await client.edit(source, candidate)
    edited = _english_fields(edit)
    if (
        edit.decision == "needs_rework"
        or _missing_required(source, edited)
        or edited == _english_fields(candidate)
    ):
        return candidate
    summary = edit.edit_summary.strip() or "Polished the English prose."
    existing = candidate.changes_description.rstrip()
    return candidate.model_copy(
        update={
            **edited,
            "changes_description": f"{existing} English copy edit: {summary}".strip(),
        }
    )


async def run_translation_workflow(
    client: TranslationClient,
    source: Source,
    *,
    max_revisions: int = 2,
) -> TranslationCandidate:
    previous: TranslationCandidate | None = None
    feedback: TranslationCritique | None = None
    last_playable: TranslationCandidate | None = None

    for attempt in range(max_revisions + 1):
        candidate = await client.propose(source, previous=previous, feedback=feedback)
        critique = await client.critique(source, candidate)

        local_issues = _local_issues(source, candidate)
        if candidate.status != "untranslatable" and not local_issues:
            last_playable = candidate
        if critique.decision == "accept" and (candidate.status == "untranslatable") != (
            critique.accepted_status == "untranslatable"
        ):
            local_issues.append(
                "The critic and writer disagree on whether the question is translatable."
            )
        if local_issues:
            critique = critique.model_copy(
                update={
                    "decision": "revise",
                    "issues": [*critique.issues, *local_issues],
                    "revision_instructions": " ".join(
                        filter(None, [critique.revision_instructions, *local_issues])
                    ),
                }
            )

        if critique.decision == "accept":
            accepted = candidate.model_copy(update={"status": critique.accepted_status})
            return await _copy_edit(client, source, accepted)

        if attempt == max_revisions:
            if critique.accepted_status != "untranslatable" and last_playable is not None:
                salvaged = last_playable.model_copy(update={"status": critique.accepted_status})
                return await _copy_edit(client, source, salvaged)
            reason = critique.summary.strip() or critique.revision_instructions.strip()
            return TranslationCandidate(
                status="untranslatable",
                question_en="",
                answer_en="",
                explanation_en="",
                acceptance_criteria_en="",
                changes_description=(
                    "No candidate passed independent review within the revision limit."
                ),
                untranslatable_reason=reason or "The translation did not pass independent review.",
            )

        previous = candidate
        feedback = critique

    raise AssertionError("unreachable")
