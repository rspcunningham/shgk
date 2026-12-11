---
language:
  - ru
  - en
pretty_name: ЧГК questions
configs:
  - config_name: default
    data_files: questions.parquet
---

# ЧГК questions

380,188 questions from the Russian quiz game «Что? Где? Когда?» (What? Where?
When?), collected from [gotquestions.online](https://gotquestions.online).
English translations are being added a few at a time.

[Browse the questions](https://rspcunningham.github.io/shgk/) ·
[Source code](https://github.com/rspcunningham/shgk)

Only plain text questions are included: none with a handout, a host note, media
or a non-standard format such as a duplet or blitz. Reprints are merged into one
record.

One file, `questions.parquet`, one row per question, ordered by `id`.

| Column | Type | Contents |
|---|---|---|
| `id` | int64 | Question id on gotquestions.online |
| `package_id` | int64 | Its package there; a package was played together, by the same teams |
| `question`, `answer` | string | Russian text |
| `explanation`, `acceptance_criteria` | string | Russian text; null when the source has none |
| `question_en`, `answer_en`, `explanation_en`, `acceptance_criteria_en` | string | English text; null when there is no translation or no Russian field |
| `translation_status` | string | `translated`, `adapted`, `untranslatable` or `untranslated` |
| `translation_notes` | string | What the translation changed, or why there is none; null when untranslated |
| `playings` | int32 | Times played with results recorded; null when none |
| `total_teams` | int32 | Teams across those playings; null when unknown |
| `solve_rate` | float64 | Fraction of those teams that answered correctly, 0 to 1; null when `total_teams` is |
| `embedding` | list of 1,536 float32 | OpenAI `text-embedding-3-small` over the Russian text |

An `adapted` question had a language-dependent detail changed so that it still
plays in English. An `untranslatable` one depends on Russian wording that has no
fair English rendering.

The text embedded is `Вопрос: {question}\n\nОтвет: {answer}\n\nКомментарий: {explanation}`,
with an empty explanation where the source has none.
