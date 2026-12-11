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
When?), collected from [gotquestions.online](https://gotquestions.online). Every
question has its Russian text and an embedding; some have play statistics and
some have an English translation. Translation is ongoing, so the English columns
fill in from one revision to the next while everything else stays fixed.

Browse the questions at <https://rspcunningham.github.io/shgk/>. The code that
builds this dataset is at <https://github.com/rspcunningham/shgk>.

The corpus keeps only plain, self-contained text questions: reprints are merged
into one record, and questions with a handout, a host note, media, or a
non-standard format (duplets, blitzes) are left out.

One file, `questions.parquet`, one row per question, ordered by `id`.

| Column | Type | Null when |
|---|---|---|
| `id` | int64 | never |
| `package_id` | int64 | never |
| `question`, `answer` | string | never |
| `explanation`, `acceptance_criteria` | string | the source has none |
| `question_en`, `answer_en` | string | there is no English version |
| `explanation_en`, `acceptance_criteria_en` | string | there is no English version, or the Russian field is null |
| `translation_status` | string | never |
| `translation_notes` | string | the question is untranslated |
| `playings` | int32 | no play data was recorded |
| `total_teams` | int32 | the number of teams is unknown |
| `solve_rate` | float64 | the number of teams is unknown |
| `embedding` | list of 1,536 float32 | never |

- `id` and `package_id` are the question and package ids on gotquestions.online.
  Questions from one package were played together, by the same teams.
- `translation_status` is `translated`, `adapted`, `untranslatable` or
  `untranslated`. An adapted question had a language-dependent detail repaired
  so that it still plays in English; an untranslatable one depends on Russian
  wording that has no fair English rendering.
- `translation_notes` describes what was changed for a translated or adapted
  question, and gives the reason for an untranslatable one.
- `playings` is how many times the question was played with results recorded,
  `total_teams` is the number of teams across those playings, and `solve_rate`
  is the fraction of them, from 0 to 1, that answered correctly.
- `embedding` is from OpenAI `text-embedding-3-small`, over the Russian text
  formatted as `Вопрос: {question}\n\nОтвет: {answer}\n\nКомментарий: {explanation}`,
  with an empty explanation where the source has none.
