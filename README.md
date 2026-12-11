# shgk

Ingest, curate, translate and embed a Russian ЧГК question corpus in SQLite.

```sh
uv sync
uv run python build.py       # fetch packages and rebuild canonical questions
uv run python translate.py 100
uv run python embed.py       # embed all pending canonical questions
```

Translation and embedding load `OPENAI_API_KEY` from the environment or ignored
`.env.local` / `.env` files. They run separately from the free corpus build.

Embeddings use OpenAI `text-embedding-3-small` with 1,536 dimensions. The input is
the original Russian `question`, `answer`, and `explanation`, formatted as:

```text
Вопрос: {question}

Ответ: {answer}

Комментарий: {explanation}
```

`embed.py` reads `questions_canonical`, including questions without an English
translation. Each successful batch commits to `embeddings` in
`data/shgk.sqlite3`. Re-running skips current vectors and resumes missing or stale
ones. Corpus rebuilds remove embeddings whose three input fields changed or whose
canonical question disappeared; changes to other fields preserve them.

Options: `--limit 100`, `--batch-size 512`, `--workers 4`, `--database PATH`.
Requests respect both the per-input and aggregate token limits, with SDK retries
for transient failures. Oversized questions stop the run without truncation.
On a failed request, successful in-flight batches are saved before the run exits.
Resuming after an interruption may repeat an API request that completed before
its database commit.

Rows are keyed by `(question_id, model, dimensions)` and include the exact input
hash, local token count, completion time, and a vector BLOB. Vectors are
little-endian float32; decode with `shgk.embeddings.decode_vector`, or
`numpy.frombuffer(blob, dtype='<f4')`. The CLI reports API input-token usage.
UMAP projection and the viewer are separate future steps.

```sh
uv run pytest
```
