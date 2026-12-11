# shgk

A frozen corpus of 380,188 Russian ЧГК questions, translated into English a few
at a time, published as one dataset, and served over a small API.

```text
pipeline/   local: translate more questions, publish the dataset
web/        deployed: a JSON API over the published dataset
data/       local only, not in git: the working corpus
```

The two sides share no code. The published Parquet file is the contract between
them; its columns are described in `pipeline/dataset_card.md`.

## Pipeline

The corpus is one DuckDB table, `data/shgk.duckdb`, with one row per question in
exactly the published shape. Its rows, Russian text, play data and embeddings are
fixed; only the translation columns change.

```sh
cd pipeline
uv run translate.py 100   # translate 100 more questions, chosen at random
uv run publish.py         # export to Parquet and push to Hugging Face
uv run pytest
```

`translate.py` reads `OPENAI_API_KEY` from the environment or from `.env.local`
or `.env` at the repository root. Each result is saved as it arrives, so an
interrupted run keeps what it finished. A question whose translation fails stays
untranslated and is drawn again later; one judged untranslatable is left alone
unless you pass `--retry-untranslatable`.

`publish.py` uses your local Hugging Face login and makes one commit on
`rspcunningham/shgk` per run.

Translation sits behind one interface, `shgk.translator.Translator`: Russian
question, answer, explanation and acceptance criteria in; English versions, a
status and notes out. `shgk.agents` is the current implementation, a writer, a
critic and a copy editor. To try a different approach, write another class with
the same `translate` method and hand it to `translate_pending` in `translate.py`.

## Web

```sh
cd web
uv run uvicorn app:app
uv run pytest
```

At startup the app copies the columns it serves out of the published Parquet
file, about 85 MB of its 1.5 GB, and queries that copy in place. It needs no
volume, is ready in about ten seconds, and runs in about 140 MB of memory.

- `GET /questions/{id}` returns one question, without its embedding.
- `GET /health` returns the dataset revision being served and its row count.

Configuration is by environment variable:

| Variable | Purpose | Default |
|---|---|---|
| `HF_TOKEN` | read access to the dataset while it is private | none |
| `DATASET_REVISION` | branch, tag or commit of the dataset to serve | `main` |
| `DATASET_REPOSITORY` | the dataset to serve | `rspcunningham/shgk` |
