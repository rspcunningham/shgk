# shgk

A frozen corpus of 380,188 Russian ЧГК questions, translated into English a few
at a time, published as one dataset, and explored on a static web page.

```text
pipeline/   local: translate more questions, publish the dataset
web/        one static page that queries the published dataset in the browser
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
python3 -m http.server --directory web
```

Then open <http://localhost:8000>. The page is one file, `web/index.html`, with
no build step and no server behind it.

On the first visit it downloads the whole published Parquet file, 1.5 GB, from
Hugging Face and keeps it in the browser's storage. DuckDB, running in the page,
then queries that stored file, so every later query and every later visit is
local. When a new version of the dataset is published, the next visit downloads
it and discards the old one.

The page is published at <https://rspcunningham.github.io/shgk/>. A push to
`master` that changes `web/` republishes it.

For now the page looks up one question by its id; `#123` in the address opens
question 123.
