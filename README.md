# shgk

380,188 questions from the Russian quiz game ЧГК (What? Where? When?),
translated into English a few at a time.

- Dataset: <https://huggingface.co/datasets/rspcunningham/shgk>
- Explorer: <https://shgk-six.vercel.app>

## Pipeline

The corpus is one DuckDB table, `data/shgk.duckdb` (not in git), with one row
per question in the published shape.

```sh
cd pipeline
uv run translate.py 100   # translate 100 more questions
uv run publish.py         # export to Parquet and push to Hugging Face
uv run pytest
```

`translate.py` needs `OPENAI_API_KEY`, from the environment or `.env.local`.
`publish.py` uses your Hugging Face login.

To translate another way, implement `shgk.translator.Translator` and pass it to
`translate_pending` in `translate.py`.

## Analysis

Views derived from the published dataset: a dictionary of concepts and a map.
It reads the dataset from Hugging Face and never writes to the corpus. What the
web page shows goes into `web/data/`.

```sh
cd analysis
uv run train.py     # learn the concepts and which ones each question has
uv run label.py     # name each concept
uv run project.py   # place every question on the map
uv run plot.py      # draw the map with chosen concepts coloured
uv run plot.py "sports"   # or with the concepts a model picks for those words
uv run pytest
```

Each step reads what the ones before it wrote. `label.py` needs
`OPENAI_API_KEY`; `plot.py` with words needs `OPENROUTER_API_KEY`. The settings for each step are constants at the top of its
script; `plot.py` writes `data/map.png`.

## Web

`web/index.html` is the whole page, and it keeps none of the dataset. A question
is fetched when it is asked for: `web/api/question.js` reads it out of the
published file where it lies on Hugging Face, about 1 MB at a time. The second
tab is the map, drawn from `web/data/coordinates.bin` as it arrives: type words
and the questions with matching concepts light up. `web/api/search.js` asks a
model on OpenRouter which concepts match, so that the key stays off the page,
and `web/api/translated.js` says which questions have an English version.

Vercel hosts it, with `web` as the project's root directory and
`OPENROUTER_API_KEY` in its environment. A push to `master` publishes it.
Hugging Face limits how often one address may read from it, and Vercel's
addresses are shared with other sites; with `HF_TOKEN` in the environment too,
the reads count against that account instead.

```sh
npm install --prefix web   # once
npx vercel dev             # the page and its functions, at http://localhost:3000
web/serve.sh               # the page alone, reloading on every change: the map, but no lookups or search
```

`vercel dev` reads the keys from the shell's environment.

## Todo

- More translations
- Data cleaning: some questions open with a preamble about the author, which
  should be removed
