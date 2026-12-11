# shgk

380,188 questions from the Russian quiz game ЧГК (What? Where? When?),
translated into English a few at a time.

- Dataset: <https://huggingface.co/datasets/rspcunningham/shgk>
- Explorer: <https://rspcunningham.github.io/shgk/>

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

## Web

`web/index.html` is the whole site. It downloads the dataset into the browser
once and queries it there with DuckDB. A push to `master` publishes it.

```sh
python3 -m http.server --directory web
```

## Todo

- More translations
- Data cleaning: some questions open with a preamble about the author, which
  should be removed
