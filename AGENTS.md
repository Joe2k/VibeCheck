# AGENTS.md

Rules for everyone working in this repo, people and AI assistants alike. Read this first, then your track in the
plan, then the contracts below. Changing this file needs approval from both other teammates.

## Setup & commands

- Install: `uv sync` (Python 3.11, all deps, the spaCy model). No uv: `pip install -r requirements.txt -e .` in a 3.11 venv.
- Secrets: copy `.env.example` to `.env` and set `OPENROUTER_API_KEY`. Never commit `.env`.
- Test: `uv run poe test` · Lint: `uv run poe lint` · Both must pass before a PR (CI runs them too).
- Build the index files: `uv run poe index` (or one `build_*` task); or copy them from the Drive folder below.
- Check search works: `uv run poe smoke` (from Dec 2) · Demo: `uv run poe demo` · Final notebooks: `uv run poe final`.
- `uv run poe` lists every task.

## Layout

- `src/vibecheck/` holds all logic; `tests/` mirrors it file for file (`src/vibecheck/search/keyword.py` →
  `tests/search/test_keyword.py`).
- `config.py`: every path, model id and tunable number. `schema.py`: the shared dataclasses. `llm.py`: the only
  way to call an LLM. `testing.py`: the fixture world (`FakeEncoder`, `fake_index()`).
- `data/` load + build data (`google_local`, `wiktionary`, `sentences`) · `features/` embeddings, sentiment,
  vibe tags · `search/` index, keyword, semantic, hybrid, systems · `slang/` dictionaries, expand, rewrite ·
  `evaluation/` test set, judge, metrics · `analysis/` gap stats · `app/demo.py` Streamlit demo.
- `notebooks/` 00–04 data + features, 05 keyword (P1), 06 semantic (P2), 07 slang (P3), 08 evaluation (P1).
- `data/` (git-ignored): `processed/` built files, `eval/` test set + labels, `llm_cache/`. `reports/`: figures
  and `numbers.md`.

## Contracts

- Tracks pass data only as the frozen dataclasses in `schema.py` (sequences are tuples): `SlangHit(term, meaning,
  source)` · `Expansion(original, expanded_text, hits, place_type)` · `Result(gmap_id, score, evidence, slang)` ·
  `PlaceCard` · `GraderCard` · `SystemConfig(query, retrievers)`.
- `SearchIndex` has 8 fields: `sentences, places, embeddings, bm25, encoder, lexicon, common_words, vibe_tags`.
  Row *i* of `sentences` and `embeddings` is `sentence_id` *i*. `load_index()` is cached.
- Signatures don't change without both other owners agreeing:
  `keyword_search(index, text, k, mask)` · `semantic_search(index, text, k, mask)` ·
  `search(index, query, system, k)` · `expand(lexicon, encoder, query, common)` · `detect_place_type(query)` ·
  `rewrite(query, complete_fn)` · `complete(model, prompt, ...)` · `judge(index, pairs, test_set, ...)` ·
  `grader_card(index, gmap_id, gloss)` · `load_lexicon(path)` · `load_common_words(path)`.
- Every lemma (fixtures, index, queries) goes through `data.sentences.lemmatize()`.
- Systems: S1 BM25 · S2 dense · S3 both (RRF) · S4 S3 + slang expansion · S5 S3 + LLM rewrite.
- Edge cases every owner handles: no slang and no place type (S4 = S3) · fewer than 10 places of a type (return
  them, don't pad) · empty or punctuation-only query (`[]`, no exception) · slang in other case or 1 edit away ·
  LLM error or junk reply (fallback / retry once, then `NaN`).

## Code rules

- Functions ≤ ~40 lines, type hints, a one-line docstring. Ruff, line length 120.
- No abstract base classes, factories or inheritance. Plain functions and frozen dataclasses.
- No paths, model names or tunable numbers outside `config.py`.
- Every LLM call goes through `llm.complete()` and its disk cache. Errors are never cached.
- Tests never touch the network or real data: use the fixtures in `tests/conftest.py` (built on `testing.py`).
- `expand()` uses only the dictionaries: **no hand-written slang → meaning mapping**, and `slang/` never imports
  `GAP_QUERIES`. Otherwise S4 vs S3 isn't a fair test.

## Notebook rules

- Notebooks only import from `src/` and show results. No `def` or `class` in a notebook
  (`tests/test_notebooks_have_no_functions.py` checks).
- Each notebook runs top to bottom with `uv run poe final` (05–08) or its own poe task (00–04).
- Every number quoted in the slides comes from a notebook output or `reports/numbers.md`.

## PRs and definition of done

- One GitHub issue = one branch = one PR. Title `Task N: <what>`, body starts `Closes #<issue>`.
- Use the template in `.github/pull_request_template.md`: short bullets or a table, not paragraphs.
- Done means: a test for the new behaviour, `uv run poe test` ✅, `uv run poe lint` ✅, and one real number from
  real data (or the fixture world if the data isn't built yet, said so).
- Stacked PRs say what they're stacked on. Don't merge your own PR.

## Review circle

- P1 Jonathan reviews P3 Prerana · P2 Saloni reviews P1 Jonathan · P3 Prerana reviews P2 Saloni.
- Reply within 24 h. The task owner has the final call on their own code.
- `AGENTS.md` changes need both other teammates' approval.

## Secrets, budget, data

- Never in git: data, models, `.env`, the LLM cache (`.gitignore` blocks `*.parquet`, `*.csv`, `*.npy`, `*.pkl`,
  `.env`, `data/llm_cache/`).
- LLM budget: $5 hard cap on the OpenRouter key; expected spend is under $1. Every call is cached, so reruns
  are free.
- The test set is frozen Dec 2: nobody edits it after that. The 75 test searches run once, on Dec 6.

## AI-use rules

- AI assistants can help write code, tests and docs, but you must be able to explain your code at the teach-back.
- Log every real use in `AI_USE.md` (one row: date, person, tool, what it did, what you checked).
- Assistants never merge PRs, never edit the frozen test set, and never add hand-written slang mappings.
- Assistants follow this file. If a request conflicts with it, stop and ask the person.

## Shared data (Google Drive)

**Team folder:** https://drive.google.com/drive/folders/1mWInU1vaMc5B0_GUJHhnHvIhg6wrFSxT

- Data, models, the LLM cache and `.env` never go into git. Built files go to this folder instead.
- The folder mirrors the repo's `data/` folder: copy `processed/` into `data/processed/` and you're ready to go.
- After you build or rebuild a file, upload it and say so in the team chat.
- Frozen files (`sentences.parquet` after Task 5's upload, `test_set.parquet` from Dec 2) are never replaced.

| File | Built by | Command |
|---|---|---|
| `processed/sf_places.parquet` | data pipeline | `uv run poe data` |
| `processed/sf_reviews.parquet` | data pipeline | `uv run poe data` |
| `processed/sentences.parquet` | P1, Task 5 | `uv run poe build_sentences` |
| `processed/bm25_index.pkl` | P1, Task 6 | `uv run poe build_bm25` |
| `processed/embeddings.npy` | P2, Task 13 | `uv run poe build_embeddings` |
| `processed/sentence_sentiment.parquet` | P2, Task 14 | `uv run poe build_sentiment` |
| `processed/slang_senses.parquet`, `processed/common_words.txt` | P3, Task 20 | `uv run poe build_slang` |
| `processed/vibe_tags.parquet` | P1, Task 11 | `uv run poe build_vibe_tags` |
| `eval/test_set.parquet` | P1, Task 7 | frozen Dec 2 |
| `llm_cache/` | everyone, via `llm.complete()` | upload after S5 rewrites and grading |
