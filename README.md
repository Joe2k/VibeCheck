# VibeCheck

Search SF cafes, restaurants and bars the way you talk:
*"a lowkey aesthetic cafe to grind on some work"*. Results come from Google Maps reviews.

CS 667 (NLP) class project. Search modules are stubs with fixed contracts until each task fills them in.

## The problem

Users search with slang. Reviewers mostly don't. In our SF data, 32 places have a review
saying "boujee" and 1,154 say "fancy", "upscale" or "classy". Keyword search misses most of them.
Full numbers: [reports/numbers.md](reports/numbers.md).

## Setup

Works on macOS and Windows. Needs [uv](https://docs.astral.sh/uv/) and ~4 GB of free disk.
Install uv with `brew install uv` (macOS) or `winget install astral-sh.uv` (Windows), then:

```bash
uv sync           # .venv with Python 3.11 + all deps
uv run poe test
```

No uv: make a Python 3.11 venv and `pip install -r requirements.txt -e .` with its pip
(`.venv/bin/pip` on macOS, `.venv\Scripts\pip` on Windows).

Kaggle token (for the slang notebook): Kaggle → Settings → API → Create New Token, then move `kaggle.json`
into `.kaggle` in your home folder:

```bash
mkdir -p ~/.kaggle && mv ~/Downloads/kaggle.json ~/.kaggle/ && chmod 600 ~/.kaggle/kaggle.json   # macOS
mkdir $HOME\.kaggle; mv $HOME\Downloads\kaggle.json $HOME\.kaggle\                                # Windows (PowerShell)
```

**Windows, "An Application Control policy has blocked this file":** Smart App Control is blocking the
unsigned Python uv downloads. Use python.org's signed one instead, then restart the terminal, delete
`.venv` and run `uv sync` again:

```powershell
winget install Python.Python.3.11
[Environment]::SetEnvironmentVariable('UV_PYTHON_PREFERENCE', 'only-system', 'User')
```

## Run

```bash
uv run poe data       # SF places + reviews, Urban Dictionary, Wiktionary slang (~1 h, mostly streaming)
uv run poe stats      # notebooks 00-03, writes reports/numbers.md
uv run poe features   # notebook 04 (~1 GB of models on first run)
```

`stats` and `features` run `data` first. `data` skips anything already downloaded, and resumes
the Wiktionary download if it stalls. To rebuild one step: `uv run python -m vibecheck.data.google_local places` (or `reviews`).

Or `uv run jupyter lab` and step through the notebooks.

| Notebook | Shows |
|---|---|
| 00_build_data | raw records, filters, map of places |
| 01_sf_stats | counts, categories, Google's Atmosphere tags, vibe words in reviews |
| 02_slang | slang vs. plain words gap table; Urban Dictionary vs. Wiktionary |
| 03_tag_queries | plain vs. slang test queries scored against Google's tags |
| 04_features | lemmas, embeddings, KeyBERT phrases, sentiment on 3 places |

## Web app

Search plus a page to explore the data (vibe map, sentiment, slang dictionary, scores). Needs the
index files in `data/processed/` (from Drive or `uv run poe index`).

```bash
uv run poe web                      # http://localhost:8000 (takes ~1 min to load the index)
VIBECHECK_FAKE=1 uv run poe web     # instant, on the 6-place test world, for UI work
```

S5 isn't live on the site: it calls a paid LLM on every search.

**Deploy (Fly.io: 2 shared CPUs, 3 GB; about $0.50 a day if always on, less since it stops when idle).** From the repo root, with `data/processed/` (including
`web_cache/`, made the first time you open Explore locally) and `data/eval/` filled in. `data/` must be a
real folder, not a symlink:

```bash
fly launch --copy-config --no-deploy   # pick a unique app name if vibecheck-sf is taken
fly deploy --ha=false                  # one machine; uploads ~1 GB, builds remotely, about 10 min
fly scale count 1 && fly machine update --yes $(fly machine list -q) --autostop=off   # demo day: no cold starts
fly apps destroy <app>                 # when you're done, so billing stops
```

**Custom domain.** The GitHub Student Pack gives a free domain for a year from Name.com (.app, .dev, .live…),
.TECH or Namecheap (.me). Then `fly certs add <domain>`, add the A and AAAA records it prints at the
registrar, and wait a few minutes.

## Data

- [Google Local 2021](https://mcauleylab.ucsd.edu/public_datasets/gdrive/googlelocal/) (UCSD McAuley Lab).
  California metadata is downloaded. The 5.35 GB reviews file is streamed, never saved.
  Cite UCTopic (ACL 2022) and Personalized Showcases (SIGIR 2023).
- Urban Dictionary words, Kaggle `therohk/urban-dictionary-words-dataset` (CC0, votes up to 2016).
- English Wiktionary via [kaikki.org](https://kaikki.org/dictionary/) (2026 extract). Only slang/informal senses are kept.

Filters (constants in `src/vibecheck/config.py`):

- **SF**: inside lat 37.70–37.83, lon -122.52 to -122.35, and the address isn't another city.
  Address alone isn't enough: "South San Francisco" and SFO both match it.
- **Type**: whole-word match on Google categories (cafe, coffee, restaurant, bar, pub, lounge...).
- **Reviews**: non-empty, 50 most recent per place, English part of Google-translated ones.

Data and model files stay out of git.

## Layout

```
src/vibecheck/
  config.py      every path, URL, model id and constant
  schema.py      frozen dataclasses passed between tracks
  io.py          downloads with resume, streaming JSON lines
  llm.py         the one LLM client (OpenRouter, disk cache)
  data/          google_local.py (SF places + reviews), wiktionary.py, sentences.py (sentences + lemmas)
  analysis/      gap.py (slang vs. plain word counts), place_stats.py
  slang/         dictionaries.py (lexicon), expand.py (slang -> plain words), rewrite.py (S5)
  search/        index.py, keyword.py (BM25), semantic.py, hybrid.py (search()), systems.py (S1-S6), rerank.py (S6)
  features/      embeddings.py, sentiment.py, vibe_tags.py
  evaluation/    tag_queries.py, test_set.py, judge.py (LLM grader), metrics.py
  app/           view.py (demo_view), api.py (web app API), explorer.py, demo.py (Streamlit)
web/             the web app: index.html, style.css, app.js (no build step)
  plots.py       chart style
  report.py      writes reports/numbers.md
notebooks/       00-04 (they call src/, never define functions)
reports/         numbers.md + charts
tests/           mirrors src/
```
