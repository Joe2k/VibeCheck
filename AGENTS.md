# AGENTS.md

Rules for everyone working in this repo, people and AI assistants alike.
The rest of this file (setup, layout, contracts, code and PR rules) comes with Task 4.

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
