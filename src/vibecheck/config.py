"""Every path, URL and tunable constant in the project. Nothing else hard-codes them."""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RAW_DIR = ROOT / "data" / "raw"
PROCESSED_DIR = ROOT / "data" / "processed"
REPORTS_DIR = ROOT / "reports"

# --- Google Local (data/google_local.py) ---

GOOGLE_LOCAL_URL = "https://mcauleylab.ucsd.edu/public_datasets/gdrive/googlelocal"
META_URL = f"{GOOGLE_LOCAL_URL}/meta-California.json.gz"
REVIEWS_URL = f"{GOOGLE_LOCAL_URL}/review-California.json.gz"
RAW_META_PATH = RAW_DIR / "meta-California.json.gz"
RAW_REVIEWS_PATH = RAW_DIR / "review-California.json.gz"  # optional local copy; streamed from the URL otherwise
PLACES_PATH = PROCESSED_DIR / "sf_places.parquet"
REVIEWS_PATH = PROCESSED_DIR / "sf_reviews.parquet"

SF_LAT = (37.70, 37.83)
SF_LON = (-122.52, -122.35)
MAX_REVIEWS_PER_PLACE = 50
ATMOSPHERE_ALIASES = {"Cosy": "Cozy", "Upmarket": "Upscale"}

# Whole-word match on Google categories. The first matching group wins.
CATEGORY_KEYWORDS = {
    "cafe": ["cafe", "café", "coffee", "espresso", "tea house", "bubble tea", "bakery"],
    "restaurant": ["restaurant", "bistro", "diner", "eatery", "steakhouse", "steak house"],
    "bar": [
        "bar",
        "pub",
        "lounge",
        "tavern",
        "brewpub",
        "gastropub",
        "brewery",
        "taproom",
        "night club",
        "beer garden",
        "beer hall",
    ],
}
# Skip categories like "Restaurant supply store".
EXCLUDE_KEYWORDS = ["supply", "supplier", "wholesaler", "equipment", "repair", "manufacturer", "distributor"]

# --- Wiktionary (data/wiktionary.py) ---

WIKTIONARY_URL = "https://kaikki.org/dictionary/English/kaikki.org-dictionary-English.jsonl.gz"
RAW_WIKTIONARY_PATH = RAW_DIR / "kaikki-English.jsonl.gz"
WIKTIONARY_SLANG_PATH = PROCESSED_DIR / "wiktionary_slang.parquet"
# Every sense (slang or not) of each term with a slang sense: expand() needs "Illuminated." to tell "dimly lit"
# from "lit bars".
WIKTIONARY_SENSES_PATH = PROCESSED_DIR / "wiktionary_senses.parquet"  # term, pos, gloss, slang
SLANG_TAGS = {"slang", "informal", "colloquial"}
BLOCK_TAGS = {"offensive", "vulgar", "ethnic", "slur"}  # not "derogatory": that would drop "bougie"
OLD_SENSE_TAGS = {"dated", "obsolete", "archaic", "historical", "rare"}  # senses nobody means in a search today

# --- Urban Dictionary (slang/dictionaries.py) ---

UD_DATASET = "therohk/urban-dictionary-words-dataset"
UD_CSV_PATH = RAW_DIR / "urbandict-word-defs.csv"
# A term needs at least one well-voted definition.
UD_MIN_UPVOTES = 100
UD_MIN_UPVOTE_RATIO = 0.7

# --- Features (features/vibe_tags.py) ---

VIBE_SEED = ["atmosphere", "vibe", "ambiance"]
VIBE_PHRASES_N = 5
VIBE_DIVERSITY = 0.5
VIBE_MAX_REVIEWS = 25  # newest reviews per place fed to KeyBERT (keeps the build near 1.5 h)

# --- Reports ---

NUMBERS_MD_PATH = REPORTS_DIR / "numbers.md"

# --- Built files (spec 5.2). Kept out of git: they live in the shared Drive folder. ---

SENTENCES_PATH = PROCESSED_DIR / "sentences.parquet"  # sentence_id, gmap_id, text, lemmas
BM25_PATH = PROCESSED_DIR / "bm25_index.pkl"
EMBEDDINGS_PATH = PROCESSED_DIR / "embeddings.npy"  # float16, row i = sentence_id i
SENTIMENT_PATH = PROCESSED_DIR / "sentence_sentiment.parquet"  # sentence_id, label
SLANG_SENSES_PATH = (
    PROCESSED_DIR / "slang_senses.parquet"
)  # term, sense, source (wiktionary, urban_dictionary, literal)
COMMON_WORDS_PATH = PROCESSED_DIR / "common_words.txt"  # one word per line
VIBE_TAGS_PATH = PROCESSED_DIR / "vibe_tags.parquet"  # gmap_id, phrases

EVAL_DIR = ROOT / "data" / "eval"
HAND_QUERIES_PATH = EVAL_DIR / "hand.jsonl"
DRAFTS_RAW_PATH = EVAL_DIR / "drafts_raw.jsonl"
DRAFTS_PATH = EVAL_DIR / "drafts.jsonl"
TEST_SET_PATH = EVAL_DIR / "test_set.parquet"  # frozen Dec 2
RUNS_PATH = EVAL_DIR / "runs.parquet"
GRADES_PATH = EVAL_DIR / "grades.parquet"
HUMAN_LABELS_PATH = EVAL_DIR / "human_labels.parquet"

LLM_CACHE_DIR = ROOT / "data" / "llm_cache"

# --- Models ---

MODELS = {
    "grader": "anthropic/claude-haiku-5.5",
    "rewriter": "openai/gpt-6-luna",
    "drafter": "google/gemini-2.5-flash-lite",
    "encoder": "sentence-transformers/all-mpnet-base-v2",
    "sentiment": "cardiffnlp/twitter-roberta-base-sentiment-latest",
    "reranker": "cross-encoder/ms-marco-MiniLM-L-6-v2",
}
# The issue's prompt + the last sentence: without it the model padded 6/13 searches with "cafes, restaurants, or bars".
REWRITE_PROMPT = (
    "Rewrite this search for cafes, restaurants or bars in plain English. Reply with the rewritten search only. "
    "Keep it short, and don't add a place type the search doesn't name."
)
DRAFT_PROMPT = (
    "Write {per_batch} different searches someone might type to find cafes, restaurants or bars in San Francisco "
    "(batch {i} of {n_batches}). Mix the kinds: about 4 slang (written the way young people talk online), "
    "3 plain (everyday English, no slang) and 3 mixed (slang and plain words together). Vary the vibe, food, "
    "price and occasion, and keep each search short. Don't name the city, a neighborhood, a landmark or a time "
    "(the search only covers San Francisco and can't filter by area or opening hours). For each, give a gloss: "
    "what the person wants, in plain "
    "English. Reply with JSON lines only, one per search: "
    '{{"text": "...", "gloss": "...", "kind": "slang" | "plain" | "mixed"}}'
)
OPENROUTER_URL = "https://openrouter.ai/api/v1/chat/completions"
LLM_TIMEOUT_S = 60
SPACY_MODEL = "en_core_web_sm"
EMBED_BATCH = 1024  # sentences per encode() call in the embeddings job; ~20% faster than 256 on CPU
SENTIMENT_BATCH = 32  # sentences per classifier call in the sentiment job; ~1.3x faster than 64 on CPU
SENTIMENT_MAX_TOKENS = 128  # longer sentences are truncated; review sentences rarely get close
SENTIMENT_LABELS = ("positive", "neutral", "negative")

# --- Search ---

RETRIEVE_K = 200  # sentences each retriever returns
TOP_K = 10  # places shown
EVIDENCE_N = 3  # place score = sum of its best 3 sentences
RRF_C = 60
SMOKE_QUERIES = ["cozy cafe", "boujee dinner spot", "loud bar"]  # `uv run poe smoke`: every system must find cafes
SEMANTIC_CHUNK = 65_536  # embedding rows scored at once: caps the float32 copy at ~200 MB
RERANK_N = 50  # S6: places the cross-encoder rescores, from their best EVIDENCE_N sentences each
RERANK_BATCH = 64  # (query, sentence) pairs per cross-encoder call
BM25_K1 = 1.5
BM25_B = 0.75

# --- Slang expansion ---

UD_DEFS_PER_TERM = 3
PLAIN_WORDS_KEPT = 5
# choose_sense() picks the slang sense closest to this. Scoring against the query instead matched spellings
# ("slaps" -> slap bass, "goated" -> Pontiac GTO): 6/13 right senses vs 11/13 on 13 practice slang words.
SENSE_ANCHOR = "a review of a restaurant, cafe or bar: the food, drinks, service, atmosphere, price and crowd"
FUZZY_MIN_LEN = 5  # query words this long may match slang within edit distance 1 ("boujie" -> "boujee")
# ...unless the word (or its base form) is this frequent in English (wordfreq Zipf): hangouts 2.7, boozy 2.5 vs
# boujie 0, goated 1.1. Without it "hangouts" became "handouts" and "brunches" became "bruncles".
REAL_WORD_ZIPF = 2.5
SENSE_ANCHOR_WEIGHT = 0.25  # with review contexts, the anchor only breaks near-ties: the contexts know the usage
# Fewer review sentences than this use the word: too few to vote, mostly other uses ("go crazy" = go mad, 12).
MIN_CONTEXTS = 20
CONTEXT_SENTENCES = 30  # review sentences using a slang word, closest to the search, that vote on its sense
FILLER_WORDS = {"person", "people", "someone", "something", "use", "describe", "term", "slang"}  # lemmas
COMMON_SHARE = 1e-4  # a word in more than this share of review sentences is not slang
# A word at least this frequent in general English (wordfreq Zipf scale) is an everyday word, not slang:
# homework 4.1, gym 4.4 vs goated 1.1, boujee 1.5, slaps 3.2, grind 3.9.
EVERYDAY_ZIPF = 4.0
# Dictionary senses containing these words are dropped (Wiktionary's "homework" = sexual intercourse, UD jokes).
SENSE_BLOCK_WORDS = {
    "anal", "ass", "bitch", "cock", "cum", "dick", "erection", "fuck", "fucked", "fucking", "genitals", "horny",
    "intercourse", "masturbate", "masturbation", "orgasm", "penis", "porn", "pussy", "rape", "raping", "sex",
    "sexual", "sexually", "shit", "slut", "tits", "boobs", "vagina", "whore",
    # Drug and weapon senses ("dope" = marijuana, "cap" = to shoot) never mean a place.
    "cannabis", "cocaine", "drug", "drugs", "firearm", "gun", "handgun", "heroin", "marijuana", "narcotic",
    "narcotics", "opiate", "shoot", "weed",
}  # fmt: skip

# --- Evaluation ---

PRACTICE_N = 25
SPLIT_SEED = 667
RELEVANT_GRADE = 2
BOOTSTRAP_N = 10_000
KAPPA_FLOOR = 0.4
JUDGE_BATCH = 10
GRADER_PROMPT = (
    "Someone searched for a cafe, restaurant or bar in San Francisco.\n"
    "Search: {text}\nWhat they want: {gloss}\n\n"
    "Grade how well each place below fits what they want, using what its reviews say:\n"
    "0 = not a fit, 1 = a weak fit, 2 = a good fit, 3 = a great fit.\n\n"
    "{cards}\n\n"
    "Reply with one line per place, in order: <number>: <grade>"
)
GRADER_RETRY = "Answer with digits only."
