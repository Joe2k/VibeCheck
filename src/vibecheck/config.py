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
SLANG_TAGS = {"slang", "informal", "colloquial"}
BLOCK_TAGS = {"offensive", "vulgar", "ethnic", "slur"}  # not "derogatory": that would drop "bougie"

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

# --- Reports ---

NUMBERS_MD_PATH = REPORTS_DIR / "numbers.md"
