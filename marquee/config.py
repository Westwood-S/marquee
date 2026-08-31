"""Every path, key and preference in one place. Each user runs their own copy on their own machine."""
from __future__ import annotations
import os
from pathlib import Path

# MARQUEE_ROOT lets tests isolate .env into a temp dir, never touching the real config
ROOT = Path(os.environ.get("MARQUEE_ROOT", Path(__file__).resolve().parent.parent))
DATA = Path(os.environ.get("MARQUEE_DATA", ROOT / "data"))


def _load_dotenv() -> None:
    f = ROOT / ".env"
    if not f.exists():
        return
    for line in f.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        os.environ.setdefault(k.strip(), v.strip())   # a real env var always wins


_load_dotenv()

# ── Local model ─────────────────────────────────────────
MODEL = os.environ.get("MARQUEE_MODEL", "")
BASE_URL = os.environ.get("MARQUEE_BASE_URL", "http://127.0.0.1:8080/v1")

# One model per stage. Defaults to the main model everywhere; set these and
# the stages split.
#
# Why splitting pays -- heat and speed track "how many weights get read per
# token", not parameter count. A MoE activates only a slice of its experts:
#     27B  dense 8bit  -> 27.5 GB/token
#     122B MoE   4bit  ->  5.5 GB/token   <- bigger model, 5x cheaper
#     35B  MoE   4bit  ->  1.7 GB/token
# So the tool loop -- high frequency, low difficulty -- wants the MoE.
FAST_MODEL = os.environ.get("MARQUEE_FAST_MODEL", "") or MODEL      # tool-calling loop
FAST_URL = os.environ.get("MARQUEE_FAST_URL", "") or BASE_URL
DEEP_MODEL = os.environ.get("MARQUEE_DEEP_MODEL", "") or MODEL      # taste-axis distillation
DEEP_URL = os.environ.get("MARQUEE_DEEP_URL", "") or BASE_URL

# ── Data-source keys ────────────────────────────────────
TMDB_TOKEN = os.environ.get("TMDB_TOKEN", "")
GOOGLE_CREDENTIALS_FILE = os.environ.get("GOOGLE_CREDENTIALS_FILE", "")

REGION = os.environ.get("MARQUEE_REGION", "US")

# ── External service endpoints ──────────────────────────
# Real services by default. Tests point these at a local fake via env vars, so
# CI needs neither an API key nor the 28 GB of model weights.
TMDB_API = os.environ.get("MARQUEE_TMDB_API", "https://api.themoviedb.org/3")
# Search backend: needs no credentials at all, which is why the setup wizard
# has no step for it.
DDG_API = os.environ.get("MARQUEE_DDG_API", "https://html.duckduckgo.com/html/")

# ── Streaming priority ──────────────────────────────────
# TMDB (JustWatch) splits availability into free / ads / flatrate / rent / buy.
# "Free" = free + ads and always sorts first; the rest follow the subscription
# order below.
FREE_TYPES = ("free", "ads")
PROVIDER_RANK = [
    "Netflix",
    "Apple TV+",
    "Max",            # what HBO Max is called now
    "HBO Max",
    "Disney Plus",
    "Hulu",
    "Amazon Prime Video",
]

# ── Recommendation policy ───────────────────────────────
# Whether to enable thinking while writing the recommendation prose.
# Observed: with it on, a model can burn the entire budget on reasoning and
# return empty content. Whether to enable it is a per-model question --
# measure it with `marquee bench` on your own cases instead of guessing.
WRITEUP_THINKING = os.environ.get("MARQUEE_WRITEUP_THINKING", "0") not in ("0", "false", "")
WRITEUP_MAX_TOKENS = int(os.environ.get("MARQUEE_WRITEUP_MAX_TOKENS", "3000"))
# Straight from the model cards: agentic tasks need generous output length.
# Skimping truncates tool calls, which surfaces as "it never converges".
TOOL_MAX_TOKENS = int(os.environ.get("MARQUEE_TOOL_MAX_TOKENS", "3000"))

NEW_RELEASE_YEARS = 2       # "new release" = came out within N years
REWATCH_MIN_YEARS = 3       # rewatch gate 1: not seen for at least N years
REWATCH_MIN_RATING = 9      # rewatch gate 2: rated at least N back then ("it stuck")
NEW_TO_OLD_RATIO = 0.75     # share of new films in the pool; old ones must fit unusually well

# Below this, don't send it. "I think you might hate this" at 70% confidence
# isn't a recommendation -- it hands the burden of choosing straight back.
MIN_CONFIDENCE = 0.8
# The goal file says to *occasionally* run an against-the-grain experiment.
# Code has to put a number on "occasionally": at most one in the last N.
AGAINST_TASTE_EVERY = 4

# ── Where things land on disk ───────────────────────────
DB_PATH = DATA / "marquee.sqlite3"
FEEDBACK_MD = DATA / "feedback.md"      # negative feedback, loaded verbatim into context
TOKENS_DIR = DATA / "tokens"


def ensure_dirs() -> None:
    DATA.mkdir(parents=True, exist_ok=True)
    TOKENS_DIR.mkdir(parents=True, exist_ok=True)


def missing_required() -> list[str]:
    out = []
    if not TMDB_TOKEN:
        out.append("TMDB_TOKEN")
    if not MODEL:
        out.append("MARQUEE_MODEL")
    return out
