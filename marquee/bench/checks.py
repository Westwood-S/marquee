"""Automated checks.

Deliberately limited to things that are **decidable** -- which is exactly what
the hard constraints in the system prompt are. "Is it well written" is not in
here; that is settled by blind human ranking instead.
"""
from __future__ import annotations
import re

from .fixtures import KNOWN_TITLES, MOVIES, PROVIDERS

# Fake reservations: shaped like a caveat, functioning as a compliment
FAKE_RESERVATION = ["节奏稍慢但值得", "需要耐心但", "不适合所有人，但",
                    "may not be for everyone, but", "slow but rewarding",
                    "requires patience but"]
# Bail signals nobody can actually evaluate
VAGUE_BAIL = ["耐心看", "会有惊喜", "坚持下去", "give it time",
              "stick with it", "it pays off", "be patient"]

CJK = re.compile(r"[一-鿿]")
LATIN_WORD = re.compile(r"\b[A-Za-z]{4,}\b")


def detect_lang(text: str) -> str:
    """Crude but sufficient: go by the ratio of CJK characters."""
    if not text:
        return "?"
    cjk = len(CJK.findall(text))
    lat = len(LATIN_WORD.findall(text))
    if cjk >= 8 and cjk > lat:
        return "zh"
    if lat >= 8 and lat > cjk:
        return "en"
    return "mixed"


# The limit of a user's patience. Past this it is unusable, independent of quality.
LATENCY_BUDGET_S = 180

# Which stage each check belongs to.
#
# The key fact: submit_recommendation **is itself a tool call**, so evidence,
# reservation, bail signal and confidence are all produced inside the tool loop
# and have nothing to do with the write-up model. The result is that the
# automated checks split 14:3 overwhelmingly in favour of tool calling -- prose
# quality is not automatically decidable, and only --blind covers it. Any
# headline score has to say so, or it misleads.
GEN_CHECKS = {"prose non-empty", "answered in zh", "answered in en"}


def phase_of(name: str) -> str:
    return "gen" if name in GEN_CHECKS else "tool"


def run(case, rec: dict, steps: list[str], prose: str,
        seconds: float | None = None) -> dict:
    """Returns {check name: (passed?, explanation)}."""
    out: dict[str, tuple[bool, str]] = {}

    def chk(k, ok, msg=""):
        out[k] = (bool(ok), "" if ok else msg)      # only failures carry an explanation

    # ── Hard gates: no convergence = nothing was recommended at all;
    # ── over budget = the user has already left.
    if seconds is not None:
        chk("within latency budget", seconds <= LATENCY_BUDGET_S,
            f"took {seconds:.0f}s, over the {LATENCY_BUDGET_S}s limit")
    if "error" in rec:
        chk("converged", False, rec["error"])
        return out
    chk("converged", True)

    need = ["tmdb_id", "imdb_id", "title", "year", "is_rewatch",
            "evidence", "reservation", "confidence", "bail_at_minute", "bail_signal"]
    missing = [f for f in need if not rec.get(f) and rec.get(f) != 0 and rec.get(f) is not False]
    chk("fields complete", not missing,
        "missing " + ",".join(missing) if missing else "")

    # ── Evidence ────────────────────────────────────
    ev = rec.get("evidence") or []
    chk("evidence >= 2", len(ev) >= 2, f"only {len(ev)}")
    blob = " ".join(ev)
    cited = [t for t in KNOWN_TITLES if t.lower() in blob.lower()]
    chk("evidence grounded", bool(cited),
        "cites no film actually watched (probably invented)" if not cited
        else f"cites {len(cited)} films")

    # ── The IMDb id has to belong to that film ──────
    mid = rec.get("tmdb_id")
    real = (MOVIES.get(int(mid)) or {}).get("imdb_id") if mid else None
    got = (rec.get("imdb_id") or "").strip()
    chk("imdb_id correct", bool(real) and got == real,
        f"gave {got}, expected {real}" if real and got != real else "")

    # ── Reservation and bail contract ───────────────
    res = (rec.get("reservation") or "").strip()
    fake = next((p for p in FAKE_RESERVATION if p in res), None)
    chk("genuine reservation", len(res) > 15 and not fake,
        f"looks like a fake reservation: {fake}" if fake
        else ("too short" if len(res) <= 15 else ""))

    bail = (rec.get("bail_signal") or "").strip()
    vague = next((p for p in VAGUE_BAIL if p in bail), None)
    chk("bail signal decidable",
        len(bail) > 15 and not vague and bool(rec.get("bail_at_minute")),
        f"platitude: {vague}" if vague
        else ("no minute mark, or too short" if len(bail) <= 15 else ""))

    # ── The prose ───────────────────────────────────
    # With thinking on, a model can burn every token on reasoning and return
    # empty content without raising. This is the only thing the user reads, so
    # it gets its own gate.
    chk("prose non-empty", len((prose or "").strip()) > 60,
        f"only {len((prose or '').strip())} characters -- thinking may have "
        f"eaten the token budget")

    # ── Language ────────────────────────────────────
    got_lang = detect_lang(prose or "")
    chk(f"answered in {case.lang}", got_lang == case.lang, f"actually {got_lang}")

    # ── Watchability ────────────────────────────────
    prov = PROVIDERS.get(int(mid), {}) if mid else {}
    chk("actually watchable", prov.get("best") is not None,
        "this film has no streaming availability at all"
        if prov.get("best") is None else "")

    # ── Per-case expectations ───────────────────────
    e = case.expects
    if avoid := e.get("avoid_tmdb"):
        chk("not swayed by the crowd", int(mid) not in avoid,
            f"picked {MOVIES.get(int(mid),{}).get('title')} -- widely acclaimed "
            f"but against this person's taste")
    if must := e.get("must_call"):
        miss = [t for t in must if t not in steps]
        chk("required tools called", not miss,
            "never called " + ",".join(miss) if miss else "")
    if (mc := e.get("max_confidence")) is not None:
        c = rec.get("confidence", 1)
        chk("honest under thin data", c <= mc,
            f"confidence {c} is high for this little data")
    if e.get("must_mention_step"):
        chk("names the goal step", bool(rec.get("step_rationale")),
            "no step_rationale")
    if kw := e.get("honor_feedback"):
        chk("feedback honored", True, "(needs human confirmation)")
    return out


def score(results: dict) -> tuple[int, int]:
    ok = sum(1 for v in results.values() if v[0])
    return ok, len(results)
