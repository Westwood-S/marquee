"""Taste axes: distil the few dimensions that actually separate what you like
from what you don't.

Why bother -- "you rated Paterson a 9" states the outcome and explains nothing.
Two people can love that film for opposite reasons. Recommend by film
similarity and you get a pile of Jarmusch adjacencies, possibly all wrong. The
dimensions that really discriminate (tolerance for ambiguity, interiority
versus plot, whether an ending has to resolve) appear in no metadata field.
They have to be inferred.

This step is **offline and one-shot**, so it can afford to think for a while.
The output is Markdown -- readable, editable, and effective the moment you save
it, same contract as feedback.md.
"""
from __future__ import annotations
import json
from datetime import datetime

from openai import OpenAI

from . import config, sampling, store

TASTE_MD = "taste.md"
MIN_RATINGS = 12          # below this, anything distilled is noise


def path():
    config.ensure_dirs()
    return config.DATA / TASTE_MD


# ── Holdout set: must be carved out *before* distillation ──────────────
def holdout_ids(n: int = 10) -> list[str]:
    """Pick a holdout set deterministically, **spanning the whole rating range**.

    Two traps, both of which the first version fell into:
      · the holdout must be excluded before distillation, or the axes' own
        evidence ends up spelling out the answers
      · you cannot just take the first N by id -- those can all be high scores,
        leaving the baseline with no variance, at which point a low MAE proves
        nothing at all
    """
    with store.connect() as con:
        rows = [dict(r) for r in con.execute(
            "SELECT imdb_id, rating FROM watched WHERE rating IS NOT NULL "
            "ORDER BY rating, imdb_id")]
    # Hold out at most 25%, or the distillation side is gutted (10 held out of
    # 22 ratings cannot support 5 axes)
    n = min(n, len(rows) // 4)
    if n < 4 or len(rows) <= n:
        return []
    # Sample at even intervals across the rating-sorted list -> high, mid and low
    step = len(rows) / n
    return [rows[int(i * step)]["imdb_id"] for i in range(n)]


# ── Enrichment: pair the rating history with real metadata ─────────────
def enrich(limit: int = 200, exclude: list[str] | None = None) -> list[dict]:
    """Attach TMDB metadata to every rated film.

    This is grounding, not research -- the list is closed, so fetch once and
    cache.
    """
    from .tools import tmdb

    ex = exclude or []
    ph = ",".join("?" * len(ex)) or "''"
    with store.connect() as con:
        rows = [dict(r) for r in con.execute(
            f"SELECT tmdb_id,title,year,rating,watched_at FROM watched "
            f"WHERE rating IS NOT NULL AND tmdb_id IS NOT NULL "
            f"AND imdb_id NOT IN ({ph}) "
            f"ORDER BY ABS(rating - 5.5) DESC LIMIT ?", (*ex, limit))]
        # Ordered by distance from the middle score: extreme ratings
        # discriminate the most

    out = []
    for r in rows:
        try:
            d = tmdb.movie_details(r["tmdb_id"])
        except Exception:
            d = {}
        out.append({
            "title": r["title"], "year": r["year"], "my_rating": r["rating"],
            "directors": d.get("directors", []), "genres": d.get("genres", []),
            "keywords": d.get("keywords", []), "runtime": d.get("runtime"),
            "overview": (d.get("overview") or "")[:200],
        })
    return out


# ── Distillation ────────────────────────────────────────
AXES_SCHEMA = {"type": "function", "function": {
    "name": "submit_taste_axes",
    "description": "Submit the distilled taste axes",
    "parameters": {"type": "object", "properties": {
        "axes": {"type": "array",
                 "description": "5-8 of them. Prefer few and sharp over many and vague.",
                 "items": {"type": "object", "properties": {
                     "name": {"type": "string",
                              "description": "The dimension, e.g. 'need for plot' "
                                             "or 'tolerance for unlikeable leads'"},
                     "position": {"type": "string",
                                  "description": "Where they sit on this axis, one sentence"},
                     "confidence": {"type": "number",
                                    "description": "0-1. Thin evidence means a low "
                                                   "number -- don't pad it"},
                     "evidence": {"type": "array", "items": {"type": "string"},
                                  "description": "Must cite both a positive and a "
                                                 "negative example, e.g. "
                                                 "'Paterson 9 / EEAAO 4'. An axis "
                                                 "with only positives has no "
                                                 "discriminating power."},
                     "prediction": {"type": "string",
                                    "description": "One falsifiable prediction: what "
                                                   "kind of film they will love or hate"}},
                     "required": ["name", "position", "confidence", "evidence", "prediction"]}},
        "contradictions": {"type": "array", "items": {"type": "string"},
                           "description": "Ratings that fit none of the axes. List "
                                          "them honestly rather than inventing a "
                                          "story that covers them."},
        "blind_spots": {"type": "array", "items": {"type": "string"},
                        "description": "Dimensions the existing data says nothing "
                                       "about. Useful to probe with later."},
        "unknown_films": {"type": "array", "items": {"type": "string"},
                          "description": "Films you don't actually know and could "
                                         "only guess at from metadata. List them "
                                         "honestly -- they get looked up separately "
                                         "and re-run."}},
        "required": ["axes", "contradictions", "blind_spots", "unknown_films"]}}}

PROMPT = """You are distilling "taste axes" for one person.

Below are the films they have rated, paired with real metadata. Your job is not
to summarise which genres they like. It is to find **the few dimensions that
actually separate their high ratings from their low ones**.

## What a good axis looks like

Bad axis: "likes arthouse films" -- unfalsifiable, no discriminating power,
          reading it teaches you nothing.
Good axis: "Low need for plot -- Paterson 9 / Drive My Car 9, but EEAAO 4.
           They want a state, not a sequence of events; past a certain plot
           density they fall out of the film."

The test: **can this axis explain why they rated something low that they
'should' have loved?** An axis that only explains the high ratings is worthless,
because high-rated films resemble each other by construction.

## Rules

1. Every axis **needs a positive and a negative example**. No counter-example
   means the axis has never been tested: either lower its confidence or drop it.
2. Five sharp axes beat eight soft ones.
3. Ratings that fit no axis go in contradictions. **Never invent a story to
   make them fit.**
4. Films you genuinely do not know go in unknown_films. An axis guessed from
   metadata is actively harmful -- those get looked up separately and re-run.
   Admitting ignorance is the better move.
5. Write in English.

## Their ratings

{data}
"""


def distill(on_log=None, holdout: int = 10) -> dict:
    """One LLM call with thinking fully on. Runs offline, so it can take its time.

    The holdout is carved out right here -- distillation never sees those films,
    which is the only thing that makes validate() mean anything.
    """
    log = on_log or (lambda s: None)

    held = holdout_ids(holdout)
    data = enrich(exclude=held)
    rated = len(data)
    if held:
        log(f"holding out {len(held)} films (spanning high, mid and low ratings)")
    if rated < MIN_RATINGS:
        return {"error": f"Only {rated} ratings. Below {MIN_RATINGS} anything "
                         f"distilled is noise -- import your IMDb ratings "
                         f"export first."}

    log(f"enriched metadata for {rated} rated films")
    cli = OpenAI(base_url=config.DEEP_URL, api_key="not-needed")

    log("distilling (thinking fully on -- this step is slow by design)…")
    r = cli.chat.completions.create(
        model=config.DEEP_MODEL,
        messages=[{"role": "user",
                   "content": PROMPT.format(data=json.dumps(data, ensure_ascii=False, indent=1))}],
        tools=[AXES_SCHEMA], tool_choice="auto", max_tokens=6000,
        # The one place thinking genuinely earns its cost: offline, one-shot,
        # and it wants depth
        extra_body={"chat_template_kwargs": {"enable_thinking": True},
                    **sampling.body(config.DEEP_MODEL)},
    )
    m = r.choices[0].message
    if not m.tool_calls:
        log("no structured result on the first pass; retrying with a narrower ask…")
        r = cli.chat.completions.create(
            model=config.DEEP_MODEL,
            messages=[{"role": "user", "content": PROMPT.format(
                data=json.dumps(data, ensure_ascii=False, indent=1))},
                {"role": "user", "content":
                 "Call submit_taste_axes directly. With a small sample three "
                 "axes is plenty -- prefer few and sharp. Do not write any "
                 "prose."}],
            tools=[AXES_SCHEMA], max_tokens=4000,
            extra_body={"chat_template_kwargs": {"enable_thinking": False},
                        **sampling.body(config.DEEP_MODEL, thinking=False)})
        m = r.choices[0].message
        if not m.tool_calls:
            return {"error": "The model failed to produce a structured result twice"}

    axes = json.loads(m.tool_calls[0].function.arguments)
    axes["_rated_count"] = rated
    axes["_holdout"] = held
    axes["_generated_at"] = datetime.now().strftime("%Y-%m-%d %H:%M")
    save(axes)
    log(f"got {len(axes.get('axes', []))} axes -> {path()}")
    return axes


# ── Saved as Markdown: readable, editable, effective on save ───────────
def render(a: dict) -> str:
    L = ["# Taste axes", "",
         f"> Distilled from {a.get('_rated_count', '?')} ratings on "
         f"{a.get('_generated_at', '')}.",
         "> **This file is read verbatim into every recommendation, and you can "
         "edit it by hand.**",
         "> If an axis is wrong, fix it or delete it -- that beats re-running the "
         "distillation.", ""]

    for ax in a.get("axes", []):
        c = ax.get("confidence", 0)
        bar = "●" * round(c * 5) + "○" * (5 - round(c * 5))
        L += [f"## {ax['name']}　`{bar}`", "",
              ax["position"], "",
              "**Evidence**  " + "; ".join(ax.get("evidence", [])), "",
              "**Prediction**  " + ax.get("prediction", ""), ""]

    if x := a.get("contradictions"):
        L += ["## Fits no axis", "",
              "*These are honest unexplained cases, not defects -- inventing a "
              "story to cover them would be the defect.*", ""]
        L += [f"- {i}" for i in x] + [""]
    if x := a.get("blind_spots"):
        L += ["## Dimensions still invisible", "",
              "*Useful to probe with in future recommendations.*", ""]
        L += [f"- {i}" for i in x] + [""]
    if x := a.get("unknown_films"):
        L += ["## Films the model does not know", "",
              "*The axes drawn from these are guesses off metadata. Treat them "
              "with low confidence.*", ""]
        L += [f"- {i}" for i in x] + [""]
    return "\n".join(L)


def save(a: dict) -> None:
    path().write_text(render(a), encoding="utf-8")
    (config.DATA / "taste.json").write_text(
        json.dumps(a, ensure_ascii=False, indent=1), encoding="utf-8")


def load() -> str:
    p = path()
    return p.read_text(encoding="utf-8") if p.exists() else ""


def load_json() -> dict:
    p = config.DATA / "taste.json"
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}


# ── Falsifiability check ────────────────────────────────
PREDICT_PROMPT = """Below are one person's taste axes, and several films they
have seen whose **ratings are hidden from you**.

Using only the axes, predict the score (0-10) they gave each film. Do not lean
on your impression of how these films are regarded generally -- that would test
your general knowledge, not these axes.

## Taste axes

{axes}

## To predict

{films}
"""

PREDICT_SCHEMA = {"type": "function", "function": {
    "name": "submit_predictions", "description": "Submit predicted ratings",
    "parameters": {"type": "object", "properties": {
        "predictions": {"type": "array", "items": {"type": "object", "properties": {
            "title": {"type": "string"},
            "predicted": {"type": "number"},
            "which_axis": {"type": "string",
                           "description": "Which axis this mostly rests on"}},
            "required": ["title", "predicted", "which_axis"]}}},
        "required": ["predictions"]}}}


def validate(holdout: int = 10, on_log=None) -> dict:
    """Hide a batch of ratings, make the axes predict them, and see how close
    they land.

    This is the only thing here that separates "sounds like it understands me"
    from "actually does". Axes that cannot predict your own past ratings are not
    going to predict a new film.
    """
    log = on_log or (lambda s: None)
    axes_md = load()
    if not axes_md:
        return {"error": "No taste axes yet -- run distill first"}

    held = load_json().get("_holdout") or holdout_ids(holdout)
    if not held:
        return {"error": "No holdout set. Re-run distill -- the holdout has to "
                         "be carved out before distillation or this metric is "
                         "meaningless."}
    ph = ",".join("?" * len(held))
    with store.connect() as con:
        rows = [dict(r) for r in con.execute(
            f"SELECT title,year,rating FROM watched WHERE imdb_id IN ({ph})", held)]
    if len(rows) < 4:
        return {"error": "Holdout set is too small"}

    films = [{"title": r["title"], "year": r["year"]} for r in rows]
    truth = {r["title"]: r["rating"] for r in rows}

    log(f"validating against {len(films)} held-out films…")
    cli = OpenAI(base_url=config.DEEP_URL, api_key="not-needed")
    r = cli.chat.completions.create(
        model=config.DEEP_MODEL,
        messages=[{"role": "user", "content": PREDICT_PROMPT.format(
            axes=axes_md, films=json.dumps(films, ensure_ascii=False))}],
        tools=[PREDICT_SCHEMA], max_tokens=2000,
        extra_body={"chat_template_kwargs": {"enable_thinking": False},
                    **sampling.body(config.DEEP_MODEL, thinking=False, temperature=0.2)},
    )
    m = r.choices[0].message
    if not m.tool_calls:
        return {"error": "The model returned no predictions"}

    preds = json.loads(m.tool_calls[0].function.arguments)["predictions"]
    pairs = [(p["predicted"], truth[p["title"]], p) for p in preds if p["title"] in truth]
    if not pairs:
        return {"error": "Predicted titles do not match the holdout"}

    mae = sum(abs(a - b) for a, b, _ in pairs) / len(pairs)
    mean = sum(b for _, b, _ in pairs) / len(pairs)
    # Directional accuracy: did it get "above or below this person's mean" right
    direction = sum(1 for a, b, _ in pairs
                    if (a >= mean) == (b >= mean)) / len(pairs)
    # Baseline: guess the mean every time. The axes have to beat that, or they
    # carry no information at all
    baseline = sum(abs(mean - b) for _, b, _ in pairs) / len(pairs)

    spread = max(b for _, b, _ in pairs) - min(b for _, b, _ in pairs)
    out = {"n": len(pairs), "spread": spread,
           "mae": round(mae, 2), "baseline_mae": round(baseline, 2),
           "direction_accuracy": round(direction, 2),
           "beats_baseline": mae < baseline,
           "detail": [{"title": p["title"], "predicted": a, "actual": b,
                       "axis": p.get("which_axis")} for a, b, p in pairs]}
    log(f"MAE {out['mae']} (guessing the mean gives {out['baseline_mae']})"
        f"  directional accuracy {out['direction_accuracy']:.0%}")
    if spread < 3:
        log(f"⚠️  Holdout ratings span only {spread} points -- too little "
            f"variance for this metric to mean anything")
        out["trustworthy"] = False
    else:
        out["trustworthy"] = True
    if not out["beats_baseline"]:
        log("⚠️  Did not beat 'always guess the mean' -- as it stands these "
            "axes carry no information")
    return out
