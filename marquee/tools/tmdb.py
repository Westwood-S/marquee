"""TMDB: catalogue plus streaming availability.

The availability data comes from JustWatch, and TMDB's terms require the
attribution to be visible in the UI -- omit it and your key gets revoked.
"""
from __future__ import annotations
from datetime import date
from typing import Any

import httpx

from .. import config, store

API = config.TMDB_API
_CACHE_TTL = 60 * 60 * 24  # catalogue data is not re-fetched within a day

ATTRIBUTION = "Streaming availability data provided by JustWatch"


def _auth(token: str) -> tuple[dict, dict]:
    """TMDB issues two kinds of key and it is very easy to copy the wrong one,
    so accept both and detect which is which.

      v4 Read Access Token -- a long JWT starting with eyJ -> Bearer header
      v3 API Key           -- 32 hex characters           -> api_key query param
    """
    token = token.strip()
    if token.startswith("eyJ") or len(token) > 60:
        return {"Authorization": f"Bearer {token}", "accept": "application/json"}, {}
    return {"accept": "application/json"}, {"api_key": token}


def verify_token(token: str) -> tuple[bool, str]:
    """Verify on the spot. Returns (valid, status code) -- the UI translates
    the code into whichever language it is running in."""
    if not token.strip():
        return False, "empty"
    headers, params = _auth(token)
    try:
        r = httpx.get(f"{API}/configuration", headers=headers, params=params, timeout=15)
    except Exception:
        return False, "unreachable"
    if r.status_code == 200:
        return True, "ok_v4" if params == {} else "ok_v3"
    if r.status_code == 401:
        return False, "invalid"
    return False, f"http_{r.status_code}"


def _client() -> httpx.Client:
    if not config.TMDB_TOKEN:
        raise RuntimeError("TMDB_TOKEN is not set -- see .env.example")
    headers, params = _auth(config.TMDB_TOKEN)
    return httpx.Client(base_url=API, headers=headers, params=params, timeout=20)


# TMDB images live on a separate CDN where the size is part of the path. w342
# stays sharp on a retina display without pulling several hundred KB per poster.
POSTER_BASE = "https://image.tmdb.org/t/p/w342"


class NotFound(LookupError):
    """TMDB answered, and there is no such id.

    Kept apart from every other failure on purpose. "This id is not a film" is
    evidence about the id itself -- and the only thing that produces it is a
    number nobody looked up. A timeout, a spent quota or a bad token says
    nothing about the id at all, and must never be read as if it did.
    """


def _get(path: str, **params) -> dict:
    key = f"tmdb:{path}:{sorted(params.items())}"
    if (hit := store.cache_get(key, _CACHE_TTL)) is not None:
        return hit
    with _client() as c:
        r = c.get(path, params=params)
        if r.status_code == 404:
            # Deliberately not cached: 404 is about this request, and TMDB does
            # add films.
            raise NotFound(f"no such TMDB resource: {path}")
        r.raise_for_status()
        data = r.json()
    store.cache_put(key, data)
    return data


# ── Tool implementations ────────────────────────────────
def search_movies(query: str, year: int | None = None) -> list[dict]:
    p = {"query": query, "include_adult": False}
    if year:
        p["primary_release_year"] = year
    return [_slim(m) for m in _get("/search/movie", **p).get("results", [])[:8]]


def discover_movies(
    keywords: str | None = None,
    genres: str | None = None,
    year_from: int | None = None,
    year_to: int | None = None,
    min_votes: int = 150,
    sort_by: str = "vote_average.desc",
) -> list[dict]:
    """Find candidates by criteria. Biased toward recent releases by default
    -- see config.NEW_RELEASE_YEARS."""
    p: dict[str, Any] = {
        "include_adult": False,
        "sort_by": sort_by,
        "vote_count.gte": min_votes,
    }
    if year_from:
        p["primary_release_date.gte"] = f"{year_from}-01-01"
    if year_to:
        p["primary_release_date.lte"] = f"{year_to}-12-31"
    if genres:
        p["with_genres"] = genres
    if keywords:
        p["with_keywords"] = keywords
    return [_slim(m) for m in _get("/discover/movie", **p).get("results", [])[:20]]


def movie_details(tmdb_id: int) -> dict:
    d = _get(f"/movie/{tmdb_id}", append_to_response="credits,keywords,external_ids")
    crew = d.get("credits", {}).get("crew", [])
    return {
        "tmdb_id": d["id"],
        "imdb_id": d.get("external_ids", {}).get("imdb_id"),
        "title": d.get("title"),
        "original_title": d.get("original_title"),
        "poster": POSTER_BASE + d["poster_path"] if d.get("poster_path") else None,
        "year": (d.get("release_date") or "")[:4],
        "runtime": d.get("runtime"),
        "overview": d.get("overview"),
        "rating": d.get("vote_average"),
        "votes": d.get("vote_count"),
        "genres": [g["name"] for g in d.get("genres", [])],
        "directors": [c["name"] for c in crew if c.get("job") == "Director"],
        "cast": [c["name"] for c in d.get("credits", {}).get("cast", [])[:6]],
        "keywords": [k["name"] for k in d.get("keywords", {}).get("keywords", [])][:15],
    }


def where_to_watch(tmdb_id: int, region: str | None = None) -> dict:
    """Availability, sorted by your priority: free > Netflix > Apple TV+ >
    Max > ..."""
    region = region or config.REGION
    data = _get(f"/movie/{tmdb_id}/watch/providers").get("results", {}).get(region, {})
    if not data:
        return {"region": region, "options": [], "best": None, "attribution": ATTRIBUTION}

    options: list[dict] = []
    for kind in ("free", "ads", "flatrate", "rent", "buy"):
        for p in data.get(kind, []):
            options.append({"provider": p["provider_name"], "type": kind})

    def rank(o: dict) -> tuple[int, int]:
        # First key: free always wins. Second: subscription services follow
        # config.PROVIDER_RANK.
        tier = 0 if o["type"] in config.FREE_TYPES else (1 if o["type"] == "flatrate" else 2)
        try:
            sub = config.PROVIDER_RANK.index(o["provider"])
        except ValueError:
            sub = len(config.PROVIDER_RANK)
        return (tier, sub)

    options.sort(key=rank)
    # Deduplicate, keeping the best entry
    seen, uniq = set(), []
    for o in options:
        if o["provider"] in seen:
            continue
        seen.add(o["provider"])
        uniq.append(o)

    return {
        "region": region,
        "options": uniq[:8],
        "best": uniq[0] if uniq else None,
        "link": data.get("link"),
        "attribution": ATTRIBUTION,
    }


def _slim(m: dict) -> dict:
    return {
        "tmdb_id": m.get("id"),
        "title": m.get("title"),
        "year": (m.get("release_date") or "")[:4],
        "rating": m.get("vote_average"),
        "votes": m.get("vote_count"),
        "overview": (m.get("overview") or "")[:280],
    }


def this_year() -> int:
    return date.today().year
