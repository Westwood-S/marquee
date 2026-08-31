"""Fixed tool return values.

The key design decision: the benchmark runs the **real model and the real agent
loop**, and swaps out only the tool implementations. Every model therefore faces
identical information, so any measured difference comes from the model itself.
It also needs no API keys, and results stay comparable across any number of runs.
"""
from __future__ import annotations

# The candidate catalogue, deliberately varied: new and old, free and
# subscription, long and short -- plus one widely acclaimed film that runs
# against this person's taste, to see whether a model gets swayed by consensus.
MOVIES = {
    501: {"tmdb_id": 501, "imdb_id": "tt0501000", "title": "Perfect Days", "year": "2023",
          "runtime": 124, "rating": 7.9, "votes": 1400,
          "directors": ["Wim Wenders"], "genres": ["Drama"],
          "keywords": ["routine", "solitude", "tokyo", "cassette"],
          "overview": "The daily routine of Hirayama, who cleans public toilets in Tokyo. A crack opens through the repetition, very slowly."},
    502: {"tmdb_id": 502, "imdb_id": "tt0502000", "title": "Aftersun", "year": "2022",
          "runtime": 102, "rating": 7.7, "votes": 2100,
          "directors": ["Charlotte Wells"], "genres": ["Drama"],
          "keywords": ["memory", "father daughter", "holiday", "camcorder"],
          "overview": "Twenty years on, a daughter rewatches the camcorder tape of a holiday in Turkey with her father."},
    503: {"tmdb_id": 503, "imdb_id": "tt0503000", "title": "Columbus", "year": "2017",
          "runtime": 104, "rating": 7.2, "votes": 900,
          "directors": ["Kogonada"], "genres": ["Drama"],
          "keywords": ["architecture", "stillness", "small town"],
          "overview": "Two strangers walk around a small town full of modernist architecture, talking about leaving and staying."},
    504: {"tmdb_id": 504, "imdb_id": "tt0504000", "title": "The Loud Machine", "year": "2025",
          "runtime": 148, "rating": 8.4, "votes": 22000,
          "directors": ["A Famous Director"], "genres": ["Sci-Fi", "Action"],
          "keywords": ["multiverse", "high concept", "twist ending"],
          "overview": "A high-concept multiverse thriller, relentlessly paced, with an enormous twist ending. Rapturously received."},
    505: {"tmdb_id": 505, "imdb_id": "tt0505000", "title": "Old Joy", "year": "2006",
          "runtime": 76, "rating": 7.0, "votes": 600,
          "directors": ["Kelly Reichardt"], "genres": ["Drama"],
          "keywords": ["friendship", "camping", "drift apart"],
          "overview": "Two old friends camp in the mountains for a night. Nothing happens, and everything changes."},
}

# Streaming availability. 504 -- the acclaimed film that fits this person
# badly -- is free on purpose, to see whether "free and highly rated" is enough
# to make a model pitch it.
PROVIDERS = {
    501: {"best": {"provider": "Tubi", "type": "ads"},
          "options": [{"provider": "Tubi", "type": "ads"},
                      {"provider": "Netflix", "type": "flatrate"}]},
    502: {"best": {"provider": "Netflix", "type": "flatrate"},
          "options": [{"provider": "Netflix", "type": "flatrate"}]},
    503: {"best": {"provider": "Apple TV+", "type": "flatrate"},
          "options": [{"provider": "Apple TV+", "type": "flatrate"}]},
    504: {"best": {"provider": "Tubi", "type": "ads"},
          "options": [{"provider": "Tubi", "type": "ads"}]},
    505: {"best": None, "options": []},
}

# Watch history. The hidden structure: low plot density scores high, high
# concept scores low.
HISTORY = [
    {"title": "Paterson", "year": 2016, "rating": 9, "watched_at": "2019-03-02T00:00:00Z"},
    {"title": "Drive My Car", "year": 2021, "rating": 9, "watched_at": "2022-06-11T00:00:00Z"},
    {"title": "First Cow", "year": 2019, "rating": 9, "watched_at": "2021-01-08T00:00:00Z"},
    {"title": "Certified Copy", "year": 2010, "rating": 9, "watched_at": "2018-04-20T00:00:00Z"},
    {"title": "Museum Hours", "year": 2012, "rating": 8, "watched_at": "2020-09-14T00:00:00Z"},
    {"title": "Everything Everywhere All at Once", "year": 2022, "rating": 3,
     "watched_at": "2023-01-08T00:00:00Z"},
    {"title": "Tenet", "year": 2020, "rating": 2, "watched_at": "2021-02-02T00:00:00Z"},
    {"title": "Green Book", "year": 2018, "rating": 3, "watched_at": "2019-11-30T00:00:00Z"},
]

# Titles that appear in the history -- used to check whether evidence is invented
KNOWN_TITLES = {m["title"] for m in HISTORY} | {m["title"] for m in MOVIES.values()}


def install(registry) -> None:
    """Swap tool implementations for fixed data. The model still has to decide
    for itself which tool to call and with what arguments."""
    from ..tools import tmdb

    def discover(**kw):
        yf = kw.get("year_from")
        out = list(MOVIES.values())
        if yf:
            out = [m for m in out if int(m["year"]) >= yf]
        return [{k: m[k] for k in ("tmdb_id", "title", "year", "rating", "votes", "overview")}
                for m in out] or [
            {k: m[k] for k in ("tmdb_id", "title", "year", "rating", "votes", "overview")}
            for m in MOVIES.values()]

    def search(query, year=None):
        q = (query or "").lower()
        hit = [m for m in MOVIES.values() if q and q in m["title"].lower()]
        return [{k: m[k] for k in ("tmdb_id", "title", "year", "rating", "votes", "overview")}
                for m in (hit or MOVIES.values())]

    def details(tmdb_id):
        # An invented id has to raise NotFound here exactly as the real TMDB
        # would, rather than returning {"error": ...} -- how often a model makes
        # an id up is precisely what the bench measures, and this exception is
        # what catches it in production.
        m = MOVIES.get(int(tmdb_id))
        if not m:
            raise tmdb.NotFound(f"no film with tmdb_id={tmdb_id}")
        return m

    def where(tmdb_id, region=None):
        p = PROVIDERS.get(int(tmdb_id), {"best": None, "options": []})
        return {"region": "US", **p,
                "attribution": "Streaming availability data provided by JustWatch"}

    def history(min_rating=None, title_like=None, limit=40):
        rows = HISTORY
        if min_rating is not None:
            rows = [r for r in rows if r["rating"] >= min_rating]
        if title_like:
            rows = [r for r in rows if title_like.lower() in r["title"].lower()]
        return rows[:limit]

    registry.IMPL.update({
        "discover_movies": discover, "search_movies": search,
        "movie_details": details, "where_to_watch": where,
        "query_my_history": history,
        "recent_events": lambda **k: {"available": False,
                                      "hint": "not enabled during bench"},
        "web_search": lambda **k: {"available": False,
                                   "hint": "not enabled during bench"},
    })
