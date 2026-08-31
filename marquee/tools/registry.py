"""Tool registry: schemas here, implementations in their own modules.

Note submit_recommendation -- it is not a real tool. It is a schema wearing a
tool's clothes, which is how we get structured output: local OpenAI-compatible
servers tend to ignore `response_format` silently, while tool calling actually
works. So it goes through this door.
"""
from __future__ import annotations
from typing import Any, Callable

from . import gcal, tmdb, websearch


def _f(name: str, desc: str, props: dict, required: list[str]) -> dict:
    return {"type": "function", "function": {
        "name": name, "description": desc,
        "parameters": {"type": "object", "properties": props, "required": required}}}


SCHEMAS: list[dict] = [
    _f("search_movies", "Search films by title. Use this when you know the title.",
       {"query": {"type": "string"}, "year": {"type": "integer"}}, ["query"]),

    _f("discover_movies",
       "Discover candidates by criteria. Use this when looking for 'a film that "
       "feels like X' rather than searching a known title. Leave year_from empty "
       "to default to recent releases only.",
       {"genres": {"type": "string", "description": "TMDB genre ids, comma separated"},
        "year_from": {"type": "integer"}, "year_to": {"type": "integer"},
        "min_votes": {"type": "integer",
                      "description": "vote-count floor, default 150, filters out noise"},
        "sort_by": {"type": "string"}}, []),

    _f("movie_details",
       "Full information for one film: director, cast, keywords, runtime, synopsis.",
       {"tmdb_id": {"type": "integer"}}, ["tmdb_id"]),

    _f("where_to_watch",
       "Where this film can be streamed. Results come back pre-sorted by "
       "priority: free > Netflix > Apple TV+ > Max. You must call this before "
       "recommending -- a film they cannot reach is not a recommendation.",
       {"tmdb_id": {"type": "integer"}}, ["tmdb_id"]),

    _f("query_my_history",
       "Query the user's watch history. Ask which films they rated highly, or "
       "whether they have seen a given film and how long ago.",
       {"min_rating": {"type": "number"}, "title_like": {"type": "string"},
        "limit": {"type": "integer"}}, []),

    _f("recent_events",
       "What the user has actually been doing lately, from their calendar.",
       {"days": {"type": "integer"}}, []),

    _f("web_search",
       "Search the web. For reviews, director interviews, release information -- "
       "things the model may not reliably know.",
       {"query": {"type": "string"}}, ["query"]),

    # ── Not a real tool: this is how we get schema-constrained output ──
    _f("submit_recommendation",
       "Commit to the final recommendation. Call once, after all research is done.",
       {"tmdb_id": {"type": "integer"},
        "imdb_id": {"type": "string",
                    "description": "Of the form tt1234567, taken from the "
                                   "imdb_id field of movie_details. Never invent "
                                   "one -- a wrong id links to a different film."},
        "title": {"type": "string"},
        "year": {"type": "integer"},
        "synopsis": {"type": "string",
                     "description": "1-2 sentences, opening setup only: who, "
                                    "where, what happens to them. No twists, no "
                                    "ending, no evaluation -- evaluation belongs "
                                    "in standout and review. Draw it from the "
                                    "overview field of movie_details rather than "
                                    "inventing plot."},
        "standout": {"type": "string",
                     "description": "The single most memorable thing about this "
                                    "film, specific enough to point at: a scene, "
                                    "a shot, a performance, a formal choice. "
                                    "Banned: 'well paced', 'great acting', and "
                                    "anything else that would be true of any "
                                    "film you substituted in."},
        "review": {"type": "string",
                   "description": "Two or three sentences of criticism: where it "
                                  "sits in film history or among its peers, how "
                                  "critics received it, where the disagreement "
                                  "is. **Call web_search before writing this** "
                                  "-- never reconstruct a critic's words from "
                                  "impression or invent a quotation. If you find "
                                  "nothing, say so plainly and give your own "
                                  "judgement."},
        "is_rewatch": {"type": "boolean",
                       "description": "Whether this is an older film they are "
                                      "rewatching. If so, the evidence must say "
                                      "why it is worth revisiting."},
        "evidence": {"type": "array", "items": {"type": "string"},
                     "description": "2-4 concrete pieces of evidence, each tied "
                                    "to something the user said or a specific "
                                    "film they have seen. Banned: empty claims "
                                    "like 'you like arthouse films'."},
        "reservation": {"type": "string",
                        "description": "What they might hate about it. Be honest "
                                       "-- this field matters more than praise."},
        "confidence": {"type": "number",
                       "description": "0-1, how sure you are they will like it. "
                                      "Be honest: thin evidence means a low "
                                      "number. Overstating confidence hurts more "
                                      "than picking the wrong film, because it "
                                      "costs the credibility of everything you "
                                      "say afterwards. **Do not submit below "
                                      "0.8** -- that means you aren't sure "
                                      "yourself, so go find a better fit instead "
                                      "of handing the choice back to them."},
        "against_taste": {"type": "boolean",
                          "description": "Whether this is a **deliberate** pick "
                                         "against their taste (the goal file's "
                                         "'occasionally probe the edges'). If so "
                                         "set true and explain in step_rationale "
                                         "why now. These have a quota and cannot "
                                         "be used as cover every time. Note: "
                                         "'they might dislike one aspect' does "
                                         "not count -- that is a reservation."},
        "runtime_min": {"type": "integer",
                        "description": "Runtime in minutes, from movie_details"},
        "bail_at_minute": {"type": "integer",
                           "description": "When they should check in with "
                                          "themselves, usually minute 15-25"},
        "bail_signal": {"type": "string",
                        "description": "A bail signal **concrete enough to "
                                       "evaluate on the spot**. Shape: if by "
                                       "minute N <some specific thing> still "
                                       "hasn't happened, or they still don't "
                                       "feel <some specific feeling>, the pick "
                                       "was wrong and they should stop. Banned: "
                                       "unevaluable filler like 'stick with it, "
                                       "it pays off'."},
        "where": {"type": "string",
                  "description": "Where to watch it, from where_to_watch"},
        "serves_step": {"type": "integer",
                        "description": "Which step of their path this film "
                                       "advances. Use 0 when no goal is set."},
        "step_rationale": {"type": "string",
                           "description": "How it advances that step. If this "
                                          "pick **deliberately violates** their "
                                          "taste axes because the goal calls for "
                                          "it, say so here -- otherwise they "
                                          "will think you got it wrong."}},
       ["tmdb_id", "imdb_id", "title", "year", "synopsis", "standout", "review",
        "is_rewatch", "against_taste", "evidence", "reservation",
        "confidence", "bail_at_minute", "bail_signal"]),
]


def _query_my_history(min_rating: float | None = None, title_like: str | None = None,
                      limit: int = 40) -> list[dict]:
    from .. import store
    sql = "SELECT title,year,rating,watched_at FROM watched WHERE 1=1"
    args: list[Any] = []
    if min_rating is not None:
        sql += " AND rating >= ?"; args.append(min_rating)
    if title_like:
        sql += " AND title LIKE ?"; args.append(f"%{title_like}%")
    sql += " ORDER BY rating DESC NULLS LAST, watched_at DESC LIMIT ?"
    args.append(limit)
    with store.connect() as con:
        return [dict(r) for r in con.execute(sql, args)]


IMPL: dict[str, Callable[..., Any]] = {
    "search_movies": tmdb.search_movies,
    "discover_movies": tmdb.discover_movies,
    "movie_details": tmdb.movie_details,
    "where_to_watch": tmdb.where_to_watch,
    "query_my_history": _query_my_history,
    "recent_events": gcal.recent_events,
    "web_search": websearch.search,
}
