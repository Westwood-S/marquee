"""Local state: cache, watched films, and the sediment of negative feedback.

Feedback is deliberately stored as Markdown rather than in the database -- you
should be able to open it and edit it yourself, and it gets loaded verbatim
into context on every recommendation.
"""
from __future__ import annotations
import json, sqlite3, time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from . import config

_SCHEMA = """
CREATE TABLE IF NOT EXISTS cache (
    key        TEXT PRIMARY KEY,
    value      TEXT NOT NULL,
    fetched_at REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS watched (
    imdb_id     TEXT PRIMARY KEY,
    tmdb_id     INTEGER,
    title       TEXT,
    year        INTEGER,
    rating      REAL,
    watched_at  TEXT,
    source      TEXT
);
CREATE TABLE IF NOT EXISTS shown (
    tmdb_id    INTEGER PRIMARY KEY,
    title      TEXT,
    shown_at   TEXT,
    verdict    TEXT          -- accepted / rejected / null
);
CREATE TABLE IF NOT EXISTS sessions (
    id         TEXT PRIMARY KEY,
    updated_at TEXT NOT NULL,
    blob       TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS watchlist (
    imdb_id    TEXT PRIMARY KEY,
    tmdb_id    INTEGER,
    title      TEXT,
    year       INTEGER,
    added_at   TEXT
);
CREATE TABLE IF NOT EXISTS said (
    id         INTEGER PRIMARY KEY AUTOINCREMENT,
    said_at    TEXT NOT NULL,
    text       TEXT NOT NULL,
    kind       TEXT,          -- ask / interview / reject
    distilled  INTEGER NOT NULL DEFAULT 0
);
"""


def connect() -> sqlite3.Connection:
    config.ensure_dirs()
    con = sqlite3.connect(config.DB_PATH)
    con.row_factory = sqlite3.Row
    con.executescript(_SCHEMA)
    _migrate(con)
    return con


def _migrate(con: sqlite3.Connection) -> None:
    """CREATE TABLE IF NOT EXISTS won't add columns to a table that already
    exists, so do it by hand."""
    have = {r["name"] for r in con.execute("PRAGMA table_info(shown)")}
    for col, decl in (("note", "TEXT"), ("verdict_at", "TEXT"),
                      ("against_taste", "INTEGER")):
        if col not in have:
            con.execute(f"ALTER TABLE shown ADD COLUMN {col} {decl}")
            con.commit()


# ── General cache (written by background prefetch, hit during conversation) ──
def cache_get(key: str, max_age: float | None = None) -> Any | None:
    with connect() as con:
        row = con.execute("SELECT value, fetched_at FROM cache WHERE key=?", (key,)).fetchone()
    if not row:
        return None
    if max_age is not None and time.time() - row["fetched_at"] > max_age:
        return None
    return json.loads(row["value"])


def cache_put(key: str, value: Any) -> None:
    with connect() as con:
        con.execute(
            "INSERT INTO cache(key,value,fetched_at) VALUES(?,?,?) "
            "ON CONFLICT(key) DO UPDATE SET value=excluded.value, fetched_at=excluded.fetched_at",
            (key, json.dumps(value, ensure_ascii=False), time.time()),
        )


# ── Watch history ───────────────────────────────────────
def upsert_watched(rows: list[dict]) -> int:
    if not rows:
        return 0
    with connect() as con:
        con.executemany(
            "INSERT INTO watched(imdb_id,tmdb_id,title,year,rating,watched_at,source) "
            "VALUES(:imdb_id,:tmdb_id,:title,:year,:rating,:watched_at,:source) "
            "ON CONFLICT(imdb_id) DO UPDATE SET "
            "  rating=COALESCE(excluded.rating, watched.rating),"
            "  watched_at=COALESCE(excluded.watched_at, watched.watched_at)",
            rows,
        )
    return len(rows)


def watched_count() -> int:
    with connect() as con:
        return con.execute("SELECT COUNT(*) c FROM watched").fetchone()["c"]


def taste_snapshot(top_n: int = 60) -> dict:
    """A taste slice for the prompt context: loved, disliked, recently watched.

    Reads from the watched table, regardless of which source it was imported
    from originally.
    """
    with connect() as con:
        loved = [dict(r) for r in con.execute(
            "SELECT title,year,rating FROM watched WHERE rating>=8 "
            "ORDER BY rating DESC, watched_at DESC LIMIT ?", (top_n,))]
        disliked = [dict(r) for r in con.execute(
            "SELECT title,year,rating FROM watched WHERE rating<=5 AND rating IS NOT NULL "
            "ORDER BY rating ASC LIMIT 25")]
        recent = [dict(r) for r in con.execute(
            "SELECT title,year,watched_at FROM watched WHERE watched_at IS NOT NULL "
            "ORDER BY watched_at DESC LIMIT 25")]
    return {"loved": loved, "disliked": disliked, "recent": recent,
            "total": watched_count()}


def rewatch_block(tmdb_id: int) -> str | None:
    """Can this film be recommended? Returns the reason if not, None if yes.

    The default is **don't pitch films they have seen**. The exception needs
    both halves: they rated it highly at the time (it stuck), and enough years
    have passed that a rewatch would land differently.

    Note that watched_at comes from IMDb's "Date Rated", not the date they
    actually watched it -- one bulk rating session stamps a pile of old films
    with today's date. So the rating is the reliable half; the date only comes
    into play once the rating has already cleared.
    """
    with connect() as con:
        row = con.execute(
            "SELECT title, rating, watched_at FROM watched WHERE tmdb_id=?", (tmdb_id,)
        ).fetchone()
    if not row:
        return None                       # never seen it -- pitch away

    title = row["title"] or f"tmdb:{tmdb_id}"
    rating = row["rating"]
    if rating is None or rating < config.REWATCH_MIN_RATING:
        return (f"They have seen {title}, rated "
                f"{rating if rating is not None else 'unrated'}, which is below "
                f"the rewatch bar of {config.REWATCH_MIN_RATING}. They do not "
                "rewatch films that failed to stick.")

    yrs = years_since_watched(tmdb_id)
    if yrs is not None and yrs < config.REWATCH_MIN_YEARS:
        return (f"They have seen {title} (rated {rating}), but only "
                f"{yrs:.1f} years ago, under the {config.REWATCH_MIN_YEARS}-year "
                "threshold. Too recent to be worth revisiting.")
    return None


def years_since_watched(tmdb_id: int) -> float | None:
    """Half of the rewatch gate: how long ago they last watched it. None if
    they never have."""
    with connect() as con:
        row = con.execute(
            "SELECT watched_at FROM watched WHERE tmdb_id=? AND watched_at IS NOT NULL", (tmdb_id,)
        ).fetchone()
    if not row or not row["watched_at"]:
        return None
    try:
        then = datetime.fromisoformat(row["watched_at"].replace("Z", "+00:00"))
    except ValueError:
        return None
    return (datetime.now(timezone.utc) - then).days / 365.25


def mark_shown(tmdb_id: int, title: str, against_taste: bool = False) -> None:
    with connect() as con:
        con.execute(
            "INSERT INTO shown(tmdb_id,title,shown_at,against_taste) VALUES(?,?,?,?) "
            "ON CONFLICT(tmdb_id) DO UPDATE SET shown_at=excluded.shown_at,"
            " against_taste=excluded.against_taste",
            (tmdb_id, title, datetime.now(timezone.utc).isoformat(), int(against_taste)),
        )
        con.commit()


def against_taste_quota_left(window: int | None = None) -> bool:
    """Is there room for another against-the-grain experiment?

    The goal file says to *occasionally* pitch something with the opposite
    emotional register, to probe the edges of their taste. "Occasionally" needs
    a number attached, or the model will invoke that clause every single time
    as cover.
    """
    window = window or config.AGAINST_TASTE_EVERY
    with connect() as con:
        rows = [r["against_taste"] for r in con.execute(
            "SELECT against_taste FROM shown ORDER BY shown_at DESC LIMIT ?", (window,))]
    return sum(1 for r in rows if r) == 0


def mark_verdict(tmdb_id: int, verdict: str, note: str = "") -> None:
    """Record how this film ended up.

    The `verdict` column existed from the first schema, but nothing ever wrote
    to it -- so a rejection lived only in the in-process session, died on the
    next restart, and the same film came back around.
    """
    if not tmdb_id:
        return
    with connect() as con:
        con.execute(
            "INSERT INTO shown(tmdb_id,title,shown_at,verdict,note,verdict_at) "
            "VALUES(?,'',?,?,?,?) "
            "ON CONFLICT(tmdb_id) DO UPDATE SET "
            "  verdict=excluded.verdict,"
            "  note=COALESCE(NULLIF(excluded.note,''), shown.note),"
            "  verdict_at=excluded.verdict_at",
            (tmdb_id, datetime.now(timezone.utc).isoformat(), verdict,
             note.strip(), datetime.now(timezone.utc).isoformat()))
        con.commit()


def rejected_films(limit: int = 40) -> list[dict]:
    with connect() as con:
        return [dict(r) for r in con.execute(
            "SELECT tmdb_id,title,note,verdict_at FROM shown WHERE verdict='rejected' "
            "ORDER BY verdict_at DESC LIMIT ?", (limit,))]


def rejected_block(tmdb_id: int) -> str | None:
    """A film they explicitly turned down never comes back. Like the rewatch
    gate, this is enforced in code rather than trusted to the model's memory."""
    if not tmdb_id:
        return None
    with connect() as con:
        row = con.execute(
            "SELECT title, note FROM shown WHERE tmdb_id=? AND verdict='rejected'",
            (tmdb_id,)).fetchone()
    if not row:
        return None
    title = row["title"] or f"tmdb:{tmdb_id}"
    why = (row["note"] or "").strip()
    return (f"They already turned {title} down"
            + (f", saying: {why}" if why else "")
            + ". Don't pitch it again, or anything cut from the same cloth.")


def recently_shown(limit: int = 30) -> list[str]:
    """Keeps the same film from being pitched over and over."""
    with connect() as con:
        return [r["title"] for r in con.execute(
            "SELECT title FROM shown ORDER BY shown_at DESC LIMIT ?", (limit,))]


# ── Feedback: written to Markdown, and read back from it into context ───
_FEEDBACK_HEADER = """# Marquee feedback log

This file is read verbatim into the context of every recommendation. Edit it by
hand whenever you like.
Each entry records why a particular pick was wrong -- negative signal carries
far more information than positive signal.

"""


def append_feedback(title: str, note: str) -> Path:
    p = config.FEEDBACK_MD
    config.ensure_dirs()
    if not p.exists():
        p.write_text(_FEEDBACK_HEADER, encoding="utf-8")
    stamp = datetime.now().strftime("%Y-%m-%d")
    with p.open("a", encoding="utf-8") as f:
        f.write(f"\n## {stamp} · {title}\n\n{note.strip()}\n")
    return p


def load_feedback() -> str:
    """Read the whole thing into context. Long context is nearly free on a
    local model (at 64 KB/token, 32k tokens is only 2.1 GB)."""
    p = config.FEEDBACK_MD
    return p.read_text(encoding="utf-8") if p.exists() else ""


# ── Sessions ────────────────────────────────────────────
# These used to live only in the process. A page refresh started a new
# conversation, and so did a hot-reload restarting the worker -- so "films
# already turned down" and "where we got to" reset to zero every time.
def save_session(sid: str, blob: dict) -> None:
    with connect() as con:
        con.execute(
            "INSERT INTO sessions(id,updated_at,blob) VALUES(?,?,?) "
            "ON CONFLICT(id) DO UPDATE SET updated_at=excluded.updated_at, "
            "blob=excluded.blob",
            (sid, datetime.now(timezone.utc).isoformat(),
             json.dumps(blob, ensure_ascii=False)))
        con.commit()


def load_session(sid: str) -> dict | None:
    with connect() as con:
        row = con.execute("SELECT blob FROM sessions WHERE id=?", (sid,)).fetchone()
    if not row:
        return None
    try:
        return json.loads(row["blob"])
    except ValueError:
        return None


def drop_session(sid: str) -> None:
    with connect() as con:
        con.execute("DELETE FROM sessions WHERE id=?", (sid,))
        con.commit()


def prune_sessions(keep: int = 20) -> None:
    """Keep only the most recent ones. A session stores the full message
    history, so letting them pile up indefinitely bloats the database."""
    with connect() as con:
        con.execute(
            "DELETE FROM sessions WHERE id NOT IN "
            "(SELECT id FROM sessions ORDER BY updated_at DESC LIMIT ?)", (keep,))
        con.commit()


# ── Watchlist ───────────────────────────────────────────
# Kept strictly separate from `watched`. These are films they marked "want to
# watch" themselves -- the strongest positive signal available -- and not one of
# them has been seen. Folding them into `watched` would treat the entire list as
# already-viewed and blacklist it permanently.
def upsert_watchlist(rows: list[dict]) -> int:
    if not rows:
        return 0
    with connect() as con:
        con.executemany(
            "INSERT INTO watchlist (imdb_id,tmdb_id,title,year,added_at) VALUES (?,?,?,?,?) "
            "ON CONFLICT(imdb_id) DO UPDATE SET title=excluded.title, year=excluded.year",
            [(r["imdb_id"], r.get("tmdb_id"), r.get("title"), r.get("year"),
              r.get("added_at")) for r in rows])
        con.commit()
    return len(rows)


def watchlist(limit: int = 60) -> list[dict]:
    with connect() as con:
        return [dict(r) for r in con.execute(
            "SELECT imdb_id,tmdb_id,title,year,added_at FROM watchlist "
            "ORDER BY added_at DESC, rowid DESC LIMIT ?", (limit,))]


def watchlist_count() -> int:
    with connect() as con:
        return con.execute("SELECT COUNT(*) FROM watchlist").fetchone()[0]


def on_watchlist(tmdb_id: int) -> bool:
    with connect() as con:
        return con.execute("SELECT 1 FROM watchlist WHERE tmdb_id=?",
                           (tmdb_id,)).fetchone() is not None


# ── Things the user said ────────────────────────────────
# Sessions are in-process and die with a restart. But the life details people
# let slip -- where they went, what is on their mind, what situation they are in
# -- deserve to outlive that: they are what the next recommendation actually
# rests on. Store the raw words here; memory.py does the distillation.
def append_said(text: str, kind: str = "ask") -> None:
    text = (text or "").strip()
    if len(text) < 4:                 # "another one" is an instruction, not a
                                      # disclosure -- don't store it
        return
    with connect() as con:
        con.execute("INSERT INTO said (said_at, text, kind) VALUES (?,?,?)",
                    (datetime.now(timezone.utc).isoformat(), text, kind))
        con.commit()


def said(limit: int = 200, only_new: bool = False) -> list[dict]:
    sql = "SELECT id, said_at, text, kind FROM said"
    if only_new:
        sql += " WHERE distilled = 0"
    sql += " ORDER BY id DESC LIMIT ?"
    with connect() as con:
        return [dict(r) for r in con.execute(sql, (limit,))][::-1]


def mark_distilled(ids: list[int]) -> None:
    if not ids:
        return
    with connect() as con:
        con.executemany("UPDATE said SET distilled = 1 WHERE id = ?",
                        [(i,) for i in ids])
        con.commit()


def undistilled_count() -> int:
    with connect() as con:
        return con.execute("SELECT COUNT(*) FROM said WHERE distilled = 0").fetchone()[0]
