"""Eat IMDb export files directly, with no third-party service in between.

Why this path exists -- IMDb has no public API (the official channel is AWS
Data Exchange, on the order of $150k/year), and the obvious workaround of
syncing through Trakt stopped being free in July 2026 when creating an API
application started requiring a paid VIP account; the community bridge for it
was archived that August.

So the default path is: export your CSV from IMDb, drop it in a directory, and
Marquee picks it up. No account, no OAuth, and nothing that breaks the day
somebody else changes their pricing.
"""
from __future__ import annotations
import csv
import io
from datetime import datetime
from pathlib import Path

from . import config, store

# Column names in IMDb exports. The header has changed a few times over the
# years, so every field gets several candidate spellings.
COLS = {
    "imdb_id": ("Const", "const", "IMDb ID"),
    "rating": ("Your Rating", "You rated", "Rating"),
    "title": ("Title", "Original Title", "title"),
    "year": ("Year", "year"),
    "rated_at": ("Date Rated", "Date Added", "created"),
    "kind": ("Title Type", "Type", "title_type"),
}

# Films only. IMDb exports mix in series, shorts and video games.
MOVIE_KINDS = {"movie", "tvmovie", "tv movie", "video", "short", "tvspecial"}


def _pick(row: dict, names: tuple[str, ...]) -> str:
    for n in names:
        if n in row and row[n] not in (None, ""):
            return str(row[n]).strip()
    # Try once more, ignoring case and surrounding whitespace
    low = {k.lower().strip(): v for k, v in row.items() if k}
    for n in names:
        v = low.get(n.lower())
        if v:
            return str(v).strip()
    return ""


def _iso(s: str) -> str | None:
    for fmt in ("%Y-%m-%d", "%a %b %d 00:00:00 %Y", "%d %b %Y", "%Y-%m-%dT%H:%M:%SZ"):
        try:
            return datetime.strptime(s, fmt).replace(tzinfo=None).isoformat() + "Z"
        except ValueError:
            continue
    return None


# Columns unique to a watchlist export. A ratings export has none of them,
# which is how the two are told apart.
WATCHLIST_COLS = ("Position", "Created", "Modified")


def looks_like_watchlist(fieldnames) -> bool:
    """Watchlist export, or ratings export?

    Both carry Const/Title/Title Type, so going by those alone imports "want to
    watch" as "already watched" -- which blacklists the entire list forever. The
    test uses the columns unique to a watchlist (Position/Created/Modified),
    plus the absence of any "Your Rating" column at all.
    """
    names = {(f or "").strip() for f in (fieldnames or [])}
    if names & set(WATCHLIST_COLS):
        return True
    return bool(names) and not (names & set(COLS["rating"]))


def parse(text: str) -> tuple[list[dict], list[str]]:
    """Returns (rows ready for the database, explanatory warnings)."""
    warn: list[str] = []
    text = text.lstrip("\ufeff")          # IMDb exports carry a BOM
    reader = csv.DictReader(io.StringIO(text))
    rows = list(reader)
    if not rows:
        return [], ["The file is empty, or it isn't CSV"]

    if not any(_pick(rows[0], COLS["imdb_id"]) for _ in (0,)):
        return [], ["No Const column -- this doesn't look like an IMDb export"]

    if looks_like_watchlist(reader.fieldnames):
        return [], ["This is a watchlist (films you want to see), not ratings "
                    "(films you have seen). Importing it as watched would "
                    "blacklist the whole list -- use `marquee import "
                    "--watchlist`, or the watchlist channel in the UI."]

    out, skipped, unrated = [], 0, 0
    for r in rows:
        iid = _pick(r, COLS["imdb_id"])
        if not iid.startswith("tt"):
            continue
        kind = _pick(r, COLS["kind"]).lower().replace(" ", "")
        if kind and kind not in {k.replace(" ", "") for k in MOVIE_KINDS}:
            skipped += 1
            continue
        raw = _pick(r, COLS["rating"])
        try:
            rating = float(raw) if raw else None
        except ValueError:
            rating = None
        if rating is None:
            unrated += 1
        year = _pick(r, COLS["year"])
        out.append({
            "imdb_id": iid, "tmdb_id": None,
            "title": _pick(r, COLS["title"]),
            "year": int(year) if year.isdigit() else None,
            "rating": rating,
            "watched_at": _iso(_pick(r, COLS["rated_at"])),
            "source": "imdb-csv",
        })
    if skipped:
        warn.append(f"Skipped {skipped} non-film entries (series, games, etc.)")
    if unrated:
        warn.append(f"{unrated} entries have no rating -- stored as "
                    "'watched but unrated'")
    return out, warn


def parse_watchlist(text: str) -> tuple[list[dict], list[str]]:
    """Parse a watchlist export. None of these have been watched -- they must
    never land in the `watched` table."""
    warn: list[str] = []
    text = text.lstrip("﻿")
    reader = csv.DictReader(io.StringIO(text))
    rows = list(reader)
    if not rows:
        return [], ["The file is empty, or it isn't CSV"]
    if not _pick(rows[0], COLS["imdb_id"]):
        return [], ["No Const column -- this doesn't look like an IMDb export"]
    if not looks_like_watchlist(reader.fieldnames):
        return [], ["This looks like ratings (films you watched and rated), "
                    "not a watchlist. Use the normal import channel."]

    out, skipped = [], 0
    for r in rows:
        iid = _pick(r, COLS["imdb_id"])
        if not iid.startswith("tt"):
            continue
        kind = _pick(r, COLS["kind"]).lower().replace(" ", "")
        if kind and kind not in {k.replace(" ", "") for k in MOVIE_KINDS}:
            skipped += 1
            continue
        year = _pick(r, COLS["year"])
        out.append({"imdb_id": iid, "tmdb_id": None,
                    "title": _pick(r, COLS["title"]),
                    "year": int(year) if year.isdigit() else None,
                    "added_at": _iso(_pick(r, ("Created", "created", "Date Added")))})
    if skipped:
        warn.append(f"Skipped {skipped} non-film entries (series, games, etc.)")
    return out, warn


def import_watchlist(text: str) -> dict:
    rows, warn = parse_watchlist(text)
    if not rows:
        return {"ok": False, "warnings": warn, "imported": 0}
    n = store.upsert_watchlist(rows)
    return {"ok": True, "imported": n, "total": store.watchlist_count(),
            "warnings": warn}


def import_any(text: str) -> dict:
    """Route by content. The drop directory promises "just put it in there",
    so it must not require the user to work out first whether the file in their
    hand is a ratings export or a watchlist."""
    reader = csv.DictReader(io.StringIO(text.lstrip("\ufeff")))
    if looks_like_watchlist(reader.fieldnames):
        r = import_watchlist(text)
        r["kind"] = "watchlist"
        return r
    r = import_text(text)
    r["kind"] = "ratings"
    return r


def import_text(text: str) -> dict:
    rows, warn = parse(text)
    if not rows:
        return {"ok": False, "warnings": warn, "imported": 0}
    n = store.upsert_watched(rows)
    rated = sum(1 for r in rows if r["rating"] is not None)
    return {"ok": True, "imported": n, "rated": rated,
            "total_library": store.watched_count(), "warnings": warn}


# ── Fire-and-forget auto import ─────────────────────────
def watch_dir() -> Path:
    d = config.DATA / "imdb-drop"
    d.mkdir(parents=True, exist_ok=True)
    return d


def scan() -> dict:
    """Consume every new CSV in the drop directory.

    Once you have updated your ratings on IMDb, re-export and drop the file in
    here -- no button to press, the background prefetch sweeps it up.
    """
    d = watch_dir()
    done = config.DATA / "imdb-drop" / ".imported"
    seen = set(done.read_text().split()) if done.exists() else set()
    total, files = 0, []
    for f in sorted(d.glob("*.csv")):
        key = f"{f.name}:{f.stat().st_size}:{int(f.stat().st_mtime)}"
        if key in seen:
            continue
        try:
            r = import_any(f.read_text(encoding="utf-8", errors="replace"))
        except Exception as e:
            files.append(f"{f.name}: read failed, {type(e).__name__}")
            continue
        if r["ok"]:
            total += r["imported"]
            files.append(f"{f.name}: {r['imported']} entries"
                         + (" (watchlist)" if r.get("kind") == "watchlist" else ""))
            seen.add(key)
        else:
            files.append(f"{f.name}: {'; '.join(r['warnings'])}")
    done.write_text("\n".join(sorted(seen)))
    return {"imported": total, "files": files, "dir": str(d),
            "total_library": store.watched_count()}


# ── Backfill tmdb_id ────────────────────────────────────
def resolve_tmdb_ids(limit: int = 400, on_log=None) -> dict:
    """IMDb exports carry no tmdb_id, but taste-axis enrichment and the
    "how long since you watched it" gate both need one.

    Resolved through TMDB's /find by imdb_id. Results are cached, so each film
    is looked up exactly once.
    """
    log = on_log or (lambda s: None)
    from .tools import tmdb

    with store.connect() as con:
        rows = [dict(r) for r in con.execute(
            "SELECT imdb_id FROM watched WHERE tmdb_id IS NULL AND imdb_id LIKE 'tt%' "
            "ORDER BY rating DESC NULLS LAST LIMIT ?", (limit,))]
    if not rows:
        return {"resolved": 0, "pending": 0}

    done = 0
    for r in rows:
        iid = r["imdb_id"]
        try:
            res = tmdb._get(f"/find/{iid}", external_source="imdb_id")
        except Exception:
            continue
        hits = res.get("movie_results") or []
        if not hits:
            continue
        with store.connect() as con:
            con.execute("UPDATE watched SET tmdb_id=? WHERE imdb_id=?",
                        (hits[0]["id"], iid))
        done += 1
        if done % 25 == 0:
            log(f"  matched {done}/{len(rows)}")

    with store.connect() as con:
        pending = con.execute(
            "SELECT COUNT(*) c FROM watched WHERE tmdb_id IS NULL").fetchone()["c"]
    log(f"matched {done} films, {pending} still unmatched")
    return {"resolved": done, "pending": pending}
