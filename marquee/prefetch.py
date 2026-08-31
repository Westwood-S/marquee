"""Background warm-up: by the time a conversation starts, the data should
already be there rather than being fetched on demand.

Strategy: kick off background threads at process start. Sources are independent
of each other, so one failure doesn't take the rest down. Results land in the
SQLite cache, where tool calls hit them directly.
"""
from __future__ import annotations
import threading
import time
from concurrent.futures import ThreadPoolExecutor

from . import store

_STATE: dict[str, dict] = {}
_LOCK = threading.Lock()


def _mark(name: str, **kw) -> None:
    with _LOCK:
        _STATE.setdefault(name, {}).update(kw)


def _run(name: str, fn) -> None:
    _mark(name, status="running", started=time.time())
    try:
        result = fn()
        _mark(name, status="ok", result=result, done=time.time())
    except Exception as e:
        _mark(name, status="error", error=f"{type(e).__name__}: {e}", done=time.time())


def _tasks() -> dict:
    from . import imdb
    from .tools import gcal

    def imdb_job():
        r = imdb.scan()
        if r["imported"]:
            imdb.resolve_tmdb_ids()
        return (f"{r['imported']} new entries ({r['total_library']} in library)"
                if r["imported"] else
                f"no new files ({r['total_library']} in library)")

    def gcal_job():
        d = gcal.recent_events(days=14)
        return (f"{len(d.get('events', []))} events" if d.get("available")
                else d.get("hint", ""))

    def memory_job():
        from . import memory
        r = memory.maybe_distill()
        if r.get("skipped"):
            return (f"waiting for {memory.MIN_NEW} new utterances before "
                    f"distilling ({r['pending']} so far)")
        return r.get("error") or f"{r['said']} utterances -> memory.md"

    def progress_job():
        from . import goal
        if not goal.has_goal():
            return "no goal set"
        r = goal.reassess()
        if "error" in r:
            return r["error"]
        return (f"step {r['current_step']}"
                + (" (changed)" if r.get("changed") else " (unchanged)"))

    return {"imdb": imdb_job, "calendar": gcal_job,
            "memory": memory_job, "progress": progress_job}


def start() -> threading.Thread:
    """Non-blocking. Returns the threads, in case you want to join them."""
    def go():
        with ThreadPoolExecutor(max_workers=5) as ex:
            for name, fn in _tasks().items():
                ex.submit(_run, name, fn)

    t = threading.Thread(target=go, daemon=True, name="marquee-prefetch")
    t.start()
    return t


def status() -> dict:
    with _LOCK:
        return {k: dict(v) for k, v in _STATE.items()}


def wait(timeout: float = 30) -> dict:
    """For when you need everything warm before starting a conversation."""
    deadline = time.time() + timeout
    while time.time() < deadline:
        s = status()
        if s and all(v.get("status") in ("ok", "error") for v in s.values()):
            return s
        time.sleep(0.2)
    return status()
