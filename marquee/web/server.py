"""Local web service: guided setup plus chat. Binds to 127.0.0.1 only."""
from __future__ import annotations
import json
import queue
import threading
from pathlib import Path
from typing import Any

import httpx
from fastapi import FastAPI, Request
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse

from .. import config, prefetch, store
from ..session import SESSIONS
from ..tools import gcal
from . import env

STATIC = Path(__file__).parent / "static"
app = FastAPI(title="Marquee")

# Background job state, for things the UI has to poll (OAuth and friends)
_JOBS: dict[str, dict] = {}
_LOCK = threading.Lock()


def _job(name: str, **kw) -> None:
    with _LOCK:
        _JOBS.setdefault(name, {}).update(kw)


# ── Pages ───────────────────────────────────────────────
@app.get("/")
def index() -> FileResponse:
    return FileResponse(STATIC / "index.html")


# ── Setup wizard state ──────────────────────────────────
def _model_ok() -> tuple[bool, str]:
    """Return a status code rather than a message. The UI is bilingual, so the
    wording is the front end's job."""
    if not config.MODEL:
        return False, "no_path"
    if not Path(config.MODEL).exists():
        return False, "bad_path"
    try:
        httpx.get(config.BASE_URL.rstrip("/") + "/models", timeout=2)
        return True, "connected"
    except Exception:
        return False, "no_server"


@app.get("/api/status")
def status() -> dict:
    ok, code = _model_ok()
    return {
        "steps": {
            "model":  {"done": ok, "code": code, "required": True},
            "tmdb":   {"done": bool(config.TMDB_TOKEN), "required": True},
            "imdb":   {"done": store.watched_count() > 0, "required": False},
            "google": {"done": (config.TOKENS_DIR / "google.json").exists(),
                       "configured": bool(config.GOOGLE_CREDENTIALS_FILE
                                          and Path(config.GOOGLE_CREDENTIALS_FILE).exists()),
                       "deps": gcal.deps_ok(),
                       # The result of the last calendar read. An app in
                       # "Testing" status expires after 7 days, and if that goes
                       # quiet silently, all the user notices is that the
                       # recommendations suddenly got worse.
                       **{k: v for k, v in gcal.health().items()
                          if k in ("available", "expired", "hint")},
                       "required": False},
        },
        "library": store.watched_count(),
        "watchlist": store.watchlist_count(),
        "model_path": config.MODEL,
        "region": config.REGION,
    }


@app.post("/api/config")
async def set_config(req: Request) -> dict:
    body = await req.json()
    allowed = {"TMDB_TOKEN", "GOOGLE_CREDENTIALS_FILE",
               "MARQUEE_MODEL", "MARQUEE_REGION"}
    for k, v in body.items():
        if k in allowed and v:
            env.write(k, str(v).strip())
    return {"ok": True}


# ── Verify credentials on the spot, so the user knows immediately ──────
@app.post("/api/verify/tmdb")
async def verify_tmdb(req: Request) -> dict:
    from ..tools import tmdb
    token = (await req.json()).get("token", "")
    ok, code = tmdb.verify_token(token)
    if ok:
        env.write("TMDB_TOKEN", token.strip())
    return {"ok": ok, "code": code}


# ── Google: install dependencies, then loopback OAuth ──────────────────
def _google_run() -> None:
    """Two stages: install the [google] extra, then open a browser to
    authorize. Both stages have to be visible in the UI."""
    from ..tools import gcal
    try:
        if not gcal.deps_ok():
            _job("google", stage="deps")
            gcal.install_deps()
        _job("google", stage="auth")
        gcal._creds()                # opens a browser and completes the flow
        _job("google", status="ok", stage="done")
    except Exception as e:
        # Include the type: str(e) is empty for plenty of exceptions, and an
        # empty string tells the user nothing.
        _job("google", status="error", error=f"{type(e).__name__}: {e}".strip())


def _google_start() -> dict:
    """Don't start a second run while one is in flight -- that pops a second
    authorization window."""
    stage = "deps" if not gcal.deps_ok() else "auth"
    with _LOCK:
        if _JOBS.get("google", {}).get("status") == "pending":
            return {"started": False, "stage": _JOBS["google"].get("stage", stage)}
        _JOBS["google"] = {"status": "pending", "stage": stage}
    threading.Thread(target=_google_run, daemon=True).start()
    return {"started": True, "stage": stage}


@app.post("/api/auth/google/start")
def google_start() -> JSONResponse:
    if not (config.GOOGLE_CREDENTIALS_FILE and Path(config.GOOGLE_CREDENTIALS_FILE).exists()):
        return JSONResponse({"error": "Upload the OAuth client JSON first"}, 400)
    return JSONResponse(_google_start())


def _bad_client_json(doc) -> str | None:
    """Is this JSON usable? Returns the reason if not.

    Step 6 of the wizard warns that the application type must be Desktop app,
    but the code used to accept whatever arrived. A file created as a Web
    application has `web` at the top level instead of `installed`, and that only
    blew up at the moment of authorization. The check moved up to the moment the
    file is dropped in.
    """
    if not isinstance(doc, dict):
        return "This isn't an OAuth client file (the top level should be an object)"
    if "web" in doc:
        return ("This is a 'Web application' client and the callback will fail. "
                "Go back to Cloud Console, create a new OAuth client ID with "
                "application type 'Desktop app', and download that instead.")
    node = doc.get("installed")
    if not isinstance(node, dict):
        return ("No `installed` field -- this doesn't look like an OAuth desktop "
                "client. Make sure you downloaded the file from the download "
                "button next to Credentials -> OAuth client ID.")
    if missing := [k for k in ("client_id", "client_secret") if not node.get(k)]:
        return f"The client file is missing {', '.join(missing)}. Download it again."
    return None


@app.post("/api/upload/google-credentials")
async def upload_google(req: Request) -> JSONResponse:
    raw = await req.body()
    try:
        doc = json.loads(raw)
    except Exception:
        return JSONResponse({"error": "Not valid JSON"}, 400)
    if bad := _bad_client_json(doc):
        # Caught here, or it only surfaces after installing dependencies and
        # opening a browser, as "ValueError: Client secrets is not in the
        # correct format"
        return JSONResponse({"error": bad}, 400)
    config.ensure_dirs()
    p = config.DATA / "google_credentials.json"
    p.write_bytes(raw)
    p.chmod(0o600)
    env.write("GOOGLE_CREDENTIALS_FILE", str(p))
    # Keep going straight from the drop: install, then authorize. No reason to
    # make the user click again.
    return JSONResponse({"ok": True, **_google_start()})


@app.get("/api/job/{name}")
def job(name: str) -> dict:
    with _LOCK:
        return _JOBS.get(name, {"status": "idle"})


# ── Data sync ───────────────────────────────────────────
@app.post("/api/sync")
def sync() -> dict:
    prefetch.start()
    return {"started": True}


@app.get("/api/sync/status")
def sync_status() -> dict:
    return prefetch.status()


# ── Chat: SSE streaming, emitting tool calls live ──────────────────────
def _rewind(sess, mid: str) -> bool:
    """Rewind the session to just before a given message was sent -- the
    precondition for regenerating that turn.

    Dropping the visible entries is not enough: that turn's exchange in the
    model history, the films pitched, and the turn counter all have to go back
    too. Otherwise the model sees its own previous answer and the regeneration
    is just a copy of it.
    """
    for i, item in enumerate(sess.transcript):
        if item.get("k") != "me" or item.get("mid") != mid:
            continue
        at = item.get("at")
        if not at:
            return False                 # an older session saved before this
                                         # version, with no checkpoint
        del sess.transcript[i + 1:]
        del sess.msgs[at["msgs"]:]
        del sess.recs[at["recs"]:]
        sess.turns = at["turns"]
        return True
    return False


def _mark_turns(sess) -> bool:
    """Backfill the two things a replay needs -- a mid and a checkpoint -- onto
    conversations saved before this version.

    Checkpoints can be recovered from the model history: every turn opens with a
    user message starting with the person's own words, whereas the prods
    injected mid-loop ("You did not call…", "Research stops here…") do not.
    Match them in order, and only accept if every one lines up. If any fails,
    abandon the whole thing: better to offer no replay button than to cut in the
    wrong place and leave a dangling tool_call in the history, which makes the
    next request a straight 400.
    """
    mes = [t for t in sess.transcript if t.get("k") == "me"]
    if not mes or all(t.get("mid") and t.get("at") for t in mes):
        return False

    bounds: list[int] = []
    pos = 0
    for t in mes:
        text = t.get("text") or ""
        if not text:
            return False
        j = next((k for k in range(pos, len(sess.msgs))
                  if sess.msgs[k].get("role") == "user"
                  and str(sess.msgs[k].get("content") or "").startswith(text)), -1)
        if j < 0:
            return False
        bounds.append(j)
        pos = j + 1

    n = done = 0                 # `done`: films handed over so far. turns and
                                 # recs are incremented together.
    for i, item in enumerate(sess.transcript):
        if item.get("k") == "rec":
            if not (item.get("rec") or {}).get("error"):
                done += 1
        elif item.get("k") == "me":
            item.setdefault("mid", f"old-{i}")
            item.setdefault("at", {"msgs": bounds[n], "recs": done, "turns": done})
            n += 1
    return True


@app.post("/api/chat")
async def chat(req: Request) -> StreamingResponse:
    body = await req.json()
    text = (body.get("text") or "").strip()
    sess = SESSIONS.get(body.get("session_id"))
    mid = str(body.get("mid") or "")

    q: queue.Queue = queue.Queue()

    stale = False
    if body.get("regen"):
        stale = not _rewind(sess, mid)
    else:
        # Checkpoint: what the session looked like before this message was
        # sent. A regeneration rewinds to exactly here.
        sess.transcript.append({"k": "me", "text": text, "mid": mid,
                                "at": {"msgs": len(sess.msgs),
                                       "recs": len(sess.recs),
                                       "turns": sess.turns}})

    def work() -> None:
        from .. import agent
        try:
            r = agent.reply(
                text, session=sess,
                on_step=lambda n, a: q.put({"type": "step", "tool": n, "args": a}),
                # Push each step's **result** to the UI too: they should be able
                # to see what the pick was based on.
                on_result=lambda e: q.put({"type": "result", **e}))
            if r["kind"] == "answer":
                # A follow-up about this film, not a request for another one --
                # answer it and pitch nothing.
                say = {"k": "say", "text": r.get("text", ""),
                       "error": r.get("error", ""), "_trace": r.get("_trace", [])}
                sess.transcript.append(say)
                q.put({"type": "answer", **say, "session_id": sess.id})
                return
            rec = r["rec"]
            sess.transcript.append({"k": "rec", "rec": rec})
            q.put({"type": "done", "rec": rec, "session_id": sess.id,
                   "turn": sess.turns})
        except Exception as e:
            q.put({"type": "error", "message": f"{type(e).__name__}: {e}"})
        finally:
            sess.save()                  # a page refresh has to come back intact
            store.prune_sessions()
            q.put(None)                  # must be in finally: there is an early
                                         # return above

    if stale:
        q.put({"type": "error", "code": "regen_stale",
               "message": "That message is no longer part of this session, "
                          "so it cannot be replayed"})
        q.put(None)
    else:
        threading.Thread(target=work, daemon=True).start()

    def stream():
        while True:
            item = q.get()
            if item is None:
                break
            yield f"data: {json.dumps(item, ensure_ascii=False, default=str)}\n\n"

    return StreamingResponse(stream(), media_type="text/event-stream",
                             headers={"Cache-Control": "no-cache",
                                      "X-Accel-Buffering": "no"})


@app.post("/api/reject")
async def reject(req: Request) -> dict:
    """Turn down the current film: drop it for this session and record it in
    feedback.md."""
    body = await req.json()
    sess = SESSIONS.get(body.get("session_id"))
    note = (body.get("note") or "").strip()
    r = sess.reject_last(note)
    sess.save()
    if r:
        # Persist it -- don't leave this only in the in-process session
        store.mark_verdict(r.get("tmdb_id", 0), "rejected", note)
        if note:
            store.append_feedback(r.get("title") or "(unknown)", note)
    return {"ok": True, "rejected": [x.get("title") for x in sess.rejected]}


@app.get("/api/session/{sid}")
def session_get(sid: str) -> dict:
    """Fetch this conversation back intact after a page refresh."""
    if not store.load_session(sid):
        return {"found": False}
    sess = SESSIONS.get(sid)          # the hot in-memory copy, restored from the
                                      # database if there isn't one
    if _mark_turns(sess):             # backfill checkpoints onto older sessions so
                                      # every message becomes replayable
        sess.save()
    return {"found": True, "id": sid, "turns": sess.turns,
            "transcript": sess.transcript}


@app.post("/api/session/reset")
async def session_reset(req: Request) -> dict:
    body = await req.json()
    if sid := body.get("session_id"):
        SESSIONS.drop(sid)
    return {"ok": True}


# ── Direct IMDb import (no third party involved) ───────────────────────
@app.post("/api/imdb/import")
async def imdb_import(req: Request) -> dict:
    from .. import imdb
    raw = (await req.body()).decode("utf-8", errors="replace")
    r = imdb.import_any(raw)          # ratings or watchlist is decided by content,
                                      # not by asking the user
    if r["ok"] and r.get("kind") != "watchlist":
        threading.Thread(target=imdb.resolve_tmdb_ids, daemon=True).start()
    return r


@app.get("/api/imdb/dropdir")
def imdb_dropdir() -> dict:
    from .. import imdb
    return {"dir": str(imdb.watch_dir()), "library": store.watched_count()}


# ── Goal interview (multi-turn) ────────────────────────
@app.get("/api/goal")
def goal_get() -> dict:
    from .. import goal
    g = goal.load_json()
    return {"has": goal.has_goal(), "markdown": goal.load(),
            "goal": g.get("goal", ""), "restated": g.get("restated", ""),
            "current_step": g.get("current_step", 0),
            "steps": [{"name": s.get("name", ""), "what": s.get("what", ""),
                       "done_when": s.get("done_when", ""),
                       "est_films": s.get("est_films")}
                      for s in g.get("steps", [])],
            "evidence": g.get("current_evidence", ""),
            "tension": g.get("tension_with_taste", ""),
            # Once hand-edited, the program stops rewriting the prose -- the UI
            # needs to say so plainly
            "user_edited": bool(g.get("_user_edited")),
            "created_at": g.get("_created_at", ""),
            "edited_at": g.get("_edited_at", ""),
            "reassessed_at": g.get("_reassessed_at", ""),
            "brief": goal.current_step_brief()}


def _goal_result(r: dict) -> JSONResponse:
    """goal.* reports failures as codes; as ever, the wording is left to the
    front end to translate."""
    return JSONResponse(r, 400 if "error" in r else 200)


@app.post("/api/goal/markdown")
async def goal_markdown(req: Request) -> JSONResponse:
    """Their own edited text. Once saved, the file belongs to them and the
    program stops regenerating it."""
    from .. import goal
    body = await req.json()
    return _goal_result(goal.save_markdown(body.get("text") or ""))


@app.post("/api/goal/step")
async def goal_step(req: Request) -> JSONResponse:
    """Move the current step by hand. Background reassessment adjusts it, but
    the final say should be theirs."""
    from .. import goal
    body = await req.json()
    try:
        i = int(body.get("step"))
    except (TypeError, ValueError):
        return JSONResponse({"error": "Step is not a number", "code": "bad_step"}, 400)
    return _goal_result(goal.set_current_step(i))


@app.post("/api/goal/revert")
def goal_revert() -> JSONResponse:
    from .. import goal
    return _goal_result(goal.revert_to_generated())


@app.post("/api/interview")
async def interview(req: Request) -> dict:
    """One interview turn. The front end sends the full history back, so this
    stays stateless."""
    from .. import goal
    body = await req.json()
    hist = [m for m in body.get("history", [])
            if m.get("role") in ("user", "assistant") and m.get("content")]
    try:
        return goal.turn(hist)
    except Exception as e:
        return {"error": f"{type(e).__name__}: {e}"}


@app.post("/api/goal/reassess")
def goal_reassess() -> dict:
    from .. import goal
    return goal.reassess()


# ── Taste axes ──────────────────────────────────────────
@app.get("/api/taste")
def taste_get() -> dict:
    from .. import taste
    md = taste.load()
    j = taste.load_json()
    return {"has": bool(md), "markdown": md,
            "axes": [{"name": a["name"], "position": a["position"],
                      "confidence": a.get("confidence", 0)}
                     for a in j.get("axes", [])],
            "rated": j.get("_rated_count", 0),
            "generated_at": j.get("_generated_at", "")}


@app.post("/api/taste/distill")
def taste_distill() -> dict:
    from .. import taste
    _job("taste", status="running")

    def run() -> None:
        try:
            r = taste.distill()
            _job("taste", status="error" if "error" in r else "ok",
                 error=r.get("error"), result=len(r.get("axes", [])))
        except Exception as e:
            _job("taste", status="error", error=f"{type(e).__name__}: {e}")

    threading.Thread(target=run, daemon=True).start()
    return {"started": True}


@app.post("/api/taste/validate")
def taste_validate() -> dict:
    from .. import taste
    return taste.validate()


@app.post("/api/feedback")
async def feedback(req: Request) -> dict:
    body = await req.json()
    p = store.append_feedback(body.get("title") or "(unknown)",
                              body.get("note") or "")
    return {"ok": True, "path": str(p)}


def serve(host: str = "127.0.0.1", port: int = 7654, open_browser: bool = True,
          reload: bool | None = None) -> None:
    """Hot reload is on by default, so editing Python needs no manual restart.

    Only the marquee/ package directory is watched. Watching the whole working
    directory means every SQLite write under data/ triggers a restart, and the
    conversation never gets anywhere.
    Static files being outside the watch is fine: index.html is read fresh on
    every request, so a browser refresh is enough.
    """
    import os
    import uvicorn
    if reload is None:
        reload = os.environ.get("MARQUEE_RELOAD", "1").lower() not in ("0", "false", "no")
    if open_browser:
        threading.Timer(1.0, lambda: __import__("webbrowser").open(f"http://{host}:{port}")).start()
    if not reload:
        uvicorn.run(app, host=host, port=port, log_level="warning")
        return
    uvicorn.run("marquee.web.server:app", host=host, port=port, log_level="warning",
                reload=True, reload_dirs=[str(Path(__file__).resolve().parent.parent)])
