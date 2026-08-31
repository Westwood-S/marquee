"""Fake external services for CI: a fake LLM plus a fake TMDB and web search.

With these, CI needs neither an API key nor the 28 GB of model weights, while
still exercising the real code path -- real HTTP, real SSE, the real tool loop.

The fake LLM is **scripted but stateful**: what it emits next depends on how
many tool results are already in the history and how many films it has pitched.
That is what makes "give me another one" actually give another one.
"""
from __future__ import annotations
import json
import os
import re
import time
import uuid

from fastapi import FastAPI, Request

app = FastAPI()

# A real model takes seconds per step. Without a delay the fake is so fast that
# transient UI states (the research log) flash past and the tests can't catch
# them. A little latency keeps them observable.
DELAY = float(os.environ.get("FAKE_LLM_DELAY_MS", "150")) / 1000

# Fake catalogue, deliberately varied along new/old and free/subscription so
# that ranking and policy can be verified
MOVIES = {
    1001: {"id": 1001, "title": "Aftersun", "release_date": "2022-10-21",
           "vote_average": 7.7, "vote_count": 2100,
           "overview": "父女在土耳其度假村的最后一个夏天。"},
    1002: {"id": 1002, "title": "Perfect Days", "release_date": "2023-12-25",
           "vote_average": 7.9, "vote_count": 1400,
           "overview": "东京公厕清洁工平山的日常。"},
    1003: {"id": 1003, "title": "Paterson", "release_date": "2016-12-28",
           "vote_average": 7.4, "vote_count": 3200,
           "overview": "公交司机每天写诗。"},
}
ORDER = [1002, 1001, 1003]     # the order the fake LLM pitches them in

PROVIDERS = {
    1002: {"flatrate": [{"provider_name": "Max"}, {"provider_name": "Netflix"}],
           "ads": [{"provider_name": "Tubi"}],
           "rent": [{"provider_name": "Apple TV"}]},
    1001: {"flatrate": [{"provider_name": "Apple TV+"}, {"provider_name": "Netflix"}]},
    1003: {"rent": [{"provider_name": "Apple TV"}]},
}


# ── Fake LLM (OpenAI-compatible) ───────────────────────
@app.get("/v1/models")
def models() -> dict:
    return {"object": "list", "data": [{"id": "fake", "object": "model"}]}


def _tc(name: str, args: dict) -> dict:
    return {"id": uuid.uuid4().hex[:8], "type": "function",
            "function": {"name": name, "arguments": json.dumps(args, ensure_ascii=False)}}


def _msg(content: str | None = None, tool_calls: list | None = None) -> dict:
    m: dict = {"role": "assistant", "content": content}
    if tool_calls:
        m["tool_calls"] = tool_calls
    return m


@app.post("/v1/chat/completions")
async def chat(req: Request) -> dict:
    import asyncio
    await asyncio.sleep(DELAY)
    body = await req.json()
    msgs = body.get("messages", [])
    tools = body.get("tools") or []
    names = {t["function"]["name"] for t in tools}
    has_tools = bool(tools)

    # Goal interview: two questions first, submit on the third turn -- this is
    # what makes the multi-turn path testable
    if "ask_next" in names or "submit_goal" in names:
        asked = sum(1 for m in msgs if m.get("role") == "assistant")
        if "ask_next" in names and asked < 2:
            return _resp(_msg(None, [_tc("ask_next", {
                "question": f"第 {asked + 1} 个问题：最近哪部片让你觉得没看够？",
                "why": "从具体的片切进去，比问抽象偏好有用"})]))
        return _resp(_msg(None, [_tc("submit_goal", {
            "goal": "想拓宽口味，别老看同一类",
            "restated": "定期看舒适区外的片，且能说出它们的差别",
            "steps": [
                {"name": "认清现在的舒适区", "what": "先看清自己反复回到什么",
                 "done_when": "能说出自己三条最强的偏好，并各举一个反例", "est_films": 5},
                {"name": "试探边界", "what": "每周一部明显在舒适区外的片",
                 "done_when": "看完 8 部舒适区外的片，且至少 2 部真的喜欢", "est_films": 8},
                {"name": "把边界变成日常", "what": "不再需要刻意挑",
                 "done_when": "连续一个月里过半是过去不会主动选的类型", "est_films": 12},
            ],
            "current_step": 2,
            "current_evidence": "记录里高分片高度集中在慢节奏欧洲片，说明第 1 步已完成",
            "tension_with_taste": "第 2 步开始就要故意违反口味轴，推他不适应的片，"
                                  "但必须说明这是刻意的",
        })]))

    # Follow-up vs. another film: decided by whether the last message looks like
    # a question
    if "route" in names:
        # Look only at what the user themselves wrote -- the prompt template
        # already contains question marks of its own.
        said = re.search(r"They now say:\n(.+?)\n\n",
                         msgs[-1].get("content") or "", re.S)
        line = said.group(1) if said else ""
        q = any(k in line for k in ("?", "？", "why", "did ", "who ", "how ",
                                    "为什么", "吗", "是谁", "怎么"))
        return _resp(_msg(None, [_tc("route", {
            "intent": "question" if q else "another",
            "why": "fake service: decided by question mark"})]))

    # Path progress reassessment
    if "submit_progress" in names:
        return _resp(_msg(None, [_tc("submit_progress", {
            "current_step": 2, "changed": False,
            "evidence": "没有新的观影记录，维持原判",
            "next_nudge": "继续推舒适区外但片长不超过 100 分钟的片"})]))

    # Taste-axis distillation
    if "submit_taste_axes" in names:
        return _resp(_msg(None, [_tc("submit_taste_axes", {
            "axes": [
                {"name": "情节需求度", "position": "低 —— 要状态不要事件",
                 "confidence": 0.8,
                 "evidence": ["Paterson 9 / 某爆米花片 3"],
                 "prediction": "会喜欢没有明确结局的片"},
                {"name": "对不讨喜主角的容忍度", "position": "高",
                 "confidence": 0.5,
                 "evidence": ["某片 8 / 某片 4"],
                 "prediction": "不需要主角讨人喜欢"},
            ],
            "contradictions": ["某部高分商业片放不进任何一条轴"],
            "blind_spots": ["对喜剧的态度完全没有数据"],
            "unknown_films": [],
        })]))

    # Holdout predictions
    if "submit_predictions" in names:
        last = msgs[-1]["content"]
        titles = re.findall(r'"title":\s*"([^"]+)"', last)
        return _resp(_msg(None, [_tc("submit_predictions", {
            "predictions": [{"title": t, "predicted": 8.5, "which_axis": "情节需求度"}
                            for t in titles]})]))

    # The call that arrives without tools is the write-up stage
    if not has_tools:
        n = sum(1 for m in msgs if m.get("role") == "assistant" and m.get("tool_calls")
                and any(t["function"]["name"] == "submit_recommendation"
                        for t in m["tool_calls"]))
        mid = ORDER[max(0, n - 1) % len(ORDER)]
        title = MOVIES[mid]["title"]
        return _resp(_msg(f"《{title}》。今晚是这部，因为你说的那件事正落在它的题眼上。\n\n"
                          f"这是假 LLM 的成稿，用于端到端验证。"))

    # How many tool results have come back this turn (since the last user message)
    last_user = max((i for i, m in enumerate(msgs) if m.get("role") == "user"), default=0)
    turn_tools = sum(1 for m in msgs[last_user:] if m.get("role") == "tool")
    submitted = sum(1 for m in msgs if m.get("role") == "assistant" and m.get("tool_calls")
                    and any(t["function"]["name"] == "submit_recommendation"
                            for t in m["tool_calls"]))

    # No submit_recommendation among the tools means this is the answer path:
    # look something up once, then reply
    if "submit_recommendation" not in names:
        if turn_tools == 0:
            return _resp(_msg(None, [_tc(
                "web_search", {"query": "fake service: background on this film"})]))
        return _resp(_msg("她父亲还在世 —— 片子里那份追忆是关于一次没能说出口的告别，"
                          "不是关于死亡。这是假 LLM 的回答，用于端到端验证。"))

    if turn_tools == 0:
        return _resp(_msg(None, [_tc("discover_movies", {"year_from": 2024, "min_votes": 50})]))
    if turn_tools == 1:
        return _resp(_msg(None, [_tc("query_my_history", {"limit": 20})]))

    mid = ORDER[submitted % len(ORDER)]
    if turn_tools == 2:
        return _resp(_msg(None, [_tc("where_to_watch", {"tmdb_id": mid})]))

    m = MOVIES[mid]
    return _resp(_msg(None, [_tc("submit_recommendation", {
        "tmdb_id": mid, "imdb_id": f"tt{mid:07d}",
        "title": m["title"], "year": int(m["release_date"][:4]),
        "is_rewatch": mid == 1003,
        "evidence": [f"你给《Paterson》打了 9 分，而《{m['title']}》共享同一个母题。",
                     "你说的那件事和这部片的核心冲突是同一个。"],
        "reservation": "它几乎没有情节，你可能四十分钟就走神。",
        "where": "Tubi（免费）" if mid == 1002 else "Netflix",
        "serves_step": 2,
        "step_rationale": "这部在你舒适区边缘 —— 慢，但用了你不熟悉的叙事结构。"
                          "这是第 2 步要的：故意的不适应。",
        "confidence": 0.55, "runtime_min": 94, "bail_at_minute": 20,
        "bail_signal": "如果到第 20 分钟你还觉得这只是个清洁工在扫厕所、"
                       "没感到重复里的裂缝，那就是我推错了，关掉别客气。",
    })]))


def _resp(message: dict) -> dict:
    return {"id": "chatcmpl-fake", "object": "chat.completion", "created": int(time.time()),
            "model": "fake", "choices": [{"index": 0, "message": message,
                                          "finish_reason": "tool_calls" if message.get("tool_calls") else "stop"}],
            "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2}}


# ── Fake TMDB ──────────────────────────────────────────
def _authed(req: Request) -> bool:
    """Accepts only fixed fake credentials, so the verification-failure path is
    testable too."""
    tok = req.headers.get("authorization", "").removeprefix("Bearer ").strip()
    return tok == "eyJ-fake-valid-token-for-tests" or req.query_params.get("api_key") == "a" * 32


@app.get("/3/configuration")
def tmdb_config(req: Request):
    if not _authed(req):
        return _json({"status_message": "Invalid API key"}, 401)
    return {"images": {"base_url": "http://fake/"}}


@app.get("/3/discover/movie")
def tmdb_discover(req: Request):
    if not _authed(req):
        return _json({}, 401)
    return {"results": list(MOVIES.values())}


@app.get("/3/search/movie")
def tmdb_search(req: Request):
    return {"results": list(MOVIES.values())}


@app.get("/3/movie/{mid}/watch/providers")
def tmdb_providers(mid: int):
    return {"results": {"US": {**PROVIDERS.get(mid, {}), "link": "https://fake/watch"}}}


@app.get("/3/movie/{mid}")
def tmdb_movie(mid: int):
    # The real TMDB answers 404 for an id that doesn't exist, and so must this
    # fake -- the difference between "no such id" and "could not ask" is the only
    # thing that identifies an invented id.
    if mid not in MOVIES:
        return _json({"status_message": "The resource you requested could not be found."}, 404)
    m = MOVIES[mid]
    return {**m, "runtime": 124, "genres": [{"name": "Drama"}],
            "credits": {"crew": [{"job": "Director", "name": "Fake Director"}], "cast": []},
            "keywords": {"keywords": [{"name": "routine"}]},
            "external_ids": {"imdb_id": f"tt{mid}"}}


# ── Fake DuckDuckGo: the default search backend, never hit for real in tests ─
@app.post("/ddg")
async def ddg(req: Request):
    """Parse the form body by hand -- fastapi's Form would drag in a
    python-multipart dependency."""
    from urllib.parse import parse_qs
    from fastapi.responses import HTMLResponse
    q = parse_qs((await req.body()).decode()).get("q", [""])[0]
    return HTMLResponse(
        '<div class="result">'
        '<a class="result__a" href="//duckduckgo.com/l/?uddg=https%3A%2F%2Ffake%2Fddg">'
        f'fake result for {q}</a>'
        '<a class="result__snippet">From the fake DuckDuckGo, for tests.</a></div>')


def _json(payload: dict, code: int):
    from fastapi.responses import JSONResponse
    return JSONResponse(payload, code)
