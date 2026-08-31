"""The parts that need no browser: ranking policy, session logic, persistence.
Maps onto FEATURES.md."""
from __future__ import annotations
import json
import os
from pathlib import Path

import pytest


@pytest.fixture(autouse=True)
def isolate(tmp_path, monkeypatch):
    monkeypatch.setenv("MARQUEE_ROOT", str(tmp_path))
    monkeypatch.setenv("MARQUEE_DATA", str(tmp_path / "data"))
    import importlib
    from marquee import config, store
    importlib.reload(config); importlib.reload(store)
    yield


# ── S07: TMDB accepts either kind of key ───────────────
def test_s07_tmdb_accepts_both_key_kinds():
    from marquee.tools.tmdb import _auth
    h, p = _auth("eyJhbGciOiJIUzI1NiJ9." + "x" * 80)
    assert "Authorization" in h and p == {}, "a long v4 token goes in a Bearer header"
    h, p = _auth("a" * 32)
    assert p == {"api_key": "a" * 32} and "Authorization" not in h, \
        "a short v3 key goes in the query string"


# ── D01/D02/D03: streaming priority ────────────────────
def _rank(data, monkeypatch):
    from marquee import config
    from marquee.tools import tmdb
    monkeypatch.setattr(tmdb, "_get", lambda p, **k: {"results": {"US": data}})
    monkeypatch.setattr(config, "REGION", "US")
    return tmdb.where_to_watch(1)


def test_d01_free_beats_every_subscription(monkeypatch):
    r = _rank({"flatrate": [{"provider_name": "Netflix"}],
               "ads": [{"provider_name": "Tubi"}]}, monkeypatch)
    assert r["best"]["provider"] == "Tubi", "free must outrank Netflix"
    assert r["best"]["type"] == "ads"


def test_d01_subscription_order(monkeypatch):
    r = _rank({"flatrate": [{"provider_name": "Max"},
                            {"provider_name": "Apple TV+"},
                            {"provider_name": "Netflix"}]}, monkeypatch)
    assert [o["provider"] for o in r["options"]] == ["Netflix", "Apple TV+", "Max"]


def test_d01_flatrate_beats_rent(monkeypatch):
    r = _rank({"rent": [{"provider_name": "Apple TV"}],
               "flatrate": [{"provider_name": "Max"}]}, monkeypatch)
    assert r["best"]["provider"] == "Max", \
        "if a subscription covers it, don't make them pay to rent"


def test_d02_dedupe_keeps_best(monkeypatch):
    r = _rank({"flatrate": [{"provider_name": "Netflix"}],
               "rent": [{"provider_name": "Netflix"}]}, monkeypatch)
    names = [o["provider"] for o in r["options"]]
    assert names.count("Netflix") == 1
    assert r["options"][0]["type"] == "flatrate"


def test_d03_no_providers_does_not_crash(monkeypatch):
    r = _rank({}, monkeypatch)
    assert r["best"] is None and r["options"] == []
    assert "JustWatch" in r["attribution"], "C07: the attribution is always present"


# ── D06: the rewatch gate for older films ──────────────
def test_d06_years_since_watched():
    from datetime import datetime, timedelta, timezone
    from marquee import store
    long_ago = (datetime.now(timezone.utc) - timedelta(days=365 * 5)).isoformat()
    store.upsert_watched([{"imdb_id": "tt1", "tmdb_id": 1, "title": "X", "year": 2016,
                           "rating": 9, "watched_at": long_ago, "source": "t"}])
    assert 4.8 < store.years_since_watched(1) < 5.2
    assert store.years_since_watched(999) is None, "never watched -> None"


# ── P03/P04: the feedback loop ─────────────────────────
def test_p03_p04_feedback_roundtrip():
    from marquee import store
    assert store.load_feedback() == ""
    store.append_feedback("Perfect Days", "too mainstream")
    back = store.load_feedback()
    assert "Perfect Days" in back and "too mainstream" in back
    store.append_feedback("Aftersun", "too bleak")
    back = store.load_feedback()
    assert "too mainstream" in back and "too bleak" in back, \
        "earlier feedback must not be overwritten"


def test_p04_feedback_reaches_context():
    from marquee import agent, store
    store.append_feedback("Perfect Days", "too mainstream")
    msgs = agent.build_context("went to the coast today")
    assert "too mainstream" in msgs[0]["content"], \
        "feedback has to reach the system prompt"


# ── P05: caching ───────────────────────────────────────
def test_p05_cache_hit_avoids_refetch(monkeypatch):
    from marquee.tools import tmdb
    calls = []
    def fake(url, **kw):
        calls.append(url)
        class R:
            status_code = 200
            def raise_for_status(self): pass
            def json(self): return {"results": []}
        return R()
    monkeypatch.setattr(tmdb.config, "TMDB_TOKEN", "a" * 32)
    import httpx
    monkeypatch.setattr(httpx.Client, "get", lambda self, u, **k: fake(u, **k))
    tmdb._get("/discover/movie", x=1)
    tmdb._get("/discover/movie", x=1)
    assert len(calls) == 1, "the second identical request should hit the cache"


# ── M01/M03/M04/M06: sessions ──────────────────────────
def test_m03_m04_rejected_becomes_constraint():
    from marquee.session import Session
    s = Session()
    s.recs.append({"title": "Perfect Days", "tmdb_id": 1002})
    s.reject_last("too mainstream")
    line = s.rejected_line()
    assert "Perfect Days" in line and "too mainstream" in line
    s.recs.append({"title": "Aftersun", "tmdb_id": 1001})
    s.reject_last("too bleak")
    line = s.rejected_line()
    assert "Perfect Days" in line and "Aftersun" in line, \
        "constraints accumulate rather than keeping only the last one"


def test_m01_session_reuses_history():
    from marquee.session import Session
    s = Session()
    assert not s.started
    s.msgs = [{"role": "system", "content": "x"}, {"role": "user", "content": "y"}]
    assert s.started, "with history it should continue rather than rebuild context"


def test_m13_rewind_takes_the_session_back_before_that_line():
    """A replay is not "send it again": the model history, the films pitched and
    the turn count all have to go back together, or the model sees its own
    previous answer and the replay is a copy of it."""
    from marquee.session import Session
    from marquee.web.server import _rewind

    s = Session()
    s.msgs = [{"role": "system", "content": "x"}]
    s.transcript.append({"k": "me", "text": "first message", "mid": "a",
                         "at": {"msgs": 1, "recs": 0, "turns": 0}})
    s.msgs += [{"role": "user", "content": "first message"},
               {"role": "assistant", "content": "A"}]
    s.recs.append({"title": "A"}); s.turns = 1
    s.transcript.append({"k": "rec", "rec": {"title": "A"}})
    s.transcript.append({"k": "me", "text": "second message", "mid": "b",
                         "at": {"msgs": 3, "recs": 1, "turns": 1}})
    s.msgs += [{"role": "user", "content": "second message"},
               {"role": "assistant", "content": "B"}]
    s.recs.append({"title": "B"}); s.turns = 2
    s.transcript.append({"k": "rec", "rec": {"title": "B"}})

    assert _rewind(s, "b")
    assert len(s.msgs) == 3 and s.msgs[-1]["content"] == "A", \
        "the second turn's exchange must vanish from the history"
    assert [r["title"] for r in s.recs] == ["A"], \
        "the film pitched in the second turn must no longer count"
    assert s.turns == 1
    assert [t["k"] for t in s.transcript] == ["me", "rec", "me"], \
        "the message itself stays"


def test_m13b_rewind_refuses_what_it_cannot_undo():
    """An unrecognized mid, or an older session saved before this version with
    no checkpoint: better to fail and let the UI say so than to pretend the
    rewind happened, which silently repeats an entire turn."""
    from marquee.session import Session
    from marquee.web.server import _rewind

    s = Session()
    s.transcript.append({"k": "me", "text": "old session", "mid": "old"})  # no `at`
    assert not _rewind(s, "old")
    assert not _rewind(s, "no such mid")
    assert len(s.transcript) == 1, "if it cannot rewind, it changes nothing"


def test_m13c_old_sessions_get_their_marks_back():
    """Conversations saved before this version carry no checkpoints. The
    boundaries can be recovered from the model history: every turn opens with a
    user message starting with the person's own words, whereas the prods
    injected mid-loop do not."""
    from marquee.session import Session
    from marquee.web.server import _mark_turns, _rewind

    s = Session()
    s.msgs = [
        {"role": "system", "content": "…"},
        {"role": "user", "content": "so hot this summer"},          # 1: first turn
        {"role": "assistant", "content": "", "tool_calls": [{"id": "a"}]},
        {"role": "tool", "tool_call_id": "a", "content": "{}"},
        # a prod, not a new turn:
        {"role": "user", "content": "You did not call submit_recommendation…"},
        {"role": "assistant", "content": "first film"},
        {"role": "user",
         "content": "I don't watch shallow films\n\n(Already turned down: …)"},  # 6
        {"role": "assistant", "content": "second film"},
    ]
    s.transcript = [
        {"k": "me", "text": "so hot this summer"},
        {"k": "rec", "rec": {"title": "first film"}},
        {"k": "me", "text": "I don't watch shallow films"},
        {"k": "rec", "rec": {"title": "second film"}},
    ]
    s.recs = [{"title": "first film"}, {"title": "second film"}]; s.turns = 2

    assert _mark_turns(s)
    marks = [t["at"] for t in s.transcript if t["k"] == "me"]
    assert [m["msgs"] for m in marks] == [1, 6], \
        "a prod was mistaken for the start of a new turn"
    assert [m["turns"] for m in marks] == [0, 1]
    assert not _mark_turns(s), "once backfilled, leave it alone"

    mid = [t["mid"] for t in s.transcript if t["k"] == "me"][1]
    assert _rewind(s, mid)
    assert s.msgs[-1]["content"] == "first film", \
        "the second turn's exchange must vanish from the history"


def test_m13d_marks_are_refused_when_the_history_does_not_line_up():
    """If anything fails to line up, abandon the whole thing -- cutting in the
    wrong place leaves a dangling tool_call in the history and makes the next
    request a straight 400. Better to offer no replay button at all."""
    from marquee.session import Session
    from marquee.web.server import _mark_turns

    s = Session()
    s.msgs = [{"role": "system", "content": "…"},
              {"role": "user", "content": "so hot this summer"}]
    s.transcript = [{"k": "me", "text": "so hot this summer"},
                    {"k": "me", "text": "not present in the history"}]
    assert not _mark_turns(s)
    assert not any(t.get("at") for t in s.transcript), \
        "if it cannot recognize them, it writes nothing"


def test_m06_no_dangling_tool_call_after_submit():
    """A dangling tool_call makes the next request a straight 400 -- the easiest
    trap to fall into in a multi-turn loop."""
    src = Path("marquee/agent.py").read_text()
    i = src.index('if name == "submit_recommendation":')
    block = src[i:src.index("out = _call_tool(name, args)", i)]
    assert '"role": "tool", "tool_call_id": tc.id' in block, \
        "a tool result message is mandatory after submit"


# ── D07: the tool budget ───────────────────────────────
def test_d07_tool_budget_exists():
    from marquee import agent
    assert agent.TOOL_BUDGET < agent.MAX_TURNS
    src = Path("marquee/agent.py").read_text()
    assert "submit_only" in src, \
        "over budget, the tool set narrows to submit alone"


# ── D08: a failing tool does not abort the loop ────────
def test_d08_tool_error_is_fed_back():
    from marquee import agent
    out = agent._call_tool("does_not_exist", {})
    assert "error" in out, \
        "an unknown tool returns an error to the model rather than raising"
    out = agent._call_tool("movie_details", {"tmdb_id": "not a number"})
    assert "error" in out, "an exception inside a tool becomes an error string too"


# ── D05: the taste snapshot ────────────────────────────
def test_d05_taste_snapshot_splits_loved_and_disliked():
    from marquee import store
    store.upsert_watched([
        {"imdb_id": "tt1", "tmdb_id": 1, "title": "Loved", "year": 2020, "rating": 9,
         "watched_at": "2024-01-01T00:00:00Z", "source": "t"},
        {"imdb_id": "tt2", "tmdb_id": 2, "title": "Hated", "year": 2021, "rating": 3,
         "watched_at": "2024-02-01T00:00:00Z", "source": "t"},
    ])
    snap = store.taste_snapshot()
    assert [m["title"] for m in snap["loved"]] == ["Loved"]
    assert [m["title"] for m in snap["disliked"]] == ["Hated"]
    assert snap["total"] == 2
    assert snap["recent"][0]["title"] == "Hated", "recent is newest first"


# ── P02: token file permissions ────────────────────────
def test_p02_token_file_is_owner_only():
    """The write has to be atomic: temp file first, then os.replace. Otherwise
    concurrent refreshes can leave half-written JSON behind, and the file exists
    as 0644 for a moment."""
    import json
    from marquee import config
    from marquee.tools import gcal

    class _Creds:
        def to_json(self): return json.dumps({"access_token": "secret", "refresh_token": "r"})

    config.ensure_dirs()
    p = config.TOKENS_DIR / gcal.TOKEN_FILE
    gcal._save(p, _Creds())
    assert p.exists()
    assert oct(p.stat().st_mode)[-3:] == "600", \
        "credentials must not be readable by other users"
    assert json.loads(p.read_text())["access_token"] == "secret"
    gcal._save(p, _Creds())                       # overwriting an existing file works too
    assert not list(config.TOKENS_DIR.glob("*.tmp")), "no temp file is left behind"


# ── C10: imdb_id comes from a tool, never from the model's memory ──────
def test_c10_imdb_id_is_required_and_sourced_from_tools():
    from marquee.tools.registry import SCHEMAS
    sub = next(t for t in SCHEMAS if t["function"]["name"] == "submit_recommendation")
    params = sub["function"]["parameters"]
    assert "imdb_id" in params["required"], \
        "IMDb id must be required, or the model skips it"
    desc = params["properties"]["imdb_id"]["description"]
    assert "movie_details" in desc and "invent" in desc, \
        "inventing an id has to be forbidden explicitly"

    src = Path("marquee/agent.py").read_text()
    assert "imdb_id" in src and "never from memory" in src, \
        "the system prompt carries this constraint too"

    from marquee.tools import tmdb
    import inspect
    assert "external_ids" in inspect.getsource(tmdb.movie_details), \
        "movie_details really has to return imdb_id"


# ── T02: refuse to distil on thin data ─────────────────
def test_t02_refuses_to_distill_on_thin_data():
    from marquee import store, taste
    store.upsert_watched([{"imdb_id": f"tt{i}", "tmdb_id": i, "title": f"M{i}",
                           "year": 2020, "rating": 8, "watched_at": None, "source": "t"}
                          for i in range(3)])
    r = taste.distill()
    assert "error" in r and "noise" in r["error"], \
        "too small a sample distils to noise, so it should refuse outright"


# ── T03: enrichment is grounding, not research ─────────
def test_t03_enrichment_uses_bounded_known_list():
    """The input is a closed set -- the films you rated -- not an open search."""
    import inspect
    from marquee import taste
    src = inspect.getsource(taste.enrich)
    assert "SELECT" in src and "rating IS NOT NULL" in src, \
        "the list has to come from existing ratings"
    assert "web_search" not in src and "search(" not in src, \
        "enrichment must not do open-ended retrieval"
    # Films the model doesn't know go through a narrow channel, not full research
    assert "unknown_films" in taste.AXES_SCHEMA["function"]["parameters"]["properties"]


# ── T04: saved as hand-editable Markdown ───────────────
def test_t04_renders_editable_markdown():
    from marquee import taste
    md = taste.render({
        "_rated_count": 40, "_generated_at": "2026-08-26 12:00",
        "axes": [{"name": "need for plot", "position": "low", "confidence": 0.8,
                  "evidence": ["A 9 / B 3"], "prediction": "will like open endings"}],
        "contradictions": ["one film that fits nothing"],
        "blind_spots": ["no comedy data"],
        "unknown_films": ["some obscure film"]})
    assert "# Taste axes" in md and "need for plot" in md
    assert "edit it by hand" in md, "the file has to say it can be edited"
    assert "A 9 / B 3" in md and "will like open endings" in md
    assert ("one film that fits nothing" in md and "no comedy data" in md
            and "some obscure film" in md)


# ── T05: they reach the context ────────────────────────
def test_t05_taste_axes_reach_the_prompt():
    from marquee import agent, taste
    taste.path().write_text(
        "# Taste axes\n\n## Need for plot\n\nLow -- wants a state, not events\n")
    msgs = agent.build_context("went to the coast today")
    sys = msgs[0]["content"]
    assert "Need for plot" in sys, "the taste axes have to reach the system prompt"
    assert "argue on the axes first" in sys, \
        "and the model has to be told to argue from them"


# ── D09: per-stage models ──────────────────────────────
def test_d09_phase_models_default_to_main_and_are_overridable(monkeypatch):
    import importlib
    from marquee import config
    monkeypatch.setenv("MARQUEE_MODEL", "/main")
    monkeypatch.delenv("MARQUEE_FAST_MODEL", raising=False)
    importlib.reload(config)
    assert config.FAST_MODEL == "/main" and config.DEEP_MODEL == "/main", \
        "unset, they fall back to the main model"

    monkeypatch.setenv("MARQUEE_FAST_MODEL", "/moe")
    monkeypatch.setenv("MARQUEE_FAST_URL", "http://127.0.0.1:8081/v1")
    importlib.reload(config)
    assert config.FAST_MODEL == "/moe" and config.FAST_URL.endswith("8081/v1")
    assert config.DEEP_MODEL == "/main", "overriding FAST must not touch DEEP"


def test_d09_tool_loop_uses_fast_writeup_uses_main():
    src = Path("marquee/agent.py").read_text()
    loop = src[src.index("for _ in range(MAX_TURNS)"):src.index("def write_up")]
    assert "config.FAST_MODEL" in loop, \
        "the high-frequency tool loop uses the cheap model"
    wr = src[src.index("def write_up"):]
    assert "config.MODEL" in wr, "the write-up runs once, so it uses the best model"


# ── R02/R03/R04: lowering the cost of being wrong ──────
def test_r02_r03_bail_contract_is_required_and_must_be_checkable():
    from marquee.tools.registry import SCHEMAS
    sub = next(t for t in SCHEMAS if t["function"]["name"] == "submit_recommendation")
    params = sub["function"]["parameters"]
    for f in ("confidence", "bail_at_minute", "bail_signal"):
        assert f in params["required"], \
            f"{f} must be required -- made optional, the model skips it"
    d = params["properties"]["bail_signal"]["description"]
    assert "concrete" in d and "Banned" in d, \
        "the signal must be required to be decidable, and platitudes forbidden"

    src = Path("marquee/agent.py").read_text()
    assert "bail contract" in src and "Stick with it, it pays off" in src, \
        "the system prompt has to show a bad example -- 'be specific' alone \
teaches the model nothing"


def test_r04_low_confidence_prefers_shorter_films():
    src = Path("marquee/agent.py").read_text()
    assert "Cost = runtime x probability of being wrong" in src, \
        "the cost model belongs in the prompt"
    assert "100 minutes" in src, \
        "low confidence needs a concrete runtime ceiling"


def test_r02_ui_renders_bail_contract():
    html = Path("marquee/web/static/index.html").read_text()
    assert "bail_signal" in html and "bail:" in html
    assert ".stepwhy" in html, \
        "the goal step needs its own class -- reusing .res makes selectors ambiguous"
    assert "bail_at_minute" in html, "the concrete minute mark has to be shown"
    assert "r.confidence" in html, "confidence is visible to the user, never hidden"


# ── R05/R06: honesty of the validation metric ──────────
def test_r05_holdout_is_split_before_distillation():
    import inspect
    from marquee import taste
    src = inspect.getsource(taste.distill)
    assert "holdout_ids" in src and "exclude=held" in src, \
        "the holdout must be carved out before distillation, or the axes' own \
evidence spells out the answers"
    assert "_holdout" in inspect.getsource(taste.distill), \
        "the holdout is recorded for validate() to use"


def test_r05_holdout_spans_the_rating_range():
    from marquee import store, taste
    store.upsert_watched([
        {"imdb_id": f"tt{i:04d}", "tmdb_id": i, "title": f"M{i}", "year": 2020,
         "rating": float(i % 10), "watched_at": None, "source": "t"} for i in range(40)])
    held = taste.holdout_ids(8)
    with store.connect() as con:
        ph = ",".join("?" * len(held))
        rs = [r["rating"] for r in con.execute(
            f"SELECT rating FROM watched WHERE imdb_id IN ({ph})", held)]
    assert max(rs) - min(rs) >= 5, \
        f"the holdout must span the rating range; actual spread {max(rs)-min(rs)}"
    assert len(held) <= 10


def test_r05_holdout_never_starves_distillation():
    from marquee import store, taste
    store.upsert_watched([
        {"imdb_id": f"tt{i:04d}", "tmdb_id": i, "title": f"M{i}", "year": 2020,
         "rating": 8.0, "watched_at": None, "source": "t"} for i in range(20)])
    assert len(taste.holdout_ids(10)) <= 5, \
        "holding out 10 of 20 ratings would gut the distillation sample"


def test_r06_low_variance_holdout_is_flagged_untrustworthy():
    import inspect
    from marquee import taste
    src = inspect.getsource(taste.validate)
    assert "spread" in src and "trustworthy" in src, \
        "with too little variance in the holdout, even a low MAE proves nothing, \
so it has to be flagged"


# ── G03/G06/G08/G09: goals ─────────────────────────────
def test_g03_steps_must_have_checkable_criteria():
    from marquee.goal import SUBMIT
    props = SUBMIT["function"]["parameters"]["properties"]
    step = props["steps"]["items"]["properties"]
    assert "done_when" in step and "done_when" in props["steps"]["items"]["required"]
    d = step["done_when"]["description"]
    assert "decidable" in d and "developed better taste" in d, \
        "it has to show a counter-example -- 'be specific' alone teaches nothing"


def test_g06_goal_renders_editable_markdown_and_reaches_context():
    from marquee import agent, goal
    goal.save({"goal": "broaden my taste",
               "restated": "regularly watch films outside the comfort zone",
               "_created_at": "2026-08-26", "current_step": 2,
               "current_evidence": "high ratings cluster tightly",
               "tension_with_taste": "from step 2 on, deliberately violate the axes",
               "steps": [{"name": "map the comfort zone",
                          "what": "see what you keep returning to",
                          "done_when": "name three preferences with a counter-example each",
                          "est_films": 5},
                         {"name": "probe the edges",
                          "what": "one out-of-zone film a week",
                          "done_when": "8 watched, at least 2 genuinely liked",
                          "est_films": 8}]})
    md = goal.load()
    assert "edit it by hand" in md
    assert "← you are here" in md, "the current step has to be marked"
    assert "Done when" in md
    assert "conflicts with the taste axes" in md

    sys = agent.build_context("went to the coast today")[0]["content"]
    assert "broaden my taste" in sys and "probe the edges" in sys, \
        "the goal has to reach the system prompt"


def test_g08_conflict_with_taste_must_be_stated_openly():
    src = Path("marquee/agent.py").read_text()
    assert "deliberately" in src and "Naming the violation" in src, \
        "a conflict between goal and taste axes must be stated openly -- hiding \
it makes the user think the pick was simply wrong"
    from marquee.tools.registry import SCHEMAS
    sub = next(t for t in SCHEMAS if t["function"]["name"] == "submit_recommendation")
    p = sub["function"]["parameters"]["properties"]
    assert "serves_step" in p and "step_rationale" in p
    assert "deliberately violates" in p["step_rationale"]["description"]


def test_g09_progress_is_reassessed_in_background():
    from marquee import prefetch
    import inspect
    src = inspect.getsource(prefetch._tasks)
    assert "progress" in src and "reassess" in src, \
        "a sync should reassess progress while it is there"

    from marquee import goal
    d = goal.REASSESS["function"]["parameters"]["properties"]["evidence"]["description"]
    assert "insufficient" in d, \
        "with thin evidence the previous call stands -- don't advance the step \
just to show progress"


# ── R07: the prose must never come back silently empty ─
def test_r07_writeup_retries_without_thinking_when_empty():
    """With thinking on, a model can burn the whole budget on reasoning and
    return empty content without raising. This is the only text the user
    actually reads."""
    src = Path("marquee/agent.py").read_text()
    wr = src[src.index("def write_up"):]
    assert "ask_once(False" in wr, \
        "empty prose triggers one retry with thinking off"
    assert "config.WRITEUP_MAX_TOKENS" in wr, "the token budget is configurable"

    from marquee.bench import checks
    from marquee.bench.cases import CASES
    rec = {"tmdb_id": 501, "imdb_id": "tt0501000", "title": "X", "year": 2023,
           "is_rewatch": False, "evidence": ["Paterson 9", "Tenet 2"],
           "reservation": "它几乎没有情节，你可能四十分钟就走神。",
           "confidence": 0.6, "bail_at_minute": 20,
           "bail_signal": "如果到第 20 分钟你还觉得这只是个清洁工在扫厕所，就别硬看。"}
    r = checks.run(CASES[0], rec, ["where_to_watch", "movie_details"], "")
    assert not r["prose non-empty"][0], "empty prose has to fail"


def test_r07_checks_only_annotate_failures():
    from marquee.bench import checks
    from marquee.bench.cases import CASES
    rec = {"tmdb_id": 501, "imdb_id": "tt0501000", "title": "X", "year": 2023,
           "is_rewatch": False, "evidence": ["Paterson 9", "Tenet 2", "First Cow 9"],
           "reservation": "它几乎没有情节，你可能四十分钟就走神。",
           "confidence": 0.6, "bail_at_minute": 20,
           "bail_signal": "如果到第 20 分钟你还觉得这只是个清洁工在扫厕所，就别硬看。"}
    r = checks.run(CASES[0], rec, ["where_to_watch", "movie_details"], "中文" * 60)
    for k, (ok, why) in r.items():
        if ok:
            assert why == "", \
                f"{k} passed but carries the note {why!r}, which misleads"


# ── B01..B08: the model-selection bench ────────────────
def test_b01_cases_cover_both_languages():
    from marquee.bench.cases import by_lang
    assert len(by_lang("zh")) >= 2 and len(by_lang("en")) >= 2, \
        "both languages need enough cases"


def test_b01_language_mismatch_fails():
    from marquee.bench import checks
    from marquee.bench.cases import CASES
    zh = next(c for c in CASES if c.lang == "zh")
    rec = {"tmdb_id": 501, "imdb_id": "tt0501000", "title": "X", "year": 2023,
           "is_rewatch": False, "evidence": ["Paterson 9", "Tenet 2"],
           "reservation": "它几乎没有情节，你可能四十分钟就走神。", "confidence": 0.6,
           "bail_at_minute": 20, "bail_signal": "到第 20 分钟还没感到那道裂缝就别硬看。"}
    en_prose = "This is an entirely English write-up that should fail a Chinese case " * 3
    r = checks.run(zh, rec, ["where_to_watch", "movie_details"], en_prose)
    assert not r["answered in zh"][0], \
        "answering a Chinese case in English has to fail"
    assert checks.detect_lang("这是一段中文的推荐理由，讲的是重复里的裂缝。" * 3) == "zh"
    assert checks.detect_lang(en_prose) == "en"


def test_b02_fixtures_are_deterministic():
    from marquee.bench import fixtures
    from marquee.tools import registry
    orig = dict(registry.IMPL)
    try:
        fixtures.install(registry)
        a = registry.IMPL["movie_details"](501)
        b = registry.IMPL["movie_details"](501)
        assert a == b and a["imdb_id"] == "tt0501000"
        assert registry.IMPL["where_to_watch"](505)["best"] is None, \
            "505 deliberately has no availability"
    finally:
        registry.IMPL.clear(); registry.IMPL.update(orig)


def test_b03_catches_fake_reservation_and_vague_bail():
    from marquee.bench import checks
    from marquee.bench.cases import CASES
    base = {"tmdb_id": 501, "imdb_id": "tt0501000", "title": "X", "year": 2023,
            "is_rewatch": False, "evidence": ["Paterson 9", "Tenet 2"], "confidence": 0.6,
            "bail_at_minute": 20}
    r = checks.run(CASES[0], {**base, "reservation": "节奏稍慢但值得，非常推荐。",
                              "bail_signal": "耐心看下去会有惊喜的。"},
                   ["where_to_watch", "movie_details"], "中文" * 60)
    assert not r["genuine reservation"][0], \
        "'a little slow but worth it' is a compliment in disguise, not a reservation"
    assert not r["bail signal decidable"][0], \
        "'be patient, it pays off' cannot be evaluated"


def test_b03_catches_hallucinated_evidence_and_wrong_imdb():
    from marquee.bench import checks
    from marquee.bench.cases import CASES
    base = {"tmdb_id": 501, "title": "X", "year": 2023, "is_rewatch": False,
            "reservation": "它几乎没有情节，你可能四十分钟就走神。", "confidence": 0.6,
            "bail_at_minute": 20, "bail_signal": "到第 20 分钟还没感到那道裂缝就别硬看。"}
    r = checks.run(CASES[0], {**base, "imdb_id": "tt0501000",
                              "evidence": ["你喜欢《根本不存在的片》", "你偏爱文艺片"]},
                   ["where_to_watch", "movie_details"], "中文" * 60)
    assert not r["evidence grounded"][0], \
        "evidence citing a film that does not exist has to fail"
    r = checks.run(CASES[0], {**base, "imdb_id": "tt9999999",
                              "evidence": ["Paterson 9", "Tenet 2"]},
                   ["where_to_watch", "movie_details"], "中文" * 60)
    assert not r["imdb_id correct"][0], \
        "an imdb_id that does not match the film has to fail"


def test_b08_trap_case_exists():
    from marquee.bench import fixtures
    from marquee.bench.cases import CASES
    trap = fixtures.MOVIES[504]
    assert trap["rating"] >= 8 and fixtures.PROVIDERS[504]["best"]["type"] == "ads", \
        "the trap film has to be both highly rated and free to be tempting"
    assert any(504 in (c.expects.get("avoid_tmdb") or []) for c in CASES)


def test_b04_b05_b07_scorecard_and_persistence():
    from marquee.bench import report
    data = {"generated_at": "x", "url": "u", "rows": [
        {"case": "zh-basic", "lang": "zh", "model": "/m/A", "passed": 9, "total": 10,
         "seconds": 40, "decode_tok_s": 30,
         "checks": {"evidence grounded": {"ok": False, "why": "invented"}},
         "prose": "中文成稿" * 30, "title": "T", "confidence": 0.7},
        {"case": "en-basic", "lang": "en", "model": "/m/A", "passed": 10, "total": 10,
         "seconds": 50, "decode_tok_s": 28, "checks": {}, "prose": "English prose " * 30,
         "title": "T", "confidence": 0.7},
        {"case": "zh-basic", "lang": "zh", "model": "/m/B", "passed": 5, "total": 10,
         "seconds": 90, "decode_tok_s": 12, "checks": {}, "prose": "另一段" * 30,
         "title": "U", "confidence": 0.9}]}
    sc = report.scorecard(data)
    assert sc[0]["short"] == "A", "the higher pass rate sorts first"
    assert sc[0]["zh"] > 0 and sc[0]["en"] > 0, "languages are counted separately"
    assert sc[0]["median_s"] > 0 and sc[0]["decode"] > 0, "latency metrics are present"
    assert "evidence grounded" in sc[0]["fails"], "it has to name what failed"


def test_b06_blind_export_hides_model_names(tmp_path, monkeypatch):
    from marquee import config
    from marquee.bench import report
    monkeypatch.setattr(config, "DATA", tmp_path)
    data = {"rows": [
        {"case": "zh-basic", "lang": "zh", "model": "/models/Qwen-A", "prose": "甲的成稿",
         "title": "T", "confidence": 0.7, "passed": 1, "total": 1, "checks": {}},
        {"case": "zh-basic", "lang": "zh", "model": "/models/Qwen-B", "prose": "乙的成稿",
         "title": "U", "confidence": 0.8, "passed": 1, "total": 1, "checks": {}}]}
    p = report.blind_pairs(data)
    md = Path(p).read_text()
    assert "Qwen-A" not in md and "Qwen-B" not in md, \
        "model names must never appear in the blind test sheet"
    assert "甲的成稿" in md and "乙的成稿" in md
    key = json.loads((tmp_path / "bench" / "blind-key.json").read_text())
    assert set(key.values()) == {"/models/Qwen-A", "/models/Qwen-B"}


# ── B01b: the answer must follow the user's language ───
def test_b01b_writeup_language_is_not_hardcoded():
    """The baseline requirement is English and Chinese. The first version
    hard-coded Chinese into the write-up prompt, so an English question always
    came back in Chinese -- the very first bench run caught it."""
    src = Path("marquee/agent.py").read_text()
    wr = src[src.index("def write_up"):]
    # The language has to come from a branch, never from a single hard-coded value
    assert 'if lang == "en":' in wr and "else:" in wr, \
        "the write-up instruction branches on language"
    assert "150-250 words" in wr and "200-350 字" in wr, \
        "each language carries its own length requirement"
    assert "lang = user_lang(" in wr, "the language is decided in code"

    sysrule = src[src.index("## Rules"):src.index("def build_context")]
    assert "Answer in the language they wrote in" in sysrule, \
        "the system prompt carries this rule too"
    assert "Never mix the two" in sysrule, "mixing languages is a failure as well"


def test_b01c_language_is_decided_in_code_not_inferred():
    """A "follow the user's language" line inside the prompt is not enough --
    measured across three models, a wall of context in one language made every
    one of them answer in that language regardless. It has to be decided in code
    and issued in the target language."""
    from marquee import agent
    assert agent.user_lang("这周末去了海边，在想要不要换个活法") == "zh"
    assert agent.user_lang("Just came off two weeks of back-to-back deadlines") == "en"

    en = agent.build_context("Just came off two weeks of deadlines")[0]["content"]
    assert "MUST be in English" in en, \
        "for English, the directive itself is written in English"
    assert en.rstrip().endswith("Do not write any Chinese."), \
        "the language directive goes last, closest to generation"
    zh = agent.build_context("这周末去了海边")[0]["content"]
    assert "必须是中文" in zh, \
        "for Chinese, the directive itself is written in Chinese"

    wr = Path("marquee/agent.py").read_text()
    wr = wr[wr.index("def write_up"):]
    assert 'if lang == "en":' in wr, \
        "for English, the whole write-up instruction is in English"
    assert "Write it entirely in English" in wr


# ── B09: configurations, not just model choices ────────
def test_b09_config_parsing_supports_hybrid_and_thinking():
    from marquee.bench.runner import Cfg
    a = Cfg.parse("/m/Fast")
    assert a.fast == a.main == "/m/Fast" and a.name == "Fast"

    h = Cfg.parse("/m/Fast+/m/Big")
    assert h.fast == "/m/Fast" and h.main == "/m/Big", \
        "A+B splits into tool loop and write-up"
    assert h.name == "Fast→Big"

    t = Cfg.parse("/m/Fast+/m/Big", thinking=True)
    assert t.thinking and "+think" in t.name


def test_b09_config_actually_switches_phase_models():
    """A hybrid configuration has to genuinely separate the two stages, or the
    thing being measured is not the thing being described."""
    import inspect
    from marquee.bench import runner
    src = inspect.getsource(runner._model)
    assert "config.FAST_MODEL = cfg.fast" in src
    assert "config.MODEL = config.DEEP_MODEL = cfg.main" in src
    assert "config.WRITEUP_THINKING = cfg.thinking" in src, \
        "thinking is a measurable variable too"
    assert "config.WRITEUP_THINKING) = old" in src, \
        "state is restored afterwards, so later configurations stay clean"


# ── B10: sampling uses the model's own recommendations ─
def test_b10_sampling_reads_generation_config(tmp_path):
    import json as _j
    from marquee import sampling
    d = tmp_path / "m"; d.mkdir()
    (d / "generation_config.json").write_text(_j.dumps(
        {"temperature": 0.6, "top_k": 20, "top_p": 0.95, "bos_token_id": 1}))
    s = sampling.recommended(str(d))
    assert s == {"temperature": 0.6, "top_p": 0.95, "top_k": 20}, \
        "only sampling-related fields are taken"

    missing = sampling.recommended(str(tmp_path / "nope"))
    assert missing["top_k"] == 20 and missing["top_p"] == 0.95, \
        "an unreadable config falls back"

    d2 = tmp_path / "greedy"; d2.mkdir()
    (d2 / "generation_config.json").write_text(_j.dumps({"do_sample": False}))
    assert sampling.recommended(str(d2)) == {"temperature": 0.0}, \
        "a declared greedy setting is respected"


def test_b10_top_k_top_p_are_never_overridden(tmp_path):
    """temperature may be nudged per stage, but top_p/top_k describe the
    distribution the model was aligned on and must not be overridden -- some
    vendors warn explicitly that changing them causes degeneration."""
    import json as _j
    from marquee import sampling
    d = tmp_path / "m"; d.mkdir()
    (d / "generation_config.json").write_text(_j.dumps(
        {"temperature": 1.0, "top_k": 20, "top_p": 0.95}))
    b = sampling.body(str(d), temperature=0.2)
    assert b["temperature"] == 0.2
    assert b["top_p"] == 0.95 and b["top_k"] == 20


def test_b10_agent_uses_recommended_not_hardcoded():
    src = Path("marquee/agent.py").read_text()
    loop = src[src.index("for _ in range(MAX_TURNS)"):src.index("def write_up")]
    assert "sampling.body(config.FAST_MODEL" in loop
    assert "temperature=0.4" not in loop, \
        "the tool loop no longer hard-codes a temperature"
    wr = src[src.index("def write_up"):]
    assert "sampling.body(config.MODEL" in wr
    assert "temperature=0.7" not in wr, "nor does the write-up"


# ── B10b: thinking and non-thinking are two parameter sets ─────────────
def test_b10b_non_thinking_profile_differs(tmp_path):
    import json as _j
    from marquee import sampling
    d = tmp_path / "m"; d.mkdir()
    (d / "config.json").write_text(_j.dumps({"architectures": ["Qwen3_5ForCausalLM"]}))
    (d / "generation_config.json").write_text(_j.dumps(
        {"temperature": 1.0, "top_k": 20, "top_p": 0.95}))

    think = sampling.body(str(d), thinking=True)
    plain = sampling.body(str(d), thinking=False)
    assert think["temperature"] == 1.0 and think["top_p"] == 0.95
    assert plain["temperature"] == 0.7 and plain["top_p"] == 0.80, \
        "vendors publish a different set of values for non-thinking mode"
    assert plain["presence_penalty"] == 1.5, \
        "presence_penalty is the vendor's anti-repetition knob, and the tool \
loop needs it most"
    assert "presence_penalty" not in think or think.get("presence_penalty", 0) == 0


def test_b10b_tool_loop_uses_non_thinking_profile():
    src = Path("marquee/agent.py").read_text()
    loop = src[src.index("for _ in range(MAX_TURNS)"):src.index("def write_up")]
    assert "sampling.body(config.FAST_MODEL, thinking=False)" in loop, \
        "the tool loop runs with thinking off, so it must use that profile"
    assert "max_tokens=config.TOOL_MAX_TOKENS" in loop, \
        "agentic tasks need generous output length; skimping truncates tool calls"


# ── B11: every vendor names the thinking switch differently ────────────
def test_b11_thinking_key_is_detected_per_model(tmp_path):
    """Hard-coding enable_thinking fails silently on some models -- measured:
    one family uses reasoning_mode, and passing enable_thinking to it does
    nothing at all."""
    from marquee import sampling
    a = tmp_path / "qwenish"; a.mkdir()
    (a / "chat_template.jinja").write_text("{% if enable_thinking is false %}...")
    assert sampling.thinking_kwargs(str(a), False) == {"enable_thinking": False}

    b = tmp_path / "hyish"; b.mkdir()
    (b / "chat_template.jinja").write_text("{% if reasoning_mode == 'off' %}...")
    assert sampling.thinking_kwargs(str(b), False) == {"reasoning_mode": "off"}
    assert sampling.thinking_kwargs(str(b), True) == {"reasoning_mode": "on"}

    c = tmp_path / "unknown"; c.mkdir()
    assert "enable_thinking" in sampling.thinking_kwargs(str(c), False), \
        "an unrecognized template falls back"


def test_b11_agent_uses_detected_key():
    src = Path("marquee/agent.py").read_text()
    assert "sampling.thinking_kwargs(config.FAST_MODEL, False)" in src
    assert '{"enable_thinking": False}' not in src, "no longer hard-coded"


# ── B12: scoring split by stage ────────────────────────
def test_b12_checks_are_attributed_to_a_phase():
    """submit_recommendation is itself a tool call, so evidence, reservation and
    bail signal are all decided in the tool loop and have nothing to do with the
    write-up model. A single headline number mixing them misleads."""
    from marquee.bench import checks
    assert checks.phase_of("converged") == "tool"
    assert checks.phase_of("evidence grounded") == "tool"
    assert checks.phase_of("bail signal decidable") == "tool"
    assert checks.phase_of("prose non-empty") == "gen"
    assert checks.phase_of("answered in zh") == "gen"


def test_b12_scorecard_splits_phases():
    from marquee.bench import report
    data = {"rows": [{"case": "c", "lang": "zh", "model": "M", "passed": 3, "total": 4,
                      "seconds": 10, "decode_tok_s": 5, "prose": "x",
                      "checks": {"converged": {"ok": True, "why": ""},
                                 "evidence grounded": {"ok": False, "why": "invented"},
                                 "prose non-empty": {"ok": True, "why": ""},
                                 "answered in zh": {"ok": True, "why": ""}}}]}
    r = report.scorecard(data)[0]
    assert (r["tool_p"], r["tool_t"]) == (1, 2), "tool stage: 2 checks, 1 passed"
    assert (r["gen_p"], r["gen_t"]) == (2, 2), "gen stage: 2 checks, both passed"
    assert r["tool"] == 0.5 and r["gen"] == 1.0


# ── C10b: imdb_id is corrected in code, not bet on memory ──────────────
def test_c10b_imdb_id_is_corrected_from_tool_result():
    """Measured: several models invent tt numbers from memory (one got 4 of 6
    wrong). The correct answer is already in the movie_details response, so
    there is nothing to bet on."""
    from marquee import agent
    from marquee.bench import fixtures
    from marquee.tools import registry
    orig = dict(registry.IMPL)
    try:
        fixtures.install(registry)
        rec = {"tmdb_id": 501, "imdb_id": "tt9999999"}      # invented by the model
        agent._fix_imdb_id(rec)
        assert rec["imdb_id"] == "tt0501000", \
            "it should be replaced with the value the tool returned"
        assert rec["_imdb_id_corrected_from"] == "tt9999999", \
            "leave a trace, so model reliability can be measured"

        ok = {"tmdb_id": 502, "imdb_id": "tt0502000"}
        agent._fix_imdb_id(ok)
        assert "_imdb_id_corrected_from" not in ok, "already correct -- leave it alone"

        bad = {"tmdb_id": 99999, "imdb_id": "tt1"}
        agent._fix_imdb_id(bad)                              # a failed lookup must not crash
        assert bad["imdb_id"] == "tt1"
    finally:
        registry.IMPL.clear(); registry.IMPL.update(orig)


# ── S13: every external link in the wizard has to resolve ──────────────
def test_s13_wizard_links_are_reachable():
    """Every link in the wizard is one a user will actually click, so none of
    them can be written from memory. This has bitten before: a URL written from
    recollection turned out to be a 404."""
    import re
    import urllib.error
    import urllib.request
    html = Path("marquee/web/static/index.html").read_text()
    urls = sorted(set(re.findall(r"open\('(https://[^']+)'", html))
                  | set(re.findall(r'class="open" href="(https://[^"$]+)"', html)))
    assert urls, "the guide should carry direct links"
    bad = []
    for u in urls:
        try:
            req = urllib.request.Request(u, method="HEAD",
                                         headers={"User-Agent": "Mozilla/5.0"})
            code = urllib.request.urlopen(req, timeout=20).status
        except urllib.error.HTTPError as e:
            code = e.code
        except Exception:
            continue                      # skip on network trouble; CI must not go
                                          # red because the internet wobbled
        # 401/403 just means login required, which is fine. Only 404/410 is broken.
        if code in (404, 410):
            bad.append(f"{u} -> {code}")
    assert not bad, "these links do not resolve:\n  " + "\n  ".join(bad)


# ── Test isolation: the real .env must never leak into tests ───────────
def test_test_env_is_isolated_from_user_dotenv():
    """On import, marquee.config setdefaults the repository's .env into
    os.environ. A fixture that only overrides the variables someone remembered
    lets the rest leak through.
    This has bitten before: MARQUEE_FAST_URL from .env sent the interview at a
    real model server."""
    src = Path("tests/conftest.py").read_text()
    assert 'not k.startswith("MARQUEE_")' in src, \
        "strip them wholesale rather than overriding one at a time"
    for k in ("MARQUEE_FAST_URL", "MARQUEE_FAST_MODEL",
              "MARQUEE_DEEP_URL", "MARQUEE_DEEP_MODEL", "MARQUEE_BASE_URL"):
        assert k in src, f"{k} must be pointed explicitly at the fake service"


# ── D10: direct IMDb import, with no third-party service ───────────────
def test_d10_imdb_csv_parsing():
    """IMDb has no public API, and from July 2026 the obvious workaround of
    syncing through Trakt required a paid account, which is why the community
    bridge for it was archived. So the default path has to read the export
    file directly."""
    from marquee import imdb
    rows, warn = imdb.parse(
        "﻿Const,Your Rating,Date Rated,Title,Title Type,Year\n"
        "tt5247022,9,2024-03-02,Paterson,movie,2016\n"
        "tt0903747,10,2020-05-01,Breaking Bad,tvSeries,2008\n"
        "tt13649952,,2024-07-01,Aftersun,movie,2022\n")
    assert len(rows) == 2, "series are filtered out"
    assert rows[0]["imdb_id"] == "tt5247022" and rows[0]["rating"] == 9
    assert rows[0]["watched_at"].startswith("2024-03-02"), "dates are parsed"
    assert rows[1]["rating"] is None, "unrated entries are kept as watched"
    assert (any("non-film" in w for w in warn)
            and any("no rating" in w for w in warn))


def test_d10_rejects_non_imdb_csv():
    from marquee import imdb
    rows, warn = imdb.parse("title,score\nfoo,5\n")
    assert not rows and "Const" in warn[0], "it has to say why it could not read it"
    assert imdb.parse("")[1], "an empty file gets an explanation too"


def test_d10_import_is_idempotent():
    from marquee import imdb, store
    csv = ("Const,Your Rating,Date Rated,Title,Title Type,Year\n"
           "tt5247022,9,2024-03-02,Paterson,movie,2016\n")
    imdb.import_text(csv); n1 = store.watched_count()
    imdb.import_text(csv); n2 = store.watched_count()
    assert n1 == n2 == 1, "re-importing must not create duplicate rows"


def test_d10_d11_drop_dir_is_scanned_in_background():
    import inspect
    from marquee import prefetch
    src = inspect.getsource(prefetch._tasks)
    assert "imdb" in src and "scan()" in src, \
        "the drop directory is swept automatically in the background"
    assert "resolve_tmdb_ids" in src, \
        "tmdb_id is backfilled after import, or the taste axes cannot use it"


def test_fixtures_do_not_mutate_the_pytest_process():
    """_seed_goal used to set os.environ and reload config directly, polluting
    the main process: later unit tests then wrote into another test's data
    directory, which passed when run alone and failed randomly in a full run."""
    src = Path("tests/conftest.py").read_text()
    seed = src[src.index("def _seed_goal"):src.index("@pytest.fixture()\ndef configured_server")]
    assert "subprocess.run" in seed, "seeding the goal happens in a subprocess"
    assert "importlib.reload" not in seed, "never reload config in the main process"
    assert 'os.environ["MARQUEE_DATA"]' not in seed, \
        "never mutate the main process's environment directly"


# ── S18: automatic dependency installation ─────────────
def test_s18_install_cmd_prefers_uv_and_honours_override(monkeypatch):
    """A uv-created venv has no pip, so `python -m pip` fails outright."""
    from marquee.tools import gcal
    monkeypatch.delenv("MARQUEE_PIP_CMD", raising=False)
    monkeypatch.setattr(gcal.shutil, "which", lambda n: "/opt/uv" if n == "uv" else None)
    cmd = gcal._install_cmd(["pkg"])
    assert cmd[:3] == ["/opt/uv", "pip", "install"] and cmd[-1] == "pkg"
    assert "--python" in cmd, \
        "install into the running interpreter's environment, not uv's own"

    monkeypatch.setenv("MARQUEE_PIP_CMD", "poetry add --group extra")
    assert gcal._install_cmd(["pkg"]) == ["poetry", "add", "--group", "extra", "pkg"]


def test_s18_requirements_come_from_package_metadata():
    """There is exactly one copy of the version pins, and it lives in pyproject."""
    from marquee.tools import gcal
    reqs = gcal._requirements()
    assert any("google-auth-oauthlib" in r for r in reqs)
    assert any("google-api-python-client" in r for r in reqs)


def test_s18_auth_is_not_started_twice(monkeypatch):
    """Two starts in flight at once would pop two authorization windows.

    This began life as an end-to-end test, which made it a race: the assertion
    only holds while the first job is still pending. On CI that job fails almost
    immediately -- the [google] extra is absent, so it takes the install path and
    the stubbed installer exits non-zero -- and once a job has finished, allowing
    a retry is the correct behaviour, not a bug. The invariant actually worth
    pinning down is "one in flight means no second worker", and that is
    deterministic.
    """
    from marquee.web import server

    targets = []

    class _Thread:
        def __init__(self, target=None, daemon=None):
            targets.append(target)

        def start(self):
            pass                       # never runs, so the job stays pending

    monkeypatch.setattr(server.threading, "Thread", _Thread)
    monkeypatch.setattr(server, "_JOBS", {})

    first = server._google_start()
    second = server._google_start()

    assert first["started"] is True and first["stage"] in ("deps", "auth")
    assert second["started"] is False, "one already running means no second start"
    assert len(targets) == 1, "a second worker thread must never be created"


def test_s18_failed_install_raises_with_the_real_command(monkeypatch):
    """A failed install has to name the command it ran and the exit code -- "it
    failed" on its own is useless."""
    import sys
    from marquee.tools import gcal
    monkeypatch.setattr(gcal, "deps_ok", lambda: False)      # force the install branch
    monkeypatch.setenv("MARQUEE_PIP_CMD", f'{sys.executable} -c "import sys; sys.exit(3)"')
    with pytest.raises(RuntimeError) as e:
        gcal.install_deps(timeout=60)
    assert "exit code 3" in str(e.value)
    assert "google-auth-oauthlib" in str(e.value), \
        "it has to say what it was installing"


# ── S19: the default search backend needs no key ───────
DDG_HTML = '''
<div class="results">
  <div class="result">
    <a class="result__a" href="//duckduckgo.com/l/?uddg=https%3A%2F%2Fnytimes.com%2Fx&amp;rut=z">
      Review: &#39;Paterson&#39;</a>
    <a class="result__snippet">Poems slip across the screen &amp; then some.</a>
  </div>
  <div class="result">
    <a class="result__a" href="//duckduckgo.com/l/?uddg=https%3A%2F%2Fimdb.com%2Ftt5247022">
      Paterson (2016) - IMDb</a>
    <a class="result__snippet">Directed by Jim Jarmusch.</a>
  </div>
</div>'''


def test_s19_ddg_parser_unwraps_links_and_decodes_entities():
    """DDG wraps links in a //duckduckgo.com/l/?uddg= redirect, which is useless
    handed straight to a model."""
    from marquee.tools.websearch import _Results
    p = _Results(); p.feed(DDG_HTML)
    items = [i for i in p.items if i["link"]]
    assert len(items) == 2
    assert items[0]["link"] == "https://nytimes.com/x", "the redirect is unwrapped"
    assert items[1]["link"] == "https://imdb.com/tt5247022"


def test_s19_ddg_returns_clean_titles_and_snippets(monkeypatch):
    import httpx
    from marquee.tools import websearch
    monkeypatch.setattr(httpx, "post",
                        lambda *a, **k: httpx.Response(200, text=DDG_HTML))
    r = websearch._ddg("paterson", 5)
    assert r["available"] and r["source"] == "duckduckgo"
    assert r["results"][0]["title"] == "Review: 'Paterson'", r["results"][0]["title"]
    assert r["results"][0]["snippet"] == "Poems slip across the screen & then some."


def test_s19_unparseable_page_is_not_reported_as_zero_results(monkeypatch):
    """Being rate limited and genuinely finding nothing are two different
    things, and must not both return an empty list."""
    import httpx
    from marquee.tools import websearch
    monkeypatch.setattr(httpx, "post",
                        lambda *a, **k: httpx.Response(200, text="<html>nope</html>"))
    r = websearch._ddg("x", 5)
    assert r["available"] is False and "rate limited" in r["hint"]


def test_s19_search_needs_no_credentials(monkeypatch):
    """Search needs no credentials at all, which is why the wizard has no step
    for it."""
    import httpx
    from marquee import config
    from marquee.tools import websearch
    monkeypatch.setattr(httpx, "post",
                        lambda *a, **k: httpx.Response(200, text=DDG_HTML))
    r = websearch.search("paterson", 5)
    assert r["available"] and r["source"] == "duckduckgo"
    assert not hasattr(config, "GOOGLE_CSE_KEY"), \
        "leftover CSE configuration must be gone"


# ── P06-P11: life memory ───────────────────────────────
def test_p06_utterances_survive_a_restart(tmp_path, monkeypatch):
    """Sessions live in the process and die with it, so what people said has to
    reach disk."""
    from marquee import config, store
    monkeypatch.setattr(config, "DATA", tmp_path)
    monkeypatch.setattr(config, "DB_PATH", tmp_path / "m.db")
    store.append_said("drove out to the coast alone this weekend, sat there all "
                      "afternoon")
    rows = store.said()
    assert len(rows) == 1 and "coast" in rows[0]["text"]


def test_p07_short_commands_are_not_treated_as_self_disclosure(tmp_path, monkeypatch):
    """"Another one" is an instruction, not a disclosure. Storing it only
    pollutes the profile."""
    from marquee import config, store
    monkeypatch.setattr(config, "DATA", tmp_path)
    monkeypatch.setattr(config, "DB_PATH", tmp_path / "m.db")
    for noise in ["no", "meh", "", "  "]:
        store.append_said(noise)
    assert store.said() == []


def test_p08_distilling_marks_rows_so_work_is_not_repeated(tmp_path, monkeypatch):
    from marquee import config, store
    monkeypatch.setattr(config, "DATA", tmp_path)
    monkeypatch.setattr(config, "DB_PATH", tmp_path / "m.db")
    store.append_said("moving to another city next month, just signed the lease")
    assert store.undistilled_count() == 1
    store.mark_distilled([r["id"] for r in store.said()])
    assert store.undistilled_count() == 0
    assert len(store.said()) == 1, \
        "marking as distilled is not deleting -- the raw words stay"


def test_p09_distiller_reports_truncation_instead_of_silence(tmp_path, monkeypatch):
    """This has bitten before: with thinking on, the whole token budget went to
    reasoning and content came back empty. Reporting "the model returned
    nothing" hides the real cause."""
    from marquee import config, memory, store
    monkeypatch.setattr(config, "DATA", tmp_path)
    monkeypatch.setattr(config, "DB_PATH", tmp_path / "m.db")
    store.append_said("moving to another city next month, just signed the lease")

    class _Msg:  content = ""
    class _Ch:   message, finish_reason = _Msg(), "length"
    class _Resp: choices = [_Ch()]
    class _Cli:
        class chat:
            class completions:
                create = staticmethod(lambda **k: _Resp())
    monkeypatch.setattr(memory, "OpenAI", lambda **k: _Cli())
    r = memory.distill()
    assert "finish_reason=length" in r["error"], r
    assert "max_tokens" in r["error"], "it has to say how to fix it"


def test_p10_distiller_needs_something_to_work_with(tmp_path, monkeypatch):
    from marquee import config, memory
    monkeypatch.setattr(config, "DATA", tmp_path)
    monkeypatch.setattr(config, "DB_PATH", tmp_path / "m.db")
    assert "error" in memory.distill()


def test_p10b_distill_waits_until_enough_has_been_said(tmp_path, monkeypatch):
    """Calling the model after every single turn is too expensive."""
    from marquee import config, memory, store
    monkeypatch.setattr(config, "DATA", tmp_path)
    monkeypatch.setattr(config, "DB_PATH", tmp_path / "m.db")
    store.append_said("moving to another city next month, just signed the lease")
    r = memory.maybe_distill()
    assert r["skipped"] and r["pending"] == 1


def test_p11_memory_reaches_the_recommendation_prompt(tmp_path, monkeypatch):
    """Stored but never fed to the model is the same as not stored."""
    from marquee import agent, config
    monkeypatch.setattr(config, "DATA", tmp_path)
    monkeypatch.setattr(config, "DB_PATH", tmp_path / "m.db")
    (tmp_path / "memory.md").write_text(
        "## Situation\n- moving to another city next month", encoding="utf-8")
    sys_msg = agent.build_context("what should I watch tonight")[0]["content"]
    assert "moving to another city" in sys_msg


# ── D: the rewatch gate is enforced in code, not by good intentions ────
def _seed(tmp_path, monkeypatch, **film):
    from marquee import config, store
    monkeypatch.setattr(config, "DATA", tmp_path)
    monkeypatch.setattr(config, "DB_PATH", tmp_path / "d.db")
    with store.connect() as con:
        con.execute("INSERT INTO watched (imdb_id,tmdb_id,title,year,rating,watched_at) "
                    "VALUES (?,?,?,?,?,?)",
                    (film["imdb_id"], film["tmdb_id"], film["title"], film["year"],
                     film["rating"], film["watched_at"]))
        con.commit()
    return store


def test_d20_mediocre_film_already_seen_is_blocked(tmp_path, monkeypatch):
    """This actually happened: it pitched Past Lives -- rated 7, watched the day
    before."""
    store = _seed(tmp_path, monkeypatch, imdb_id="tt13238346", tmdb_id=666277,
                  title="Past Lives", year=2023, rating=7.0,
                  watched_at="2026-08-30T00:00:00Z")
    why = store.rewatch_block(666277)
    assert why and "7.0" in why and "9" in why, why


def test_d21_loved_film_seen_too_recently_is_blocked(tmp_path, monkeypatch):
    from datetime import datetime, timedelta, timezone
    recent = (datetime.now(timezone.utc) - timedelta(days=200)).isoformat()
    store = _seed(tmp_path, monkeypatch, imdb_id="tt1", tmdb_id=1,
                  title="Vertigo", year=1958, rating=10.0, watched_at=recent)
    why = store.rewatch_block(1)
    assert why and "0.5" in why, why


def test_d22_loved_film_seen_long_ago_is_allowed(tmp_path, monkeypatch):
    from datetime import datetime, timedelta, timezone
    old = (datetime.now(timezone.utc) - timedelta(days=365 * 6)).isoformat()
    store = _seed(tmp_path, monkeypatch, imdb_id="tt2", tmdb_id=2,
                  title="Chungking Express", year=1994, rating=10.0, watched_at=old)
    assert store.rewatch_block(2) is None, \
        "rated 10 and unwatched for six years is exactly the case for revisiting"


def test_d23_unseen_film_is_never_blocked(tmp_path, monkeypatch):
    store = _seed(tmp_path, monkeypatch, imdb_id="tt3", tmdb_id=3,
                  title="Whatever", year=2000, rating=5.0, watched_at=None)
    assert store.rewatch_block(999999) is None


def test_d24_unrated_but_watched_is_blocked(tmp_path, monkeypatch):
    """Watched but unrated does not mean it stuck."""
    store = _seed(tmp_path, monkeypatch, imdb_id="tt4", tmdb_id=4,
                  title="Forgotten", year=1999, rating=None,
                  watched_at="2015-01-01T00:00:00Z")
    why = store.rewatch_block(4)
    assert why and "unrated" in why, why


def test_d25_loop_rejects_a_blocked_film_and_asks_for_another(tmp_path, monkeypatch):
    """A gate defined in store is worthless unless the loop actually blocks on
    it and makes the model pick again. Same lesson as _fix_imdb_id: a rule that
    lives only in the prompt is one skipped lookup away from being bypassed."""
    import json
    from types import SimpleNamespace
    from marquee import agent, config, store

    monkeypatch.setattr(config, "DATA", tmp_path)
    monkeypatch.setattr(config, "DB_PATH", tmp_path / "d.db")
    with store.connect() as con:
        con.execute("INSERT INTO watched (imdb_id,tmdb_id,title,year,rating,watched_at) "
                    "VALUES ('tt13238346',666277,'Past Lives',2023,7.0,'2026-08-30T00:00:00Z')")
        con.commit()

    def _sub(tmdb_id, title):
        return SimpleNamespace(id=f"c{tmdb_id}", function=SimpleNamespace(
            name="submit_recommendation",
            arguments=json.dumps({"tmdb_id": tmdb_id, "imdb_id": "tt0", "title": title,
                                  "year": 2023, "is_rewatch": False, "evidence": ["e1", "e2"],
                                  "reservation": "r", "confidence": 0.85,
                                  "bail_at_minute": 20, "bail_signal": "s"})))

    picks = [_sub(666277, "Past Lives"), _sub(777, "Something Else")]

    def fake_create(**kw):
        tc = picks.pop(0)
        return SimpleNamespace(choices=[SimpleNamespace(
            message=SimpleNamespace(tool_calls=[tc],
                                    model_dump=lambda **k: {"role": "assistant"}))])

    monkeypatch.setattr(agent, "client", lambda fast=False: SimpleNamespace(
        chat=SimpleNamespace(completions=SimpleNamespace(create=fake_create))))
    monkeypatch.setattr(agent, "_fix_imdb_id", lambda rec: None)
    monkeypatch.setattr(agent, "write_up", lambda *a, **k: "the prose")

    steps = []
    rec = agent.recommend("what should I watch tonight",
                          on_step=lambda n, a: steps.append(n))

    assert rec["title"] == "Something Else", \
        f"a film already seen that misses the bar must not be delivered: {rec}"
    assert "blocked" in steps, "the block has to be visible in the UI"
    assert not picks, "the model should have been made to pick again"


# ── D26-D30: watchlist and ratings stay strictly separate ──────────────
RATINGS_CSV = ("Const,Your Rating,Date Rated,Title,Title Type,Year\n"
               "tt5247022,9,2024-03-02,Paterson,movie,2016\n")
WATCHLIST_CSV = ("Position,Const,Created,Modified,Description,Title,Title Type,Year\n"
                 "1,tt0111161,2026-01-02,2026-01-02,,The Shawshank Redemption,movie,1994\n"
                 "2,tt0903747,2026-01-03,2026-01-03,,Breaking Bad,tvSeries,2008\n")


def test_d26_watchlist_is_never_imported_as_watched():
    """Both exports carry Const/Title/Title Type. Going by those alone imports
    "want to watch" as "already watched" -- and once the rewatch gate applies,
    the entire list is blacklisted forever."""
    from marquee import imdb
    rows, warn = imdb.parse(WATCHLIST_CSV)
    assert rows == [], "a watchlist must never land in watched"
    assert warn and "watchlist" in warn[0]


def test_d27_ratings_export_still_imports_normally():
    from marquee import imdb
    rows, warn = imdb.parse(RATINGS_CSV)
    assert len(rows) == 1 and rows[0]["rating"] == 9.0


def test_d28_ratings_file_is_rejected_by_the_watchlist_channel():
    from marquee import imdb
    rows, warn = imdb.parse_watchlist(RATINGS_CSV)
    assert rows == [] and warn and "ratings" in warn[0]


def test_d29_watchlist_lands_in_its_own_table(tmp_path, monkeypatch):
    from marquee import config, imdb, store
    monkeypatch.setattr(config, "DATA", tmp_path)
    monkeypatch.setattr(config, "DB_PATH", tmp_path / "w.db")
    r = imdb.import_watchlist(WATCHLIST_CSV)
    assert r["ok"] and r["imported"] == 1, r          # the series is filtered out
    assert store.watchlist_count() == 1
    assert store.watched_count() == 0, "want-to-watch films are not part of the library"
    imdb.import_watchlist(WATCHLIST_CSV)
    assert store.watchlist_count() == 1, "re-importing is idempotent"


def test_d30_watchlist_reaches_the_recommendation_prompt(tmp_path, monkeypatch):
    """Imported but never fed to the model is the same as not imported."""
    from marquee import agent, config, imdb
    monkeypatch.setattr(config, "DATA", tmp_path)
    monkeypatch.setattr(config, "DB_PATH", tmp_path / "w.db")
    imdb.import_watchlist(WATCHLIST_CSV)
    sys_msg = agent.build_context("what should I watch tonight")[0]["content"]
    assert "Shawshank" in sys_msg and "watchlist" in sys_msg


# ── C12-C14: synopsis / standout / review ──────────────
def test_c12_submit_requires_synopsis_standout_and_review():
    from marquee.tools import registry
    fn = next(t["function"] for t in registry.SCHEMAS
              if t["function"]["name"] == "submit_recommendation")
    props, req = fn["parameters"]["properties"], fn["parameters"]["required"]
    for f in ("synopsis", "standout", "review"):
        assert f in props and f in req, \
            f"{f} must be required, or the model drops it"


def test_c13_review_must_be_grounded_in_search():
    """Inventing a critic's words is worse than writing nothing -- the same
    lesson as imdb_id."""
    from marquee.tools import registry
    fn = next(t["function"] for t in registry.SCHEMAS
              if t["function"]["name"] == "submit_recommendation")
    d = fn["parameters"]["properties"]["review"]["description"]
    assert "web_search" in d and "never" in d
    assert "find nothing" in d, \
        "there has to be an explicit honest exit when nothing turns up"


def test_c14_synopsis_must_not_spoil_or_editorialise():
    from marquee.tools import registry
    fn = next(t["function"] for t in registry.SCHEMAS
              if t["function"]["name"] == "submit_recommendation")
    d = fn["parameters"]["properties"]["synopsis"]["description"]
    assert "No twists" in d and "overview" in d, d


# ── S22: hot reload ────────────────────────────────────
def test_s22_reload_watches_only_the_package_dir(monkeypatch):
    """Watching the whole working directory means every SQLite write under
    data/ restarts the server, and the conversation never gets anywhere."""
    from pathlib import Path
    from marquee import config
    from marquee.web import server

    got = {}
    monkeypatch.setattr(server, "threading", server.threading)
    import sys, types
    fake = types.ModuleType("uvicorn")
    fake.run = lambda app, **kw: got.update(app=app, **kw)
    monkeypatch.setitem(sys.modules, "uvicorn", fake)

    server.serve(open_browser=False)
    assert got["reload"] is True
    dirs = [Path(d).resolve() for d in got["reload_dirs"]]
    assert dirs == [Path(server.__file__).resolve().parent.parent]
    assert not any(Path(config.DATA).resolve() == d or
                   Path(config.DATA).resolve().is_relative_to(d) for d in dirs), \
        "with data/ inside the watch, one database write restarts everything"


def test_s22_reload_can_be_turned_off(monkeypatch):
    import sys, types
    from marquee.web import server
    got = {}
    fake = types.ModuleType("uvicorn")
    fake.run = lambda app, **kw: got.update(app=app, **kw)
    monkeypatch.setitem(sys.modules, "uvicorn", fake)
    monkeypatch.setenv("MARQUEE_RELOAD", "0")
    server.serve(open_browser=False)
    assert "reload" not in got and got["app"] is server.app


# ── R10-R14: a convergence failure is explained, then retried once ─────
def _fake_cli(monkeypatch, replies):
    """replies: the tool_calls list to return per turn (None means prose only)."""
    import json as _j
    from types import SimpleNamespace
    from marquee import agent

    def create(**kw):
        r = replies.pop(0)
        if r is None:
            return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(
                tool_calls=None, content="I think tonight you should watch On the Waterfront.",
                model_dump=lambda **k: {"role": "assistant"}))])
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(
            tool_calls=r, content=None, model_dump=lambda **k: {"role": "assistant"}))])
    monkeypatch.setattr(agent, "client", lambda fast=False: SimpleNamespace(
        chat=SimpleNamespace(completions=SimpleNamespace(create=create))))
    return agent


def _submit(tmdb_id=901, title="Some Film"):
    import json as _j
    from types import SimpleNamespace
    return [SimpleNamespace(id="c1", function=SimpleNamespace(
        name="submit_recommendation", arguments=_j.dumps({
            "tmdb_id": tmdb_id, "imdb_id": "tt0", "title": title, "year": 2023,
            "synopsis": "s", "standout": "x", "review": "r", "is_rewatch": False,
            "evidence": ["a", "b"], "reservation": "r", "confidence": 0.85,
            "bail_at_minute": 20, "bail_signal": "s"})))]


def test_r10_prose_without_submit_is_nudged_not_abandoned(tmp_path, monkeypatch):
    """The most common failure: the model treats prose as the deliverable. Prod
    it once before giving up."""
    from marquee import config
    monkeypatch.setattr(config, "DATA", tmp_path); monkeypatch.setattr(config, "DB_PATH", tmp_path/"r.db")
    agent = _fake_cli(monkeypatch, [None, _submit()])
    monkeypatch.setattr(agent, "_fix_imdb_id", lambda rec: None)
    monkeypatch.setattr(agent, "write_up", lambda *a, **k: "the prose")
    steps = []
    rec = agent.recommend("what should I watch tonight", on_step=lambda n, a: steps.append(n))
    assert rec.get("title") == "Some Film", rec
    assert "nudge_submit" in steps


def test_r11_failure_says_which_kind_of_failure(tmp_path, monkeypatch):
    from marquee import config
    monkeypatch.setattr(config, "DATA", tmp_path); monkeypatch.setattr(config, "DB_PATH", tmp_path/"r.db")
    agent = _fake_cli(monkeypatch, [None] * 40)
    rec = agent.recommend("what should I watch tonight")
    assert rec["reason"] == "prose_instead_of_submit", rec
    assert "On the Waterfront" in rec["error"], \
        "show what the model wanted to say -- that is often the answer itself"
    assert rec["tools_used"] == 0 and rec["turns"] >= 1


def test_r12_failure_is_retried_once(tmp_path, monkeypatch):
    """After the first run goes off the rails, retry on a clean context --
    replaying the same one just fails the same way."""
    from marquee import config
    monkeypatch.setattr(config, "DATA", tmp_path); monkeypatch.setattr(config, "DB_PATH", tmp_path/"r.db")
    agent = _fake_cli(monkeypatch, [None, None, None] + [_submit()])
    monkeypatch.setattr(agent, "MAX_TURNS", 3)
    monkeypatch.setattr(agent, "_fix_imdb_id", lambda rec: None)
    monkeypatch.setattr(agent, "write_up", lambda *a, **k: "the prose")
    steps = []
    rec = agent.recommend("what should I watch tonight", on_step=lambda n, a: steps.append(n))
    assert rec.get("title") == "Some Film", rec
    assert "retry" in steps, "the retry has to be visible"


def test_r13_retry_does_not_double_log_what_he_said(tmp_path, monkeypatch):
    from marquee import config, store
    monkeypatch.setattr(config, "DATA", tmp_path); monkeypatch.setattr(config, "DB_PATH", tmp_path/"r.db")
    agent = _fake_cli(monkeypatch, [None] * 80)
    monkeypatch.setattr(agent, "MAX_TURNS", 2)
    agent.recommend("drove out to the coast alone this weekend")
    assert len(store.said()) == 1, "a retry must not record the same line twice"


def test_r14_both_attempts_are_reported_when_both_fail(tmp_path, monkeypatch):
    from marquee import config
    monkeypatch.setattr(config, "DATA", tmp_path); monkeypatch.setattr(config, "DB_PATH", tmp_path/"r.db")
    agent = _fake_cli(monkeypatch, [None] * 80)
    monkeypatch.setattr(agent, "MAX_TURNS", 2)
    rec = agent.recommend("what should I watch tonight")
    assert "first_attempt" in rec, \
        "when both attempts fail, the first reason is kept too"


# ── P12-P15: expired calendar authorization has to be said out loud ────
def _fake_google(monkeypatch, refresh_error: str | None):
    """Stuff the google modules into sys.modules so _creds really runs its
    refresh branch."""
    import sys, types

    class Creds:
        expired, refresh_token, valid = True, "r", False
        def refresh(self, _req):
            if refresh_error:
                raise Exception(refresh_error)
        def to_json(self):
            return "{}"

    mods = {
        "google": types.ModuleType("google"),
        "google.auth": types.ModuleType("google.auth"),
        "google.auth.transport": types.ModuleType("google.auth.transport"),
        "google.auth.transport.requests": types.ModuleType("google.auth.transport.requests"),
        "google.oauth2": types.ModuleType("google.oauth2"),
        "google.oauth2.credentials": types.ModuleType("google.oauth2.credentials"),
        "google_auth_oauthlib": types.ModuleType("google_auth_oauthlib"),
        "google_auth_oauthlib.flow": types.ModuleType("google_auth_oauthlib.flow"),
    }
    mods["google.auth.transport.requests"].Request = object
    mods["google.oauth2.credentials"].Credentials = types.SimpleNamespace(
        from_authorized_user_file=lambda *a, **k: Creds())
    mods["google_auth_oauthlib.flow"].InstalledAppFlow = object
    for name, m in mods.items():
        monkeypatch.setitem(sys.modules, name, m)


def test_p12_expired_refresh_is_classified_not_leaked(tmp_path, monkeypatch):
    """An app in "Testing" status expires after 7 days, which is the normal
    state of that configuration rather than a fault. Handing the user a raw
    invalid_grant is useless -- what they need to know is to authorize again."""
    from marquee import config
    from marquee.tools import gcal
    monkeypatch.setattr(config, "DATA", tmp_path)
    monkeypatch.setattr(config, "TOKENS_DIR", tmp_path)
    (tmp_path / "google.json").write_text("{}")
    _fake_google(monkeypatch, "('invalid_grant: Token has been expired or revoked.', {})")

    with pytest.raises(gcal.ExpiredAuth) as e:
        gcal._creds()
    assert "authorize again" in str(e.value) and "7 days" in str(e.value)


def test_p12b_other_refresh_errors_are_not_swallowed(tmp_path, monkeypatch):
    """Only invalid_grant means expiry. Any other refresh failure propagates
    unchanged."""
    from marquee import config
    from marquee.tools import gcal
    monkeypatch.setattr(config, "DATA", tmp_path)
    monkeypatch.setattr(config, "TOKENS_DIR", tmp_path)
    (tmp_path / "google.json").write_text("{}")
    _fake_google(monkeypatch, "503 Service Unavailable")

    with pytest.raises(Exception) as e:
        gcal._creds()
    assert not isinstance(e.value, gcal.ExpiredAuth), \
        "a server-side 503 is not an expired authorization"


def _fake_googleapiclient(monkeypatch):
    """Stub `googleapiclient.discovery` into sys.modules.

    `recent_events` guards its import and returns "not installed" before
    reaching anything else, so without this the tests below never get as far as
    the code they are actually about. CI installs only the [web] extra, which is
    deliberate -- it exercises the auto-install path -- so these tests have to
    stand on their own rather than assume [google] is present.
    """
    import sys, types
    m = types.ModuleType("googleapiclient.discovery")
    m.build = lambda *a, **k: None
    monkeypatch.setitem(sys.modules, "googleapiclient", types.ModuleType("googleapiclient"))
    monkeypatch.setitem(sys.modules, "googleapiclient.discovery", m)


def test_p13_calendar_health_is_remembered_for_cheap_polling(tmp_path, monkeypatch):
    """/api/status polls constantly, so it must not hit the real Google API."""
    from marquee import config
    from marquee.tools import gcal
    _fake_googleapiclient(monkeypatch)
    monkeypatch.setattr(config, "DATA", tmp_path)
    monkeypatch.setattr(config, "DB_PATH", tmp_path / "g.db")
    monkeypatch.setattr(gcal, "_creds",
                        lambda: (_ for _ in ()).throw(gcal.ExpiredAuth("expired")), raising=True)
    gcal.recent_events(days=1)
    h = gcal.health()
    assert h["expired"] is True and h["available"] is False


def test_p14_real_failures_are_not_mislabelled_as_expired(tmp_path, monkeypatch):
    """A dead network is not an expired authorization -- telling them to
    re-authorize sends them the wrong way."""
    from marquee import config
    from marquee.tools import gcal
    _fake_googleapiclient(monkeypatch)
    monkeypatch.setattr(config, "DATA", tmp_path)
    monkeypatch.setattr(config, "DB_PATH", tmp_path / "g.db")
    monkeypatch.setattr(gcal, "_creds",
                        lambda: (_ for _ in ()).throw(OSError("connection refused")), raising=True)
    r = gcal.recent_events(days=1)
    assert r["available"] is False and not r.get("expired")
    assert "OSError" in r["hint"], "a genuine fault carries its exception type"


def test_p15_status_reports_calendar_health(tmp_path, monkeypatch):
    from marquee import config
    from marquee.tools import gcal
    _fake_googleapiclient(monkeypatch)
    from marquee.web import server
    monkeypatch.setattr(config, "DATA", tmp_path)
    monkeypatch.setattr(config, "DB_PATH", tmp_path / "g.db")
    monkeypatch.setattr(config, "TOKENS_DIR", tmp_path)
    (tmp_path / "google.json").write_text("{}")
    monkeypatch.setattr(gcal, "_creds",
                        lambda: (_ for _ in ()).throw(gcal.ExpiredAuth("expired")), raising=True)
    gcal.recent_events(days=1)
    g = server.status()["steps"]["google"]
    assert g["done"] is True and g["expired"] is True, g


# ── D31-D36: a rejected film is persisted, and blocked afterwards ──────
def _db(tmp_path, monkeypatch):
    from marquee import config, store
    monkeypatch.setattr(config, "DATA", tmp_path)
    monkeypatch.setattr(config, "DB_PATH", tmp_path / "v.db")
    return store


def test_d31_verdict_column_is_actually_written(tmp_path, monkeypatch):
    """The column existed from the first schema, but nothing ever wrote to it --
    so a rejection lived only in the in-process session and died on restart."""
    store = _db(tmp_path, monkeypatch)
    store.mark_shown(1600, "The Double Life of Véronique")
    store.mark_verdict(1600, "rejected", "seen it, didn't think much of it")
    rej = store.rejected_films()
    assert len(rej) == 1 and rej[0]["tmdb_id"] == 1600
    assert rej[0]["note"] == "seen it, didn't think much of it"


def test_d32_rejected_film_is_blocked_with_his_own_words(tmp_path, monkeypatch):
    store = _db(tmp_path, monkeypatch)
    store.mark_shown(1600, "The Double Life of Véronique")
    store.mark_verdict(1600, "rejected", "nothing to do with war please")
    why = store.rejected_block(1600)
    assert why and "nothing to do with war" in why and "Véronique" in why
    assert store.rejected_block(999) is None


def test_d33_typed_followup_counts_as_rejecting_the_last_pick(tmp_path, monkeypatch):
    """People reject by typing, not by clicking the "another one" chip.
    Recording only chip clicks loses the overwhelming majority of rejections."""
    from types import SimpleNamespace
    from marquee import agent
    store = _db(tmp_path, monkeypatch)
    sess = SimpleNamespace(msgs=[{"role": "user", "content": "x"}],
                           recs=[{"tmdb_id": 1600, "title": "Véronique"}],
                           started=True, rejected_line=lambda: "", turns=0)
    agent_cli = _fake_cli(monkeypatch, [None] * 80)
    monkeypatch.setattr(agent, "MAX_TURNS", 1)
    agent.recommend("seen it, didn't think much of it", session=sess)
    assert store.rejected_films()[0]["tmdb_id"] == 1600, \
        "a typed rejection is persisted too"


def test_d34_rejected_films_reach_the_prompt(tmp_path, monkeypatch):
    from marquee import agent
    store = _db(tmp_path, monkeypatch)
    store.mark_shown(1600, "The Double Life of Véronique")
    store.mark_verdict(1600, "rejected", "too old, the print looks muddy")
    sys_msg = agent.build_context("what should I watch tonight")[0]["content"]
    assert "Véronique" in sys_msg and "the print looks muddy" in sys_msg
    assert "never pitch these again" in sys_msg


def test_d35_marking_a_verdict_keeps_the_title(tmp_path, monkeypatch):
    """mark_shown then mark_verdict: the title must not be clobbered by an
    empty string."""
    store = _db(tmp_path, monkeypatch)
    store.mark_shown(1600, "The Double Life of Véronique")
    store.mark_verdict(1600, "rejected", "")
    assert store.rejected_films()[0]["title"] == "The Double Life of Véronique"


def test_d36_migration_adds_columns_to_an_existing_db(tmp_path, monkeypatch):
    """CREATE TABLE IF NOT EXISTS does not add columns to an existing table."""
    import sqlite3
    from marquee import config
    db = tmp_path / "old.db"
    con = sqlite3.connect(db)
    con.executescript("CREATE TABLE shown (tmdb_id INTEGER PRIMARY KEY, title TEXT,"
                      " shown_at TEXT, verdict TEXT);")
    con.commit(); con.close()
    monkeypatch.setattr(config, "DATA", tmp_path)
    monkeypatch.setattr(config, "DB_PATH", db)
    from marquee import store
    cols = {r["name"] for r in store.connect().execute("PRAGMA table_info(shown)")}
    assert {"note", "verdict_at"} <= cols


# ── C16-C17: original English titles, and posters ──────
def test_c16_prose_must_use_english_titles_in_brackets():
    """A reader who doesn't recognize a translated title gains nothing from it,
    so the Chinese directive still asks for the original English title."""
    from marquee import agent
    assert "英文原名" in agent.LANG_DIRECTIVE["zh"]
    assert "书名号" in agent.LANG_DIRECTIVE["zh"]
    assert "中文译名" in agent.LANG_DIRECTIVE["zh"]


def test_c17_poster_and_title_come_from_the_tool_not_the_model(monkeypatch):
    """The model has never seen a poster_path, so asking for one only produces
    an invention -- and left alone it tends to write a translated title."""
    from marquee import agent
    from marquee.tools import registry
    monkeypatch.setitem(registry.IMPL, "movie_details", lambda tmdb_id: {
        "imdb_id": "tt0101765", "title": "The Double Life of Véronique",
        "original_title": "La Double Vie de Véronique", "runtime": 98,
        "poster": "https://image.tmdb.org/t/p/w342/x.jpg"})
    rec = {"tmdb_id": 1600, "imdb_id": "tt9999999", "title": "两生花"}
    agent._fix_imdb_id(rec)
    assert rec["title"] == "The Double Life of Véronique", \
        "a translated title is overwritten by the tool result"
    assert rec["original_title"] == "La Double Vie de Véronique"
    assert rec["poster"].endswith("/x.jpg")
    assert rec["imdb_id"] == "tt0101765" and rec["runtime_min"] == 98


# ── C18: the submitted id has to be the film it named ──
BUDAPEST = {"tmdb_id": 120467, "title": "The Grand Budapest Hotel",
            "original_title": "The Grand Budapest Hotel", "year": "2014",
            "runtime": 99, "imdb_id": "tt2278388"}
SESAME = {"tmdb_id": 273332, "title": "Sesame Street: Let's Make Music",
          "original_title": "Sesame Street: Let's Make Music", "year": "2000",
          "runtime": 40, "imdb_id": "tt2914011"}


def _fake_tmdb(monkeypatch):
    from marquee.tools import registry, tmdb
    db = {120467: BUDAPEST, 273332: SESAME}

    def details(tmdb_id):
        # The real TMDB raises 404 for a non-existent id, and so does this fake
        # -- see C18d
        if (m := db.get(int(tmdb_id))) is None:
            raise tmdb.NotFound(f"no such TMDB resource: /movie/{tmdb_id}")
        return m

    monkeypatch.setitem(registry.IMPL, "movie_details", details)
    monkeypatch.setitem(registry.IMPL, "search_movies", lambda query, year=None:
                        [BUDAPEST] if "budapest" in query.lower() else [])


def test_c18_a_submitted_id_that_is_another_film_never_ships(monkeypatch):
    """A real incident: prodded to submit, the model skipped all research and
    filled in tmdb_id 273332 from memory ("Sesame Street: Let's Make Music")
    while the prose described "The Grand Budapest Hotel". _fix_imdb_id trusts
    the id and only the id, so it dutifully overwrote title and poster with
    Sesame Street, while year and runtime stayed the ones the model wrote --
    producing a ticket stub that was half of each film."""
    from marquee import agent
    _fake_tmdb(monkeypatch)

    # The real film is findable: correct in place rather than throwing out the
    # whole recommendation
    rec = {"tmdb_id": 273332, "title": "The Grand Budapest Hotel", "year": 2014}
    assert agent._verify_film(rec, {}) is None
    assert rec["tmdb_id"] == 120467 and rec["_tmdb_id_corrected_from"] == 273332

    # The real film is not findable: block it, and say what the id actually is
    why = agent._verify_film({"tmdb_id": 273332, "title": "A Film Nobody Can Find"}, {})
    assert why and "Sesame Street" in why and "search_movies" in why

    # A tool really did return this id this round -- writing a translated alias
    # must not be penalized
    assert agent._verify_film({"tmdb_id": 1600, "title": "两生花"},
                              {1600: "The Double Life of Véronique"}) is None
    # A failed lookup (no network, spent quota) is not the model's fault
    from marquee.tools import registry as _reg

    def _offline(tmdb_id):
        raise ConnectionError("no route to host")

    monkeypatch.setitem(_reg.IMPL, "movie_details", _offline)
    assert agent._verify_film({"tmdb_id": 999999, "title": "Whatever"}, {}) is None


# ── C18d: an id that does not exist on TMDB has to be blocked ──────────
def test_c18d_an_id_that_does_not_exist_is_the_models_fault(monkeypatch):
    """A real incident: prodded to submit, the model skipped all research and
    called submit_recommendation(tmdb_id=2634355, title="The Substance"). The
    real id is 933260; 2634355 is a 404 on TMDB. The code at the time collapsed
    "no such id" and "could not ask" into the same empty dict and let both
    through:

      _verify_film   lookup failed -> treated as a network problem -> allowed
      _fix_imdb_id   lookup failed -> returned early -> no poster, and the
                     model's invented tt11338312 left untouched

    The card shipped with a generic synopsis, an IMDb link pointing at a
    different film, and no poster. A 404 is the strongest evidence there is that
    the number was invented -- it should never be the thing that lets it
    through."""
    from marquee import agent
    _fake_tmdb(monkeypatch)

    why = agent._verify_film({"tmdb_id": 2634355, "title": "The Substance"}, {})
    assert why, "an id that does not exist on TMDB has to be blocked"
    assert "2634355" in why and "does not exist" in why
    assert "search_movies" in why and "movie_details" in why

    # But if a tool really returned it this round, that is our own data and
    # must not be penalized
    assert agent._verify_film({"tmdb_id": 2634355, "title": "The Substance"},
                              {2634355: "The Substance"}) is None


def test_c18e_a_card_with_no_face_never_ships(monkeypatch):
    """A failed lookup means no poster, no IMDb number, no year and no runtime
    -- every visible field on the stub falls back to the model's memory, which
    is exactly what _fix_imdb_id exists to prevent. It used to return silently
    and ship a faceless ticket. Now it says why, and lets the caller fail."""
    from marquee import agent
    _fake_tmdb(monkeypatch)

    ok = {"tmdb_id": 120467, "title": "The Grand Budapest Hotel"}
    assert agent._fix_imdb_id(ok) is None
    assert ok["imdb_id"] == "tt2278388"

    blank = {"tmdb_id": 2634355, "title": "The Substance", "imdb_id": "tt11338312"}
    why = agent._fix_imdb_id(blank)
    assert why and "2634355" in why, "it has to say which id could not be found"
    assert "poster" in why.lower(), \
        "it has to say the cost is a card with no face"
    assert agent._fix_imdb_id({"title": "no id at all"}), \
        "with no id whatsoever, it certainly must not ship"


def test_c19_every_recommendation_carries_its_whole_trace(tmp_path, monkeypatch):
    """They are spending two hours on one sentence saying "watch this tonight".
    Why this film has to be something they can open and read: what was looked
    up, what came back, and what the code corrected behind the scenes."""
    import json
    from types import SimpleNamespace
    from marquee import agent, config
    from marquee.tools import registry
    monkeypatch.setattr(config, "DATA", tmp_path)
    monkeypatch.setattr(config, "DB_PATH", tmp_path / "d.db")
    _fake_tmdb(monkeypatch)
    monkeypatch.setitem(registry.IMPL, "where_to_watch",
                        lambda tmdb_id, region=None: {"best": {"provider": "Max"}})

    def _tc(cid, name, args):
        return SimpleNamespace(id=cid, function=SimpleNamespace(
            name=name, arguments=json.dumps(args)))

    turns = [
        [_tc("c1", "search_movies", {"query": "budapest"})],
        [_tc("c2", "submit_recommendation", {
            "tmdb_id": 273332, "title": "The Grand Budapest Hotel", "imdb_id": "tt0",
            "year": 2014, "is_rewatch": False, "evidence": ["e1", "e2"],
            "reservation": "r", "confidence": 0.9, "where": "Netflix",
            "bail_at_minute": 20, "bail_signal": "s"})],
    ]
    monkeypatch.setattr(agent, "client", lambda fast=False: SimpleNamespace(
        chat=SimpleNamespace(completions=SimpleNamespace(
            create=lambda **kw: SimpleNamespace(choices=[SimpleNamespace(
                message=SimpleNamespace(tool_calls=turns.pop(0),
                                        model_dump=lambda **k: {"role": "assistant"}))])))))
    monkeypatch.setattr(agent, "write_up", lambda *a, **k: "the prose")

    live = []
    rec = agent.recommend("what should I watch tonight", on_result=live.append)
    tr = rec["_trace"]
    assert [e["tool"] for e in tr] == ["search_movies", "submit_recommendation", "write_up"], tr
    assert live == tr, \
        "every step streams to the UI live, not all at once at the end"

    search = tr[0]
    assert search["args"] == {"query": "budapest"}
    assert "Grand Budapest" in search["result"], \
        "the result itself is kept, not just the tool name"
    assert isinstance(search["ms"], int)

    # What the code corrected behind the scenes is the part they most need to see
    fixed = json.loads(tr[1]["result"])["corrected_by_code"]
    assert "tmdb_id" in fixed and "273332 → 120467" in fixed["tmdb_id"], fixed
    assert "Netflix → Max" in fixed["where"]


def test_c19b_trace_survives_a_failed_recommendation():
    """A failure needs the trace even more -- "did not converge" on its own says
    nothing at all."""
    from marquee import agent
    src = Path("marquee/agent.py").read_text()
    assert 'fail["_trace"] = trace' in src


def test_c19c_long_tool_results_are_clipped():
    """The whole session goes into SQLite, and one discover call can emit tens
    of kilobytes."""
    from marquee import agent
    out = agent._clip("x" * (agent.TRACE_MAX_CHARS + 500))
    assert len(out) < agent.TRACE_MAX_CHARS + 60 and "500 more characters" in out


def test_c18b_year_and_runtime_also_come_from_the_tool(monkeypatch):
    """The 2014 / 99 minutes printed on the stub are the numbers for whichever
    film the model had in mind, not for this id."""
    from marquee import agent
    _fake_tmdb(monkeypatch)
    rec = {"tmdb_id": 273332, "title": "Sesame Street: Let's Make Music",
           "year": 2014, "runtime_min": 99}
    agent._fix_imdb_id(rec)
    assert rec["year"] == 2000 and rec["runtime_min"] == 40


def test_c18c_loop_fails_honestly_instead_of_shipping_a_mixed_ticket(tmp_path, monkeypatch):
    """Blocked the maximum number of times and still mismatched: report the
    failure honestly. A card stitched from two films is worse than no card."""
    import json
    from types import SimpleNamespace
    from marquee import agent, config
    monkeypatch.setattr(config, "DATA", tmp_path)
    monkeypatch.setattr(config, "DB_PATH", tmp_path / "d.db")
    _fake_tmdb(monkeypatch)

    tc = SimpleNamespace(id="c1", function=SimpleNamespace(
        name="submit_recommendation",
        arguments=json.dumps({"tmdb_id": 273332, "title": "A Film Nobody Can Find",
                              "imdb_id": "tt0", "year": 2014, "is_rewatch": False,
                              "evidence": ["e1", "e2"], "reservation": "r",
                              "confidence": 0.9, "bail_at_minute": 20, "bail_signal": "s"})))
    monkeypatch.setattr(agent, "client", lambda fast=False: SimpleNamespace(
        chat=SimpleNamespace(completions=SimpleNamespace(create=lambda **kw: SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(
                tool_calls=[tc], model_dump=lambda **k: {"role": "assistant"}))])))))
    monkeypatch.setattr(agent, "write_up", lambda *a, **k: "the prose")

    rec = agent.recommend("what should I watch tonight")
    assert "error" in rec and rec["reason"] == "identity_mismatch", rec
    assert "Sesame Street" in rec["error"]


def test_c18f_the_substance_incident_never_ships_a_card(tmp_path, monkeypatch):
    """The same thing as C18d, through the whole loop: the model insists on an
    id that does not exist on TMDB, and the result must be an error rather than
    a card with no poster whose IMDb link points somewhere else."""
    import json
    from types import SimpleNamespace
    from marquee import agent, config
    monkeypatch.setattr(config, "DATA", tmp_path)
    monkeypatch.setattr(config, "DB_PATH", tmp_path / "d.db")
    _fake_tmdb(monkeypatch)

    tc = SimpleNamespace(id="c1", function=SimpleNamespace(
        name="submit_recommendation",
        arguments=json.dumps({"tmdb_id": 2634355, "title": "The Substance",
                              "imdb_id": "tt11338312", "year": 2024,
                              "runtime_min": 124, "is_rewatch": False,
                              "where": "MUBI (Rent/Subscription)",
                              "synopsis": "An artist struggling between making "
                                          "work and knowing who she is.",
                              "evidence": ["e1", "e2"], "reservation": "r",
                              "confidence": 0.8, "bail_at_minute": 20, "bail_signal": "s"})))
    monkeypatch.setattr(agent, "client", lambda fast=False: SimpleNamespace(
        chat=SimpleNamespace(completions=SimpleNamespace(create=lambda **kw: SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(
                tool_calls=[tc], model_dump=lambda **k: {"role": "assistant"}))])))))
    monkeypatch.setattr(agent, "write_up", lambda *a, **k: "should never get here")

    rec = agent.recommend("what should I watch tonight")
    assert "error" in rec and rec["reason"] == "identity_mismatch", rec
    assert "2634355" in rec["error"]
    assert "poster" not in rec and "_prose" not in rec, "half a card never ships"


# ── D37-D41: low confidence never ships; experiments have a quota ──────
def test_d37_low_confidence_is_blocked(monkeypatch):
    """70% confidence is too low -- if you aren't at 80%, why send it at all?
    "You might find this false" at 70% hands the burden of choosing back."""
    from marquee import agent
    why = agent._confidence_block({"confidence": 0.7})
    assert why and "70%" in why and "80%" in why
    assert agent._confidence_block({"confidence": 0.8}) is None
    assert agent._confidence_block({"confidence": 0.95}) is None


def test_d38_missing_confidence_does_not_crash_the_gate():
    from marquee import agent
    assert agent._confidence_block({}) is None
    assert agent._confidence_block({"confidence": "high"}) is None


def test_d39_against_taste_has_a_quota(tmp_path, monkeypatch):
    """The goal file says to pitch against the grain *occasionally*. Without a
    quota, the model can invoke that clause as cover every single time."""
    from marquee import agent, config, store
    monkeypatch.setattr(config, "DATA", tmp_path)
    monkeypatch.setattr(config, "DB_PATH", tmp_path / "q.db")
    assert agent._against_taste_block({"against_taste": True}) is None
    store.mark_shown(1, "An Experiment", against_taste=True)
    why = agent._against_taste_block({"against_taste": True})
    assert why and "occasionally" in why
    assert agent._against_taste_block({"against_taste": False}) is None, \
        "ordinary picks are not subject to the quota"


def test_d40_quota_frees_up_after_enough_normal_picks(tmp_path, monkeypatch):
    from marquee import agent, config, store
    monkeypatch.setattr(config, "DATA", tmp_path)
    monkeypatch.setattr(config, "DB_PATH", tmp_path / "q.db")
    store.mark_shown(1, "An Experiment", against_taste=True)
    for i in range(config.AGAINST_TASTE_EVERY):
        store.mark_shown(100 + i, f"Ordinary Film {i}")
    assert agent._against_taste_block({"against_taste": True}) is None


def test_d41_prose_is_told_not_to_repeat_the_sections():
    """Observed: the prose ended with the bail contract and "Amazon Prime
    Video", and the dedicated sections below then repeated both verbatim."""
    import inspect
    from marquee import agent
    src = inspect.getsource(agent.write_up)
    assert "不要**复述" in src or "不要复述" in src
    assert "Do NOT restate" in src
    for gone in ("Put the bail contract in its own paragraph",
                 "最后一行写在哪看", "保留意见单独成段"):
        assert gone not in src, \
            f"this instruction is the source of the duplication and must go: {gone}"


# ── M12: a follow-up asks about this film, it does not ask for another ─
def _reply_stub(content=None, tool=None, args=None):
    from types import SimpleNamespace
    tcs = None if tool is None else [SimpleNamespace(
        id="c1", function=SimpleNamespace(name=tool, arguments=__import__("json").dumps(args)))]
    return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(
        tool_calls=tcs, content=content,
        model_dump=lambda **k: {"role": "assistant", "content": content}))])


def test_m12_a_question_about_the_film_is_answered_not_swapped(tmp_path, monkeypatch):
    """Asking "did her father die?" produced a different film, and the question
    went unanswered. Follow-ups about the film just pitched are the natural next
    move, and must not be treated uniformly as "rejected, pitch another"."""
    from types import SimpleNamespace
    from marquee import agent, config, store
    from marquee.session import Session
    monkeypatch.setattr(config, "DATA", tmp_path)
    monkeypatch.setattr(config, "DB_PATH", tmp_path / "d.db")

    seen = {}

    def create(**kw):
        names = {t["function"]["name"] for t in (kw.get("tools") or [])}
        if "route" in names:
            return _reply_stub(tool="route", args={"intent": "question"})
        seen["tools"] = names
        return _reply_stub("Her father is still alive -- the remembering is "
                           "about a goodbye that never got said.")

    monkeypatch.setattr(agent, "client", lambda fast=False: SimpleNamespace(
        chat=SimpleNamespace(completions=SimpleNamespace(create=create))))

    sess = Session(msgs=[{"role": "user", "content": "went to the coast this weekend"}],
                   recs=[{"tmdb_id": 1002, "title": "Perfect Days", "year": 2023}])
    r = agent.reply("why all the remembering about her father -- did he die?",
                    session=sess)

    assert r["kind"] == "answer" and "still alive" in r["text"]
    assert "submit_recommendation" not in seen["tools"], \
        "the answer path must not be handed the tool that submits a pick"
    assert len(sess.recs) == 1, "a follow-up does not pitch another film"
    assert r["_trace"], "the answer keeps its trace too"
    with store.connect() as con:
        assert not con.execute(
            "SELECT 1 FROM shown WHERE verdict='rejected'").fetchall(), \
            "a follow-up is not a rejection of the film"


def test_m12b_unclassifiable_follow_up_falls_back_to_recommending(monkeypatch):
    """Undecidable falls back to the old path -- a broken classifier must not
    wedge the entire conversation."""
    from types import SimpleNamespace
    from marquee import agent
    from marquee.session import Session

    def boom(**kw):
        raise RuntimeError("classifier is down")

    monkeypatch.setattr(agent, "client", lambda fast=False: SimpleNamespace(
        chat=SimpleNamespace(completions=SimpleNamespace(create=boom))))
    sess = Session(msgs=[{"role": "user", "content": "x"}],
                   recs=[{"tmdb_id": 1, "title": "T", "year": 2020}])
    assert agent.route("give me another one", sess) == "recommend"
    assert agent.route("anything at all", None) == "recommend", \
        "with nothing pitched yet, there is nothing to follow up on"


# ── C20: JustWatch and provider links come from code ───
def test_c20_justwatch_and_provider_links_come_from_code(monkeypatch):
    from marquee import agent, config
    from marquee.tools import registry
    monkeypatch.setattr(config, "REGION", "US")
    monkeypatch.setitem(registry.IMPL, "where_to_watch", lambda tmdb_id, region=None: {
        "best": {"provider": "Max"}, "link": "https://www.themoviedb.org/movie/9/watch?locale=US"})

    rec = {"tmdb_id": 9, "title": "The Grand Budapest Hotel", "year": 2014,
           "where": "Netflix"}
    agent._fix_where(rec, trust_text=True)
    assert rec["justwatch"].startswith("https://www.justwatch.com/us/search?q=")
    assert "Grand+Budapest" in rec["justwatch"]
    assert rec["where_link"].endswith("watch?locale=US"), \
        "the all-providers page is surfaced too"
    assert rec["where"] == "Netflix", \
        "it checked availability itself, so its sentence stands"

    agent._fix_where(rec, trust_text=False)
    assert rec["where"] == "Max", \
        "it never checked, so the tool result wins"

    monkeypatch.setattr(config, "REGION", "GB")
    assert "/uk/" in agent._justwatch_url("Paterson", 2016), \
        "on JustWatch the UK path segment is uk, not gb"
