"""The benchmark runner: real model, real agent loop, fixed tool data."""
from __future__ import annotations
import json
import time
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime

from .. import config
from ..session import Session
from ..tools import registry
from . import checks, fixtures
from .cases import CASES, Case


@dataclass
class Cfg:
    """One configuration under test. Not just "which model" but "wired how" --
    the tool loop and the write-up can use different models, and thinking is
    itself a variable."""
    fast: str                      # used for the tool-calling loop
    main: str                      # used for writing the recommendation
    thinking: bool = False         # thinking on/off for the write-up
    label: str = ""

    @property
    def name(self) -> str:
        if self.label:
            return self.label
        f, m = _short(self.fast), _short(self.main)
        base = f if f == m else f"{f}→{m}"
        return base + ("  +think" if self.thinking else "")

    @staticmethod
    def parse(spec: str, thinking: bool = False) -> "Cfg":
        """`A` -> A everywhere; `A+B` -> A for the tool loop, B for the write-up."""
        if "+" in spec:
            a, b = spec.split("+", 1)
            return Cfg(fast=a.strip(), main=b.strip(), thinking=thinking)
        return Cfg(fast=spec.strip(), main=spec.strip(), thinking=thinking)


def _short(p: str) -> str:
    return p.rstrip("/").split("/")[-1]


class Usage:
    def __init__(self) -> None:
        self.prompt = self.completion = self.calls = 0
        self.first_token_at: float | None = None


@contextmanager
def _model(cfg: "Cfg", url: str, usage: Usage):
    """Temporarily switch the whole process to one configuration, recording
    token usage as it goes."""
    from .. import agent
    old = (config.MODEL, config.FAST_MODEL, config.BASE_URL, config.FAST_URL,
           config.DEEP_MODEL, config.DEEP_URL, config.WRITEUP_THINKING)
    config.MODEL = config.DEEP_MODEL = cfg.main
    config.FAST_MODEL = cfg.fast
    config.BASE_URL = config.FAST_URL = config.DEEP_URL = url
    config.WRITEUP_THINKING = cfg.thinking

    real_client = agent.client

    def wrapped(fast: bool = False):
        cli = real_client(fast)
        inner = cli.chat.completions.create

        def create(*a, **kw):
            t0 = time.time()
            r = inner(*a, **kw)
            if usage.first_token_at is None:
                usage.first_token_at = time.time() - t0
            u = getattr(r, "usage", None)
            if u:
                usage.prompt += u.prompt_tokens or 0
                usage.completion += u.completion_tokens or 0
            usage.calls += 1
            return r

        cli.chat.completions.create = create
        return cli

    agent.client = wrapped
    try:
        yield
    finally:
        agent.client = real_client
        (config.MODEL, config.FAST_MODEL, config.BASE_URL, config.FAST_URL,
         config.DEEP_MODEL, config.DEEP_URL, config.WRITEUP_THINKING) = old


@contextmanager
def _context(case: Case):
    """Inject the case's own taste axes / goal / feedback into context without
    touching the user's real files."""
    from .. import goal, store, taste
    old = (taste.load, goal.load, store.load_feedback, store.recently_shown,
           store.mark_shown)
    taste.load = lambda: case.taste
    goal.load = lambda: case.goal
    store.load_feedback = lambda: case.feedback
    store.recently_shown = lambda limit=30: []
    store.mark_shown = lambda *a, **k: None
    try:
        yield
    finally:
        (taste.load, goal.load, store.load_feedback, store.recently_shown,
         store.mark_shown) = old


def run_case(cfg: "Cfg", url: str, case: Case, on_log=None) -> dict:
    from .. import agent
    log = on_log or (lambda s: None)
    fixtures.install(registry)

    usage, steps = Usage(), []
    sess = Session()
    t0 = time.time()
    with _model(cfg, url, usage), _context(case):
        rec = agent.recommend(case.text, session=sess,
                              on_step=lambda n, a: steps.append(n))
        first_elapsed = time.time() - t0
        second = None
        if case.followup and "error" not in rec:
            second = agent.recommend(case.followup, session=sess,
                                     on_step=lambda n, a: steps.append(n))
    elapsed = time.time() - t0

    res = checks.run(case, rec, steps, rec.get("_prose", ""), seconds=elapsed)
    if case.followup:
        ok = (second and "error" not in second
              and second.get("title") != rec.get("title"))
        res["follow-up changed the film"] = (
            bool(ok), "" if ok else "second turn repeated the film or failed outright")

    ok, total = checks.score(res)
    dec = usage.completion / elapsed if elapsed else 0
    log(f"    {case.id:18s} {ok}/{total}  {elapsed:5.1f}s  {dec:5.1f} tok/s")
    return {
        "case": case.id, "lang": case.lang, "model": cfg.name,
        "fast_model": cfg.fast, "main_model": cfg.main, "thinking": cfg.thinking,
        "checks": {k: {"ok": v[0], "why": v[1]} for k, v in res.items()},
        "passed": ok, "total": total,
        "seconds": round(elapsed, 1), "first_turn_seconds": round(first_elapsed, 1),
        "tool_calls": len(steps), "llm_calls": usage.calls,
        "prompt_tokens": usage.prompt, "completion_tokens": usage.completion,
        "decode_tok_s": round(dec, 1),
        "title": rec.get("title"), "confidence": rec.get("confidence"),
        "prose": rec.get("_prose", ""),
        "rec": {k: v for k, v in rec.items() if not k.startswith("_")},
        "second_title": (second or {}).get("title"),
    }


def run(cfgs: list["Cfg"], url: str, cases: list[Case] | None = None,
        on_log=None, repeat: int = 1) -> dict:
    """With repeat > 1, run every case several times.

    Intermittent failures -- burning the budget without ever reaching
    submit_recommendation, say -- are invisible to a single sample. Measured:
    the same model over the same cases failed to converge 3 of 6 times on one
    run and 0 of 6 on the next. Reliability cannot be judged without repetition.
    """
    log = on_log or (lambda s: None)
    cases = cases or CASES
    rows = []
    for cfg in cfgs:
        log(f"\n  {cfg.name}")
        for c in cases:
            for i in range(repeat):
                try:
                    r = run_case(cfg, url, c, on_log=log)
                    r["run"] = i
                    rows.append(r)
                    continue
                except Exception as e:
                    pass
                log(f"    {c.id:18s} crashed")
                rows.append({"case": c.id, "lang": c.lang, "model": cfg.name,
                             "run": i, "checks": {}, "passed": 0, "total": 1,
                             "seconds": 0, "error": "crashed"})
    out = {"generated_at": datetime.now().isoformat(timespec="seconds"),
           "url": url, "rows": rows}
    save(out)
    return out


def save(data: dict) -> str:
    config.ensure_dirs()
    d = config.DATA / "bench"
    d.mkdir(exist_ok=True)
    p = d / f"{datetime.now().strftime('%Y%m%d-%H%M%S')}.json"
    p.write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")
    (d / "latest.json").write_text(json.dumps(data, ensure_ascii=False, indent=1),
                                   encoding="utf-8")
    return str(p)
