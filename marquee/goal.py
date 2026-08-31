"""The goal interview: work out what someone is actually after when they watch
films, then lay out a path to it.

Why this exists -- "a film they'll enjoy tonight" and "a film that moves them
one step toward their goal" are two different things, and sometimes they
conflict. Someone trying to broaden their taste specifically needs the system to
violate their taste axes now and then. Without asking, the system just keeps
feeding them back into their comfort zone.

The interview is multi-turn: one question at a time, until there is enough. It
is deliberately not a form, because the first answer to "what do you want out of
watching films" is almost always a polite abstraction. It takes a follow-up or
two to reach the real one.

Same discipline as the taste axes: every step needs a **decidable completion
criterion**, or you end up with a list of pleasant-sounding phase names that
nothing can ever verify.
"""
from __future__ import annotations
import json
from datetime import datetime

from openai import OpenAI

from . import config, sampling, store

GOAL_MD = "goal.md"
MAX_QUESTIONS = 6


def path():
    config.ensure_dirs()
    return config.DATA / GOAL_MD


ASK = {"type": "function", "function": {
    "name": "ask_next",
    "description": "Not enough yet -- ask one more question",
    "parameters": {"type": "object", "properties": {
        "question": {"type": "string",
                     "description": "One question only. Conversational, short, concrete."},
        "why": {"type": "string",
                "description": "What you are trying to establish with it (not shown to them)"}},
        "required": ["question", "why"]}}}

SUBMIT = {"type": "function", "function": {
    "name": "submit_goal",
    "description": "Enough has been established -- submit the goal and the path",
    "parameters": {"type": "object", "properties": {
        "goal": {"type": "string",
                 "description": "One sentence, in their own words as far as "
                                "possible. Do not elevate it or make it sound "
                                "grander than they did."},
        "restated": {"type": "string",
                     "description": "Their goal restated in operational terms: "
                                    "what kind of viewing counts as movement "
                                    "toward it"},
        "steps": {"type": "array", "description": "3-6 steps, nearest first",
                  "items": {"type": "object", "properties": {
                      "name": {"type": "string"},
                      "what": {"type": "string",
                               "description": "What this step concretely involves"},
                      "done_when": {"type": "string",
                                    "description": "A **decidable** completion "
                                                   "criterion. 'Watch 8 slow films "
                                                   "from different countries and be "
                                                   "able to articulate how at least "
                                                   "3 of them differ' is decidable; "
                                                   "'developed better taste' is not."},
                      "est_films": {"type": "integer"}},
                      "required": ["name", "what", "done_when", "est_films"]}},
        "current_step": {"type": "integer",
                         "description": "Which step their existing watch history "
                                        "puts them on"},
        "current_evidence": {"type": "string",
                             "description": "What justifies placing them on that "
                                            "step. Cite specific films they have "
                                            "watched. If the history is too thin, "
                                            "say so rather than forcing a call."},
        "tension_with_taste": {"type": "string",
                               "description": "When this goal requires "
                                              "**deliberately violating** their "
                                              "taste axes. If the goal is to "
                                              "broaden, that means regularly "
                                              "pitching outside the comfort zone. "
                                              "Write 'none' if there is no "
                                              "conflict."}},
        "required": ["goal", "restated", "steps", "current_step",
                     "current_evidence", "tension_with_taste"]}}}

SYSTEM = """You are running a short interview to find out **what this person is
actually after when they watch films**.

This is not a questionnaire. Ask one question at a time and let their answer
decide the next one. At most {max_q} questions.

## What you are digging for

The first answer to a question like this is usually an abstraction -- "watch
more good films", "develop better taste". Neither converts into a
recommendation strategy. Keep going until you reach something operational:

- working through a specific list, or filling a specific gap
  (-> recommendations should advance in order, and be countable)
- wanting something to say when films come up in conversation
  (-> pitch films with discourse around them)
- wanting to understand why they like a certain kind of film
  (-> pitch control cases, even counter-examples)
- wanting to stop watching the same thing forever
  (-> pitch **deliberately** outside the comfort zone, and say that you are)
- just unwinding before sleep
  (-> nothing demanding; this is a perfectly legitimate goal)

These imply completely different, sometimes opposite, strategies. That is why
it has to be asked rather than assumed.

## Rules

1. **One question at a time.** Don't fire off three at once.
2. **Ask concrete, not abstract.** "Which film recently left you wanting more?"
   is far more useful than "what kind of viewing experience do you seek?"
3. **Never elevate what they said.** If they say they want to unwind, they want
   to unwind -- don't repackage it as "seeking the poetry of the everyday".
4. By question {max_q} you must submit. Don't let it run on.
5. If their first message already makes it clear, two or three questions is
   plenty.
6. Keep it conversational and short.

{lang_rule}

## Their existing watch history

{history}
"""


def _history_brief() -> str:
    from . import store
    t = store.taste_snapshot(top_n=25)
    if not t["total"]:
        return ("(no history yet -- when judging which step they are on, say the "
                "evidence is insufficient)")
    return json.dumps({"total": t["total"],
                       "rated_high": [f"{m['title']} {m['rating']}" for m in t["loved"][:15]],
                       "rated_low": [f"{m['title']} {m['rating']}" for m in t["disliked"][:8]]},
                      ensure_ascii=False)


def turn(history: list[dict]) -> dict:
    """One interview turn. `history` is [{role, content}, ...].

    Returns {"question": ...} to keep going, or {"goal": {...}} when done.
    """
    from .agent import LANG_DIRECTIVE, user_lang

    asked = sum(1 for m in history if m.get("role") == "assistant")
    # Follow the language they are answering in -- same reasoning as
    # agent.user_lang(): decide in code, then issue the directive in the target
    # language, where it outweighs the wall of English above it.
    said = " ".join(m.get("content") or "" for m in history
                    if m.get("role") == "user")
    msgs = [{"role": "system",
             "content": SYSTEM.format(max_q=MAX_QUESTIONS, history=_history_brief(),
                                      lang_rule=LANG_DIRECTIVE[user_lang(said)])},
            *history]
    if asked >= MAX_QUESTIONS - 1:
        msgs.append({"role": "user",
                     "content": "(That is enough. Call submit_goal now.)"})

    cli = OpenAI(base_url=config.FAST_URL, api_key="not-needed")
    r = cli.chat.completions.create(
        model=config.FAST_MODEL, messages=msgs,
        tools=[SUBMIT] if asked >= MAX_QUESTIONS - 1 else [ASK, SUBMIT],
        max_tokens=1200,
        extra_body={"chat_template_kwargs": {"enable_thinking": False},
                    **sampling.body(config.FAST_MODEL, thinking=False)})
    m = r.choices[0].message
    if not m.tool_calls:
        return {"question": m.content or "Tell me a bit more?"}

    tc = m.tool_calls[0]
    args = json.loads(tc.function.arguments or "{}")
    if tc.function.name == "submit_goal":
        args["_created_at"] = datetime.now().strftime("%Y-%m-%d")
        save(args)
        return {"goal": args}
    return {"question": args.get("question", "Tell me a bit more?"),
            "_why": args.get("why", "")}


# ── Saved as hand-editable Markdown ─────────────────────
def render(g: dict) -> str:
    cur = g.get("current_step", 1)
    L = ["# Viewing goal", "",
         f"> Interviewed {g.get('_created_at', '')}. **This file is read into "
         f"every recommendation, and you can edit it by hand.**",
         "", f"## {g['goal']}", "", g.get("restated", ""), ""]
    if t := g.get("tension_with_taste"):
        if t.strip().lower() not in ("none", "无", ""):
            L += ["### Where this conflicts with the taste axes", "",
                  "*At these moments a recommendation should deliberately go "
                  "against current preferences, and say why.*", "", t, ""]
    L += ["## Path", ""]
    for i, s in enumerate(g.get("steps", []), 1):
        mark = "▶︎" if i == cur else ("✓" if i < cur else " ")
        L += [f"### {mark} Step {i} · {s['name']}"
              + ("  **← you are here**" if i == cur else ""),
              "", s["what"], "",
              f"**Done when**  {s['done_when']}",
              f"**Roughly**  {s.get('est_films', '?')} films", ""]
    L += ["## Why they are placed here", "", g.get("current_evidence", ""), ""]
    return "\n".join(L)


def save(g: dict) -> None:
    """Write the goal back.

    Once someone has hand-edited goal.md, render() must never overwrite it. The
    file says at the top that it can be edited by hand, while the background
    reassess runs on every prefetch -- so a single step change would silently
    wipe out whatever they wrote, and all they would see is their own words
    inexplicably gone.
    """
    _save_json(g)
    if not g.get("_user_edited"):
        path().write_text(render(g), encoding="utf-8")


def _save_json(g: dict) -> None:
    config.ensure_dirs()          # this used to piggyback on path() creating the
                                  # directory; reordering means doing it here
    (config.DATA / "goal.json").write_text(
        json.dumps(g, ensure_ascii=False, indent=1), encoding="utf-8")


def save_markdown(text: str) -> dict:
    """Their own edited text. From here on the file belongs to them and the
    program stops regenerating it."""
    text = (text or "").strip()
    if not text:
        return {"error": "The text is empty", "code": "goal_empty"}
    config.ensure_dirs()
    path().write_text(text + "\n", encoding="utf-8")
    g = load_json()
    g["_user_edited"] = True
    g["_edited_at"] = datetime.now().strftime("%Y-%m-%d")
    _save_json(g)
    return {"ok": True, "edited_at": g["_edited_at"]}


def set_current_step(i: int) -> dict:
    """Move the current step by hand. The background reassessment adjusts it
    automatically, but the final say should be theirs."""
    g = load_json()
    if not g:
        return {"error": "No goal set yet", "code": "no_goal"}
    n = len(g.get("steps", []))
    if not (1 <= i <= n):
        return {"error": f"Step must be between 1 and {n}",
                "code": "bad_step", "max": n}
    g["current_step"] = i
    g["_reassessed_at"] = datetime.now().strftime("%Y-%m-%d")
    save(g)
    return {"ok": True, "current_step": i}


def revert_to_generated() -> dict:
    """Roll back to the generated version after an edit goes wrong."""
    g = load_json()
    if not g:
        return {"error": "No goal set yet", "code": "no_goal"}
    g.pop("_user_edited", None)
    g.pop("_edited_at", None)
    _save_json(g)
    path().write_text(render(g), encoding="utf-8")
    return {"ok": True}


def load() -> str:
    p = path()
    return p.read_text(encoding="utf-8") if p.exists() else ""


def load_json() -> dict:
    p = config.DATA / "goal.json"
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}


def has_goal() -> bool:
    return path().exists()


# ── Background reassessment: which step are they on now ─────────────────
REASSESS = {"type": "function", "function": {
    "name": "submit_progress",
    "description": "Submit a fresh judgement of which step they are on",
    "parameters": {"type": "object", "properties": {
        "current_step": {"type": "integer"},
        "changed": {"type": "boolean",
                    "description": "Whether this differs from the last judgement"},
        "evidence": {"type": "string",
                     "description": "Cite specific films they have newly watched. "
                                    "With too little new history, say the evidence "
                                    "is insufficient and the previous call stands."},
        "next_nudge": {"type": "string",
                       "description": "What upcoming recommendations should lean "
                                      "toward in order to reach the next step"}},
        "required": ["current_step", "changed", "evidence", "next_nudge"]}}}


def reassess() -> dict:
    """After new films get watched, re-judge which step of the path they are on.

    Runs alongside the background prefetch -- a goal should not be something you
    set once and never revisit.
    """
    g = load_json()
    if not g:
        return {"error": "No goal set yet", "code": "no_goal"}

    with store.connect() as con:
        recent = [dict(r) for r in con.execute(
            "SELECT title,year,rating,watched_at FROM watched "
            "WHERE watched_at IS NOT NULL ORDER BY watched_at DESC LIMIT 30")]

    cli = OpenAI(base_url=config.FAST_URL, api_key="not-needed")
    r = cli.chat.completions.create(
        model=config.FAST_MODEL,
        messages=[{"role": "user", "content":
                   f"Here is their viewing goal and path:\n\n{load()}\n\n"
                   f"Here is what they have watched recently:\n"
                   f"{json.dumps(recent, ensure_ascii=False)}\n\n"
                   f"Which step are they on now? Base the judgement on the "
                   f"specific films watched. If the evidence is thin, say so "
                   f"honestly and leave the previous call standing -- do not "
                   f"advance the step just to show progress."}],
        tools=[REASSESS], max_tokens=900,
        extra_body={"chat_template_kwargs": {"enable_thinking": False},
                    **sampling.body(config.FAST_MODEL, thinking=False, temperature=0.3)})
    m = r.choices[0].message
    if not m.tool_calls:
        return {"error": "The model returned no judgement"}

    p = json.loads(m.tool_calls[0].function.arguments)
    if p.get("current_step") and p["current_step"] != g.get("current_step"):
        g["current_step"] = p["current_step"]
        g["current_evidence"] = p.get("evidence", "")
        g["_reassessed_at"] = datetime.now().strftime("%Y-%m-%d")
        save(g)
    return p


def current_step_brief() -> str:
    """One-line summary for the recommendation context."""
    g = load_json()
    if not g:
        return ""
    steps = g.get("steps", [])
    i = g.get("current_step", 1)
    if not (1 <= i <= len(steps)):
        return ""
    s = steps[i - 1]
    return (f"Step {i}/{len(steps)}, {s['name']} -- {s['what']}  "
            f"Done when: {s['done_when']}")
