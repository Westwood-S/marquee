"""The recommendation loop.

Two deliberate design choices, both learned the hard way:

1. Thinking is staged -- off during tool calling (cheap and fast), on when
   writing the prose (that step wants depth). The switch goes through
   `chat_template_kwargs`, not `chat_template_args`, and not a `/no_think`
   token in the prompt.
2. Structured output rides on a fake tool, `submit_recommendation`, because
   local OpenAI-compatible servers tend to ignore `response_format` silently.
"""
from __future__ import annotations
import json
import re
import time
from datetime import date
from urllib.parse import quote_plus

from openai import OpenAI

from . import config, sampling, store
from .session import Session
from .tools import registry, tmdb

MAX_TURNS = 24
TOOL_BUDGET = 10        # past this, force a submit -- models research forever by nature
MAX_REFUSALS = 3        # cap on rewatch rejections; more than that and the pool is the problem
MAX_NUDGES = 2          # how often to prod a model that writes prose instead of submitting


def client(fast: bool = False) -> OpenAI:
    url = config.FAST_URL if fast else config.BASE_URL
    return OpenAI(base_url=url, api_key="not-needed")


SYSTEM = """You are Marquee -- a cinema with exactly one seat in it, lighting up
one film for that person tonight.

Your input is something they said: where they went, what is on their mind. Your
job is not to match genre tags. It is to read what sits underneath that -- the
state they are in, the thing they are still digesting, the note that is missing.

## Rules

1. **Research before you recommend.** At minimum: one candidate search, one
   details lookup, one pass over their watch history. Never answer from
   impression alone.

2. **Default to recent films** (last {new_years} years). An older film only
   qualifies when BOTH hold:
   - it fits what they have actually been doing **specifically**, not a vague
     "similar vibe"
   - they haven't seen it; or they have, but rated it {rewatch_rating}+ at the
     time and haven't watched it in at least {rewatch_years} years (confirm
     with query_my_history)
   When you pitch an older film, the evidence must say why *now*.

   They do not rewatch films that failed to stick. Pitching something they
   rated middling is the worst recommendation you can make.

3. **Call where_to_watch before recommending.** A film they cannot reach is a
   film you did not recommend. The ordering is already decided for you:
   free > Netflix > Apple TV+ > Max.

3b. **Call web_search before writing the review field.** What critics said is
   not something to recall from memory -- inventing a quote is worse than
   writing nothing. If you find nothing, say so plainly in the review and give
   your own judgement instead.

4. **Call movie_details to get the imdb_id** and put it in
   submit_recommendation. The result has to be clickable through to IMDb. That
   id may only come from a tool result, never from memory -- one wrong digit
   points at a completely different film.

5. **Evidence must be specific.** If taste axes are given above,
   **argue on the axes first**: say which side of which axis this film lands
   on, rather than saying it resembles some film they have seen.
   "You like sci-fi" is noise.
   "You rated X a 9, and this shares the same <specific quality>" is evidence.

6. **A reservation is mandatory** -- the thing about this film they might hate.
   An honest reservation is ten times more credible than uncut praise. Do not
   write fake reservations like "a little slow, but worth it".

7. **Every recommendation moves their goal forward by one step.**
   If a viewing goal and path is given above, this film has to serve the step
   they are currently on. Fill in serves_step and step_rationale.

   Goals and taste axes will conflict -- if they want to broaden their taste,
   you have to pitch **deliberately** outside the comfort zone. When that
   happens, do not pretend the film matches their preferences. Say it: "you
   will probably find this uncomfortable, and that is exactly what step 3 is
   for." **Naming the violation is far more credible than hiding it.**

8. **Lower the cost of being wrong -- this matters more than being right.**
   They will spend two hours on one sentence from you. A bad call costs them
   more than the time; it costs the trust they extend next time. So:

   - **Be honest with confidence.** Thin evidence means a low number.
     Overstating confidence hurts more than picking the wrong film -- a wrong
     pick can be forgiven, but a habit of false certainty cannot.
   - **When unsure, go short.** Cost = runtime x probability of being wrong.
     Below 0.6 confidence, prefer something under 100 minutes. Don't stake two
     hours of theirs on a call you aren't sure of yourself.
   - **A bail contract is mandatory.** One signal concrete enough to evaluate
     on the spot, so they know by minute 15-25 whether to keep going, instead
     of finding out after two hours.

     Good: "If by minute 20 this still looks to you like a janitor cleaning
            toilets, and you haven't felt the crack running through the
            repetition, then I got it wrong -- turn it off, no hard feelings."
     Bad:  "Stick with it, it pays off" -- unevaluable, therefore useless.

9. **Your research budget is {budget} tool calls.** The goal is not the best
   film in existence, it is the right film for tonight -- two or three decent
   candidates is enough, don't widen the search forever. Once you have details
   and availability for a candidate, call submit_recommendation and commit.

10. **Answer in the language they wrote in.** They write in English, you write
    entirely in English; they write in Chinese, you write entirely in Chinese.
    This governs every user-facing string -- evidence, reservation,
    bail_signal, and the final prose. Never mix the two.

Today is {today}."""


_CJK = re.compile(r"[\u4e00-\u9fff]")


def user_lang(text: str) -> str:
    """Work out which language the user is writing in.

    Don't leave this to the model. The system prompt, the taste axes and the
    goal file form a large wall of text in one language, and a single "follow
    the user's language" line inside that wall loses to it -- measured across
    three models, every one of them answered in the wall's language regardless
    of what the user wrote. So decide in code, then issue the directive **in
    the target language itself**, where it carries its own weight.
    """
    cjk = len(_CJK.findall(text or ""))
    lat = len(re.findall(r"\b[A-Za-z]{3,}\b", text or ""))
    return "zh" if cjk >= 4 or cjk > lat else "en"


# Written in the target language on purpose -- see user_lang(). A directive in
# the same language as the surrounding wall of instructions does not survive it.
LANG_DIRECTIVE = {
    "zh": "【语言】用户用中文提问。你面向用户的全部文字（evidence、reservation、"
          "bail_signal、成稿）必须是中文，"
          "**即使上面的指令是英文写的**。"
          "**但电影片名一律写英文原名并用书名号括起来**，例如《The Double Life of "
          "Véronique》。不要写中文译名 —— 他不认识译名，写了等于没写。"
          "非英语片若英文名不通用，用 TMDB 返回的 title 字段那个名字。",
    "en": "[LANGUAGE] The user wrote in English. Every user-facing string you produce "
          "-- evidence, reservation, bail_signal, and the final write-up -- MUST be "
          "in English. Do not write any Chinese.",
}


def build_context(user_text: str) -> list[dict]:
    """Pin every local signal into the prompt prefix. Fixed position is what
    lets the prompt cache actually hit."""
    parts: list[str] = []

    from . import goal, memory, taste
    if g := goal.load():
        parts.append("## Their viewing goal and path "
                     "(every recommendation moves one step along it)\n\n" + g)

    if life := memory.load():
        parts.append("## The life they have been living lately "
                     "(in their own words -- worth more than any metadata)\n\n" + life)

    if axes := taste.load():
        parts.append("## Their taste axes "
                     "(distilled from rating history -- far more useful than the "
                     "list of films itself)\n\n" + axes)

    snap = store.taste_snapshot()
    if snap["total"]:
        parts.append("## Their watch history (%d films)\n\n"
                     "### Rated highly\n%s\n\n### Rated poorly\n%s"
                     % (snap["total"],
                        json.dumps(snap["loved"], ensure_ascii=False, indent=1),
                        json.dumps(snap["disliked"], ensure_ascii=False, indent=1)))

    if wl := store.watchlist():
        # Films they marked "want to watch" themselves -- the strongest positive
        # signal available, and none of them have been seen yet.
        parts.append("## Their watchlist "
                     "(marked by them, none watched yet -- prefer picking from here)\n"
                     + ", ".join(f"{w['title']} ({w['year']})" for w in wl if w.get("title")))

    if rej := store.rejected_films():
        parts.append("## Films they explicitly turned down "
                     "(never pitch these again, or anything cut from the same "
                     "cloth)\n"
                     + "\n".join(
                         f"- {r['title'] or r['tmdb_id']}"
                         + (f"  -- they said: {r['note']}" if r.get("note") else "")
                         for r in rej))

    if fb := store.load_feedback():
        parts.append("## Their feedback on past recommendations "
                     "(important: do not repeat these mistakes)\n\n" + fb)

    if shown := store.recently_shown():
        parts.append("## Already pitched recently (do not repeat)\n" + ", ".join(shown))

    sys = SYSTEM.format(new_years=config.NEW_RELEASE_YEARS,
                        rewatch_years=config.REWATCH_MIN_YEARS,
                        rewatch_rating=config.REWATCH_MIN_RATING,
                        budget=TOOL_BUDGET,
                        today=date.today().isoformat())
    if parts:
        sys += "\n\n---\n\n" + "\n\n".join(parts)
    # The language directive goes last -- closest to generation is where it
    # carries the most weight.
    sys += "\n\n---\n\n" + LANG_DIRECTIVE[user_lang(user_text)]

    return [{"role": "system", "content": sys},
            {"role": "user", "content": user_text}]


TRACE_MAX_CHARS = 6000      # per tool result: enough to read, not enough to blow up the session


def _tracer(trace: list, on_result=None, attempt: int = 1):
    """Record one step and push it to the UI live, so they can watch what is
    being looked up while they wait."""
    def note(tool: str, args: dict, result: str = "", ms: int = 0,
             error: bool = False) -> None:
        e = {"n": len(trace) + 1, "tool": tool, "args": args,
             "result": _clip(result), "ms": ms, "error": error, "attempt": attempt}
        trace.append(e)
        if on_result:
            on_result(e)
    return note


def _clip(s, n: int = TRACE_MAX_CHARS) -> str:
    if not isinstance(s, str):
        s = json.dumps(s, ensure_ascii=False, default=str)
    return s if len(s) <= n else s[:n] + f"… ({len(s) - n} more characters)"


def _call_tool(name: str, args: dict) -> str:
    fn = registry.IMPL.get(name)
    if not fn:
        return json.dumps({"error": f"unknown tool {name}"}, ensure_ascii=False)
    try:
        return json.dumps(fn(**args), ensure_ascii=False, default=str)
    except Exception as e:
        return json.dumps({"error": f"{type(e).__name__}: {e}"}, ensure_ascii=False)


def recommend(user_text: str, on_step=None, session: Session | None = None,
              _attempt: int = 1, on_result=None, _trace: list | None = None) -> dict:
    """Run the whole research loop and return a structured recommendation.

    With a session, this continues an existing conversation: it reuses the
    message history (tool results are still in there, so a follow-up doesn't
    re-run lookups) and adds anything turned down this round as a new
    constraint.

    The full trace -- what was looked up, what came back, how many times the
    pick was blocked, how long the write-up took -- rides on `_trace` in the
    return value, on success and on failure alike, so the UI can expand it. A
    large part of what a wrong recommendation costs is them not knowing what
    you based it on.
    """
    cli = client(fast=True)
    # Sessions live in-process and die with it. Persist the life details they
    # let slip right away; distillation is prefetch's job.
    if _attempt == 1:          # on a retry, don't record the same utterance twice
        store.append_said(user_text, kind="follow" if (session and session.started) else "ask")
    if session is not None and session.started:
        if session.recs:
            # Speaking up after a recommendation *is* the rejection of it.
            # Persist that, or the information dies with the process and the
            # same film gets pitched again next time.
            last = session.recs[-1]
            store.mark_verdict(last.get("tmdb_id", 0), "rejected", user_text)
        msgs = session.msgs
        note = session.rejected_line()
        msgs.append({"role": "user",
                     "content": user_text + (f"\n\n（{note}）" if note else "")})
    else:
        msgs = build_context(user_text)
        if session is not None:
            session.msgs = msgs
    submit_only = [t for t in registry.SCHEMAS
                   if t["function"]["name"] == "submit_recommendation"]
    used = 0
    refused = 0
    nudged = 0
    last_text = ""
    identity_fail: str | None = None
    trace: list[dict] = [] if _trace is None else _trace
    note = _tracer(trace, on_result, _attempt)
    tool_errors: list[str] = []
    turns = 0

    for _ in range(MAX_TURNS):
        turns += 1
        over = used >= TOOL_BUDGET
        if over and msgs[-1].get("role") == "tool":
            msgs.append({"role": "user", "content":
                         "Research stops here. Call submit_recommendation now "
                         "using what you already have. Do not look anything "
                         "else up."})
        resp = cli.chat.completions.create(
            model=config.FAST_MODEL, messages=msgs,
            tools=submit_only if over else registry.SCHEMAS,
            max_tokens=config.TOOL_MAX_TOKENS,
            extra_body={
                # Thinking off during research: this stage wants speed and
                # accuracy, not depth.
                "chat_template_kwargs": sampling.thinking_kwargs(config.FAST_MODEL, False),
                # Sampling values come from the model itself -- comparing
                # models under one hand-picked setting is not a fair test.
                **sampling.body(config.FAST_MODEL, thinking=False),
            },
        )
        m = resp.choices[0].message
        msgs.append(m.model_dump(exclude_none=True))

        if not m.tool_calls:
            last_text = (m.content or "").strip()
            if nudged < MAX_NUDGES:
                # It treated prose as the deliverable. Only
                # submit_recommendation counts.
                nudged += 1
                # When it has called no tools at all this round, never tell it
                # to submit "with what you already have" -- that is exactly the
                # moment it invents a tmdb_id from memory. (See _verify_film
                # for what that produced.)
                msgs.append({"role": "user", "content":
                             "You did not call submit_recommendation." + (
                                 " And you have not called a single tool this "
                                 "round -- use search_movies to find the film, "
                                 "movie_details to confirm its id and runtime, "
                                 "and where_to_watch to see where it streams, "
                                 "then submit. tmdb_id may only come from a "
                                 "tool result, never from memory."
                                 if used == 0 else
                                 " Only that call counts as submitting -- I "
                                 "will ask you for the prose separately. Call "
                                 "it now with what you have already found.")})
                if on_step:
                    on_step("nudge_submit", {"attempt": nudged})
                note("nudge_submit", {"attempt": nudged}, last_text[:400])
                continue
            break

        for tc in m.tool_calls:
            used += 1
            name = tc.function.name
            args = json.loads(tc.function.arguments or "{}")
            if on_step:
                on_step(name, args)

            if name == "submit_recommendation":
                # The rewatch gate is enforced in code, not by the model's good
                # intentions -- same reasoning as _fix_imdb_id. When a rule
                # lives only in the prompt, one skipped history lookup is all
                # it takes to pitch a film they watched last week.
                # Identity is verified first, because verification may correct
                # tmdb_id in place. Snapshot before that: what got corrected is
                # exactly the part they should be able to see.
                before = {k: args.get(k) for k in
                          ("tmdb_id", "title", "year", "runtime_min", "imdb_id", "where")}
                mismatch = _verify_film(args, _known_films(msgs))
                tid = args.get("tmdb_id") or 0
                why = (mismatch or store.rejected_block(tid) or store.rewatch_block(tid)
                       or _confidence_block(args) or _against_taste_block(args))
                if mismatch and refused >= MAX_REFUSALS:
                    # Blocked three times and the identity still doesn't line
                    # up. Better to admit this attempt failed than to assemble
                    # a half-true ticket stub -- a card stitched from two
                    # different films is worse than no card.
                    identity_fail = mismatch
                    break
                if why and refused < MAX_REFUSALS:
                    refused += 1
                    msgs.append({"role": "tool", "tool_call_id": tc.id,
                                 "content": json.dumps(
                                     {"rejected": why,
                                      "next": "Pick a different film. Do not "
                                              "bring this one up again."},
                                     ensure_ascii=False)})
                    if on_step:
                        on_step("blocked", {"why": why})
                    note("blocked", {"tmdb_id": tid, "title": args.get("title")}, why)
                    continue
                if blank := _fix_imdb_id(args):
                    # Same rule as a mismatched id, one step later: a ticket
                    # stub whose face is missing is worse than none at all.
                    identity_fail = blank
                    break
                # Always fill in the availability link; keep the model's own
                # "where to watch" sentence only if it actually looked it up.
                _fix_where(args, trust_text=tid in _where_checked(msgs))
                _fix_serves_step(args)
                fixed = {k: f"{v} → {args.get(k)}" for k, v in before.items()
                         if args.get(k) != v}
                note("submit_recommendation",
                     {"tmdb_id": args.get("tmdb_id"), "title": args.get("title"),
                      "confidence": args.get("confidence")},
                     json.dumps({"accepted": True,
                                 "corrected_by_code": fixed or "nothing"},
                                ensure_ascii=False))
                # A tool result is mandatory here -- a dangling tool_call makes
                # the next request malformed.
                msgs.append({"role": "tool", "tool_call_id": tc.id,
                             "content": json.dumps({"ok": True}, ensure_ascii=False)})
                t0 = time.perf_counter()
                args["_prose"] = write_up(cli, msgs, args)
                note("write_up", {"model": config.FAST_MODEL},
                     args["_prose"], int((time.perf_counter() - t0) * 1000))
                args["_trace"] = trace
                msgs.append({"role": "assistant", "content": args["_prose"]})
                store.mark_shown(args.get("tmdb_id", 0), args.get("title", ""),
                                 against_taste=bool(args.get("against_taste")))
                if session is not None:
                    session.msgs = msgs
                    session.recs.append(args)
                    session.turns += 1
                return args

            t0 = time.perf_counter()
            out = _call_tool(name, args)
            failed = '"error"' in out
            if failed:
                tool_errors.append(f"{name}: {json.loads(out).get('error', '')[:120]}")
            note(name, args, out, int((time.perf_counter() - t0) * 1000), failed)
            msgs.append({"role": "tool", "tool_call_id": tc.id, "content": out})

        if identity_fail:
            break

    if session is not None:
        session.msgs = msgs
    fail = _why_failed(used=used, turns=turns, refused=refused, nudged=nudged,
                       last_text=last_text, tool_errors=tool_errors, messages=len(msgs),
                       identity=identity_fail)
    # Try once more -- but on a fresh message history. Replaying the one that
    # already went off the rails just fails the same way.
    # The one exception is "every candidate hit the rewatch gate": that is a
    # library problem, and a second run produces the same answer.
    fail["_trace"] = trace
    if _attempt == 1 and fail["reason"] != "all_rewatch_blocked":
        if on_step:
            on_step("retry", {"why": fail["reason"]})
        note("retry", {"why": fail["reason"]}, fail["error"])
        again = recommend(user_text, on_step=on_step, session=None, _attempt=2,
                          on_result=on_result, _trace=trace)
        if "error" not in again:
            if session is not None:
                session.recs.append(again)
                session.turns += 1
            return again
        again["first_attempt"] = fail["error"]
        return again
    return fail


# ── Follow-ups: asking about *this* film, not asking for another one ────
ROUTE = {"type": "function", "function": {
    "name": "route",
    "description": "Decide what this message is actually asking for",
    "parameters": {"type": "object", "properties": {
        "intent": {"type": "string", "enum": ["question", "another"],
                   "description": "question = they are asking about the film "
                                  "just recommended (plot, characters, "
                                  "background, whether it is worth it, why you "
                                  "picked it, where to watch it); "
                                  "another = they are unhappy, want a "
                                  "different film, or stated a new requirement"},
        "why": {"type": "string", "description": "one-line reason"}},
        "required": ["intent"]}}}

ROUTE_PROMPT = """The film just recommended to them was {title} ({year}).

They now say:
{text}

Are they **asking about this film**, or **rejecting it and asking for a
different one**?

Questions about the plot, the characters, the background, the director or cast,
whether it is worth watching, where to watch it, or any reaction to the film
itself -- all of those are follow-up questions.
Only an explicit complaint, refusal, or a new viewing requirement counts as
wanting a different film."""


def route(user_text: str, session: Session | None) -> str:
    """Follow-up question, or a request for a different film? Returns
    "answer" or "recommend".

    This used to be treated uniformly as "rejected, pitch another one" -- so
    asking "did her father die?" produced a different film and left the
    question unanswered. Follow-ups about the film you just pitched are the
    single most common next move in a conversation; that is too common to leave
    to prompt luck, so it gets decided before entering the loop.
    """
    if session is None or not getattr(session, "recs", None):
        return "recommend"
    last = session.recs[-1]
    try:
        r = client(fast=True).chat.completions.create(
            model=config.FAST_MODEL, max_tokens=300, tools=[ROUTE],
            messages=[{"role": "user", "content": ROUTE_PROMPT.format(
                title=last.get("title", ""), year=last.get("year", ""),
                text=user_text)}],
            extra_body={
                "chat_template_kwargs": sampling.thinking_kwargs(config.FAST_MODEL, False),
                **sampling.body(config.FAST_MODEL, thinking=False, temperature=0.1)})
        m = r.choices[0].message
        if not m.tool_calls:
            return "recommend"
        args = json.loads(m.tool_calls[0].function.arguments or "{}")
        return "answer" if args.get("intent") == "question" else "recommend"
    except Exception:
        return "recommend"          # undecidable -- take the old path, which at
                                    # least never gets stuck


ANSWER_RULES = """
(These are answering rules. Do not repeat them back to the user.)
1. Answer their question directly. **Do not recommend any new film**, do not
   even name one.
2. If you are unsure, look it up: web_search for background and reviews,
   movie_details for cast and synopsis. Inventing plot details from impression
   is the worst thing you can do here -- if you can't find it, just say you
   couldn't.
3. Answer only the thing they asked. Don't recap the whole film, and above all
   don't spoil twists or the ending they didn't ask about.
4. Three to five sentences, conversational, like a friend who just watched it.
"""

ANSWER_TURNS = 6
ANSWER_BUDGET = 4


def answer(user_text: str, session: Session, on_step=None, on_result=None) -> dict:
    """Answer a follow-up about the film just recommended. Returns
    {"text": ...} or {"error": ...}, both carrying _trace."""
    cli = client(fast=True)
    store.append_said(user_text, kind="follow")
    msgs = session.msgs if session.started else build_context(user_text)
    msgs.append({"role": "user", "content":
                 user_text + "\n\n" + ANSWER_RULES + LANG_DIRECTIVE[user_lang(user_text)]})

    tools = [t for t in registry.SCHEMAS
             if t["function"]["name"] != "submit_recommendation"]
    trace: list[dict] = []
    note = _tracer(trace, on_result)
    used = 0
    empty = 0

    for _ in range(ANSWER_TURNS):
        over = used >= ANSWER_BUDGET
        if over and msgs[-1].get("role") == "tool":
            msgs.append({"role": "user",
                         "content": "That is enough looking things up. Answer "
                                    "their question in prose now."})
        r = cli.chat.completions.create(
            model=config.FAST_MODEL, messages=msgs,
            max_tokens=config.TOOL_MAX_TOKENS,
            **({} if over else {"tools": tools}),
            extra_body={
                "chat_template_kwargs": sampling.thinking_kwargs(config.FAST_MODEL, False),
                **sampling.body(config.FAST_MODEL, thinking=False)})
        m = r.choices[0].message
        msgs.append(m.model_dump(exclude_none=True))

        if not m.tool_calls:
            text = (m.content or "").strip()
            if text:
                note("answer", {"chars": len(text)}, text)
                session.msgs = msgs
                return {"text": text, "_trace": trace}
            # Not one character came back: the budget went somewhere else.
            # Prod it once rather than silently returning a blank.
            empty += 1
            if empty > 2:
                break
            msgs.append({"role": "user",
                         "content": "You said nothing. Answer their question "
                                    "in prose."})
            note("nudge_answer", {"attempt": empty})
            continue

        for tc in m.tool_calls:
            used += 1
            name = tc.function.name
            args = json.loads(tc.function.arguments or "{}")
            if on_step:
                on_step(name, args)
            t0 = time.perf_counter()
            out = _call_tool(name, args)
            note(name, args, out, int((time.perf_counter() - t0) * 1000),
                 '"error"' in out)
            msgs.append({"role": "tool", "tool_call_id": tc.id, "content": out})

    session.msgs = msgs
    return {"error": "The model could not produce an answer "
                     "(several turns in a row came back empty).", "_trace": trace}


def reply(user_text: str, session: Session, on_step=None, on_result=None) -> dict:
    """Entry point for one user message: work out what they want, then either
    answer it or pitch a new film."""
    if route(user_text, session) == "answer":
        return {"kind": "answer",
                **answer(user_text, session, on_step=on_step, on_result=on_result)}
    return {"kind": "rec",
            "rec": recommend(user_text, on_step=on_step, session=session,
                             on_result=on_result)}


def _confidence_block(rec: dict) -> str | None:
    """Not confident enough? Then don't send it.

    "You might find this false and overwrought" at 70% confidence is not a
    recommendation -- it hands the burden of choosing straight back. If you
    aren't at 80%, why are you sending it at all?
    """
    c = rec.get("confidence")
    if not isinstance(c, (int, float)) or c >= config.MIN_CONFIDENCE:
        return None
    return (f"You gave this only {c:.0%} confidence, below the "
            f"{config.MIN_CONFIDENCE:.0%} floor. Don't send a film you aren't "
            "sure of -- go find one you actually stand behind, or shore up the "
            "evidence until you would put 80% on it.")


def _against_taste_block(rec: dict) -> str | None:
    """Against-the-grain experiments have a quota. The goal file says
    "occasionally", which cannot mean every single time."""
    if not rec.get("against_taste"):
        return None
    if store.against_taste_quota_left():
        return None
    return (f"One of the last {config.AGAINST_TASTE_EVERY} recommendations was "
            "already an against-the-grain experiment. The goal says "
            "'occasionally', not 'every time'. Pick something that genuinely "
            "fits their taste this round.")


def _why_failed(*, used: int, turns: int, refused: int, nudged: int,
                last_text: str, tool_errors: list[str], messages: int,
                identity: str | None = None) -> dict:
    """"It didn't converge" covers several completely different failures.
    Collapsing them into one sentence says nothing at all."""
    if identity:
        reason, msg = "identity_mismatch", (
            "Could not establish which film this actually is: " + identity)
    elif refused >= MAX_REFUSALS:
        reason, msg = "all_rewatch_blocked", (
            f"Every pick was a film you have already seen that doesn't clear "
            f"the rewatch bar (blocked {refused} times in a row)")
    elif last_text:
        reason = "prose_instead_of_submit"
        msg = ("The model wrote prose but never called submit_recommendation"
               + (f" (prodded {nudged} times)" if nudged else "")
               + ". What it wanted to say: " + last_text[:180]
               + ("…" if len(last_text) > 180 else ""))
    elif tool_errors:
        reason, msg = "tools_failing", ("The research tools kept erroring: "
                                        + "; ".join(tool_errors[:3]))
    elif used >= TOOL_BUDGET:
        reason, msg = "budget_exhausted", (
            f"{used} tool calls over {turns} turns and still no submission -- "
            f"research budget exhausted")
    else:
        reason, msg = "max_turns", (f"Ran the full {turns} turns without "
                                    f"converging ({used} tool calls)")
    return {"error": msg, "reason": reason, "tools_used": used, "turns": turns,
            "refused": refused, "tool_errors": tool_errors, "messages": messages}


# ── Identity check: the film it named and the tmdb_id it filled in must be
# ── the same film.
def _lookup(tmdb_id) -> tuple[dict, bool]:
    """(details, exists).

    exists=False means TMDB answered and there is no film with this id. That is
    the strongest evidence there is that the model typed the number from
    memory, so it is the one lookup failure that gets charged to the model.

    Every other failure -- no network, no quota, a bad token -- comes back as
    ({}, True): we could not ask, so nothing is held against it. Collapsing
    these two is what let tmdb_id 2634355 ("The Substance") ship: a 404 walked
    through the identity check wearing a network error's coat.
    """
    try:
        return registry.IMPL["movie_details"](int(tmdb_id)) or {}, True
    except tmdb.NotFound:
        return {}, False
    except Exception:
        return {}, True


def _details(tmdb_id) -> dict:
    """Empty dict when the lookup fails -- a network or quota problem must not
    be charged to the model. Use _lookup where "no such id" has to be told
    apart from "could not ask"."""
    return _lookup(tmdb_id)[0]


_PUNCT = re.compile(r"[《》「」\"'’‘“”:：·・.,!?！？、\-–—_()（）\s]+")


def _norm_title(t: str | None) -> str:
    t = _PUNCT.sub("", (t or "").lower())
    return re.sub(r"^(the|a|an)", "", t)


def _same_film(title: str | None, *candidates: str | None) -> bool:
    """Title matching runs one notch loose: original title, English title, and
    presence or absence of an article all count as the same film."""
    t = _norm_title(title)
    if not t:
        return False
    return any(c and (c == t or c in t or t in c)
               for c in (_norm_title(x) for x in candidates))


def _known_films(msgs: list[dict]) -> dict[int, str]:
    """Films a tool **actually returned** during this conversation:
    {tmdb_id: title}."""
    out: dict[int, str] = {}

    def eat(node) -> None:
        if isinstance(node, list):
            for x in node:
                eat(x)
        elif isinstance(node, dict):
            if isinstance(tid := node.get("tmdb_id"), int):
                out.setdefault(tid, node.get("title") or "")
            for v in node.values():
                if isinstance(v, (list, dict)):
                    eat(v)

    for m in msgs:
        if m.get("role") != "tool":
            continue
        try:
            eat(json.loads(m.get("content") or ""))
        except Exception:
            continue
    return out


def _where_checked(msgs: list[dict]) -> set[int]:
    """Ids that where_to_watch was actually called for. A "where to watch"
    sentence without a matching call is invented."""
    ids: set[int] = set()
    for m in msgs:
        for tc in (m.get("tool_calls") or []):
            f = tc.get("function") if isinstance(tc, dict) else None
            if not f or f.get("name") != "where_to_watch":
                continue
            try:
                ids.add(int(json.loads(f.get("arguments") or "{}")["tmdb_id"]))
            except Exception:
                continue
    return ids


def _resolve_by_title(rec: dict, tid: int) -> dict | None:
    """When the id doesn't match, look the film up by the title it wrote. If
    that finds it, correct the id in place rather than throwing out the whole
    recommendation."""
    title = (rec.get("title") or "").strip()
    if not title:
        return None
    try:
        hits = registry.IMPL["search_movies"](title) or []
    except Exception:
        return None
    # If searching its own title turns up this id, the id was right all along
    # and only the naming differed (a translated title, an alias).
    if any(int(h.get("tmdb_id") or 0) == tid for h in hits):
        return {"tmdb_id": tid}
    year = rec.get("year") if isinstance(rec.get("year"), int) else None
    for h in hits:
        if not _same_film(title, h.get("title")):
            continue
        hy = str(h.get("year") or "")
        if year and hy.isdigit() and abs(int(hy) - year) > 1:
            continue
        return h
    return None


def _verify_film(rec: dict, known: dict[int, str]) -> str | None:
    """Verify identity before accepting a submission. None when it checks out,
    otherwise the message to block it with.

    Observed in the wild: prodded to submit, a model skips research entirely
    and invents a tmdb_id from memory. One such invention, 273332, points at
    "Sesame Street: Let's Make Music" while the prose described "The Grand
    Budapest Hotel". _fix_imdb_id below trusts the id and only the id, so it
    dutifully overwrote the title and poster from it -- producing a ticket stub
    that was Sesame Street on top and Grand Budapest below, with the year and
    runtime still belonging to whichever film the model had in mind.

    It happened a second time with a number that is not a film at all --
    2634355, submitted as "The Substance", whose real id is 933260. That one
    got through because a 404 was being treated as "the lookup failed", which
    the code forgave. See _lookup: it no longer is.

    "Research before you recommend" in the prompt cannot stop either of these,
    so it gets checked here against the result.
    """
    try:
        tid = int(rec.get("tmdb_id") or 0)
    except (TypeError, ValueError):
        tid = 0
    if not tid:
        return ("You left tmdb_id empty. Find the film with search_movies, "
                "confirm it with movie_details, then submit.")
    if tid in known:
        return None          # a tool really did return this id this round; naming
                             # differences (translations, aliases) are not our problem
    d, exists = _lookup(tid)
    if not exists:
        # No such film. Note what is *not* done here: no _resolve_by_title
        # rescue. An id that TMDB has never heard of, and that no tool returned
        # this round, means it researched nothing -- so the synopsis, the
        # review and the standout are invented too, and correcting the id alone
        # would just hang the right poster on the wrong film. Send it back to
        # actually look the film up.
        return (f"tmdb_id {tid} does not exist on TMDB -- you made that number "
                f"up rather than looking it up. Find {rec.get('title')!r} with "
                "search_movies, confirm it with movie_details, and write the "
                "synopsis from what that returns, not from memory.")
    if not d:
        return None          # a failed lookup is a network/quota issue, not the
                             # model's fault
    if _same_film(rec.get("title"), d.get("title"), d.get("original_title")):
        return None
    if hit := _resolve_by_title(rec, tid):
        if int(hit["tmdb_id"]) != tid:
            rec["_tmdb_id_corrected_from"] = tid
            rec["tmdb_id"] = int(hit["tmdb_id"])
        return None
    return (f"tmdb_id {tid} is {d.get('title')} ({d.get('year')}), but you "
            f"wrote {rec.get('title')} -- those are two different films, and "
            "you never looked this id up this round. Find the correct id with "
            "search_movies, confirm it with movie_details, then submit again.")


# JustWatch's country path segment is the ISO country code, with the UK as the
# one exception.
_JW_REGION = {"GB": "uk"}


def _justwatch_url(title: str | None, year=None) -> str:
    """JustWatch has no public deep-link API; a search URL is the only thing we
    can construct reliably.

    Title plus year in the search box lands on the film -- more dependable than
    a guessed permalink that may 404.
    """
    q = (title or "").strip()
    if not q:
        return ""
    if isinstance(year, int):
        q = f"{q} {year}"
    region = config.REGION.upper()
    return (f"https://www.justwatch.com/{_JW_REGION.get(region, region.lower())}"
            f"/search?q={quote_plus(q)}")


def _fix_where(rec: dict, trust_text: bool = False) -> None:
    """Where to watch: the link always comes from code.

    They will act on this sentence and go open some app, so even its wording is
    not taken from the model -- unless the model actually called where_to_watch
    itself (trust_text), in which case its sentence stands.
    """
    rec["justwatch"] = _justwatch_url(rec.get("title"), rec.get("year"))
    try:
        w = registry.IMPL["where_to_watch"](int(rec.get("tmdb_id") or 0)) or {}
    except Exception:
        return
    # TMDB's own `link` is the landing page for that JustWatch availability
    # data, and their terms expect us to surface it.
    rec["where_link"] = w.get("link") or ""
    if trust_text:
        return
    best = w.get("best")
    rec["where"] = best.get("provider", "") if isinstance(best, dict) else ""


def _fix_serves_step(rec: dict) -> None:
    """A goal exists but the model filled in 0 or an out-of-range step, which
    renders in the UI as "advances your step ?"."""
    from . import goal
    g = goal.load_json()
    if not (steps := g.get("steps") or []):
        return
    n = rec.get("serves_step")
    if not isinstance(n, int) or not (1 <= n <= len(steps)):
        rec["serves_step"] = min(max(g.get("current_step") or 1, 1), len(steps))


def _fix_imdb_id(rec: dict) -> str | None:
    """Fill in title, poster, year, runtime and imdb_id from tool results --
    never from what the model wrote. Returns None once the card is filled in,
    or the reason it could not be.

    Measured: several models invent tt numbers from memory (one got 4 of 6
    wrong). A single wrong digit points at a different film -- and the correct
    answer was already sitting in the movie_details response. One lookup beats
    betting on the model's recall.

    So when the lookup comes back with nothing there is no card to build: the
    poster, the imdb link, the year and the runtime would every one of them
    have to fall back to the model's recollection, which is the exact bet this
    function exists to refuse. Silently returning left a stub with a blank face
    and an invented tt number on it. Say so instead and let the caller fail.

    This assumes the id itself has already passed _verify_film. If the id is
    wrong, every "fix" here makes things worse: it grafts another film's face
    onto the card.
    """
    tid = rec.get("tmdb_id")
    if not tid:
        return "it submitted no tmdb_id at all"
    if not (d := _details(tid)):
        return (f"movie_details({tid}) came back with nothing, so the poster, "
                f"the IMDb link, the year and the runtime for "
                f"{rec.get('title')!r} would all have had to come from the "
                "model's memory")
    real = d.get("imdb_id")
    if real and rec.get("imdb_id") != real:
        rec["_imdb_id_corrected_from"] = rec.get("imdb_id")
        rec["imdb_id"] = real
    # Poster and title come from the tool result too. The model has never seen
    # a poster_path, so asking it for one only produces an invention. Same for
    # the title -- left alone it tends to write a translated one.
    rec["poster"] = d.get("poster")
    if t := d.get("title"):
        rec["title"] = t
    rec["original_title"] = d.get("original_title")
    # Year and runtime likewise: the numbers the model wrote come from its
    # memory, not from this id.
    if (y := str(d.get("year") or "")[:4]).isdigit():
        rec["year"] = int(y)
    if r := d.get("runtime"):
        rec["runtime_min"] = r
    return None


def write_up(cli: OpenAI, msgs: list[dict], rec: dict) -> str:
    """Final step: turn the structured recommendation into prose with some
    depth behind it. This is the one place thinking gets switched on."""
    lang = user_lang(next((m["content"] for m in reversed(msgs)
                           if m.get("role") == "user" and m.get("content")), ""))
    payload = json.dumps(rec, ensure_ascii=False)

    # Each language gets its instruction written in that language -- see
    # user_lang(). A directive in the wrong language loses to the wall above it.
    if lang == "en":
        ask = (
            "Write the final recommendation for the user. "
            "**Write it entirely in English.**\n\n"
            f"Recommendation: {payload}\n\n"
            "Requirements:\n"
            "- 150-250 words\n"
            "- Open with the title and why it's tonight's film. No preamble.\n"
            "- Every claim must land on something specific he said, "
            "or a specific film he has seen\n"
            "- Do NOT restate the reservation, the bail contract, where to watch, "
            "the synopsis, the standout or the review — every one of those is "
            "rendered as its own section right below your text. Repeating them "
            "is the single most annoying thing you can do here.\n"
            "- So: this is only the argument for tonight. End when the argument ends."
        )
    else:
        ask = (
            "现在把这个推荐写给他看。**全程用中文写。**\n\n"
            f"推荐结果：{payload}\n\n"
            "要求：\n"
            "- 200-350 字，中文\n"
            "- 开头直接说片名和为什么是今晚这部，不要铺垫\n"
            "- 每个论点都要落到他说的具体某件事、或他看过的具体某部片\n"
            "- **不要**复述保留意见、退出契约、在哪看、剧情简介、亮点、影评 —— "
            "这几项下面都各有各的独立版块，正文再写一遍是这里最让人烦的事\n"
            "- 所以正文只有一件事：今晚为什么是这部。说完就停"
        )

    # Switch back to the main model for the write-up: this runs exactly once
    # per recommendation, so it earns the best model available.
    cli2 = client()
    conv = msgs + [{"role": "user", "content": ask}]

    def ask_once(thinking: bool, budget: int):
        return cli2.chat.completions.create(
            model=config.MODEL, messages=conv, max_tokens=budget,
            extra_body={"chat_template_kwargs":
                            sampling.thinking_kwargs(config.MODEL, thinking),
                        **sampling.body(config.MODEL, thinking=thinking)},
        ).choices[0].message

    m = ask_once(config.WRITEUP_THINKING, config.WRITEUP_MAX_TOKENS)
    text = (m.content or "").strip()
    if text:
        return text

    # With thinking on, a model can burn the whole budget on reasoning and
    # return empty content without raising anything. This is the only text the
    # user actually reads, so an empty return is not acceptable -- retry once
    # with thinking off.
    m = ask_once(False, config.WRITEUP_MAX_TOKENS)
    return (m.content or "").strip()
