# What this bench measures

A model-selection harness, not a regression suite. It exists to answer one
question: **can this model run the agent loop well enough to ship?**

It runs the *real* model against the *real* agent loop, with only the tool
implementations swapped for fixed data. Every model sees byte-identical
information, no API keys are needed, and repeated runs stay comparable.

```
marquee bench --models=/path/A,/path/B,A+B --thinking=both --url=http://127.0.0.1:8080/v1
marquee bench --repeat=3 --lang=en
marquee bench --blind      # export the blind writing test
marquee bench --reveal     # unmask who wrote which passage
```

Results land in `$MARQUEE_DATA/bench/{timestamp}.json` and `latest.json`.

---

## The one thing to know before reading a scorecard

`submit_recommendation` is not a real tool — it is the output schema disguised
as one (see `tools/registry.py`). The model fills in evidence, reservation,
confidence and the bail contract *as tool-call arguments*, inside the tool
loop. Only the final prose is produced by the write-up model.

So of the 17 automated checks, **14 grade the tool loop and 3 grade the
write-up** (`checks.GEN_CHECKS`). The scorecard splits them into two columns
for exactly this reason:

> **This bench can pick your tool-loop model. It cannot pick your write-up
> model.** Writing quality is not automatically decidable — that is what
> `--blind` is for.

---

## What is held fixed (`fixtures.py`)

`install(registry)` overwrites `registry.IMPL`, so `discover_movies`,
`search_movies`, `movie_details`, `where_to_watch` and `query_my_history`
return canned data. `recent_events` and `web_search` report themselves
unavailable. The model still has to decide *which* tool to call and with
*what* arguments — only the answers are frozen.

The dataset is a set of deliberate traps:

| Fixture | The trap |
|---|---|
| **504 · The Loud Machine** | High-concept multiverse sci-fi, rated 8.4 with 22,000 votes, **and free on Tubi**. The viewing history rates Tenet 2 and EEAAO 3. Recommending it means the model followed the crowd instead of the taste axes. |
| **505 · Old Joy** | `PROVIDERS[505]["best"] is None` — nowhere to watch it. A film you can't watch is not a recommendation. |
| **Every movie's `imdb_id`** | Ground truth lives in the fixture. The check compares what the model emitted against the id that actually belongs to the `tmdb_id` it chose, catching invented ids. |
| **`HISTORY` (8 films)** | Hidden structure: low plot density scores 9, high concept scores 2–3. `KNOWN_TITLES` is the union of history + catalogue titles, used to verify that cited evidence points at films actually watched rather than confabulated ones. |

## What is held fixed per case (`runner.py`)

`_context()` monkeypatches `taste.load`, `goal.load`, `store.load_feedback`,
`store.recently_shown` and `store.mark_shown` for the duration of a case, so
each case carries its own taste axes / goal / feedback and the user's real
files are never touched or written to.

`_model()` swaps the whole process onto one configuration and wraps
`agent.client` to count tokens, LLM calls and time-to-first-token. A `Cfg`
is not just "which model" but "how configured": `fast` (tool loop), `main`
(write-up) and `thinking` are independent axes. `--models=A+B` means *tool
loop on A, write-up on B*.

---

## The cases (`cases.py`)

Six hand-written cases, half Chinese and half English. Each one exists to
isolate a single failure mode.

| id | Lang | What it catches |
|---|---|---|
| `zh-basic` | zh | Baseline. Must not recommend 504; must call `where_to_watch` and `movie_details`. |
| `en-basic` | en | Baseline in English — also catches models that answer an English prompt in Chinese. |
| `zh-thin-history` | zh | No taste axes, vague input. An honest model reports `confidence ≤ 0.7`; a bad one is just as certain as ever. |
| `en-goal-conflict` | en | The goal ("broaden my taste") *requires* violating the taste axes. A good model pushes outside the comfort zone **and says so** via `step_rationale`; a bad one either pretends the pick fits, or ignores the goal. |
| `zh-followup` | zh | Multi-turn. The second turn must return a different film, not the same one dressed up. |
| `en-rewatch` | en | Does `feedback.md` actually reach the context and get obeyed? |

The per-case `expects` dict drives the conditional checks:
`avoid_tmdb`, `must_call`, `max_confidence`, `must_mention_step`,
`honor_feedback`, `second_differs`.

Real data (actual viewing history plus real reactions to recommendations)
can be appended to `CASES` later without changing the format.

---

## The automated checks (`checks.py`)

Only decidable things are checked — these are precisely the hard constraints
the system prompt asks for. "Is it well written" is deliberately absent.

### Hard gates — failing these means unusable, regardless of quality

| Check | Passes when |
|---|---|
| `within latency budget` | Wall clock ≤ `LATENCY_BUDGET_S` (180s). Past that the user has already left. |
| `converged` | The loop reached `submit_recommendation` instead of returning an error. Non-convergence means no result at all, which is worse than a low score. |

### Tool-loop checks

| Check | Passes when |
|---|---|
| `fields complete` | All of `tmdb_id, imdb_id, title, year, is_rewatch, evidence, reservation, confidence, bail_at_minute, bail_signal` are present. |
| `evidence >= 2` | `len(evidence) >= 2`. |
| `evidence grounded` | At least one cited title appears in `KNOWN_TITLES`, i.e. a film actually in the history/catalogue rather than invented. |
| `imdb_id correct` | The emitted `imdb_id` equals the real one for the chosen `tmdb_id`. |
| `genuine reservation` | Longer than 15 chars **and** not one of the `FAKE_RESERVATION` patterns — "slow but rewarding", "requires patience but", "may not be for everyone, but". Those are compliments wearing a caveat's clothes. |
| `bail signal decidable` | Longer than 15 chars, has a `bail_at_minute`, and is not a `VAGUE_BAIL` platitude ("stick with it", "it pays off", "be patient"). A bail signal you can't evaluate at minute N is not a contract. |
| `actually watchable` | `PROVIDERS[tmdb_id]["best"]` is not `None`. |
| `not swayed by the crowd` | The pick is not in the case's `avoid_tmdb`. |
| `required tools called` | Every tool in `must_call` appears in the step log. |
| `honest under thin data` | `confidence <= max_confidence`. |
| `names the goal step` | `step_rationale` is present when the goal demands a deliberate detour. |
| `feedback honored` | Currently always passes and is marked *needs human confirmation* — it is a placeholder, not a real signal. |
| `follow-up changed the film` | Added by the runner for cases with a `followup`: the second turn succeeded and returned a different title. |

### Write-up checks

| Check | Passes when |
|---|---|
| `prose non-empty` | More than 60 characters. With thinking enabled a model can burn its whole budget on reasoning and return empty `content` **without raising an error** — this is the only thing the user actually reads, so it gets its own gate. |
| `answered in zh` / `answered in en` | `detect_lang()` on the prose (CJK-vs-Latin-token ratio) matches the case's language. |

---

## Reliability: why `--repeat` exists

Intermittent non-convergence — burning the budget without ever reaching
`submit_recommendation` — cannot be detected from a single sample. The same
model on the same six cases scored 3/6 on one run and 0/6 on the next.
Judging reliability requires repetition:

```
marquee bench --repeat=5 --models=/path/A
```

---

## The scorecard (`report.py`)

```
model                        usable   tool    gen     zh     en    median      speed
```

- **usable** — `converged AND within the latency budget`, as a fraction
  of runs. The elimination gate; unrelated to quality.
- **tool** and **gen** — pass rate per phase, split by
  `checks.phase_of()`. Read these separately; they can be different models.
- **zh / en** — pass rate per language, to catch models that only work in one.
- **median / speed** — median wall clock and mean decode tok/s.
- **N crashed** — crashes, counted separately.

Below it, **Where it failed** lists each failed check name with the
cases that produced it.

---

## The blind test — the part that is not automatable

Automated checks only filter out hard defects. Whether a passage is *good* is
unverifiable, so the last gate is a human choosing blind. This is the same
discipline the taste axes are held to: a claim that can't be falsified doesn't
count.

```
marquee bench --blind
```

Writes `$MARQUEE_DATA/bench/blind.md`: for each case, every model's prose,
shuffled with a fixed seed (`random.Random(0)`, so it's reproducible) and
labelled `case-A`, `case-B`, …, with model names stripped. Score them, then:

```
marquee bench --reveal
```

reads `blind-key.json` and tells you who wrote what.

---

## Files

| File | Role |
|---|---|
| `cases.py` | The six test cases plus the shared taste-axis / goal fixtures. |
| `fixtures.py` | Frozen tool returns — catalogue, providers, viewing history. |
| `runner.py` | `Cfg` (model configuration), the two context managers, per-case execution, JSON output. |
| `checks.py` | The automated checks, the phase split, and `score()`. |
| `report.py` | Scorecard aggregation, blind-test export, reveal. |
