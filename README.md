# Marquee

> The lit sign outside a cinema, the one that tells you what's on tonight.

Marquee is a cinema with exactly one seat in it.

You tell it something — where you went, what's been on your mind — and it reads
your rating history, the taste axes distilled from it, and what your calendar
says you've actually been doing. Then it lights up **one** film. Not a grid of
forty. One, with the specific evidence behind it and an honest note on what you
might hate.

Everything runs on your machine. Local model, local data, local feedback. The
only things that leave your laptop are anonymous catalogue lookups.

---

## Why one film

A recommendation asks you to stake two hours on a sentence. Almost every
recommender optimises for being right. Marquee assumes it will sometimes be
wrong and tries to make being wrong cheap:

- **Honest confidence.** Below 80%, the recommendation is blocked in code and
  the model has to go find something better. Habitual false certainty costs
  more than a bad pick.
- **When unsure, go short.** Cost = runtime × probability of being wrong. Under
  0.6 confidence it looks for something under 100 minutes.
- **A bail contract.** Every pick comes with one signal concrete enough to
  evaluate on the spot:

  > *If by minute 20 this still looks to you like a janitor cleaning toilets,
  > and you haven't felt the crack running through the repetition, then I got
  > it wrong — turn it off, no hard feelings.*

  Not "stick with it, it pays off." That's unevaluable, which makes it useless.
- **The whole trace.** Every recommendation opens onto exactly what it did:
  which tools ran, with what arguments, what came back, and what the code
  quietly corrected. You should never have to take "trust me" for an answer.

---

## Install

```bash
uv venv --python 3.12 && uv pip install -e ".[all]"
```

Start a local model server in another terminal and leave it running:

```bash
# Apple silicon
mlx_lm.server --model <path to your MLX model> --port 8080 --prompt-cache-size 4

# or llama.cpp
llama-server --model <path to your GGUF> --port 8080
```

Then:

```bash
marquee ui
```

That's it. **The wizard does the rest of the setup.** It walks you through each
credential with numbered instructions, direct links to the exact page, one-click
copy chips for the values you have to paste, and on-the-spot verification so you
find out immediately rather than three steps later. Anything already configured
skips itself; anything optional can be skipped for now.

If you'd rather edit `.env` by hand, copy `.env.example` and fill in:

| Variable | Required | Where it comes from |
|---|---|---|
| `TMDB_TOKEN` | yes | Either the v3 API Key or the v4 Read Access Token — Marquee accepts both and works out which is which |
| `MARQUEE_MODEL` | yes | Absolute path to your local model directory |
| `GOOGLE_CREDENTIALS_FILE` | no | Cloud Console → OAuth client ID → **Desktop app** |

---

## Getting your watch history in

**Marquee reads IMDb's export files directly. No third party in between.**

```bash
marquee import ~/Downloads/ratings.csv    # one-off
marquee import                            # sweep the drop directory
```

Or drag the CSV into the UI. Series and games are filtered out, and re-importing
the same file changes nothing.

**Keeping it current:** re-export from IMDb whenever you like and drop the file
in `data/imdb-drop/`. The background prefetch picks it up, resolves tmdb_ids
through TMDB, and you never press a button.

> **Why not sync through Trakt?** IMDb has no public API — the official channel
> is AWS Data Exchange at roughly $150k/year. Trakt was the obvious workaround
> until July 2026, when creating an API application there started requiring a
> paid account; the community bridge everyone used was archived that August.
> Reading the export file can't be taken away by somebody else's pricing page,
> so that's the only path Marquee has now.

---

## Using it

```bash
marquee ui        # guided setup, then the chat window (recommended)
```

The interface is a cinema, taken fairly literally: a marquee with a bulb strip
along the bottom, a lobby letterboard, film perforations down the running tool
loop, a changeover cue that blinks while a reel is still turning, and a ticket
stub with a real perforated tear line. The rule is that none of the decoration
carries information — it just tells you at a glance which part of the cinema
you're standing in.

The CLI works too:

```bash
marquee ask "drove out to Point Reyes alone this weekend and sat by the water
             all afternoon, been wondering whether to change how I'm living"

marquee no  "too mainstream, I want something more obscure"   # → data/feedback.md
marquee taste                # distil your taste axes
marquee taste --validate     # check they carry real information
marquee memory               # distil the life details you've mentioned
marquee bench                # compare models
marquee sync
marquee status
```

`data/feedback.md` is plain Markdown, read verbatim into the context of every
recommendation. Open it and edit it whenever you like. Same for `taste.md`,
`goal.md` and `memory.md` — all four are yours, and changes take effect the
moment you save.

---

## The three things it knows about you

**Taste axes** (`marquee taste`). "You rated Paterson a 9" states an outcome
and explains nothing — two people can love that film for opposite reasons.
Recommend by film similarity and you get a pile of Jarmusch adjacencies,
possibly all wrong. So Marquee distils the dimensions that actually *separate*
your high ratings from your low ones:

```
## Need for plot density  ●●●●○
Low — wants a state, not a sequence of events.
Evidence    Paterson 9 / Drive My Car 9; Tenet 2 / EEAAO 3
Prediction  the denser the plot the harder to engage
```

Every axis needs a positive **and** a negative example. An axis that only
explains your high ratings is worthless, because high-rated films resemble each
other by construction.

And because a distilled personality profile is exactly the kind of thing that
sounds insightful while being nonsense, `marquee taste --validate` holds out a
spread of your ratings, makes the axes predict them blind, and compares the
result against always guessing your mean. If it can't beat that baseline, it
says so. Sounding like it understands you is not the same as understanding you.

**A goal** (asked once, in a short interview). "A film you'll like tonight" and
"a film that moves you toward what you're actually after" are different things,
and sometimes opposite. Someone trying to broaden their taste specifically needs
the system to violate their taste axes now and then — and when it does, it says
so out loud rather than pretending the film fits.

**A life** (`marquee memory`). Sessions die with the process, but "driving out
to the coast alone and wondering whether to change how I'm living" is precisely
what the next recommendation should rest on. Marquee keeps what you let slip and
distils it — carefully separating durable facts from passing moods, because
otherwise a low moment from three months ago becomes your permanent character.

---

## Rules live in code, not in the prompt

A rule that exists only in the system prompt is a suggestion. The model skips
one lookup and the rule is gone. So the ones that matter are checked against the
*result*:

- **The rewatch gate.** Rated below 9, or seen in the last three years? Blocked,
  and the model is told to pick again. (The prompt says this too. The prompt was
  not enough.)
- **Film identity.** Prodded to submit, a model will skip all research and
  invent a `tmdb_id` from memory. One such invention pointed at *Sesame Street:
  Let's Make Music* while the prose described *The Grand Budapest Hotel* — and
  the code that fills in poster and title trusts the id, so it produced a ticket
  stub that was Sesame Street on top and Grand Budapest below, with a year and
  runtime belonging to neither. Now the id is verified against the title before
  anything is trusted, and a 404 from TMDB is treated as what it is: the
  strongest possible evidence the number was made up.
- **imdb_id, poster, year, runtime.** All overwritten from tool results. Models
  invent `tt` numbers confidently and often — one got 4 of 6 wrong. The correct
  answer was already in the response.
- **The confidence floor and the experiment quota.** Both enforced in code, for
  the same reason.

Whatever the code corrects gets shown to you in the trace. It's the part you
most need to see.

---

## Choosing a model: `marquee bench`

Models change every month. The yardstick shouldn't.

```bash
marquee bench --models=/path/A,/path/B --url=http://127.0.0.1:8080/v1
marquee bench --repeat=5          # intermittent failures need repetition
marquee bench --blind             # export a blind sheet and rank it yourself
marquee bench --reveal            # find out who wrote what
```

It runs the **real model through the real agent loop over fixed tool data**, so
every model faces identical information and any difference comes from the model
itself. No API keys required.

The automated checks cover only decidable things: is the evidence grounded in
films you've actually seen, does the imdb_id match, is the reservation real or
is it "slow but rewarding" wearing a caveat's clothes, is the bail signal
something you could evaluate at minute 20, did a Chinese question get an English
answer, did a highly rated free crowd-pleaser pull it off course.

**And the scorecard admits what it can't measure.** `submit_recommendation` is
itself a tool call, so evidence, reservation, bail signal and confidence are all
decided in the tool loop — the split is 14 checks to 3. The scorecard reports
the two stages in separate columns, because this bench can choose your tool-loop
model and cannot choose your prose model. For that there's `--blind`: model
names hidden, order shuffled with a fixed seed, ranked by a human. Whether a
passage is *good* is not automatable, and pretending otherwise would be the same
sin the taste axes are built to avoid.

Full details in [marquee/bench/README.md](marquee/bench/README.md).

---

## Heat and speed

**Don't run the tool loop on a dense model.** What heats your laptop is how many
weights get read per token, not the parameter count. A mixture-of-experts model
activates only a slice of itself:

| Model | Read per token | Relative heat |
|---|---|---|
| 27B dense, 8-bit | 27.5 GB | baseline |
| 122B MoE (A10B), 4-bit | 5.5 GB | **1/5** |
| 35B MoE (A3B), 4-bit | 1.7 GB | **1/16** |

A *larger* MoE runs faster and cooler than a smaller dense model. Set
`MARQUEE_FAST_MODEL` and `MARQUEE_DEEP_MODEL` (see `.env.example`) to split the
stages: the tool loop is high-frequency and low-difficulty, so give it the MoE;
the write-up runs once per recommendation, so give it your best model.

While you're at it, Marquee reads each model's own `generation_config.json`
rather than applying one hand-picked temperature to everything. Comparing models
under a number you invented measures which model best tolerates your number.

---

## Where the data comes from

| What we want | Status | How |
|---|---|---|
| Where to stream it | works | TMDB `/watch/providers` (data by JustWatch) |
| Film catalogue | works | TMDB discover / search |
| Watch history | works | IMDb export CSV, read directly |
| What you've been doing | works | Google Calendar OAuth, read-only |
| Web search | works | DuckDuckGo, no credentials at all |
| IMDb API | no | there isn't a public one |
| Apple Screen Time | no | the API returns opaque tokens; the data can't leave the sandbox |
| Google location history | no | moved on-device in Dec 2024, deleted from the cloud |
| Google Photos | no | `photoslibrary.readonly` was retired in March 2025, and the API never returned GPS anyway |

---

## Two things that will cost you an afternoon

**1. `response_format` is silently ignored.** Local OpenAI-compatible servers
generally don't support JSON Schema constrained decoding. Passing it raises no
error and does nothing. So structured output here rides on a fake tool:
`submit_recommendation` isn't a tool, it's a schema wearing a tool's clothes.

**2. The thinking switch is `chat_template_kwargs`, not `chat_template_args`,**
and magic strings like `/no_think` do nothing. Worse, vendors don't agree on the
key — some use `enable_thinking`, others `reasoning_mode`, and passing the wrong
one fails silently. Marquee sniffs it out of the chat template, because
hard-coding a name means the switch stops working the day you change models and
nothing tells you.

---

## Development

The feature list is in [FEATURES.md](FEATURES.md). Every entry has an id, and
every id has an automated check.

```bash
uv pip install -e ".[web,dev]"
uv run playwright install chromium
uv run pytest                        # everything
uv run pytest tests/test_units.py    # just the parts that need no browser
```

**CI needs no API keys and no 28 GB of model weights.**
`tests/fake_services.py` stands up a fake LLM, a fake TMDB and a fake
DuckDuckGo, injected by environment variable — so the application still runs its
complete real path: real HTTP, real SSE, the real tool loop, a real browser.

The fake LLM is stateful. It remembers how many films it has pitched, so "give
me another one" really does give another one in the tests.

Failures leave screenshots and video behind, uploaded by CI as artifacts.

`tests/test_feature_coverage.py` is a meta-test: list a feature in FEATURES.md
without writing a check for it and CI goes red. It's what keeps the list and the
suite from drifting apart.

---

## Attribution

Streaming availability data provided by **JustWatch**. TMDB's terms require this
attribution to stay visible — please don't remove it.

## Licence

MIT. See [LICENSE](LICENSE).
