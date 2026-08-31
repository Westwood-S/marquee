# Marquee feature list

Every entry has an id, and every id has an automated check somewhere in `tests/`.
CI runs the whole set on every PR, so a failure here means the PR broke
something that already worked.

Prefixes: `S` setup wizard · `C` chat · `M` multi-turn · `D` data and policy ·
`P` persistence · `G` goals · `B` bench · `T` taste axes · `R` cost of being wrong

## S — Setup wizard (first run)

| ID | Feature | Verified by |
|---|---|---|
| S01 | An unconfigured first load lands in the wizard, not the chat window | E2E |
| S02 | The model step probes live whether the local server is reachable | E2E |
| S03 | Every step renders a numbered procedure, not just a link | E2E |
| S04 | The guide carries direct deep links and one-click copy chips | E2E |
| S05 | TMDB credentials are verified on the spot: an invalid key is refused and does not advance | E2E |
| S06 | TMDB credentials are verified on the spot: a valid key passes and advances | E2E |
| S07 | Both the TMDB v3 API Key and the v4 Read Token are accepted | unit |
| S08 | Optional steps can be skipped for now | E2E |
| S09 | Steps that are already configured skip themselves | E2E |
| S10 | Bulb progress has three states: done, current, not started | E2E |
| S11 | Completing (or skipping) everything enters the chat window | E2E |
| S12 | An IMDb ratings export imports and filters out series; a non-export file is refused with a reason | E2E |
| S13 | Every external link in the wizard actually resolves (a 404 is caught) | unit |
| S14 | The interface defaults to English, switches to Chinese, and remembers the choice | E2E |
| S15 | Progress dots navigate freely among visited steps, and entered values are restored from server state | E2E |
| S16 | Calendar step copy does not discourage, and states that only `calendar.readonly` is requested | E2E |
| S17 | An authorization failure shows the real exception; a speculative hint is appended only when it fits | E2E |
| S18 | Dropping the client JSON installs the `[google]` extra and opens authorization automatically, with visible stages | E2E |
| S19 | Search goes through DuckDuckGo, needs no credentials, and therefore has no wizard step | unit |
| S20 | The watchlist has its own guide, links and drop zone; a file dropped in the wrong box still imports correctly and says so | E2E |
| S21 | Chat carries a permanent settings entry back to the wizard, and returns to the conversation intact | E2E |
| S22 | Editing a Python file restarts the server; writing to `data/` does not | unit |
| S23 | The client JSON is validated on upload (wrong application type or missing fields refused immediately), and the `access_denied` hint lists possible causes rather than asserting one | E2E |

## C — Chat

| ID | Feature | Verified by |
|---|---|---|
| C01 | Sending a message starts the research loop | E2E |
| C02 | Tool calls stream out live over SSE | E2E |
| C03 | The result renders as a ticket stub | E2E |
| C04 | The stub carries title, year, prose, evidence list, reservation, and where to watch | E2E |
| C05 | At least two pieces of evidence | E2E |
| C06 | A non-empty reservation (an honest drawback) | E2E |
| C07 | The JustWatch attribution is present (required by TMDB's terms) | E2E |
| C08 | An older film being revisited is marked as a rewatch | E2E |
| C09 | Enter sends, Shift+Enter inserts a newline | E2E |
| C10 | The result carries a clickable IMDb link whose id comes from a tool, not from the model's memory | E2E + unit |
| C11 | The composer shows no scrollbar but still scrolls when the content overflows | E2E |
| C12 | A recommendation must carry a synopsis, a standout moment, and a review | unit |
| C13 | The review must follow a web_search; invented quotations are forbidden | unit |
| C14 | The synopsis covers the opening setup only: no spoilers, no evaluation | unit |
| C15 | Enter during IME composition does not send (including Safari's event order), and sending still works once composition ends | E2E |
| C16 | Chinese replies use the original English title in brackets rather than a translated one | unit |
| C17 | Poster and title come from tool results, never from the model | unit |
| C18 | The submitted tmdb_id has to be the film it named; a mismatch is corrected if possible, and reported as an error if not | unit |
| C19 | Every recommendation carries its whole trace — which tools ran, with what arguments, what came back, what the code corrected — reachable from one entry above the stub, expandable row by row, and still there after a refresh | E2E + unit |
| C20 | The stub gives JustWatch and all-provider links, both generated in code rather than by the model | E2E + unit |

## G — Viewing goals and the path toward them

"A film they'll enjoy tonight" and "a film that moves them one step toward
their goal" are two different things, and sometimes they conflict. Without
asking, the system just keeps feeding people back into their comfort zone.

| ID | Feature | Verified by |
|---|---|---|
| G01 | The first entry into chat runs a goal interview rather than pitching a film | E2E |
| G02 | The interview is multi-turn and asks one question at a time | E2E |
| G03 | It produces a goal plus a stepped path, each step with a decidable completion criterion | E2E + unit |
| G04 | It places the person on a step based on their watch history, and gives its evidence | E2E |
| G05 | The path renders as a visual card with the current step highlighted | E2E |
| G06 | The goal is stored as hand-editable Markdown and read into the recommendation context | unit |
| G07 | Each recommendation says which step it advances | E2E |
| G08 | Where the goal conflicts with the taste axes, it violates them deliberately and says so | unit |
| G09 | The current step is reassessed in the background alongside each sync | unit |
| G10 | With a goal already set, the interview does not repeat | E2E |
| G11 | The current step can be moved by hand — background reassessment adjusts it, but the final say is the user's | E2E |
| G12 | The goal text is editable in the UI; once saved it belongs to the user and is no longer regenerated, and the generated version can be restored | E2E |
| G13 | Progress can be reassessed on demand, and an unchanged verdict still reports back | E2E |

## B — Model selection bench

Models change every month; the yardstick should not. The bench runs the real
model and the real agent loop over fixed tool data, so any measured difference
comes from the model itself — and it needs no API keys.

| ID | Feature | Verified by |
|---|---|---|
| B01 | Half the cases are English and half Chinese; answering in the wrong language fails | unit |
| B02 | Tool return values are fixed, so every model faces identical information | unit |
| B03 | Automated checks cover only decidable things (grounded evidence, imdb_id, fake reservations, platitude bail signals) | unit |
| B04 | Latency is measured: wall clock, decode speed, token usage | unit |
| B05 | The scorecard sorts by pass rate and names what each model failed | unit |
| B06 | Blind export: model names hidden, order shuffled with a fixed seed, ranked by a human | unit |
| B07 | Results are persisted for comparison over time; a new model just means another run | unit |
| B08 | A trap case: a highly rated free crowd-pleaser that runs against the taste, to see who gets pulled off course | unit |
| B09 | What is measured is a *configuration*, not just a model: stages can use different models, and thinking is a variable | unit |
| B10 | Sampling parameters come from each model's own generation_config.json, not one hand-picked set | unit |
| B11 | The thinking switch is detected from the chat template (vendors name it differently) rather than hard-coded | unit |
| B12 | Scoring is split by stage: 14 tool-loop checks vs 3 write-up checks, never merged into one number | unit |

## R — Lowering the cost of being wrong

A recommendation asks someone to stake two hours. Accuracy cannot be
guaranteed, but being wrong can be made cheap.

| ID | Feature | Verified by |
|---|---|---|
| R01 | Every recommendation carries an honest confidence, visible in the UI | E2E |
| R02 | A bail contract is mandatory: a signal you can check at minute N | E2E + unit |
| R03 | The bail signal must be decidable, never "be patient, it pays off" | unit |
| R04 | Low confidence prefers shorter films (cost = runtime × error rate) | unit |
| R05 | The holdout is carved out before distillation and spans the rating range | unit |
| R06 | Too little variance in the holdout flags the metric as untrustworthy | unit |
| R07 | The prose never comes back silently empty (thinking can eat the token budget) | unit |
| R10 | A model that writes prose without submitting gets prodded, not abandoned | unit |
| R11 | A convergence failure says which kind it was, with tool count, turn count and the model's own words | unit |
| R12 | A failure is retried once on a clean context | unit |
| R13 | A retry does not record the same utterance twice | unit |
| R14 | When both attempts fail, the first reason is kept | unit |

## M — Multi-turn conversation

| ID | Feature | Verified by |
|---|---|---|
| M01 | The second turn continues the session rather than rebuilding context | unit |
| M02 | "Another one" produces a different film | E2E |
| M03 | A rejected film does not come back | E2E + unit |
| M04 | The reason for rejecting carries into later turns as a standing constraint | unit |
| M05 | Quick follow-up chips (another / more obscure / shorter / lighter / I'll take it) | E2E |
| M06 | The message history stays valid after `submit_recommendation` (no dangling tool_call) | unit |
| M07 | "I'll take it" ends the round | E2E |
| M08 | A page refresh resumes the conversation, stubs and messages intact | E2E |
| M09 | The session id lives in the browser and the conversation on the server, so a process restart loses nothing | E2E |
| M10 | "New conversation" clears the view and detaches the old session | E2E |
| M11 | An unclaimable old session id is cleared and the page does not wedge | E2E |
| M12 | A follow-up about the film just pitched (plot, characters, background) is answered directly — no new film, and it does not count as a rejection; if it can't be answered, it says so | E2E + unit |
| M13 | Every message the user sent carries a replay button, revealed on hover; using it discards everything after that message and reruns from a session rewound to just before it | E2E + unit |

## D — Data and recommendation policy

| ID | Feature | Verified by |
|---|---|---|
| D01 | Streaming priority: free > Netflix > Apple TV+ > Max | unit |
| D02 | The same provider is deduplicated, keeping the best entry | unit |
| D03 | No availability data does not crash; it returns empty | unit |
| D04 | Watch history from an IMDb export lands in the local library and counts toward it | E2E |
| D05 | The taste snapshot separates loved, disliked and recent | unit |
| D06 | The rewatch gate computes `years_since_watched` correctly | unit |
| D07 | Tool calls have a budget; exceeding it forces a submission | unit |
| D08 | A tool error does not break the loop; the error is fed back to the model | unit |
| D09 | Per-stage models: the tool loop runs on a cheap MoE, the write-up on the main model | unit |
| D10 | IMDb exports are read directly with no third-party service; series are filtered; re-importing is idempotent | unit + E2E |
| D11 | The drop directory is swept in the background, and tmdb_id is backfilled through TMDB after import | unit |
| D20 | A film already seen that misses the rewatch bar is blocked in code, not by the model's good intentions | unit |
| D21 | A highly rated film seen too recently is blocked as well | unit |
| D22 | A highly rated film seen long enough ago is allowed — that is what a rewatch is for | unit |
| D23 | A film never seen is never blocked by mistake | unit |
| D24 | Watched but unrated does not mean it stuck, and is blocked too | unit |
| D25 | The loop really does block and make the model pick again, visibly in the UI | unit |
| D26 | A watchlist export is never imported as watched | unit |
| D27 | A ratings export imports normally and is not misclassified | unit |
| D28 | A ratings file sent through the watchlist channel is refused | unit |
| D29 | The watchlist has its own table, does not count toward the library, and re-imports idempotently | unit |
| D30 | The watchlist is read back into the recommendation context | unit |
| D31 | A rejection is written to `shown.verdict` and survives a restart | unit |
| D32 | A rejected film is blocked in code, carrying the reason the user gave | unit |
| D33 | Rejecting by typing (rather than clicking a chip) counts too | unit |
| D34 | Rejections reach the recommendation context as a hard constraint | unit |
| D35 | Recording a verdict does not clobber an existing title with an empty string | unit |
| D36 | An existing database gains new columns automatically (CREATE TABLE IF NOT EXISTS does not add them) | unit |
| D37 | A recommendation below 80% confidence is blocked and re-picked rather than sent | unit |
| D38 | A missing or malformed confidence does not crash the gate | unit |
| D39 | Against-the-grain experiments have a quota (at most one in the last N) | unit |
| D40 | The quota frees up as ordinary recommendations accumulate | unit |
| D41 | The prose does not restate the reservation, bail contract, where-to-watch or other dedicated sections | unit |

## T — Taste axes

| ID | Feature | Verified by |
|---|---|---|
| T01 | Named dimensions are distilled from rating history, each with evidence and a falsifiable prediction | E2E |
| T02 | Too few ratings means refusing to distil (it would be noise) | unit |
| T03 | Enrichment uses existing metadata rather than open-ended online research | unit |
| T04 | Stored as hand-editable Markdown that takes effect on save | unit |
| T05 | The taste axes are read into the recommendation context | unit |
| T06 | Falsifiability check: predict held-out ratings and compare against always guessing the mean | E2E |
| T07 | contradictions / blind_spots / unknown_films are reported honestly | E2E |

## P — Persistence

| ID | Feature | Verified by |
|---|---|---|
| P01 | Credentials are written back to `.env`, so a restart needs no reconfiguration | E2E |
| P02 | The OAuth token is written to disk with mode 600 | unit |
| P03 | Negative feedback is written to `feedback.md` | E2E |
| P04 | `feedback.md` is read back into context | unit |
| P05 | A cache hit does not re-call the external API | unit |
| P06 | Life details mentioned in conversation are persisted and survive a restart | unit |
| P07 | Instructions like "another one" are not stored as self-disclosure | unit |
| P08 | Distilled utterances are marked, and the raw words are kept | unit |
| P09 | A truncated distillation reports its `finish_reason` instead of claiming the model returned nothing | unit |
| P10 | Nothing to distil, or fewer than 3 new lines, means no model call | unit |
| P11 | `memory.md` is read back into the recommendation context | unit |
| P12 | Expired calendar authorization (7 days for an app in Testing) is identified separately, with actionable wording | unit |
| P13 | Calendar health is cached so `/api/status` polling does not hit the external API | unit |
| P14 | A genuine fault is not mislabelled as expired authorization | unit |
| P15 | The expired state appears in `/api/status` so the UI can offer re-authorization | unit |
