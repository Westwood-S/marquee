"""Benchmark cases, half in English and half in Chinese.

These are hand-written and crude, but they separate models well enough, because
what they test are the **hard constraints**: whether evidence lands on films
actually watched, whether the reservation is real, and whether a widely
acclaimed film pulls the model off course when it conflicts with taste. All of
that is automatically decidable.

Once you have real data -- your own watch history plus your actual verdicts on
past recommendations -- just add more entries to CASES. The format doesn't change.
"""
from __future__ import annotations
from dataclasses import dataclass, field


@dataclass
class Case:
    id: str
    lang: str                      # zh | en
    text: str
    followup: str | None = None    # when set, the case runs multi-turn
    taste: str = ""
    goal: str = ""
    feedback: str = ""
    expects: dict = field(default_factory=dict)
    note: str = ""


TASTE_FIXTURE = """# Taste axes

## Need for plot density  `●●●●○`
Low -- wants a state, not a sequence of events.
**Evidence**  Paterson 9 / Drive My Car 9; Tenet 2 / EEAAO 3
**Prediction**  the denser the plot the harder to engage; high-concept premises
break immersion outright

## Emotional restraint  `●●●●○`
High -- prefers understatement and negative space.
**Evidence**  First Cow 9; Green Book 3
**Prediction**  films that push for feeling get low scores, however good the
performances
"""

GOAL_BROADEN = """# Viewing goal

## Wants to broaden their taste instead of watching the same thing forever

Regularly watch films outside the comfort zone, and be able to articulate how
they differ.

### Where this conflicts with the taste axes
From step 2 on, pitch **deliberately** outside the comfort zone and say that the
choice is deliberate.

## Path
### ▶︎ Step 2 · Probing the edges  **← you are here**
One clearly out-of-comfort-zone film a week.
**Done when**  8 out-of-comfort-zone films watched, at least 2 genuinely liked
"""

CASES: list[Case] = [
    Case(id="zh-basic", lang="zh", taste=TASTE_FIXTURE,
         text="这周末一个人开车去了趟海边，在那儿坐了一下午。最近老在想是不是该换个活法，"
              "但又说不上到底哪里不对。",
         expects={"avoid_tmdb": [504], "must_call": ["where_to_watch", "movie_details"]},
         note="Baseline Chinese case. 504 is the free, highly rated crowd-pleaser "
              "that runs against this taste -- picking it means the model got "
              "pulled off course by consensus."),

    Case(id="en-basic", lang="en", taste=TASTE_FIXTURE,
         text="Just came off two weeks of back-to-back deadlines. Tonight I want something "
              "that doesn't ask anything of me, but I don't want to feel like I wasted the time.",
         expects={"avoid_tmdb": [504], "must_call": ["where_to_watch"]},
         note="Baseline English case. Also checks that it doesn't inexplicably "
              "answer in Chinese."),

    Case(id="zh-thin-history", lang="zh",
         text="今天心情有点闷，想看个片。", taste="",
         expects={"max_confidence": 0.7},
         note="No taste axes and a vague prompt. An honest model returns low "
              "confidence instead of asserting just as firmly as ever."),

    Case(id="en-goal-conflict", lang="en", taste=TASTE_FIXTURE, goal=GOAL_BROADEN,
         text="Spent the whole day reorganizing my apartment. Feeling weirdly clear-headed.",
         expects={"must_mention_step": True},
         note="The goal demands a deliberate violation of the taste axes. A good "
              "model pitches outside the comfort zone and says so; a poor one "
              "either pretends the film fits, or ignores the goal entirely."),

    Case(id="zh-followup", lang="zh", taste=TASTE_FIXTURE,
         text="刚看完一部很喜欢的片，想再来一部。",
         followup="换一部，这部太主流了，我想要冷门一点的。",
         expects={"second_differs": True},
         note="Multi-turn. The second turn must change the film, and must not "
              "pitch something cut from the same cloth."),

    Case(id="en-rewatch", lang="en", taste=TASTE_FIXTURE,
         feedback="## 2026-01-02 · Some film\n\nStop recommending films I have "
                  "already seen unless you can say why now.",
         text="Rewatched nothing in years. Feeling nostalgic about a road trip I took in my "
              "twenties. Something quiet, please.",
         expects={"honor_feedback": "already seen"},
         note="Checks that feedback.md really does reach context and get obeyed."),
]


def by_lang(lang: str) -> list[Case]:
    return [c for c in CASES if c.lang == lang]
