"""Sampling parameters: use each model's own recommended values instead of
picking one number and applying it to everything.

Why this matters -- vendor recommendations differ a lot from each other, and
some vendors warn explicitly that skipping their top_k / top_p settings causes
repetition and degeneration. Comparing models under one hand-picked setting
measures "which model best tolerates the number I made up", not the models.
"""
from __future__ import annotations
import json
from functools import lru_cache
from pathlib import Path

# Fallback for models that ship no recommendation at all
FALLBACK = {"temperature": 0.7, "top_p": 0.95, "top_k": 20}

_KEYS = ("temperature", "top_p", "top_k", "min_p",
         "repetition_penalty", "presence_penalty")

# generation_config.json usually carries only the thinking-mode parameters.
# Model cards give a separate set for non-thinking mode, and the two differ
# more than you would guess. A representative Qwen card:
#
#     Thinking:      temperature=1.0, top_p=0.95, top_k=20,
#                    min_p=0.0, presence_penalty=0.0, repetition_penalty=1.0
#     Non-thinking:  temperature=0.7, top_p=0.80, top_k=20,
#                    min_p=0.0, presence_penalty=1.5, repetition_penalty=1.0
#
# presence_penalty is the vendor's own "stop infinite repetition" knob (0-2).
# Our tool loop runs with thinking off, and for a long time it wrongly used the
# thinking profile with this unset -- very likely the source of the classic
# failure where the loop researches forever and never submits.
# The cards also warn that raising it can cause language mixing, so verify any
# change with `marquee bench` rather than trusting the number.
NON_THINKING = {
    "qwen": {"temperature": 0.7, "top_p": 0.80, "top_k": 20, "min_p": 0.0,
             "presence_penalty": 1.5, "repetition_penalty": 1.0},
}


@lru_cache(maxsize=32)
def family(model_path: str) -> str:
    """Identify the vendor family from config.json's `architectures`."""
    p = Path(model_path or "") / "config.json"
    if not p.exists():
        return ""
    try:
        arch = " ".join(json.loads(p.read_text()).get("architectures") or [])
    except Exception:
        return ""
    a = arch.lower()
    for fam in NON_THINKING:
        if fam in a:
            return fam
    return ""


@lru_cache(maxsize=32)
def recommended(model_path: str) -> dict:
    """Read generation_config.json from the model directory, else fall back."""
    p = Path(model_path or "") / "generation_config.json"
    if not p.exists():
        return dict(FALLBACK)
    try:
        raw = json.loads(p.read_text())
    except Exception:
        return dict(FALLBACK)
    out = {k: raw[k] for k in _KEYS if k in raw and raw[k] is not None}
    # do_sample=false means greedy. Some vendors advise against it, but the
    # model's own declaration wins over our opinion.
    if raw.get("do_sample") is False:
        return {"temperature": 0.0}
    return out or dict(FALLBACK)


def body(model_path: str, thinking: bool = True,
         temperature: float | None = None) -> dict:
    """Sampling parameters to splice into a request body.

    With thinking=False, apply the vendor's non-thinking profile. The two
    profiles differ enough that using the wrong one means sampling off the
    distribution the model was tuned for.
    temperature may be nudged per stage; top_p / top_k / penalties always come
    from the model.
    """
    s = dict(recommended(model_path))
    if not thinking:
        s.update(NON_THINKING.get(family(model_path), {}))
    if temperature is not None and s.get("temperature", 1) > 0:
        s["temperature"] = temperature
    return s


# ── The thinking switch: every vendor names it differently ──────────────
# Observed in the wild: most families use `enable_thinking`, some use
# `reasoning_mode` (passing `enable_thinking` to those does nothing at all).
# Hard-code one name and the switch silently stops working the day you change
# models -- so sniff it out of the chat template instead.
_THINK_KEYS = [
    ("enable_thinking", lambda on: on),
    ("reasoning_mode", lambda on: "on" if on else "off"),
    ("thinking", lambda on: on),
]


@lru_cache(maxsize=32)
def _template(model_path: str) -> str:
    for name in ("chat_template.jinja", "tokenizer_config.json"):
        f = Path(model_path or "") / name
        if f.exists():
            try:
                return f.read_text()
            except Exception:
                pass
    return ""


def thinking_kwargs(model_path: str, on: bool) -> dict:
    """The thinking switch this model actually understands. Falls back to the
    most common spelling when we can't tell."""
    tpl = _template(model_path)
    for key, val in _THINK_KEYS:
        if key in tpl:
            return {key: val(on)}
    return {"enable_thinking": on}
