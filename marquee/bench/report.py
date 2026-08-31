"""Scorecard plus blind test.

Automated checks only filter out outright defects. "Is it well written" is not
verifiable by machine, so the final gate has to be a human choosing blind. Same
discipline as making the taste axes pass a falsifiability check.
"""
from __future__ import annotations
import json
import random
from collections import defaultdict

from .. import config
from . import checks


def scorecard(data: dict) -> list[dict]:
    by = defaultdict(list)
    for r in data["rows"]:
        by[r["model"]].append(r)

    out = []
    for m, rows in by.items():
        p = sum(r["passed"] for r in rows)
        t = sum(r["total"] for r in rows)
        zh = [r for r in rows if r["lang"] == "zh"]
        en = [r for r in rows if r["lang"] == "en"]
        secs = [r["seconds"] for r in rows if r.get("seconds")]
        dec = [r["decode_tok_s"] for r in rows if r.get("decode_tok_s")]
        # Convergence gets its own number -- not converging means no result at
        # all, which is worse than a low score.
        conv = [r for r in rows
                if (r.get("checks") or {}).get("converged", {}).get("ok")
                or (r.get("total", 0) > 1)]
        # Split by stage: tool loop vs write-up. They can run on different
        # models, so they have to be read separately.
        tp = tt = gp = gt = 0
        for r in rows:
            for k, v in (r.get("checks") or {}).items():
                if checks.phase_of(k) == "gen":
                    gt += 1; gp += bool(v["ok"])
                else:
                    tt += 1; tp += bool(v["ok"])
        fails = defaultdict(list)
        for r in rows:
            for k, v in (r.get("checks") or {}).items():
                if not v["ok"]:
                    fails[k].append(r["case"])
        out.append({
            "model": m, "short": m.rstrip("/").split("/")[-1] if "/" in m else m,
            "passed": p, "total": t, "rate": p / t if t else 0,
            "zh": _rate(zh), "en": _rate(en),
            "median_s": sorted(secs)[len(secs)//2] if secs else 0,
            "max_s": max(secs) if secs else 0,
            "decode": sum(dec)/len(dec) if dec else 0,
            "crashes": sum(1 for r in rows if r.get("error")),
            "tool_p": tp, "tool_t": tt, "tool": tp / tt if tt else 0,
            "gen_p": gp, "gen_t": gt, "gen": gp / gt if gt else 0,
            "runs": len(rows), "converged": len(conv),
            "conv_rate": len(conv) / len(rows) if rows else 0,
            # The hard "can you even use this" gate: converged AND inside the
            # latency budget.
            "usable": sum(1 for r in rows
                          if (r.get("checks") or {}).get("converged", {}).get("ok")
                          and (r.get("checks") or {})
                              .get("within latency budget", {}).get("ok", True)),
            "fails": dict(fails),
        })
    return sorted(out, key=lambda x: (-x["rate"], x["median_s"]))


def _rate(rows):
    p = sum(r["passed"] for r in rows); t = sum(r["total"] for r in rows)
    return p / t if t else 0


def blind_pairs(data: dict, out_path=None) -> str:
    """Export the blind test: every model's prose for the same case, shuffled,
    with model names hidden."""
    by_case = defaultdict(list)
    for r in data["rows"]:
        if r.get("prose"):
            by_case[r["case"]].append(r)

    key, lines = {}, ["# Blind test: which one is better written", "",
                      "> Model names are hidden. Score each passage 1-5 within a "
                      "case, or just mark the best one.",
                      "> Judge **the writing only** -- the hard constraints are "
                      "already covered by the automated checks.", ""]
    rnd = random.Random(0)          # fixed seed, so the sheet is reproducible
    for cid, rows in by_case.items():
        rnd.shuffle(rows)
        lines += [f"## {cid}", ""]
        for i, r in enumerate(rows):
            tag = f"{cid}-{chr(65+i)}"
            key[tag] = r["model"]
            lines += [f"### {tag}", "",
                      f"*{r.get('title')} · confidence {r.get('confidence')}*", "",
                      r["prose"].strip(), "", "Score: ____", "", "---", ""]

    config.ensure_dirs()
    d = config.DATA / "bench"; d.mkdir(exist_ok=True)
    p = out_path or (d / "blind.md")
    p.write_text("\n".join(lines), encoding="utf-8")
    (d / "blind-key.json").write_text(json.dumps(key, ensure_ascii=False, indent=1),
                                      encoding="utf-8")
    return str(p)


def reveal() -> dict:
    p = config.DATA / "bench" / "blind-key.json"
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}


def load_latest() -> dict:
    p = config.DATA / "bench" / "latest.json"
    if not p.exists():
        raise FileNotFoundError("bench has never been run")
    return json.loads(p.read_text(encoding="utf-8"))
