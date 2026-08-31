"""End-to-end verification of the taste axes: distil -> save -> falsifiability check."""
from __future__ import annotations
import time
from pathlib import Path

import httpx


def _wait(server: str, job: str, timeout: float = 60) -> dict:
    end = time.time() + timeout
    while time.time() < end:
        j = httpx.get(f"{server}/api/job/{job}").json()
        if j.get("status") in ("ok", "error"):
            return j
        time.sleep(0.5)
    raise TimeoutError(job)


def test_t01_t07_distill_produces_axes_with_evidence(configured_server, app_env):
    # Seed enough samples -- below the threshold it correctly refuses
    import sqlite3
    db = Path(app_env["MARQUEE_DATA"]) / "marquee.sqlite3"
    con = sqlite3.connect(db)
    con.executemany(
        "INSERT OR REPLACE INTO watched(imdb_id,tmdb_id,title,year,rating,watched_at,source)"
        " VALUES(?,?,?,?,?,?,?)",
        [(f"tt900{i}", 1001 + i % 3, f"Seed {i}", 2020, 9 if i % 2 else 3,
          "2024-01-01T00:00:00Z", "seed") for i in range(20)])
    con.commit(); con.close()

    httpx.post(f"{configured_server}/api/taste/distill")
    j = _wait(configured_server, "taste")
    assert j["status"] == "ok", j.get("error")

    t = httpx.get(f"{configured_server}/api/taste").json()
    assert t["has"] and t["axes"], "at least one axis should come out"

    md = t["markdown"]
    assert "# Taste axes" in md
    assert "**Evidence**" in md, "T01: every axis carries evidence"
    assert "**Prediction**" in md, "T01: every axis carries a falsifiable prediction"
    # T07: unexplained cases are reported honestly
    assert "Fits no axis" in md
    assert "Dimensions still invisible" in md

    # Written to disk, and hand-editable
    f = Path(app_env["MARQUEE_DATA"]) / "taste.md"
    assert f.exists() and "edit it by hand" in f.read_text()


def test_t06_validation_compares_against_baseline(configured_server, app_env):
    import sqlite3
    db = Path(app_env["MARQUEE_DATA"]) / "marquee.sqlite3"
    con = sqlite3.connect(db)
    con.executemany(
        "INSERT OR REPLACE INTO watched(imdb_id,tmdb_id,title,year,rating,watched_at,source)"
        " VALUES(?,?,?,?,?,?,?)",
        [(f"tt800{i}", 1001 + i % 3, f"Holdout {i}", 2020, 9 if i % 2 else 3,
          "2024-01-01T00:00:00Z", "seed") for i in range(20)])
    con.commit(); con.close()

    httpx.post(f"{configured_server}/api/taste/distill")
    _wait(configured_server, "taste")

    r = httpx.post(f"{configured_server}/api/taste/validate", timeout=120).json()
    assert "error" not in r, r
    for k in ("mae", "baseline_mae", "direction_accuracy", "beats_baseline", "n"):
        assert k in r, f"missing {k}"
    assert r["n"] >= 4
    assert isinstance(r["beats_baseline"], bool), \
        "it has to answer 'did it beat guessing the mean' outright -- that is \
the heart of falsifiability"
    assert r["detail"] and "actual" in r["detail"][0]
