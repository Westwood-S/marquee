"""Meta-test: every feature listed in FEATURES.md must have automated coverage.

Add a feature and forget the test, and this fails -- which is what keeps the
list and the suite from drifting apart.
"""
from __future__ import annotations
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def _feature_ids() -> set[str]:
    md = (ROOT / "FEATURES.md").read_text()
    return set(re.findall(r"^\|\s*([SCMDP]\d{2})\s*\|", md, re.M))


def _tested_ids() -> set[str]:
    ids: set[str] = set()
    for f in (ROOT / "tests").glob("test_*.py"):
        for name in re.findall(r"^def (test_\w+)", f.read_text(), re.M):
            ids |= {m.upper() for m in re.findall(r"_([scmdp]\d{2})b?(?=_)", name)}
    return ids


def test_features_md_is_parseable():
    ids = _feature_ids()
    assert len(ids) >= 30, \
        f"only parsed {len(ids)} entries -- the FEATURES.md table may be malformed"


def test_every_feature_has_a_test():
    missing = sorted(_feature_ids() - _tested_ids())
    assert not missing, (
        "these features are listed in FEATURES.md but have no test:\n  "
        + "\n  ".join(missing)
        + "\n(just put the feature id in the test function name, e.g. test_c04_...)")


def test_no_orphan_tests():
    orphan = sorted(_tested_ids() - _feature_ids())
    assert not orphan, \
        "these tests cite ids that do not exist in FEATURES.md: " + ", ".join(orphan)
