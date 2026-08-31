"""Write values entered in the setup wizard back to .env, so they survive a restart."""
from __future__ import annotations
import os
import re
from pathlib import Path

from .. import config

ENV = config.ROOT / ".env"


def write(key: str, value: str) -> None:
    if not ENV.exists():
        example = config.ROOT / ".env.example"
        ENV.write_text(example.read_text() if example.exists() else "")
    lines = ENV.read_text().splitlines()
    pat = re.compile(rf"^\s*{re.escape(key)}\s*=")
    for i, ln in enumerate(lines):
        if pat.match(ln):
            lines[i] = f"{key}={value}"
            break
    else:
        lines.append(f"{key}={value}")
    ENV.write_text("\n".join(lines) + "\n")
    ENV.chmod(0o600)

    # Take effect in this process immediately -- no restart needed
    os.environ[key] = value
    setattr(config, key, value)
