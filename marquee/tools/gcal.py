"""Google Calendar -- the "what have I actually been doing lately" signal.

It is the only high-quality source in that family still genuinely open:
  · Screen Time    -> the API returns opaque tokens; the data can't leave the sandbox
  · Location history -> moved on-device in Dec 2024, deleted from the cloud, no API
  · Calendar       -> OAuth works fine
"""
from __future__ import annotations
import importlib
import importlib.util
import os
import shlex
import shutil
import subprocess
import sys
import threading
from datetime import datetime, timedelta, timezone
from pathlib import Path

from .. import config

SCOPES = ["https://www.googleapis.com/auth/calendar.readonly"]
HEALTH_KEY = "gcal:health"


class ExpiredAuth(RuntimeError):
    """Authorization expired -- fixable by re-authorizing, and worth keeping
    distinct from an actual failure."""


def health() -> dict:
    """The result of the last calendar read. /api/status polls constantly, so
    it must not hit the real API on every poll."""
    from .. import store
    return store.cache_get(HEALTH_KEY) or {}
TOKEN_FILE = "google.json"
DEPS = ("google.auth", "google_auth_oauthlib", "googleapiclient")


def deps_ok() -> bool:
    """Whether the [google] extra is installed."""
    for m in DEPS:
        try:
            if importlib.util.find_spec(m) is None:
                return False
        except (ImportError, ValueError):
            return False
    return True


def _requirements() -> list[str]:
    """Read the [google] extra from package metadata -- don't keep a second
    copy of the version pins here."""
    import importlib.metadata as md
    try:
        reqs = md.requires("marquee") or []
    except md.PackageNotFoundError:
        reqs = []
    out = [r.split(";")[0].strip() for r in reqs if 'extra == "google"' in r]
    return out or ["google-auth-oauthlib>=1.2", "google-api-python-client>=2.140"]


def _install_cmd(pkgs: list[str]) -> list[str]:
    # A uv-created venv usually has no pip, so prefer uv. MARQUEE_PIP_CMD is
    # there for people using some other package manager.
    if custom := os.environ.get("MARQUEE_PIP_CMD"):
        return shlex.split(custom) + pkgs
    if uv := shutil.which("uv"):
        return [uv, "pip", "install", "--python", sys.executable, *pkgs]
    return [sys.executable, "-m", "pip", "install", *pkgs]


def install_deps(timeout: float = 300) -> None:
    """Install into the environment of the running interpreter. Raises with the
    real command output on failure."""
    if deps_ok():
        return
    cmd = _install_cmd(_requirements())
    p = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
    importlib.invalidate_caches()          # make freshly installed packages
                                           # visible to this process right away
    if not deps_ok():
        tail = (p.stderr or p.stdout or "").strip().splitlines()[-6:]
        raise RuntimeError(
            f"Still not importable after installing. Command: "
            f"{shlex.join(cmd)} (exit code {p.returncode})"
            + ("\n" + "\n".join(tail) if tail else ""))

_LOCK = threading.Lock()          # serialize within the process, so two
                                  # prefetches never refresh at once


def _save(tok: Path, creds) -> None:
    """Atomic write: temp file in the same directory, then os.replace.

    A plain write_text can leave half-written JSON behind if two refreshes
    race. Doing the chmod before the replace also closes the window where the
    file briefly exists as 0644.
    """
    tmp = tok.with_name(f"{tok.name}.{os.getpid()}.tmp")
    tmp.write_text(creds.to_json())
    tmp.chmod(0o600)
    os.replace(tmp, tok)


def _creds():
    try:
        from google.auth.transport.requests import Request
        from google.oauth2.credentials import Credentials
        from google_auth_oauthlib.flow import InstalledAppFlow
    except ImportError as e:
        # A bare ModuleNotFoundError means nothing to a user. Say what is
        # missing and how to fix it.
        raise RuntimeError(
            f"Missing Google client dependency ({e.name}). "
            "Run: uv pip install 'marquee[google]'") from e

    config.ensure_dirs()
    tok = config.TOKENS_DIR / TOKEN_FILE

    with _LOCK:
        creds = Credentials.from_authorized_user_file(str(tok), SCOPES) if tok.exists() else None

        if creds and creds.expired and creds.refresh_token:
            try:
                creds.refresh(Request())
            except Exception as e:
                # For an app still in "Testing" status, Google caps refresh
                # tokens at 7 days. Past that this raises invalid_grant, which
                # is not a fault but the normal state of that configuration --
                # so it has to read as "re-authorize" rather than a raw error.
                if "invalid_grant" in str(e).lower() or "expired" in str(e).lower():
                    raise ExpiredAuth(
                        "Calendar authorization expired. While the app sits in "
                        "'Testing' status Google only grants 7 days, so just "
                        "authorize again. (Publishing to Production removes "
                        "this, but that requires public privacy policy and "
                        "terms-of-service links.)") from e
                raise
        elif not creds or not creds.valid:
            cf = Path(config.GOOGLE_CREDENTIALS_FILE or "")
            if not cf.exists():
                raise RuntimeError(
                    "No Google OAuth client file. Cloud Console -> Credentials "
                    "-> Create OAuth client ID (application type: Desktop app) "
                    "-> download the JSON, then put its path in "
                    "GOOGLE_CREDENTIALS_FILE in .env")
            creds = InstalledAppFlow.from_client_secrets_file(str(cf), SCOPES).run_local_server(port=0)
        else:
            return creds          # still valid -- reuse as is, don't rewrite the file

        _save(tok, creds)
        return creds


def _remember(out: dict) -> dict:
    from .. import store
    store.cache_put(HEALTH_KEY, {"available": out.get("available", False),
                                 "hint": out.get("hint", ""),
                                 "expired": out.get("expired", False)})
    return out


def recent_events(days: int = 14, limit: int = 40) -> dict:
    try:
        from googleapiclient.discovery import build
    except ImportError:
        return _remember({"available": False,
                          "hint": "Not installed. Run: "
                                  "uv pip install 'marquee[google]'"})
    try:
        svc = build("calendar", "v3", credentials=_creds(), cache_discovery=False)
    except ExpiredAuth as e:
        # Flagged separately so the UI can offer "re-authorize" instead of
        # showing an error nobody can act on.
        return _remember({"available": False, "expired": True, "hint": str(e)})
    except Exception as e:
        return _remember({"available": False, "hint": f"{type(e).__name__}: {e}"})

    now = datetime.now(timezone.utc)
    res = svc.events().list(
        calendarId="primary",
        timeMin=(now - timedelta(days=days)).isoformat(),
        timeMax=now.isoformat(),
        singleEvents=True, orderBy="startTime", maxResults=limit,
    ).execute()

    events = []
    for e in res.get("items", []):
        start = e.get("start", {})
        events.append({
            "summary": e.get("summary"),
            "location": e.get("location"),
            "start": start.get("dateTime") or start.get("date"),
            "all_day": "date" in start,
        })
    return _remember({"available": True, "window_days": days, "events": events})
