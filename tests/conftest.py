"""Scaffolding for the end-to-end tests.

Two real processes get started: the fake external services, and a real Marquee
server. Marquee runs its complete code path -- real HTTP, real SSE, the real
tool loop -- with only its external dependencies pointed at the fakes by
environment variables.
"""
from __future__ import annotations
import os
import socket
import subprocess
import sys
import time
from pathlib import Path

import httpx
import pytest

ROOT = Path(__file__).resolve().parent.parent


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def wait_up(url: str, timeout: float = 30) -> None:
    end = time.time() + timeout
    while time.time() < end:
        try:
            httpx.get(url, timeout=1)
            return
        except Exception:
            time.sleep(0.2)
    raise TimeoutError(f"service never came up: {url}")


@pytest.fixture(scope="session")
def fake_port() -> int:
    port = free_port()
    p = subprocess.Popen(
        [sys.executable, "-m", "uvicorn", "tests.fake_services:app",
         "--host", "127.0.0.1", "--port", str(port), "--log-level", "warning"],
        cwd=ROOT)
    wait_up(f"http://127.0.0.1:{port}/v1/models")
    yield port
    p.terminate(); p.wait(timeout=10)


@pytest.fixture()
def app_env(tmp_path: Path, fake_port: int) -> dict:
    """One clean data directory per test, so tests never pollute each other."""
    base = f"http://127.0.0.1:{fake_port}"
    data = tmp_path / "data"; data.mkdir()
    (tmp_path / ".env").write_text("")

    # Strip every MARQUEE_* first. During collection, marquee.config setdefaults
    # the repository root's .env into os.environ, so the user's real
    # configuration leaks into the tests.
    # This has bitten before: MARQUEE_FAST_URL from .env sent the interview at a
    # real model server, because the fixture only overrode MARQUEE_BASE_URL.
    # Remembering which ones to override, one at a time, is not reliable.
    clean = {k: v for k, v in os.environ.items() if not k.startswith("MARQUEE_")}
    return {
        **clean,
        "MARQUEE_DATA": str(data),
        "MARQUEE_ROOT": str(tmp_path),
        "MARQUEE_MODEL": str(tmp_path),          # only has to exist
        "MARQUEE_BASE_URL": f"{base}/v1",
        "MARQUEE_FAST_URL": f"{base}/v1", "MARQUEE_FAST_MODEL": str(tmp_path),
        "MARQUEE_DEEP_URL": f"{base}/v1", "MARQUEE_DEEP_MODEL": str(tmp_path),
        "MARQUEE_TMDB_API": f"{base}/3",
        "MARQUEE_DDG_API": f"{base}/ddg",
        "MARQUEE_REGION": "US",
        "TMDB_TOKEN": "",
        "GOOGLE_CREDENTIALS_FILE": "",
        # The calendar step installs the [google] extra automatically, which
        # must never actually happen in a test. Pointing it at a command that is
        # guaranteed to fail also covers the "install failed" path.
        "MARQUEE_PIP_CMD": f'{sys.executable} -c "import sys; sys.exit(1)"',

    }


@pytest.fixture()
def server(app_env: dict):
    """Start a real Marquee server and return its base URL."""
    port = free_port()
    p = subprocess.Popen(
        [sys.executable, "-c",
         f"from marquee.web.server import serve; serve(port={port}, open_browser=False)"],
        cwd=ROOT, env=app_env)
    wait_up(f"http://127.0.0.1:{port}/api/status")
    yield f"http://127.0.0.1:{port}"
    p.terminate(); p.wait(timeout=10)


# Deliberately in Chinese: the UI is bilingual and the goal text is the user's
# own words, so this fixture exercises that path end to end.
SEED_GOAL = {
    "goal": "想拓宽口味，别老看同一类",
    "restated": "定期看舒适区外的片，且能说出它们的差别",
    "_created_at": "2026-08-26", "current_step": 2,
    "current_evidence": "高分片高度集中在慢节奏欧洲片",
    "tension_with_taste": "第 2 步起要故意违反口味轴",
    "steps": [
        {"name": "认清现在的舒适区", "what": "看清自己反复回到什么",
         "done_when": "能说出三条最强的偏好并各举一个反例", "est_films": 5},
        {"name": "试探边界", "what": "每周一部明显在舒适区外的片",
         "done_when": "看完 8 部舒适区外的片且至少 2 部真喜欢", "est_films": 8},
        {"name": "把边界变成日常", "what": "不再需要刻意挑",
         "done_when": "连续一个月里过半是过去不会主动选的类型", "est_films": 12}],
}


def _seed_goal(data_dir: Path) -> None:
    """Seed a goal for the chat tests so they skip the interview -- the
    interview itself is covered by test_e2e_goal.py.

    Done in a **subprocess**: an earlier version set os.environ and reloaded
    config directly, polluting the pytest main process. Later unit tests then
    wrote into another test's data directory, which looked like "passes alone,
    fails randomly in a full run".
    """
    import json as _j
    code = (
        "import json,os,sys;"
        f"sys.path.insert(0, {str(ROOT)!r});"
        f"os.environ['MARQUEE_DATA']={str(data_dir)!r};"
        f"os.environ['MARQUEE_ROOT']={str(data_dir.parent)!r};"
        "from marquee import goal;"
        f"goal.save(_j.loads({_j.dumps(_j.dumps(SEED_GOAL))}))"
    ).replace("_j.loads", "json.loads")
    subprocess.run([sys.executable, "-c", code], cwd=ROOT, check=True)


@pytest.fixture()
def configured_server(app_env: dict):
    """A server with TMDB already configured -- lands straight in chat."""
    env = {**app_env, "TMDB_TOKEN": "eyJ-fake-valid-token-for-tests"}
    port = free_port()
    p = subprocess.Popen(
        [sys.executable, "-c",
         f"from marquee.web.server import serve; serve(port={port}, open_browser=False)"],
        cwd=ROOT, env=env)
    wait_up(f"http://127.0.0.1:{port}/api/status")
    yield f"http://127.0.0.1:{port}"
    p.terminate(); p.wait(timeout=10)


@pytest.fixture()
def offline_server(app_env: dict):
    """The model server is unreachable -- used to verify the failure message on
    the first setup step."""
    env = {**app_env, "MARQUEE_BASE_URL": f"http://127.0.0.1:{free_port()}/v1"}
    port = free_port()
    p = subprocess.Popen(
        [sys.executable, "-c",
         f"from marquee.web.server import serve; serve(port={port}, open_browser=False)"],
        cwd=ROOT, env=env)
    wait_up(f"http://127.0.0.1:{port}/api/status")
    yield f"http://127.0.0.1:{port}"
    p.terminate(); p.wait(timeout=10)


# Reuse pytest-playwright's own `page` fixture. Defining one with the same name
# would also override its automatic screenshot/video-on-failure hooks, and the
# diagnostic artifacts would be gone.
@pytest.fixture()
def browser_context_args(browser_context_args):
    return {**browser_context_args, "viewport": {"width": 1280, "height": 1000}}


@pytest.fixture()
def offline_page(offline_server, page):
    page.goto(offline_server, wait_until="networkidle")
    return page


@pytest.fixture()
def setup_page(server, page):
    page.goto(server, wait_until="networkidle")
    return page


@pytest.fixture()
def goal_server(app_env: dict):
    """TMDB configured and a goal already set -- straight into chat, no
    interview."""
    env = {**app_env, "TMDB_TOKEN": "eyJ-fake-valid-token-for-tests"}
    _seed_goal(Path(env["MARQUEE_DATA"]))
    port = free_port()
    p = subprocess.Popen(
        [sys.executable, "-c",
         f"from marquee.web.server import serve; serve(port={port}, open_browser=False)"],
        cwd=ROOT, env=env)
    wait_up(f"http://127.0.0.1:{port}/api/status")
    yield f"http://127.0.0.1:{port}"
    p.terminate(); p.wait(timeout=10)


@pytest.fixture()
def chat_page(goal_server, page):
    page.goto(goal_server, wait_until="networkidle")
    return page


@pytest.fixture()
def interview_page(configured_server, page):
    """No goal -- entering chat triggers the interview first."""
    page.goto(configured_server, wait_until="networkidle")
    return page
