"""End-to-end verification of the goal interview: multi-turn questions -> path
-> folded into recommendations."""
from __future__ import annotations
from pathlib import Path

from playwright.sync_api import expect

from tests.test_e2e_chat import TALK, ask, enter_chat


def answer(pg, text):
    pg.fill("#q", text)
    pg.click("#send")


def test_g01_g02_first_chat_starts_a_multi_turn_interview(interview_page):
    pg = enter_chat(interview_page)
    # G01: interview first, rather than pitching a film straight away
    expect(pg.locator(".them").first).to_be_visible(timeout=15000)
    expect(pg.locator(".them").first).to_contain_text("trying to get out of")
    expect(pg.locator(".ticket")).to_have_count(0)

    # G02: one question at a time, over several turns
    answer(pg, "想多看点好电影")
    expect(pg.locator(".them")).to_have_count(2, timeout=30000)
    answer(pg, "最近看《Paterson》没看够")
    expect(pg.locator(".them")).to_have_count(3, timeout=30000)


def test_g03_g04_g05_produces_a_path_with_checkable_steps(interview_page):
    pg = enter_chat(interview_page)
    expect(pg.locator(".them").first).to_be_visible(timeout=15000)
    for t in ("想多看点好电影", "最近看《Paterson》没看够", "老看同一类，想换换"):
        answer(pg, t)
        pg.wait_for_timeout(1200)

    path = pg.locator(".path")
    expect(path).to_be_visible(timeout=30000)
    # G03: every step has a decidable completion criterion
    steps = path.locator(".step")
    assert steps.count() >= 3
    for i in range(steps.count()):
        assert "Done when:" in steps.nth(i).inner_text()
    # G05: the current step is highlighted, and only one is
    assert path.locator(".step.now").count() == 1
    expect(path.locator(".step.now")).to_contain_text("you are here")


def test_g04_g10_goal_persists_and_shows_in_header(interview_page, configured_server):
    import httpx
    pg = enter_chat(interview_page)
    expect(pg.locator(".them").first).to_be_visible(timeout=15000)
    for t in ("想多看点好电影", "看《Paterson》没看够", "老看同一类"):
        answer(pg, t); pg.wait_for_timeout(1200)
    expect(pg.locator(".path")).to_be_visible(timeout=30000)

    # G04: the current step is backed by evidence
    g = httpx.get(f"{configured_server}/api/goal").json()
    assert g["has"] and g["current_step"] >= 1
    assert g["steps"] and all(s["done_when"] for s in g["steps"])

    # Path progress appears in the header
    expect(pg.locator(".pills")).to_contain_text("Step", timeout=10000)

    # G10: reopening does not repeat the interview
    pg.reload(wait_until="networkidle")
    pg.wait_for_timeout(1500)
    assert pg.locator(".them").count() == 0, \
        "with a goal already set, it must not ask again"


def test_g07_recommendation_states_which_step_it_advances(interview_page):
    pg = enter_chat(interview_page)
    expect(pg.locator(".them").first).to_be_visible(timeout=15000)
    for t in ("想多看点好电影", "看《Paterson》没看够", "老看同一类"):
        answer(pg, t); pg.wait_for_timeout(1200)
    expect(pg.locator(".path")).to_be_visible(timeout=30000)

    t = ask(pg, TALK)
    sec = t.locator(".sec", has_text="Advances your step")
    expect(sec).to_be_visible()
    assert len(sec.inner_text().strip()) > 20


# ── G11/G12: the goal belongs to them, and is editable in the UI ───────
def open_goal(pg):
    """Open the goal page from the path pill in the header."""
    enter_chat(pg)
    expect(pg.locator("#gpill")).to_be_visible(timeout=15000)
    pg.click("#gpill")
    expect(pg.locator("#goalview")).to_be_visible()
    return pg


def test_g11_current_step_can_be_moved_by_hand(chat_page, goal_server):
    import httpx
    pg = open_goal(chat_page)
    expect(pg.locator("#goalcard h2")).to_contain_text("想拓宽口味")
    # The seeded goal sits on step 2
    expect(pg.locator(".gstep.now")).to_contain_text("试探边界")

    pg.click('.gstep[data-step="1"]')
    expect(pg.locator(".gstep.now")).to_contain_text("认清现在的舒适区", timeout=10000)
    assert httpx.get(f"{goal_server}/api/goal").json()["current_step"] == 1
    # The header has to follow, or returning to the chat still shows the old step
    expect(pg.locator(".pills")).to_contain_text("Step", timeout=5000)
    assert "1" in pg.locator("#gpill").inner_text()


def test_g12_markdown_is_editable_and_revertible(chat_page, goal_server):
    import httpx
    pg = open_goal(chat_page)
    pg.click('.gtabs button[data-tab="text"]')
    expect(pg.locator("#gtext")).to_be_visible()
    assert "想拓宽口味" in pg.locator("#gtext").input_value()

    pg.fill("#gtext", "# 我自己写的目标\n\n每周看一部我原本不会选的片。")
    pg.click("#gsave")
    expect(pg.locator("#gmsg.ok")).to_be_visible(timeout=10000)

    g = httpx.get(f"{goal_server}/api/goal").json()
    assert "我自己写的目标" in g["markdown"] and g["user_edited"], \
        "once edited it belongs to them, and the program stops regenerating it"

    # A bad edit has to be revertible -- destructive actions confirm once first
    pg.click("#grevert")
    expect(pg.locator("#grevert")).to_contain_text("Discard")
    pg.click("#grevert")
    expect(pg.locator("#gmsg.ok")).to_be_visible(timeout=10000)
    g = httpx.get(f"{goal_server}/api/goal").json()
    assert "我自己写的目标" not in g["markdown"] and not g["user_edited"]


def test_g13_progress_can_be_rechecked_on_demand(chat_page):
    pg = open_goal(chat_page)
    pg.click("#greassess")
    # Even an unchanged verdict speaks up, and surfaces what to lean toward next
    expect(pg.locator("#gmsg.ok")).to_contain_text("same step", timeout=30000)
    expect(pg.locator("#gmsg")).to_contain_text("100 分钟")
