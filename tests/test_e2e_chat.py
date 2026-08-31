"""End-to-end verification of chat and multi-turn conversation."""
from __future__ import annotations
import re
from pathlib import Path

from playwright.sync_api import expect

# Deliberately in Chinese: the UI is bilingual, and this exercises the path
# where the language is decided in code (see agent.user_lang).
TALK = "这周末一个人开车去了海边，坐了一下午，在想是不是该换个活法"


def enter_chat(pg):
    """Skip every optional step and land in the chat window."""
    for _ in range(4):
        if pg.locator("#chat").is_visible():
            break
        if pg.locator("#sk").count():
            pg.click("#sk"); pg.wait_for_timeout(150)
        else:
            break
    expect(pg.locator("#chat")).to_be_visible()
    return pg


def ask(pg, text):
    pg.fill("#q", text)
    pg.click("#send")
    expect(pg.locator(".ticket").last).to_be_visible(timeout=45000)
    return pg.locator(".ticket").last


# ── C01/C02: the research process is visible ───────────
def test_c01_c02_shows_tool_calls_while_working(chat_page):
    pg = enter_chat(chat_page)
    pg.fill("#q", TALK)
    pg.click("#send")
    expect(pg.locator(".work")).to_be_visible(timeout=20000)
    expect(pg.locator(".work")).to_contain_text("discover_movies", timeout=30000)
    expect(pg.locator(".ticket")).to_be_visible(timeout=45000)
    expect(pg.locator(".work")).to_have_count(0)   # the log is removed once the
                                                   # result arrives


# ── C03..C07: the ticket stub is complete ──────────────
def test_c03_c04_ticket_has_all_parts(chat_page):
    t = ask(enter_chat(chat_page), TALK)
    expect(t.locator(".tk-title")).not_to_be_empty()
    expect(t.locator(".tk-meta")).to_contain_text(re.compile(r"\d{4}"))
    expect(t.locator(".prose")).not_to_be_empty()
    expect(t.locator(".ev")).to_be_visible()
    expect(t.locator(".res")).to_be_visible()
    expect(t.locator(".where")).to_be_visible()


def test_c05_at_least_two_pieces_of_evidence(chat_page):
    t = ask(enter_chat(chat_page), TALK)
    assert t.locator(".ev li").count() >= 2, \
        "fewer than two pieces of evidence is just talk"


def test_c06_reservation_is_not_empty(chat_page):
    t = ask(enter_chat(chat_page), TALK)
    assert len(t.locator(".res").inner_text().strip()) > 10, \
        "the reservation cannot be perfunctory"


def test_c07_justwatch_attribution_present(chat_page):
    """Required by TMDB's terms; dropping it gets the key revoked."""
    t = ask(enter_chat(chat_page), TALK)
    expect(t.locator(".attr")).to_contain_text("JustWatch")


def test_c09_enter_sends_shift_enter_newlines(chat_page):
    pg = enter_chat(chat_page)
    pg.click("#q")
    pg.keyboard.type("first line")
    pg.keyboard.press("Shift+Enter")
    pg.keyboard.type("second line")
    assert "\n" in pg.locator("#q").input_value(), \
        "Shift+Enter inserts a newline rather than sending"
    pg.keyboard.press("Enter")
    expect(pg.locator(".me")).to_be_visible(timeout=10000)
    assert pg.locator("#q").input_value() == "", "Enter sends and clears"


# ── M02/M03/M05: multi-turn ────────────────────────────
def test_m05_quick_reply_chips_render(chat_page):
    ask(enter_chat(chat_page), TALK)
    chips = chat_page.locator(".chips .chip")
    assert chips.count() >= 5
    labels = [chips.nth(i).inner_text() for i in range(chips.count())]
    assert "Something else" in labels and "This one" in labels


def test_m02_m03_switch_gives_a_different_film(chat_page):
    pg = enter_chat(chat_page)
    first = ask(pg, TALK).locator(".tk-title").inner_text()

    pg.click(".chips .chip:has-text('Something else')")
    expect(pg.locator(".ticket")).to_have_count(2, timeout=45000)
    second = pg.locator(".ticket").last.locator(".tk-title").inner_text()

    assert second != first, f"'another one' returned the same film: {first}"

    pg.click(".chips .chip:has-text('Something else')")
    expect(pg.locator(".ticket")).to_have_count(3, timeout=45000)
    third = pg.locator(".ticket").last.locator(".tk-title").inner_text()
    assert third not in (first, second), "a rejected film must not come back"


def test_m03_rejected_recorded_in_session(chat_page, goal_server):
    import httpx
    pg = enter_chat(chat_page)
    ask(pg, TALK)
    pg.click(".chips .chip:has-text('Too mainstream')")
    expect(pg.locator(".ticket")).to_have_count(2, timeout=45000)
    # The session records the film that was turned down
    sid = pg.evaluate("SID")
    r = httpx.post(f"{goal_server}/api/reject",
                   json={"session_id": sid, "note": ""}).json()
    assert len(r["rejected"]) >= 2


def test_m07_keep_it_ends_the_round(chat_page):
    pg = enter_chat(chat_page)
    ask(pg, TALK)
    pg.click(".chips .chip.keep")
    expect(pg.locator(".chips")).to_contain_text("Enjoy the film")


# ── P03: feedback reaches disk ─────────────────────────
def test_p03_rejection_note_written_to_feedback_md(chat_page, app_env):
    pg = enter_chat(chat_page)
    ask(pg, TALK)
    pg.click(".chips .chip:has-text('Too mainstream')")
    expect(pg.locator(".ticket")).to_have_count(2, timeout=45000)
    md = Path(app_env["MARQUEE_DATA"]) / "feedback.md"
    assert md.exists(), "the rejection reason settles into feedback.md"
    assert "mainstream" in md.read_text()


# ── D04: watch history lands in the local library ──────
def test_d04_imdb_export_lands_in_library(configured_server):
    """The default path: read an IMDb export directly, with no third party. What
    gets imported counts toward the library."""
    import httpx
    csv = ("Const,Your Rating,Date Rated,Title,Title Type,Year\n"
           "tt5247022,9,2024-03-02,Paterson,movie,2016\n"
           "tt6723592,2,2021-02-02,Tenet,movie,2020\n")
    r = httpx.post(f"{configured_server}/api/imdb/import", content=csv).json()
    assert r["ok"] and r["imported"] == 2
    assert httpx.get(f"{configured_server}/api/status").json()["library"] == 2


# ── C08: the rewatch marker ────────────────────────────
def test_c08_rewatch_is_badged(chat_page):
    """The third pick is an older film being revisited, and the stub says so
    explicitly."""
    pg = enter_chat(chat_page)
    ask(pg, TALK)
    for n in (2, 3):
        pg.click(".chips .chip:has-text('Something else')")
        expect(pg.locator(".ticket")).to_have_count(n, timeout=45000)
    last = pg.locator(".ticket").last
    expect(last.locator(".tk-meta .re")).to_be_visible()
    expect(last.locator(".tk-meta .re")).to_have_text("rewatch")


# ── C10: the IMDb link ─────────────────────────────────
def test_c10_ticket_has_clickable_imdb_link(chat_page):
    t = ask(enter_chat(chat_page), TALK)
    link = t.locator("a.imdb")
    expect(link).to_be_visible()
    href = link.get_attribute("href")
    assert re.fullmatch(r"https://www\.imdb\.com/title/tt\d+/", href), href
    assert link.get_attribute("target") == "_blank"


# ── R01/R02: confidence and the bail contract ──────────
def test_r01_r02_ticket_shows_confidence_and_bail_contract(chat_page):
    t = ask(enter_chat(chat_page), TALK)
    conf = t.locator(".conf")
    expect(conf).to_be_visible()
    expect(conf).to_contain_text("confidence")

    bail = t.locator(".bail")
    expect(bail).to_be_visible()
    # Minute N is written as a timecode -- every time in a cinema is.
    # Assert on the format rather than the word "min": the minute mark has to
    # genuinely appear in it.
    at = bail.locator(".at").inner_text().strip()
    assert re.fullmatch(r"00:\d{2}:00", at), at
    assert int(at.split(":")[1]) > 0, "minute 0 is not a moment you can check yourself at"
    assert len(bail.inner_text().strip()) > 20, "the bail signal cannot be a platitude"


# ── C11: the composer shows no scrollbar ───────────────
def test_c11_composer_scrollbar_is_hidden_but_still_scrolls(chat_page):
    """That bar sits next to the send key: ugly and useless, since the caret is
    already in view. But the composer still has to scroll -- long content must
    not be hidden with overflow:hidden."""
    pg = enter_chat(chat_page)
    pg.fill("#q", "quite a long line of text.\n" * 40)
    m = pg.evaluate("""() => { const q = document.querySelector('#q');
      return {scroll: q.scrollHeight, client: q.clientHeight,
              gutter: q.offsetWidth - q.clientWidth,
              sw: getComputedStyle(q).scrollbarWidth}; }""")
    assert m["scroll"] > m["client"], \
        "the content really does overflow -- otherwise there is no scrollbar to test"
    assert m["gutter"] <= 2, f"the scrollbar still takes {m['gutter']}px of width"
    assert m["sw"] == "none"


# ── C15: Enter during IME composition does not send ────
def test_c15_enter_while_composing_does_not_send(chat_page):
    """Typing Latin letters through a Chinese IME, Enter commits the letters
    rather than sending. Treat it as a send and a half-written message flies
    off."""
    pg = enter_chat(chat_page)
    pg.click("#q")
    pg.keyboard.type("hello")
    before = pg.locator(".me").count()

    left = pg.evaluate("""() => {
      const q = document.querySelector('#q');
      q.dispatchEvent(new KeyboardEvent('keydown',
        {key:'Enter', isComposing:true, bubbles:true, cancelable:true}));
      return q.value; }""")
    assert left == "hello", "Enter during composition must not clear the composer"
    assert pg.locator(".me").count() == before, "nothing should have been sent"


def test_c15_safari_orders_compositionend_before_keydown(chat_page):
    """Safari fires compositionend before keydown, by which point isComposing is
    already false -- checking only isComposing misses this path."""
    pg = enter_chat(chat_page)
    pg.click("#q")
    pg.keyboard.type("world")
    before = pg.locator(".me").count()

    left = pg.evaluate("""() => {
      const q = document.querySelector('#q');
      q.dispatchEvent(new CompositionEvent('compositionstart', {bubbles:true}));
      q.dispatchEvent(new CompositionEvent('compositionend', {bubbles:true}));
      q.dispatchEvent(new KeyboardEvent('keydown',
        {key:'Enter', isComposing:false, bubbles:true, cancelable:true}));
      return q.value; }""")
    assert left == "world", "the Enter that commits the text must not send either"
    assert pg.locator(".me").count() == before


def test_c15_enter_still_sends_after_composition_finishes(chat_page):
    """Blocking Enter during composition must not also block a normal send."""
    pg = enter_chat(chat_page)
    pg.click("#q")
    pg.evaluate("""() => { const q = document.querySelector('#q');
      q.dispatchEvent(new CompositionEvent('compositionstart', {bubbles:true}));
      q.dispatchEvent(new CompositionEvent('compositionend', {bubbles:true})); }""")
    pg.keyboard.type("组完字之后这句要能发出去")   # "this should send once composition ends"
    pg.wait_for_timeout(60)               # let the compositionend beat pass
    pg.keyboard.press("Enter")
    expect(pg.locator(".me").last).to_contain_text("组完字之后", timeout=10000)
    assert pg.locator("#q").input_value() == ""


# ── M08-M11: a refresh resumes where it left off ───────
def test_m08_refresh_keeps_the_conversation(chat_page):
    """A refresh used to start a new session: films turned down and how far the
    conversation had got both reset to zero."""
    pg = enter_chat(chat_page)
    ask(pg, TALK)
    title = pg.locator(".tk-title").last.inner_text()

    pg.reload(wait_until="networkidle")
    enter_chat(pg)                       # this fixture has an empty library, so a
                                         # refresh drops back into the wizard
    expect(pg.locator(".ticket").last).to_be_visible(timeout=20000)
    assert pg.locator(".tk-title").last.inner_text() == title, \
        "the previous ticket has to still be there"
    expect(pg.locator(".me").first).to_contain_text("海边")
    expect(pg.locator(".resumed")).to_be_visible()


def test_m09_session_id_survives_in_the_browser(chat_page):
    pg = enter_chat(chat_page)
    ask(pg, TALK)
    sid = pg.evaluate("localStorage.getItem('marquee.sid')")
    assert sid, "the session id lives in the browser, or a refresh cannot reclaim it"
    pg.reload(wait_until="networkidle")
    enter_chat(pg)
    expect(pg.locator(".ticket").last).to_be_visible(timeout=20000)
    assert pg.evaluate("localStorage.getItem('marquee.sid')") == sid


def test_m10_start_fresh_clears_it(chat_page):
    pg = enter_chat(chat_page)
    ask(pg, TALK)
    pg.reload(wait_until="networkidle")
    enter_chat(pg)
    expect(pg.locator(".resumed")).to_be_visible(timeout=20000)
    pg.click("#newchat")
    expect(pg.locator(".hello")).to_be_visible()
    assert pg.locator(".ticket").count() == 0, "a new conversation starts clean"
    assert not pg.evaluate("localStorage.getItem('marquee.sid')")


def test_m11_stale_session_id_does_not_wedge_the_page(chat_page):
    """The server-side session is gone (different machine, cleared database) --
    the page must not wedge because of it."""
    pg = enter_chat(chat_page)
    pg.evaluate("localStorage.setItem('marquee.sid', 'nope-does-not-exist')")
    pg.reload(wait_until="networkidle")
    enter_chat(pg)
    expect(pg.locator("#chat")).to_be_visible(timeout=20000)
    # Wait for the condition rather than sampling it once: enterChat() reveals
    # #chat *before* it awaits /api/goal and resume(), so the id is still being
    # cleared at the moment the panel becomes visible. On a fast machine those
    # awaits resolve in microseconds and a plain read happens to pass; on a
    # loaded CI runner it does not.
    pg.wait_for_function("() => !localStorage.getItem('marquee.sid')", timeout=20000)


# ── C19: every recommendation opens onto its whole process ─────────────
def test_c19_trace_opens_from_above_the_ticket(chat_page):
    pg = enter_chat(chat_page)
    ask(pg, TALK)

    bar = pg.locator(".tracebar").last
    expect(bar).to_be_visible()
    expect(bar).to_contain_text("tool calls")
    bar.click()

    expect(pg.locator("#traceview")).to_be_visible()
    rows = pg.locator("#traceview .tre")
    assert rows.count() >= 3, \
        "candidate search, details lookup and write-up all have to be visible"
    tools = pg.locator("#traceview .tre-t").all_inner_texts()
    assert {"search_movies", "discover_movies"} & set(tools), tools
    assert "write_up" in tools, \
        "the write-up is part of the process too, not just the tools"

    # Expanded row by row on the detail page, showing both arguments and results
    pg.locator("#traceview .tre-h").first.click()
    body = pg.locator("#traceview .tre.on .tre-b").first
    expect(body).to_be_visible()
    assert len(body.inner_text().strip()) > 20

    pg.click("#trall")                        # expand everything
    assert pg.locator("#traceview .tre.on").count() == rows.count()

    pg.click("#trclose")
    expect(pg.locator("#chat")).to_be_visible()


def test_c19b_trace_is_still_there_after_a_refresh(chat_page):
    """The process is persisted alongside the stub, so it still opens after a
    refresh."""
    pg = enter_chat(chat_page)
    ask(pg, TALK)
    pg.reload(wait_until="networkidle")
    enter_chat(pg)                       # this fixture has an empty library, so a
                                         # refresh drops back into the wizard
    expect(pg.locator(".ticket").last).to_be_visible(timeout=20000)
    pg.locator(".tracebar").last.click()
    expect(pg.locator("#traceview .tre")).not_to_have_count(0)


# ── M12 / C20: follow-ups get answered; links are complete ─────────────
def test_m12_following_up_about_the_film_gets_an_answer(chat_page):
    """After a pick, the most natural next message is a question about it. Any
    question used to produce a different film instead."""
    pg = enter_chat(chat_page)
    ask(pg, TALK)
    assert pg.locator(".ticket").count() == 1

    # "why all the remembering about her father -- did he die?"
    pg.fill("#q", "为什么要追忆父亲，她的父亲死了吗？")
    pg.click("#send")
    expect(pg.locator(".them.say")).to_be_visible(timeout=45000)
    assert pg.locator(".ticket").count() == 1, \
        "a follow-up must not push another stub in"
    assert len(pg.locator(".them.say").inner_text().strip()) > 10

    # The answer opens onto its process too, and survives a refresh
    assert pg.locator(".tracebar").count() >= 2
    pg.reload(wait_until="networkidle")
    enter_chat(pg)
    expect(pg.locator(".them.say")).to_be_visible(timeout=20000)


def test_c20_ticket_links_to_justwatch(chat_page):
    pg = enter_chat(chat_page)
    t = ask(pg, TALK)
    jw = t.locator(".jw")
    expect(jw).to_be_visible()
    assert "justwatch.com" in jw.get_attribute("href")
    expect(t.locator(".imdb")).to_be_visible()


# ── M13: every message can be replayed ─────────────────
def test_m13_regenerate_replays_that_line(chat_page):
    """Asking the same thing twice should recompute the answer.

    The easy mistake is to just send the message again: the model then sees its
    own previous answer and the replay is a copy of it. So what actually needs
    verifying is whether the session was rewound -- the fake LLM picks which
    film to pitch by how many times it has submitted, so only a real rewind
    lands back on the first one.
    """
    pg = enter_chat(chat_page)
    ask(pg, TALK)
    first = pg.locator(".tk-title").last.inner_text()

    btn = pg.locator(".mesg .regen").first
    assert btn.evaluate("el => getComputedStyle(el).opacity") == "0", \
        "the replay button is not permanent: one on every message leaves the eye \
nowhere to rest"
    pg.locator(".mesg").first.hover()
    expect(btn).to_have_css("opacity", "1")

    btn.click()
    expect(pg.locator(".work")).to_be_visible()
    expect(pg.locator(".ticket")).to_have_count(1, timeout=45000)
    assert pg.locator(".me").count() == 1, \
        "a replay is not a repeat -- there is only ever one copy of the message"
    assert pg.locator(".tk-title").last.inner_text() == first, \
        "the session was not rewound: the model saw its own previous answer and \
pitched the next film along"


def test_m13b_regenerated_answer_survives_a_refresh(chat_page):
    """The turn discarded by a replay must not reappear after a refresh."""
    pg = enter_chat(chat_page)
    ask(pg, TALK)
    pg.fill("#q", "换一部")   # "give me another one"
    pg.click("#send")
    expect(pg.locator(".ticket")).to_have_count(2, timeout=45000)

    pg.locator(".mesg").last.hover()
    pg.locator(".mesg .regen").last.click()
    expect(pg.locator(".ticket")).to_have_count(2, timeout=45000)
    titles = pg.locator(".tk-title").all_inner_texts()

    pg.reload(wait_until="networkidle")
    enter_chat(pg)                       # this fixture has an empty library, so a
                                         # refresh drops back into the wizard
    expect(pg.locator(".ticket").last).to_be_visible(timeout=20000)
    assert pg.locator(".tk-title").all_inner_texts() == titles, \
        "the discarded turn must not come back to life"
    assert pg.locator(".me").count() == 2
