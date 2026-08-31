"""End-to-end verification of the setup wizard. Real browser, real server,
real HTTP."""
from __future__ import annotations
import re
from pathlib import Path

from playwright.sync_api import expect

VALID = "eyJ-fake-valid-token-for-tests"


def test_s01_first_load_shows_setup_not_chat(setup_page):
    expect(setup_page.locator("#setup")).to_be_visible()
    expect(setup_page.locator("#chat")).to_be_hidden()


def test_s02_model_step_shown_when_server_down(offline_page):
    """With no model server running, the wizard stops on step one and says so."""
    expect(offline_page.locator("h2")).to_have_text("Local model")
    expect(offline_page.locator("#v_model")).to_contain_text("not running")
    expect(offline_page.locator("#v_model .dot.bad")).to_be_visible()


def test_s02b_model_step_auto_passes_when_server_up(setup_page):
    """When the model is reachable this step is skipped automatically."""
    expect(setup_page.locator("h2")).to_have_text("Film data")
    assert setup_page.locator(".bulb.done").count() == 1


def test_s03_guide_has_numbered_steps(setup_page):
    guide = setup_page.locator(".guide").first
    expect(guide).to_be_visible()
    assert guide.locator("li").count() >= 3, \
        "the guide is a multi-step procedure, not just a link"


def test_s04_guide_has_deeplinks_and_copy_chips(setup_page):
    expect(setup_page.locator("h2")).to_have_text("Film data")
    links = setup_page.locator(".guide a.open")
    assert links.count() >= 2, "every step carries a direct deep link"
    for i in range(links.count()):
        href = links.nth(i).get_attribute("href")
        assert href.startswith("https://"), href
    assert setup_page.locator(".copy").count() >= 1, \
        "fixed values are copyable in one click"


def test_s05_invalid_tmdb_token_is_rejected(setup_page):
    setup_page.fill("#f_tmdb", "obviously not a valid token")
    setup_page.click("#go")
    expect(setup_page.locator("#v_tmdb")).to_have_class(re.compile("bad"), timeout=15000)
    expect(setup_page.locator("h2")).to_have_text("Film data", timeout=2000)   # did not advance


def test_s06_valid_tmdb_token_advances(setup_page):
    setup_page.fill("#f_tmdb", VALID)
    setup_page.click("#go")
    expect(setup_page.locator("h2")).to_have_text("Your watch history", timeout=15000)


def test_s08_optional_step_can_be_skipped(setup_page):
    setup_page.fill("#f_tmdb", VALID); setup_page.click("#go")
    expect(setup_page.locator("h2")).to_have_text("Your watch history", timeout=15000)
    expect(setup_page.locator("#sk")).to_be_visible()          # only optional steps offer skip
    setup_page.click("#sk")
    expect(setup_page.locator("h2")).to_have_text("What you've been up to")


def test_s10_bulbs_reflect_progress(setup_page):
    bulbs = setup_page.locator(".bulb")
    assert bulbs.count() == 4
    setup_page.fill("#f_tmdb", VALID); setup_page.click("#go")
    expect(setup_page.locator("h2")).to_have_text("Your watch history", timeout=15000)
    assert setup_page.locator(".bulb.done").count() == 2, \
        "the two completed steps show as dim amber"
    assert setup_page.locator(".bulb.on").count() == 1, "exactly one bulb is lit"


def test_s11_finishing_setup_enters_chat(setup_page):
    setup_page.fill("#f_tmdb", VALID); setup_page.click("#go")
    expect(setup_page.locator("h2")).to_have_text("Your watch history", timeout=15000)
    for _ in range(2):          # skip both IMDb and calendar
        setup_page.click("#sk")
        setup_page.wait_for_timeout(150)
    expect(setup_page.locator("#chat")).to_be_visible()
    expect(setup_page.locator("#setup")).to_be_hidden()
    # With no goal, there is no welcome message -- it goes straight into the
    # interview, which is the intended behaviour
    expect(setup_page.locator(".them").first).to_be_visible(timeout=15000)
    expect(setup_page.locator(".them").first).to_contain_text("trying to get out of")


IMDB_CSV = (
    "Const,Your Rating,Date Rated,Title,Title Type,Year\n"
    "tt5247022,9,2024-03-02,Paterson,movie,2016\n"
    "tt6723592,2,2021-02-02,Tenet,movie,2020\n"
    "tt0903747,10,2020-05-01,Breaking Bad,tvSeries,2008\n")


def test_s12_imdb_csv_imports_and_filters_tv(setup_page, configured_server):
    """The default path no longer goes through Trakt -- from July 2026, creating
    an API application there required a paid account."""
    import httpx
    setup_page.fill("#f_tmdb", VALID); setup_page.click("#go")
    expect(setup_page.locator("h2")).to_have_text("Your watch history", timeout=15000)
    expect(setup_page.locator("#idrop")).to_be_visible()

    r = httpx.post(f"{configured_server}/api/imdb/import", content=IMDB_CSV).json()
    assert r["ok"] and r["imported"] == 2, \
        "series are filtered out, leaving 2 films"
    assert r["rated"] == 2


def test_s12_bad_csv_is_rejected(configured_server):
    import httpx
    r = httpx.post(f"{configured_server}/api/imdb/import",
                   content="foo,bar\n1,2\n").json()
    assert not r["ok"] and r["warnings"], \
        "a non-IMDb export gets an explanation"


def test_p01_credentials_persist_to_env(setup_page, app_env):
    setup_page.fill("#f_tmdb", VALID); setup_page.click("#go")
    expect(setup_page.locator("h2")).to_have_text("Your watch history", timeout=15000)
    env = Path(app_env["MARQUEE_ROOT"]) / ".env"
    assert VALID in env.read_text(), "verified credentials are written back to .env"
    assert oct(env.stat().st_mode)[-3:] == "600", \
        "the credentials file must be mode 600"


def test_s09_configured_steps_are_skipped(chat_page):
    """With TMDB already configured, both the model and TMDB steps skip
    themselves."""
    expect(chat_page.locator("h2")).to_have_text("Your watch history", timeout=10000)
    assert chat_page.locator(".bulb.done").count() == 2


# ── S14: the interface is bilingual ────────────────────
def test_s14_ui_defaults_to_english(setup_page):
    """Other people will use this, so the default language is English."""
    expect(setup_page.locator(".tag")).to_have_text("Tonight's film, chosen for you")
    expect(setup_page.locator("h2")).to_have_text("Film data")
    expect(setup_page.locator("#go")).to_have_text("Continue")
    expect(setup_page.locator("#langsw button.on")).to_have_text("EN")


def test_s14_switching_to_chinese_translates_everything(setup_page):
    setup_page.click("#langsw button[data-l=zh]")
    expect(setup_page.locator("h2")).to_have_text("电影数据")
    expect(setup_page.locator("#go")).to_have_text("继续")
    expect(setup_page.locator(".tag")).to_have_text("今晚为你点亮一部电影")
    # The guide text is translated too, not just the buttons
    expect(setup_page.locator(".guide")).to_contain_text("随便复制哪一个都行")
    assert setup_page.evaluate("document.documentElement.lang") == "zh"


def test_s14_language_choice_is_remembered(setup_page):
    setup_page.click("#langsw button[data-l=zh]")
    expect(setup_page.locator("h2")).to_have_text("电影数据")
    setup_page.reload(wait_until="networkidle")
    expect(setup_page.locator("h2")).to_have_text("电影数据", timeout=10000)
    expect(setup_page.locator("#langsw button.on")).to_have_text("中文")


def test_s14_links_survive_translation(setup_page):
    """Links are the easiest thing to drop or mistype while translating."""
    for lang in ("zh", "en"):
        setup_page.click(f"#langsw button[data-l={lang}]")
        links = setup_page.locator(".guide a.open")
        assert links.count() >= 2, f"deep links are missing under {lang}"
        for i in range(links.count()):
            assert links.nth(i).get_attribute("href").startswith("https://")


# ── S15: stepping back through the dots ────────────────
def test_s15_done_bulb_goes_back_to_that_step(setup_page):
    """Completed steps are reachable by clicking their dot. It used to only go
    forward, so a mistyped value was unrecoverable."""
    setup_page.fill("#f_tmdb", VALID); setup_page.click("#go")
    expect(setup_page.locator("h2")).to_have_text("Your watch history", timeout=15000)

    setup_page.locator('.bulb[data-i="1"]').click()
    expect(setup_page.locator("h2")).to_have_text("Film data")
    assert setup_page.locator(".bulb.done").count() == 1, \
        "stepping back moves the progress dots back too"


def test_s15_unreached_bulbs_are_not_clickable(setup_page):
    """Steps never reached are not clickable -- jumping ahead would bypass
    validation of the required fields."""
    expect(setup_page.locator("h2")).to_have_text("Film data")
    assert setup_page.locator(".bulb[data-i]").count() == 1, \
        "only completed bulbs are clickable"
    assert setup_page.locator(".bulb.on[data-i]").count() == 0
    setup_page.locator(".bulb").nth(3).click()                 # last bulb: nothing happens
    expect(setup_page.locator("h2")).to_have_text("Film data")


def test_s15_typed_values_survive_going_back(setup_page):
    """Stepping back keeps the entered values, or "continue" fails validation
    immediately."""
    setup_page.fill("#f_tmdb", VALID); setup_page.click("#go")
    expect(setup_page.locator("h2")).to_have_text("Your watch history", timeout=15000)
    setup_page.locator('.bulb[data-i="1"]').click()
    expect(setup_page.locator("h2")).to_have_text("Film data")
    expect(setup_page.locator("#f_tmdb")).to_have_value(VALID)

    setup_page.click("#go")                                     # walking it again passes
    expect(setup_page.locator("h2")).to_have_text("Your watch history", timeout=15000)


# ── S16: the wording on the calendar step ──────────────
def test_s16_calendar_step_does_not_talk_user_out_of_it(setup_page):
    """The skip button is already there; the copy should not also talk people
    out of it."""
    setup_page.fill("#f_tmdb", VALID); setup_page.click("#go")
    expect(setup_page.locator("h2")).to_have_text("Your watch history", timeout=15000)
    setup_page.click("#sk")
    expect(setup_page.locator("h2")).to_have_text("What you've been up to")

    why = setup_page.locator(".why").inner_text()
    for word in ("skip", "fiddly", "come back"):
        assert word not in why.lower(), f"the copy is discouraging: {why!r}"
    expect(setup_page.locator("#sk")).to_be_visible()            # skip is still available


def test_s16_calendar_step_states_scope_and_no_photos(setup_page):
    """Read-only calendar access belongs on the screen, not only in a code
    comment."""
    setup_page.fill("#f_tmdb", VALID); setup_page.click("#go")
    expect(setup_page.locator("h2")).to_have_text("Your watch history", timeout=15000)
    setup_page.click("#sk")
    note = setup_page.locator(".note")
    expect(note).to_contain_text("calendar.readonly")
    expect(note).to_contain_text("Photos")


def test_s15_completed_steps_show_what_is_already_saved(setup_page, configured_server):
    """Returning to a completed step shows that it is already configured, rather
    than a blank form."""
    import httpx
    setup_page.fill("#f_tmdb", VALID); setup_page.click("#go")
    expect(setup_page.locator("h2")).to_have_text("Your watch history", timeout=15000)
    httpx.post(f"{configured_server}/api/imdb/import", content=IMDB_CSV)
    setup_page.click("#sk")
    expect(setup_page.locator("h2")).to_have_text("What you've been up to")

    setup_page.locator('.bulb[data-i="2"]').click()            # back to the IMDb step
    expect(setup_page.locator("#v_imdb")).to_have_class(re.compile("ok"))
    expect(setup_page.locator("#v_imdb")).to_contain_text("Already imported")
    expect(setup_page.locator("#idrop")).to_have_text("✓")

    setup_page.locator('.bulb[data-i="1"]').click()            # back to the TMDB step
    expect(setup_page.locator("#v_tmdb")).to_have_class(re.compile("ok"))
    expect(setup_page.locator("#v_tmdb")).to_contain_text("Already verified")


def test_s15_completed_step_continues_without_retyping(setup_page, configured_server):
    """Credentials already saved to .env pass even when the field comes back
    empty -- a password field does not echo plaintext."""
    import httpx
    setup_page.fill("#f_tmdb", VALID); setup_page.click("#go")
    expect(setup_page.locator("h2")).to_have_text("Your watch history", timeout=15000)
    httpx.post(f"{configured_server}/api/imdb/import", content=IMDB_CSV)
    setup_page.click("#sk")
    expect(setup_page.locator("h2")).to_have_text("What you've been up to")

    setup_page.locator('.bulb[data-i="1"]').click()
    setup_page.fill("#f_tmdb", "")                              # clear it
    setup_page.click("#go")
    expect(setup_page.locator("h2")).to_have_text("Your watch history", timeout=15000)
    setup_page.click("#go")                                     # same for IMDb: no re-upload
    expect(setup_page.locator("h2")).to_have_text("What you've been up to")


def test_s15_state_survives_a_page_reload(setup_page, configured_server):
    """After a refresh the library is still there -- that state lives on the
    server, not in memory."""
    import httpx
    setup_page.fill("#f_tmdb", VALID); setup_page.click("#go")
    expect(setup_page.locator("h2")).to_have_text("Your watch history", timeout=15000)
    httpx.post(f"{configured_server}/api/imdb/import", content=IMDB_CSV)

    setup_page.reload(wait_until="networkidle")
    # Once imported the step counts as done, so a refresh skips past it
    expect(setup_page.locator("h2")).to_have_text("What you've been up to", timeout=15000)
    setup_page.locator('.bulb[data-i="2"]').click()
    expect(setup_page.locator("#v_imdb")).to_contain_text("Already imported", timeout=10000)
    expect(setup_page.locator("#v_imdb")).to_contain_text("2")


def test_s15_bulbs_also_go_forward_again(setup_page):
    """After stepping back you can step forward again -- the dots are
    navigation, not just reverse gear."""
    setup_page.fill("#f_tmdb", VALID); setup_page.click("#go")
    expect(setup_page.locator("h2")).to_have_text("Your watch history", timeout=15000)
    setup_page.click("#sk")
    expect(setup_page.locator("h2")).to_have_text("What you've been up to")   # now on step 4

    setup_page.locator('.bulb[data-i="1"]').click()                # back to TMDB
    expect(setup_page.locator("h2")).to_have_text("Film data")
    assert setup_page.locator(".bulb.seen").count() == 2, \
        "the two steps visited but ahead of the current one are a notch brighter"

    setup_page.locator('.bulb[data-i="3"]').click()                # jump to the furthest step
    expect(setup_page.locator("h2")).to_have_text("What you've been up to")
    assert setup_page.locator(".bulb.seen").count() == 0


def test_s15_current_step_bulb_is_not_a_target(setup_page):
    expect(setup_page.locator("h2")).to_have_text("Film data")
    assert setup_page.locator(".bulb.on[data-i]").count() == 0, \
        "the current bulb is not clickable"


def test_s15_auto_skipped_steps_are_reachable(chat_page):
    """Auto-skipped steps count as visited, or someone who is fully configured
    can never go back and change anything."""
    expect(chat_page.locator("h2")).to_have_text("Your watch history", timeout=10000)
    chat_page.locator('.bulb[data-i="1"]').click()
    expect(chat_page.locator("h2")).to_have_text("Film data")


# ── S17: an authorization failure tells the truth ──────
def test_s17_google_auth_failure_shows_the_real_error(setup_page):
    """Don't paper over the real exception with "you forgot to add a test user"
    -- that is only a guess."""
    setup_page.fill("#f_tmdb", VALID); setup_page.click("#go")
    expect(setup_page.locator("h2")).to_have_text("Your watch history", timeout=15000)
    setup_page.click("#sk")
    expect(setup_page.locator("h2")).to_have_text("What you've been up to")

    # Post valid JSON so the flow reaches real authorization (the google extra
    # is not installed in tests, so this is guaranteed to fail)
    setup_page.evaluate("""fetch('/api/upload/google-credentials', {method:'POST',
      body: '{"installed": {"client_id": "x", "client_secret": "y"}}'}).then(r => r.json())""")
    setup_page.wait_for_timeout(500)
    setup_page.click("#go")

    err = setup_page.locator("#v_google")
    expect(err).to_have_class(re.compile("bad"), timeout=20000)
    # Which exception you get depends on whether [google] is installed, but both
    # paths must surface the real one
    expect(err.locator(".err")).to_contain_text("Error")
    assert "Test users" not in err.inner_text(), \
        "this error has nothing to do with test users -- don't guess"


def test_s17_access_denied_still_gets_the_test_users_hint(setup_page):
    """When it really is access_denied, the guess is right and stays."""
    html = setup_page.evaluate(
        "authErr({status:'error', error:'AccessDeniedError: (access_denied) ...'})")
    assert "access_denied" in html, "the real error still leads"
    assert "Test users" in html, "here the hint is accurate, so it is appended"


def test_s17_missing_credentials_error_is_shown_verbatim(setup_page):
    """A server-side 400 explanation is shown verbatim, never swallowed."""
    setup_page.fill("#f_tmdb", VALID); setup_page.click("#go")
    expect(setup_page.locator("h2")).to_have_text("Your watch history", timeout=15000)
    setup_page.click("#sk")
    setup_page.click("#go")                       # continue without uploading JSON
    expect(setup_page.locator("#v_google")).to_have_class(re.compile("bad"), timeout=10000)
    expect(setup_page.locator("#v_google .err")).to_contain_text("JSON")


# ── S18: everything after the JSON drop is automatic ───
def test_s18_dropping_json_starts_install_and_auth_by_itself(setup_page):
    """The manual part ends at the drop. Installing dependencies and opening the
    authorization window should not cost another click."""
    setup_page.fill("#f_tmdb", VALID); setup_page.click("#go")
    expect(setup_page.locator("h2")).to_have_text("Your watch history", timeout=15000)
    setup_page.click("#sk")
    expect(setup_page.locator("h2")).to_have_text("What you've been up to")

    # The drop zone's file input is created on click and never attached to the
    # DOM, so the file chooser is the only way in
    with setup_page.expect_file_chooser() as fc:
        setup_page.click("#drop")
    fc.value.set_files(files=[{
        "name": "client.json", "mimeType": "application/json",
        "buffer": b'{"installed": {"client_id": "x", "client_secret": "y"}}'}])

    # "Continue" was never clicked: the drop zone turned to a tick and moved on
    expect(setup_page.locator("#drop")).to_have_text("✓", timeout=10000)
    expect(setup_page.locator("#v_google")).to_have_class(re.compile("bad"), timeout=20000)
    err = setup_page.locator("#v_google .err").inner_text()
    assert "Error" in err and "Test users" not in err, \
        f"the real exception has to be shown: {err!r}"


def test_s18_ui_tells_user_what_happens_after_the_drop(setup_page):
    """Say on screen what is happening automatically, rather than leaving people
    guessing at a motionless page."""
    setup_page.fill("#f_tmdb", VALID); setup_page.click("#go")
    expect(setup_page.locator("h2")).to_have_text("Your watch history", timeout=15000)
    setup_page.click("#sk")
    guide = setup_page.locator(".guide").last
    expect(guide).to_contain_text("installs the Google client libraries")
    expect(guide).to_contain_text("Allow")


def test_s18_auth_is_not_started_twice(setup_page, configured_server):
    """If the upload starts one and "continue" starts another, two authorization
    windows open."""
    import httpx
    r1 = httpx.post(f"{configured_server}/api/upload/google-credentials",
                    content='{"installed": {"client_id": "x", "client_secret": "y"}}').json()
    assert r1["started"] is True and r1["stage"] in ("deps", "auth")
    r2 = httpx.post(f"{configured_server}/api/auth/google/start", json={}).json()
    assert r2["started"] is False, "one already running means no second start"


def test_s18_every_actionable_console_step_has_a_deep_link(setup_page):
    """This is where a 403 access_denied comes from: step 4 was the only
    actionable step without a link, so people finished reading it with no idea
    which page to go to, and skipped it."""
    setup_page.fill("#f_tmdb", VALID); setup_page.click("#go")
    expect(setup_page.locator("h2")).to_have_text("Your watch history", timeout=15000)
    setup_page.click("#sk")
    expect(setup_page.locator("h2")).to_have_text("What you've been up to")

    items = setup_page.locator(".guide li")
    for i in range(items.count()):
        li = items.nth(i)
        # Any step that requires action in Cloud Console needs a direct link
        if "console.cloud.google.com" in (li.inner_html() or "") or "Audience" in li.inner_text():
            assert li.locator("a.open").count() == 1, \
                f"step {i+1} has no direct link: {li.inner_text()[:60]!r}"

    test_users = items.filter(has_text="Test users").first
    href = test_users.locator("a.open").get_attribute("href")
    assert href == "https://console.cloud.google.com/auth/audience", href


def test_s18_access_denied_hint_links_straight_to_the_fix(setup_page):
    """Saying "you forgot to add a test user" is not enough -- it has to be one
    click away."""
    html = setup_page.evaluate(
        "authErr({status:'error', error:'AccessDeniedError: (access_denied) ...'})")
    assert "access_denied" in html
    assert "console.cloud.google.com/auth/audience" in html, \
        "the hint carries a direct link"


def test_s18_stage_message_never_guesses_at_installing(setup_page):
    """When the server reports no stage (an old process still running, say), do
    not default to "installing dependencies" -- that is the stage with side
    effects, and guessing it wrong is the most misleading option."""
    assert setup_page.evaluate("stageMsg(undefined)") == "Checking…"
    assert setup_page.evaluate("stageMsg('nonsense')") == "Checking…"
    assert "Installing" in setup_page.evaluate("stageMsg('deps')")
    assert "Browser opened" in setup_page.evaluate("stageMsg('auth')")


# ── S20: the watchlist has its own guide and drop zone ──
WATCHLIST_CSV = ("Position,Const,Created,Modified,Description,Title,Title Type,Year\n"
                 "1,tt0111161,2026-01-02,2026-01-02,,The Shawshank Redemption,movie,1994\n")


def _to_imdb_step(pg):
    pg.fill("#f_tmdb", VALID); pg.click("#go")
    expect(pg.locator("h2")).to_have_text("Your watch history", timeout=15000)
    return pg


def test_s20_watchlist_has_its_own_guide_and_dropzone(setup_page):
    """This used to be one sentence and a link. Ratings has a step-by-step guide
    and a drop zone, and the watchlist deserves the same."""
    _to_imdb_step(setup_page)
    heads = setup_page.locator("h3.sub")
    assert heads.count() == 2, "watched and want-to-watch are separate sections"
    expect(heads.nth(1)).to_have_text("Films you want to see")
    expect(setup_page.locator("#wldrop")).to_be_visible()
    expect(setup_page.locator("#idrop")).to_be_visible()

    wl_guide = setup_page.locator(".guide").last
    assert wl_guide.locator("a.open").count() == 2, \
        "both the export and download steps carry direct links"
    hrefs = [wl_guide.locator("a.open").nth(i).get_attribute("href") for i in range(2)]
    assert "list/watchlist" in hrefs[0] and "exports" in hrefs[1], hrefs


def test_s20_dropping_a_watchlist_reports_into_the_watchlist_row(setup_page):
    _to_imdb_step(setup_page)
    with setup_page.expect_file_chooser() as fc:
        setup_page.click("#wldrop")
    fc.value.set_files(files=[{"name": "WATCHLIST.csv", "mimeType": "text/csv",
                               "buffer": WATCHLIST_CSV.encode()}])
    expect(setup_page.locator("#v_wl")).to_contain_text("Added to your watchlist", timeout=15000)
    expect(setup_page.locator("#wldrop")).to_have_text("✓")
    expect(setup_page.locator("#v_imdb")).to_be_empty(), \
        "the ratings field is unaffected"


def test_s20_wrong_box_still_works_and_says_so(setup_page):
    """Dropping a file in the wrong box happens easily and should not be
    punished."""
    _to_imdb_step(setup_page)
    with setup_page.expect_file_chooser() as fc:
        setup_page.click("#idrop")                      # deliberately into the watched box
    fc.value.set_files(files=[{"name": "WATCHLIST.csv", "mimeType": "text/csv",
                               "buffer": WATCHLIST_CSV.encode()}])
    expect(setup_page.locator("#v_imdb")).to_contain_text("watchlist", timeout=15000)
    expect(setup_page.locator("#v_wl")).to_contain_text("Added to your watchlist")


# ── S21: settings are reachable at any time ────────────
def test_s21_settings_button_reopens_setup_from_chat(chat_page):
    """Once in chat there used to be no way back -- and anyone fully configured
    never saw the wizard at all."""
    from tests.test_e2e_chat import enter_chat
    pg = enter_chat(chat_page)
    expect(pg.locator("#settings")).to_be_visible()
    pg.click("#settings")
    expect(pg.locator("#setup")).to_be_visible()
    expect(pg.locator("#chat")).to_be_hidden()


def test_s21_every_step_is_reachable_from_settings(chat_page):
    """Entered from settings, every step is clickable -- including the ones
    already configured."""
    from tests.test_e2e_chat import enter_chat
    pg = enter_chat(chat_page)
    pg.click("#settings")
    expect(pg.locator("#setup")).to_be_visible()
    total = pg.locator(".bulb").count()
    assert pg.locator(".bulb[data-i]").count() == total - 1, \
        "every bulb but the current one is clickable"
    pg.locator(f'.bulb[data-i="{total - 1}"]').click()
    expect(pg.locator("h2")).to_have_text("What you've been up to")


def test_s21_back_to_chat_does_not_restart_the_conversation(chat_page):
    """Returning to the chat clears no messages and does not re-run the
    interview."""
    from tests.test_e2e_chat import enter_chat
    pg = enter_chat(chat_page)
    expect(pg.locator("#inner > *").first).to_be_visible(timeout=15000)   # wait for real content
    before = pg.locator("#inner").inner_html()
    assert before.strip(), "with no content there is nothing to preserve"
    pg.click("#settings")
    expect(pg.locator("#setup")).to_be_visible()
    expect(pg.locator("#back")).to_be_visible()
    pg.click("#back")
    expect(pg.locator("#chat")).to_be_visible()
    assert pg.locator("#inner").inner_html() == before, \
        "the transcript is left exactly as it was"


def test_s21_first_run_has_no_back_to_chat_button(setup_page):
    """Before chat has ever been entered, "back to chat" means nothing."""
    expect(setup_page.locator("#setup")).to_be_visible()
    assert setup_page.locator("#back").count() == 0


# ── S23: the client JSON is validated the moment it is dropped ─────────
def test_s23_web_application_client_is_rejected_on_upload(configured_server):
    """Step 6 of the wizard warns that the application type must be Desktop app,
    but the code used to accept anything -- so the wrong type only blew up after
    installing dependencies and opening a browser."""
    import httpx
    r = httpx.post(f"{configured_server}/api/upload/google-credentials",
                   content='{"web": {"client_id": "x", "client_secret": "y"}}')
    assert r.status_code == 400
    assert "Desktop app" in r.json()["error"], r.json()


def test_s23_non_oauth_json_is_rejected_with_a_useful_reason(configured_server):
    import httpx
    for body, want in [('{}', "installed"),
                       ('[1,2,3]', "object"),
                       ('{"installed": {"client_id": "x"}}', "client_secret")]:
        r = httpx.post(f"{configured_server}/api/upload/google-credentials", content=body)
        assert r.status_code == 400, body
        assert want in r.json()["error"], (body, r.json())


def test_s23_valid_desktop_client_still_passes(configured_server):
    import httpx
    r = httpx.post(f"{configured_server}/api/upload/google-credentials",
                   content='{"installed": {"client_id": "x", "client_secret": "y"}}')
    assert r.status_code == 200 and r.json()["ok"] is True


def test_s23_access_denied_hint_lists_causes_instead_of_asserting_one(setup_page):
    """This has bitten before: asserting "you didn't add a test user" when they
    had."""
    html = setup_page.evaluate(
        "authErr({status:'error', error:'AccessDeniedError: (access_denied) ...'})")
    assert "access_denied" in html
    for cause in ("Test users", "different account", "different Cloud project", "Cancel"):
        assert cause in html, f"a possible cause is missing: {cause}"
