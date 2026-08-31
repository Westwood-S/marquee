from __future__ import annotations
import sys

from rich.console import Console
from rich.markdown import Markdown
from rich.panel import Panel

from . import config, prefetch, store
from .tools import tmdb

c = Console()


def _preflight() -> bool:
    if missing := config.missing_required():
        c.print(f"[red]Missing configuration: {', '.join(missing)}[/red]")
        c.print("Copy .env.example to .env and fill it in.")
        return False
    return True


def cmd_ask(text: str) -> None:
    if not _preflight():
        sys.exit(1)
    from . import agent

    prefetch.start()          # pull data in the background while the conversation starts

    steps: list[str] = []
    with c.status("[dim]researching…[/dim]") as st:
        def on_step(name, args):
            steps.append(name)
            st.update(f"[dim]{name}({', '.join(f'{k}={v}' for k, v in list(args.items())[:2])})[/dim]")
        rec = agent.recommend(text, on_step=on_step)

    if "error" in rec:
        c.print(f"[red]{rec['error']}[/red]")
        return

    c.print(Panel(Markdown(rec.get("_prose", "")),
                  title=f"[bold]{rec['title']}[/bold] ({rec['year']})"
                        + ("  · rewatch" if rec.get("is_rewatch") else ""),
                  border_style="yellow"))
    c.print(f"[dim]{len(steps)} tool calls: {' -> '.join(steps)}[/dim]")
    c.print(f"[dim]{tmdb.ATTRIBUTION}[/dim]")
    c.print("\n[dim]Not right? marquee no 'what was wrong'[/dim]")


def cmd_no(note: str) -> None:
    shown = store.recently_shown(1)
    title = shown[0] if shown else "(unknown)"
    p = store.append_feedback(title, note)
    c.print(f"[green]noted[/green] -> {p}")
    c.print("[dim]The next recommendation will carry this. "
            "You can edit that file directly.[/dim]")


def cmd_auth(what: str) -> None:
    if what == "google":
        from .tools import gcal
        r = gcal.recent_events(days=1)
        c.print("[green]✅ Google authorized[/green]" if r.get("available")
                else f"[red]{r.get('hint')}[/red]")
    else:
        c.print("usage: marquee auth google")


def cmd_sync() -> None:
    prefetch.start()
    with c.status("[dim]syncing…[/dim]"):
        s = prefetch.wait(120)
    for name, v in s.items():
        icon = {"ok": "✅", "error": "⚠️ ", "running": "…"}.get(v.get("status"), "?")
        c.print(f"  {icon} {name}: {v.get('result') or v.get('error', '')}")


def cmd_ui(port: int = 7654) -> None:
    try:
        from .web.server import serve
    except ImportError:
        c.print("[red]web dependencies missing[/red]  uv pip install -e '.[web]'")
        sys.exit(1)
    c.print(f"[bold]Marquee[/bold] -> [yellow]http://127.0.0.1:{port}[/yellow]"
            f"  [dim](Ctrl-C to quit)[/dim]")
    serve(port=port)


def cmd_memory(show: bool = False) -> None:
    from . import memory
    if show or not store.said(limit=1):
        md = memory.load()
        c.print(Markdown(md) if md else
                "[dim]No life memory yet -- have a few conversations first[/dim]")
        if md:
            c.print(f"\n[dim]Stored at {memory.path()}; edit it by hand any time[/dim]")
        return
    r = memory.distill(on_log=lambda m: c.print(f"[dim]{m}[/dim]"))
    if "error" in r:
        c.print(f"[red]{r['error']}[/red]"); return
    c.print(Markdown(memory.load()))
    c.print(f"\n[dim]Stored at {r['path']}; edit by hand and it takes effect "
            f"immediately[/dim]")


def cmd_taste(validate: bool = False) -> None:
    from . import taste
    if validate:
        r = taste.validate(on_log=lambda m: c.print(f"[dim]{m}[/dim]"))
        if "error" in r:
            c.print(f"[red]{r['error']}[/red]"); return
        ok = r["beats_baseline"]
        c.print(f"\n  MAE                    [bold]{r['mae']}[/bold]   "
                f"(guessing the mean: {r['baseline_mae']})")
        c.print(f"  directional accuracy   [bold]{r['direction_accuracy']:.0%}[/bold]")
        c.print(f"  beats baseline         "
                + ("[green]yes[/green]" if ok else
                   "[red]no -- these axes carry no information[/red]"))
        for d in r["detail"]:
            c.print(f"    [dim]{d['title'][:28]:30s} predicted {d['predicted']:<5} "
                    f"actual {d['actual']:<5} <- {d.get('axis','')}[/dim]")
        return
    r = taste.distill(on_log=lambda m: c.print(f"[dim]{m}[/dim]"))
    if "error" in r:
        c.print(f"[red]{r['error']}[/red]"); return
    c.print(Markdown(taste.load()))
    c.print(f"\n[dim]Stored at {taste.path()}; edit it by hand any time[/dim]")
    c.print("[dim]Check whether it carries real information: "
            "marquee taste --validate[/dim]")


def cmd_bench(args: list[str]) -> None:
    from .bench import report, runner
    from .bench.cases import CASES

    if "--blind" in args:
        d = report.load_latest()
        path = report.blind_pairs(d)
        c.print(f"[green]blind test exported[/green] -> {path}")
        c.print("[dim]Read it, score it, then run marquee bench --reveal to see "
                "which model wrote which[/dim]")
        return
    if "--reveal" in args:
        for tag, m in sorted(report.reveal().items()):
            c.print(f"  {tag:16s} {m.rstrip('/').split('/')[-1]}")
        return

    from .bench.runner import Cfg
    specs = []
    for a in args:
        if a.startswith("--models="):
            specs = [x.strip() for x in a.split("=", 1)[1].split(",") if x.strip()]
    if not specs:
        specs = [config.MODEL]
    th = next((a.split("=", 1)[1] for a in args if a.startswith("--thinking=")), "off")
    modes = [False, True] if th == "both" else [th in ("on", "1", "true")]
    models = [Cfg.parse(s, thinking=t) for s in specs for t in modes]
    url = next((a.split("=", 1)[1] for a in args if a.startswith("--url=")), config.BASE_URL)
    lang = next((a.split("=", 1)[1] for a in args if a.startswith("--lang=")), None)
    cases = [x for x in CASES if x.lang == lang] if lang else CASES

    c.print(f"[dim]{len(models)} configurations x {len(cases)} cases, server {url}[/dim]")
    c.print("[dim]A+B means: A for the tool loop, B for the write-up[/dim]")
    rep = int(next((a.split("=", 1)[1] for a in args if a.startswith("--repeat=")), "1"))
    if rep > 1:
        c.print(f"[dim]{rep} runs per case -- intermittent non-convergence is "
                f"invisible to a single sample[/dim]")
    data = runner.run(models, url, cases, on_log=lambda m: c.print(f"[dim]{m}[/dim]"),
                      repeat=rep)

    c.print("\n[bold]Scorecard[/bold]")
    c.print(f"  {'model':28s} {'usable':>7s} {'tool':>6s} {'gen':>6s} "
            f"{'zh':>6s} {'en':>6s} {'median':>9s} {'speed':>10s}")
    c.print("  " + "─" * 86)
    for r in report.scorecard(data):
        cv = f"{r['usable']}/{r['runs']}"
        c.print(f"  {r['short'][:27]:28s} {cv:>7s} {r['tool']:>5.0%} {r['gen']:>5.0%} "
                f"{r['zh']:>5.0%} {r['en']:>5.0%} {r['median_s']:>8.0f}s "
                f"{r['decode']:>8.1f}t/s"
                + ("  [red]%d crashed[/red]" % r["crashes"] if r["crashes"] else ""))

    c.print("\n[bold]Where it failed[/bold]")
    for r in report.scorecard(data):
        if not r["fails"]:
            c.print(f"  {r['short'][:29]:30s} [green]all passed[/green]"); continue
        for k, cs in r["fails"].items():
            c.print(f"  {r['short'][:29]:30s} [yellow]{k}[/yellow] ({', '.join(cs)})")

    c.print("\n[dim]'tool' = checks decided in the tool loop (14 of them); "
            "'gen' = the write-up stage (3).[/dim]")
    c.print("[dim]At 14:3 the automated checks overwhelmingly measure tool "
            "calling -- writing quality is not automatically decidable.[/dim]")
    c.print("[dim]'usable' = converged AND finished inside the latency budget. "
            "Anything short of that is out, regardless of quality.[/dim]")
    c.print("[dim]The automated checks only catch outright defects. For whether "
            "it is well written, run marquee bench --blind[/dim]")


def cmd_import(args: list[str]) -> None:
    from . import imdb
    from pathlib import Path as _P
    if "--watchlist" in args:
        rest = [a for a in args if a != "--watchlist"]
        if not rest:
            c.print("[red]usage: marquee import --watchlist <watchlist.csv>[/red]")
            return
        f = _P(rest[0]).expanduser()
        if not f.exists():
            c.print(f"[red]{f} not found[/red]"); return
        r = imdb.import_watchlist(f.read_text(encoding="utf-8", errors="replace"))
        for w in r.get("warnings", []):
            c.print(f"  [dim]{w}[/dim]")
        if not r["ok"]:
            c.print("[yellow]Nothing was imported[/yellow]"); return
        c.print(f"[green]watchlist +{r['imported']}[/green] ({r['total']} total)")
        return
    if args:
        f = _P(args[0]).expanduser()
        if not f.exists():
            c.print(f"[red]{f} not found[/red]"); return
        r = imdb.import_text(f.read_text(encoding="utf-8", errors="replace"))
    else:
        r = imdb.scan()
        c.print(f"[dim]scanning {r['dir']}[/dim]")
        for line in r["files"]:
            c.print(f"  {line}")
        r = {"ok": bool(r["imported"]), "imported": r["imported"],
             "total_library": r["total_library"], "warnings": []}
    if not r["ok"]:
        c.print("[yellow]Nothing was imported[/yellow]")
        for w in r.get("warnings", []):
            c.print(f"  {w}")
        return
    c.print(f"[green]imported {r['imported']} entries[/green], "
            f"{r['total_library']} films in library")
    for w in r.get("warnings", []):
        c.print(f"  [dim]{w}[/dim]")
    with c.status("[dim]resolving tmdb_ids through TMDB…[/dim]"):
        res = imdb.resolve_tmdb_ids(on_log=lambda m: None)
    c.print(f"[dim]matched {res['resolved']}, {res['pending']} still unmatched[/dim]")


def cmd_status() -> None:
    c.print(f"model      {config.MODEL or '[red]not configured[/red]'}")
    c.print(f"server     {config.BASE_URL}")
    c.print(f"region     {config.REGION}")
    c.print(f"library    {store.watched_count()} films")
    c.print(f"feedback   {'yes' if store.load_feedback() else 'no'}"
            f"  ({config.FEEDBACK_MD})")
    for k, label in [("TMDB_TOKEN", "TMDB")]:
        c.print(f"{label:8} {'✅' if getattr(config, k) else '—'}")


USAGE = """[bold]Marquee[/bold] · one film, lit up for tonight

  marquee ui                                    <- web interface (recommended)
  marquee ask "drove out to the coast today, been wondering about quitting"
  marquee no  "too mainstream, I want something more obscure"
  marquee auth google
  marquee bench --models=A,B,A+B --thinking=both <- compare models/configurations
  marquee bench --blind                         <- export the blind test sheet
  marquee memory                                <- distil the life details they mentioned
  marquee memory --show                         <- just read it, don't re-distil
  marquee taste                                 <- distil the taste axes
  marquee taste --validate                      <- check they carry real information
  marquee import ~/Downloads/ratings.csv        <- import an IMDb ratings export
  marquee import --watchlist ~/Downloads/WATCHLIST.csv  <- import a watchlist
  marquee import                                <- sweep the drop directory
  marquee sync
  marquee status
"""


def main() -> None:
    args = sys.argv[1:]
    if not args:
        c.print(USAGE); return
    cmd, rest = args[0], args[1:]
    if cmd == "ask" and rest:      cmd_ask(" ".join(rest))
    elif cmd == "no" and rest:     cmd_no(" ".join(rest))
    elif cmd == "auth" and rest:   cmd_auth(rest[0])
    elif cmd == "ui":              cmd_ui(int(rest[0]) if rest else 7654)
    elif cmd == "import":          cmd_import(rest)
    elif cmd == "bench":           cmd_bench(rest)
    elif cmd == "memory":          cmd_memory("--show" in rest)
    elif cmd == "taste":           cmd_taste("--validate" in rest)
    elif cmd == "sync":            cmd_sync()
    elif cmd == "status":          cmd_status()
    else:                          c.print(USAGE)


if __name__ == "__main__":
    main()
