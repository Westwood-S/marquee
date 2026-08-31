"""Web search -- for reviews, background, release information.

Goes through DuckDuckGo: no account, no key, no quota. Which is exactly why the
setup wizard has no step for it.
"""
from __future__ import annotations
from html import unescape
from html.parser import HTMLParser
from urllib.parse import parse_qs, urlparse

import httpx

from .. import config, store

_TTL = 60 * 60 * 6
_UA = ("Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 "
       "(KHTML, like Gecko) Chrome/124.0 Safari/537.36")


def search(query: str, num: int = 5) -> dict:
    key = f"search:ddg:{query}:{num}"
    if (hit := store.cache_get(key, _TTL)) is not None:
        return hit

    out = _ddg(query, num)
    if out.get("available"):
        store.cache_put(key, out)
    return out


def _unwrap(href: str) -> str:
    """DDG wraps links in a redirect: //duckduckgo.com/l/?uddg=<real URL>"""
    if "uddg=" not in href:
        return href
    q = parse_qs(urlparse(href).query).get("uddg")
    return q[0] if q else href


class _Results(HTMLParser):
    """On the results page, result__a carries title + link and
    result__snippet carries the summary."""

    def __init__(self) -> None:
        super().__init__()
        self.items: list[dict] = []
        self._field: str | None = None

    def handle_starttag(self, tag: str, attrs: list) -> None:
        cls = dict(attrs).get("class") or ""
        if "result__a" in cls:
            self.items.append({"title": "", "snippet": "",
                               "link": _unwrap(dict(attrs).get("href", ""))})
            self._field = "title"
        elif "result__snippet" in cls and self.items:
            self._field = "snippet"

    def handle_endtag(self, tag: str) -> None:
        if tag in ("a", "div"):
            self._field = None

    def handle_data(self, data: str) -> None:
        if self._field and self.items:
            self.items[-1][self._field] += data


def _ddg(query: str, num: int) -> dict:
    try:
        r = httpx.post(config.DDG_API, data={"q": query},
                       headers={"User-Agent": _UA}, timeout=20,
                       follow_redirects=True)
    except Exception as e:
        return {"available": False, "hint": f"{type(e).__name__}: {e}"}
    if r.status_code != 200:
        return {"available": False, "hint": f"DuckDuckGo HTTP {r.status_code}"}

    p = _Results()
    p.feed(r.text)
    results = [{"title": unescape(i["title"]).strip(),
                "snippet": unescape(i["snippet"]).strip(),
                "link": i["link"]}
               for i in p.items if i["link"] and i["title"].strip()][:num]
    if not results:
        # Say so when parsing found nothing, rather than reporting "0 results"
        # -- those are two different things and must not be conflated.
        return {"available": False,
                "hint": "DuckDuckGo returned nothing parseable "
                        "(rate limited, or the page structure changed)"}
    return {"available": True, "source": "duckduckgo", "results": results}
