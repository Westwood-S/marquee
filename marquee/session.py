"""State for a single conversation.

People keep talking until they are happy, so we have to remember:
  · the full message history (tool results included -- a follow-up should not
    re-run the same lookups)
  · films already pitched and turned down (don't circle back to them)
  · preferences voiced during this conversation ("something more obscure")
"""
from __future__ import annotations
import uuid
from dataclasses import dataclass, field


@dataclass
class Session:
    id: str = field(default_factory=lambda: uuid.uuid4().hex[:12])
    msgs: list[dict] = field(default_factory=list)
    recs: list[dict] = field(default_factory=list)        # what we pitched
    rejected: list[dict] = field(default_factory=list)    # what got turned down
    turns: int = 0
    # The visible stream: after a refresh this is what redraws the conversation
    # exactly as it was. msgs can't do that job -- it's full of tool calls and
    # tool results.
    transcript: list[dict] = field(default_factory=list)

    @property
    def started(self) -> bool:
        return bool(self.msgs)

    def reject_last(self, note: str = "") -> dict | None:
        if not self.recs:
            return None
        r = self.recs[-1]
        r["_rejected_note"] = note
        self.rejected.append(r)
        return r

    def rejected_line(self) -> str:
        if not self.rejected:
            return ""
        bits = []
        for r in self.rejected:
            n = r.get("_rejected_note", "")
            bits.append(f"{r.get('title')}" + (f" (they said: {n})" if n else ""))
        return ("Already turned down in this conversation: " + "; ".join(bits)
                + ". Don't pitch these again, and don't pitch anything cut from "
                  "the same cloth.")


    # ── Persistence ─────────────────────────────────────
    FIELDS = ("msgs", "recs", "rejected", "turns", "transcript")

    def dump(self) -> dict:
        return {k: getattr(self, k) for k in self.FIELDS}

    def save(self) -> None:
        from . import store
        store.save_session(self.id, self.dump())

    @classmethod
    def restore(cls, sid: str, blob: dict) -> "Session":
        s = cls(id=sid)
        for k in cls.FIELDS:
            if k in blob:
                setattr(s, k, blob[k])
        return s


class Registry:
    """Session table. Memory holds the hot copy; disk lets a session survive a
    page refresh or a process restart."""

    def __init__(self) -> None:
        self._d: dict[str, Session] = {}

    def get(self, sid: str | None) -> Session:
        if sid:
            if sid in self._d:
                return self._d[sid]
            from . import store
            if blob := store.load_session(sid):     # process restarted -- fish it out of the db
                s = Session.restore(sid, blob)
                self._d[sid] = s
                return s
        s = Session()
        self._d[s.id] = s
        return s

    def drop(self, sid: str) -> None:
        from . import store
        self._d.pop(sid, None)
        store.drop_session(sid)


SESSIONS = Registry()
