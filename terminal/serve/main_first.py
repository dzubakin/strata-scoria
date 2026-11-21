"""serve/main_first.py - local patch: the main client first.

The engine keeps one conversation on the card.  A request of another conversation parks the live one (or loses it),
and the live one's next turn waits for that request's whole answer.  STRATA_SERVE_MAIN_FIRST=<grace_s>[,<cap_s>
[,<min_tokens>]] (the run config's env, else the server's; unset, empty or 0 = off) holds every other request at the
queue.  It waits while a main request is queued or running, and for <grace_s> after one ends: the gap between an
agent's turns, its tool runs included.  A held request goes after <cap_s> of holding (1800 when absent), so a script
never waits for ever.  The server's own queue deadline (--queue-timeout) still applies to it.

Main = a request whose User-Agent matches STRATA_SERVE_MAIN_UA (a regex; ^claude-cli/ when absent: Claude Code).
With <min_tokens> > 0, a request whose output allowance is at least that many tokens is main as well: its max_tokens
after the server fits it to the context, or the whole room left when it sends none.  A server start has
seen no main request, so nothing is held until one comes.  With --batch the hold is off: requests run side by side.
The held requests keep their places under --max-queue; a main client by its User-Agent is never refused there.
"""
from __future__ import annotations

import re
import threading
import time
from typing import Callable

DEFAULT_UA = r"^claude-cli/"
DEFAULT_CAP_S = 1800.0


class MainFirst:
    """The hold's state: the main requests queued or running, the clock at the last one's end, and the counters."""

    def __init__(self, grace_s: float, cap_s: float = DEFAULT_CAP_S, min_tokens: int = 0, ua: str = DEFAULT_UA,
                 clock: Callable[[], float] = time.monotonic):
        self.grace_s, self.cap_s, self.min_tokens = float(grace_s), float(cap_s), int(min_tokens)
        self.ua = re.compile(ua)
        self.clock = clock
        self.cv = threading.Condition()
        self.active = 0                    # main requests queued or running
        self.last_end: float | None = None  # clock() at the last main request's end; None = none since the start
        self.held = 0                      # other requests that waited at the hold
        self.held_s = 0.0                  # their waits, summed
        self.capped = 0                    # of them, the ones that went at the cap

    def describe(self) -> str:
        tokens = f", or max_tokens >= {self.min_tokens}" if self.min_tokens > 0 else ""
        return (f"grace {self.grace_s:g} s, cap {self.cap_s:g} s; main = User-Agent ~ {self.ua.pattern!r}{tokens}")

    def is_main(self, user_agent: str | None, max_tokens: object) -> bool:
        if user_agent and self.ua.search(user_agent):
            return True
        return (self.min_tokens > 0 and isinstance(max_tokens, int) and not isinstance(max_tokens, bool)
                and max_tokens >= self.min_tokens)

    def begin(self) -> None:
        """A main request enters the queue."""
        with self.cv:
            self.active += 1

    def end(self) -> None:
        """A main request leaves: answered, cancelled or failed.  The grace starts now."""
        with self.cv:
            self.active -= 1
            self.last_end = self.clock()
            self.cv.notify_all()

    def left(self, since: float) -> float:
        """Seconds that another request, held since `since`, still waits; 0 = it may go."""
        now = self.clock()
        cap = self.cap_s - (now - since)
        if self.active > 0:
            w = cap
        elif self.last_end is None:
            w = 0.0
        else:
            w = min(self.grace_s - (now - self.last_end), cap)
        return max(0.0, w)

    def wait(self, since: float, timeout: float) -> float:
        """Wait up to `timeout` seconds, less when a main request ends; return left(since) after it."""
        with self.cv:
            w = self.left(since)
            if w > 0:
                self.cv.wait(min(w, timeout))
            return self.left(since)

    def note_release(self, since: float) -> tuple[float, bool]:
        """Count a held request that goes now; return its wait and whether the cap released it."""
        waited = self.clock() - since
        capped = waited >= self.cap_s
        with self.cv:
            self.held += 1
            self.held_s += waited
            self.capped += int(capped)
        return waited, capped


def parse(value: str | None, ua: str | None = None) -> MainFirst | None:
    """STRATA_SERVE_MAIN_FIRST and STRATA_SERVE_MAIN_UA: None when off; ValueError naming the bad value."""
    text = (value or "").strip()
    if text in ("", "0"):
        return None
    parts = [p.strip() for p in text.split(",")]
    try:
        if len(parts) > 3 or "" in parts:
            raise ValueError
        grace = float(parts[0])
        cap = float(parts[1]) if len(parts) > 1 else DEFAULT_CAP_S
        tokens = int(parts[2]) if len(parts) > 2 else 0
    except ValueError:
        raise ValueError(f"STRATA_SERVE_MAIN_FIRST={value!r} is not <grace_s>[,<cap_s>[,<min_tokens>]]") from None
    if not (0 < grace <= 3600 and grace <= cap <= 86400 and tokens >= 0):
        raise ValueError(f"STRATA_SERVE_MAIN_FIRST={value!r}: want 0 < grace_s <= 3600, grace_s <= cap_s <= 86400, "
                         "min_tokens >= 0")
    pattern = ua if ua else DEFAULT_UA
    try:
        re.compile(pattern)
    except re.error as e:
        raise ValueError(f"STRATA_SERVE_MAIN_UA={pattern!r} is not a regex: {e}") from None
    return MainFirst(grace, cap, tokens, pattern)
