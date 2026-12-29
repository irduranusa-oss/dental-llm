"""How much a stranger may spend. ``/chat`` is open for the public widget and every answer costs money.

The server of NACHGPT says who it is with the gateway key that already existed and has no limit here. Counts live in memory:
a restart clears them, which is enough to stop a script.
"""
from __future__ import annotations

import hmac
import os
import threading
import time
from collections import deque

MINUTE, DAY = 60, 86400
_lock = threading.Lock()
_seen: dict[str, deque] = {}
_all: deque = deque()


def _limit(name: str, default: int) -> int:
    try:
        return max(0, int(os.getenv(name, "") or default))
    except ValueError:
        return default


def is_gateway(headers) -> bool:
    expected = (os.getenv("NACHGPT_GATEWAY_TOKEN") or "").strip()
    supplied = (headers.get("X-NACHGPT-Gateway-Token") or "").strip()
    return bool(expected) and hmac.compare_digest(supplied.encode("utf-8"), expected.encode("utf-8"))


def caller(request) -> str:
    """The address that Railway saw, never the list that the caller can write."""
    if request is None:
        return "unknown"
    return (request.headers.get("X-Real-IP") or "").strip()[:64] or (request.client.host if request.client else "unknown")


def allow(who: str, now: float | None = None) -> int:
    """0 when it may go on; otherwise the seconds to wait."""
    now = time.time() if now is None else now
    per_minute, per_day, everybody = _limit("PUBLIC_CHAT_PER_MINUTE", 8), _limit("PUBLIC_CHAT_PER_DAY", 60), _limit("PUBLIC_CHAT_ALL_PER_DAY", 300)
    with _lock:
        while _all and _all[0] <= now - DAY:
            _all.popleft()
        mine = _seen.setdefault(who, deque())
        while mine and mine[0] <= now - DAY:
            mine.popleft()
        lately = sum(t > now - MINUTE for t in mine)
        wait = 0
        if len(_all) >= everybody:
            wait = int(_all[0] + DAY - now) + 1 if _all else DAY
        elif len(mine) >= per_day:
            wait = int(mine[0] + DAY - now) + 1 if mine else DAY
        elif lately >= per_minute:
            wait = MINUTE
        if wait:
            if not mine:
                _seen.pop(who, None)
            return wait
        mine.append(now)
        _all.append(now)
        if len(_seen) > 5000:  # addresses that have not come today
            for key in [k for k, v in _seen.items() if not v or v[-1] <= now - DAY]:
                del _seen[key]
    return 0


def reset() -> None:
    with _lock:
        _seen.clear()
        _all.clear()
