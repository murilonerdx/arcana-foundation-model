"""Polite HTTP: robots.txt per host, per-host delay (crawl-delay honored), global fetch budget, size cap.

No CAPTCHA bypass, no cookies/logins, no proxy rotation, no header spoofing: one generic User-Agent.
A 429/503 doubles the host delay; a second one blocks the host for the rest of the run.
"""
from __future__ import annotations

import time
import re
import urllib.robotparser  # noqa: F401  (kept for type compatibility)
from dataclasses import dataclass
from urllib.parse import urlsplit

import requests

from .config import USER_AGENT, Limits


class BudgetExceeded(Exception):
    pass


class Robots:
    """RFC 9309 robots.txt with Google-style wildcards ('*', '$'), longest match wins, Allow wins ties.
    urllib.robotparser ignores wildcards, so 'Disallow: /private/*' would wrongly allow /private/x."""

    def __init__(self, text: str = "", ua: str = "", disallow_all: bool = False):
        self.disallow_all = disallow_all
        self.rules: list[tuple[bool, str]] = []
        self.delay: float | None = None
        token = ua.split("/")[0].lower()
        groups, cur, last_was_agent = [], None, False
        for raw in text.splitlines():
            line = raw.split("#", 1)[0].strip()
            if ":" not in line:
                continue
            k, v = (x.strip() for x in line.split(":", 1))
            k = k.lower()
            if k == "user-agent":
                if not last_was_agent:
                    cur = {"agents": [], "rules": [], "delay": None}
                    groups.append(cur)
                cur["agents"].append(v.lower())
                last_was_agent = True
                continue
            last_was_agent = False
            if cur is None:
                continue
            if k in ("allow", "disallow"):
                cur["rules"].append((k == "allow", v))
            elif k == "crawl-delay":
                try:
                    cur["delay"] = float(v)
                except ValueError:
                    pass
        mine = [g for g in groups if any(a != "*" and a in token for a in g["agents"])]
        chosen = mine or [g for g in groups if "*" in g["agents"]]
        for g in chosen:
            self.rules += [(a, pth) for a, pth in g["rules"] if pth or not a]
            self.delay = g["delay"] if g["delay"] is not None else self.delay

    @staticmethod
    def _rx(path: str) -> re.Pattern:
        end = path.endswith("$")
        body = re.escape(path[:-1] if end else path).replace(r"\*", ".*")
        return re.compile("^" + body + ("$" if end else ""))

    def can_fetch(self, url: str) -> bool:
        if self.disallow_all:
            return False
        from urllib.parse import urlsplit
        p = urlsplit(url)
        target = (p.path or "/") + (("?" + p.query) if p.query else "")
        best_len, allow = -1, True
        for is_allow, path in self.rules:
            if not path:  # "Disallow:" (empty) = allow everything
                continue
            if self._rx(path).match(target):
                ln = len(path)
                if ln > best_len or (ln == best_len and is_allow):
                    best_len, allow = ln, is_allow
        return allow


@dataclass
class Response:
    url: str
    status: int
    content_type: str
    content: bytes

    @property
    def text(self) -> str:
        """Header charset, else <meta charset>, else strict UTF-8, else cp1252 (never silent U+FFFD)."""
        enc = None
        if "charset=" in self.content_type:
            enc = self.content_type.split("charset=")[-1].split(";")[0].strip().strip('"') or None
        if not enc:
            m = re.search(rb"<meta[^>]+charset=[\"']?([A-Za-z0-9_-]+)", self.content[:4096], re.I)
            enc = m.group(1).decode("ascii") if m else None
        for e in [x for x in (enc, "utf-8") if x]:
            try:
                return self.content.decode(e)
            except (LookupError, UnicodeDecodeError):
                continue
        return self.content.decode("cp1252", "replace")


class PoliteFetcher:
    def __init__(self, limits: Limits, user_agent: str = USER_AGENT, session: requests.Session | None = None):
        self.limits = limits
        self.ua = user_agent
        self.s = session or requests.Session()
        self.s.headers.update({"User-Agent": user_agent, "Accept-Language": "en,pt;q=0.8,*;q=0.5"})
        self.robots: dict[str, Robots | None] = {}
        self.last: dict[str, float] = {}
        self.delay: dict[str, float] = {}
        self.blocked: set[str] = set()
        self.fetches = 0
        self.started = time.time()

    @staticmethod
    def host(url: str) -> str:
        p = urlsplit(url)
        return f"{p.scheme}://{p.netloc}"

    def budget_left(self) -> bool:
        return self.fetches < self.limits.max_fetches and time.time() - self.started < self.limits.max_seconds

    def _wait(self, host: str) -> None:
        d = self.delay.get(host, self.limits.min_delay_s)
        dt = time.time() - self.last.get(host, 0)
        if dt < d:
            time.sleep(d - dt)
        self.last[host] = time.time()

    def _robots(self, host: str) -> Robots | None:
        """None = everything allowed (404 / no rules)."""
        if host in self.robots:
            return self.robots[host]
        self._wait(host)
        self.fetches += 1
        try:
            r = self.s.get(host + "/robots.txt", timeout=20)
        except requests.RequestException:
            self.robots[host] = Robots(disallow_all=True)  # unreachable robots -> be conservative
            return self.robots[host]
        if r.status_code in (401, 403) or r.status_code >= 500:
            rp = Robots(disallow_all=True)
        elif r.status_code == 200 and "text/html" not in r.headers.get("content-type", ""):
            rp = Robots(r.text, self.ua)
            if rp.delay:
                self.delay[host] = max(float(rp.delay), self.limits.min_delay_s)
        else:
            rp = None  # 404 or an HTML page instead of robots rules -> no restrictions
        self.robots[host] = rp
        return rp

    def allowed(self, url: str) -> bool:
        rp = self._robots(self.host(url))
        return True if rp is None else rp.can_fetch(url)

    def get(self, url: str, params: dict | None = None, accept: str | None = None, timeout: int = 40,
            max_bytes: int | None = None) -> Response:
        if not self.budget_left():
            raise BudgetExceeded(f"fetch budget reached ({self.fetches})")
        host = self.host(url)
        if host in self.blocked:
            raise PermissionError(f"host_blocked_this_run: {host}")
        full = requests.Request("GET", url, params=params).prepare().url
        if not self.allowed(full):
            raise PermissionError(f"robots_disallow: {full}")
        self._wait(host)
        self.fetches += 1
        headers = {"Accept": accept} if accept else {}
        r = self.s.get(full, timeout=timeout, stream=True, headers=headers, allow_redirects=True)
        if r.status_code in (429, 503):
            if self.delay.get(host, 0) > self.limits.min_delay_s:
                self.blocked.add(host)
            self.delay[host] = self.delay.get(host, self.limits.min_delay_s) * 2
            r.close()
            raise ConnectionError(f"rate_limited_{r.status_code}: {host}")
        if r.url != full and not self.allowed(r.url):  # redirect target must be allowed too
            r.close()
            raise PermissionError(f"robots_disallow_redirect: {r.url}")
        buf, size = [], 0
        for chunk in r.iter_content(65536):
            size += len(chunk)
            if size > (max_bytes or self.limits.max_bytes):
                r.close()
                raise ValueError(f"too_large: >{max_bytes or self.limits.max_bytes} bytes")
            buf.append(chunk)
        return Response(r.url, r.status_code, r.headers.get("content-type", ""), b"".join(buf))

    def get_json(self, url: str, params: dict | None = None, timeout: int = 40):
        r = self.get(url, params=params, accept="application/json", timeout=timeout)
        if r.status != 200:
            raise ConnectionError(f"http_{r.status}: {url}")
        import json
        return json.loads(r.content)
