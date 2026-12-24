"""Polite HTTP: robots.txt per host, per-host delay (crawl-delay honored), global fetch budget, size cap.

No CAPTCHA bypass, no cookies/logins, no proxy rotation, no header spoofing: one generic User-Agent.
A 429/503 doubles the host delay; a second one blocks the host for the rest of the run.
"""
from __future__ import annotations

import time
import urllib.robotparser
from dataclasses import dataclass
from urllib.parse import urlsplit

import requests

from .config import USER_AGENT, Limits


class BudgetExceeded(Exception):
    pass


@dataclass
class Response:
    url: str
    status: int
    content_type: str
    content: bytes

    @property
    def text(self) -> str:
        enc = "utf-8"
        if "charset=" in self.content_type:
            enc = self.content_type.split("charset=")[-1].split(";")[0].strip() or "utf-8"
        try:
            return self.content.decode(enc, "replace")
        except LookupError:
            return self.content.decode("utf-8", "replace")


class PoliteFetcher:
    def __init__(self, limits: Limits, user_agent: str = USER_AGENT, session: requests.Session | None = None):
        self.limits = limits
        self.ua = user_agent
        self.s = session or requests.Session()
        self.s.headers.update({"User-Agent": user_agent, "Accept-Language": "en,pt;q=0.8,*;q=0.5"})
        self.robots: dict[str, urllib.robotparser.RobotFileParser | None] = {}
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

    def _robots(self, host: str) -> urllib.robotparser.RobotFileParser | None:
        """None = everything allowed (404 / no rules). Raises PermissionError when host forbids all."""
        if host in self.robots:
            return self.robots[host]
        rp = urllib.robotparser.RobotFileParser()
        self._wait(host)
        self.fetches += 1
        try:
            r = self.s.get(host + "/robots.txt", timeout=20)
        except requests.RequestException:
            rp.disallow_all = True  # unreachable robots -> be conservative
            self.robots[host] = rp
            return rp
        if r.status_code in (401, 403):
            rp.disallow_all = True
        elif r.status_code >= 500:
            rp.disallow_all = True
        elif r.status_code == 200 and "text/html" not in r.headers.get("content-type", ""):
            rp.parse(r.text.splitlines())
            cd = rp.crawl_delay(self.ua)
            if cd:
                self.delay[host] = max(float(cd), self.limits.min_delay_s)
        else:
            rp = None  # 404 or an HTML page instead of robots rules -> no restrictions
        self.robots[host] = rp
        return rp

    def allowed(self, url: str) -> bool:
        rp = self._robots(self.host(url))
        return True if rp is None else rp.can_fetch(self.ua, url)

    def get(self, url: str, params: dict | None = None, accept: str | None = None, timeout: int = 40) -> Response:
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
            if size > self.limits.max_bytes:
                r.close()
                raise ValueError(f"too_large: >{self.limits.max_bytes} bytes")
            buf.append(chunk)
        return Response(r.url, r.status_code, r.headers.get("content-type", ""), b"".join(buf))

    def get_json(self, url: str, params: dict | None = None, timeout: int = 40):
        r = self.get(url, params=params, accept="application/json", timeout=timeout)
        if r.status != 200:
            raise ConnectionError(f"http_{r.status}: {url}")
        import json
        return json.loads(r.content)
