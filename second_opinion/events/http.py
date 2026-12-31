"""One paced client for the agency hosts: serial, a second apart per host, inside one time budget.

Any failure (an HTTP error, a timeout, a 200 that is not JSON, an empty body) is retried once
after 30 seconds when the budget allows, then raised as ``Failed`` so the caller can mark the
source not checked. No contact detail is ever sent: these hosts ask for none.
"""

import json
import time
from urllib.parse import urlsplit

from .. import settings

RETRY_WAIT_S = 30
TIMEOUT_S = 20
USER_AGENT = "second-opinion-records/1.0"
FORBIDDEN = ("/v1/data/", "/v1/metadata/license-agreement")     # CMS endpoints that need a licence token


class Failed(Exception):
    """A source could not be read tonight."""


class Http:
    def __init__(self, http=None, *, clock=time.monotonic, sleep=time.sleep, budget_s=None, gap_s=None):
        self.http, self.clock, self.sleep = http, clock, sleep
        self.budget_s = settings.EVENTS_TIME_BUDGET_S if budget_s is None else budget_s
        self.gap_s = settings.EVENTS_HOST_GAP_S if gap_s is None else gap_s
        self.t0 = clock()
        self.stats: dict = {}
        self.raw: dict = {}                # url -> body, for the night's raw file and for fixtures
        self._last: dict = {}

    def left(self) -> float:
        return self.budget_s - (self.clock() - self.t0)

    def _once(self, url: str):
        """``(status, text)``; status is None when nothing came back."""
        host = urlsplit(url).netloc
        st = self.stats.setdefault(host, {"requests": 0, "refusals": 0, "bytes": 0})
        if host in self._last:
            wait = self.gap_s - (self.clock() - self._last[host])
            if wait > 0:
                self.sleep(wait)
        if self.http is None:
            import requests
            self.http = requests.Session()
            self.http.headers.update({"User-Agent": USER_AGENT, "Accept": "application/json"})
        st["requests"] += 1
        try:
            try:
                resp = self.http.get(url, timeout=TIMEOUT_S)
            except TypeError:                           # a test double with no timeout argument
                resp = self.http.get(url)
            status, text = getattr(resp, "status_code", 200), resp.text
        except Exception as e:  # noqa: BLE001 - every transport failure is "not checked"
            status, text = getattr(getattr(e, "response", None), "status_code", None), ""
        finally:
            self._last[host] = self.clock()
        if status in (403, 429):
            st["refusals"] += 1
        st["bytes"] += len(text or "")
        return status, text or ""

    def get_json(self, url: str, *, empty_on_404=False):
        """The parsed body. ``empty_on_404`` is for a search API that answers 404 for no match."""
        if any(part in url for part in FORBIDDEN):
            raise ValueError(f"this endpoint is never called: {url}")
        for attempt in (1, 2):
            if self.left() <= 0:
                raise Failed("time_budget")
            status, text = self._once(url)
            if status == 404 and empty_on_404:
                return None
            if status == 200 and text.strip():
                try:
                    data = json.loads(text)
                except ValueError:
                    data = None
                if isinstance(data, (dict, list)):
                    self.raw[url] = text
                    return data
            if attempt == 1:
                if self.left() <= RETRY_WAIT_S:
                    raise Failed(f"http_{status}" if status != 200 else "not_json")
                self.sleep(RETRY_WAIT_S)
        raise Failed(f"http_{status}" if status != 200 else "not_json")
