"""Per-client request limits for the web UI, so it can be served publicly.

Two kinds, both in-process (right for the single waitress process i2bs-web runs):

- RateLimiter: token buckets per client and per kind of request ("upload",
  "preview"...). A bucket holds up to `burst` tokens and refills at `per_second`;
  each request takes one, and a request finding the bucket empty is refused.
  A bucket can also count seconds of work, charged once a job is done.
- BusyLimiter: the CPU-heavy work (decoding uploads, previews, writing
  schematics) runs in a few slots shared by everyone, at most `per_client` of
  them per client at once. A request waits up to `wait` seconds for a slot.

Clients are keyed by IP address, IPv6 by /64 (one household or server usually
gets a whole /64, so per-address limits would be trivial to sidestep).
"""

from __future__ import annotations

import ipaddress
import threading
import time
from contextlib import contextmanager
from dataclasses import dataclass


@dataclass(frozen=True)
class Rate:
    burst: int
    per_second: float


class Limited(Exception):
    """A request refused for now; `retry_after` is in seconds."""

    status = 429

    def __init__(self, message: str, retry_after: float):
        super().__init__(message)
        self.retry_after = max(1, int(retry_after + 0.999))


class ServerBusy(Limited):
    status = 503


def client_key(addr: str | None) -> str:
    """The rate-limit key for a client address: IPv4 as is, IPv6 as its /64."""
    try:
        ip = ipaddress.ip_address((addr or "").strip())
    except ValueError:
        return (addr or "unknown")[:64]
    if ip.version == 6:
        if ip.ipv4_mapped:
            return str(ip.ipv4_mapped)
        return str(ipaddress.ip_network(f"{ip}/64", strict=False))
    return str(ip)


class RateLimiter:
    PRUNE_EVERY = 60.0  # seconds
    MAX_BUCKETS = 200_000  # past this (a flood from many addresses), forget everyone rather than grow

    def __init__(self) -> None:
        self._buckets: dict[tuple[str, str], tuple[float, float, Rate]] = {}  # -> (tokens, at, rate)
        self._lock = threading.Lock()
        self._pruned = time.monotonic()

    def hit(self, client: str, name: str, rate: Rate, cost: float = 1.0) -> float:
        """Take `cost` tokens: 0.0 if allowed, else the seconds until there are enough."""
        return self._take(client, name, rate, cost, force=False)

    def charge(self, client: str, name: str, rate: Rate, cost: float) -> None:
        """Take `cost` tokens even if that leaves the bucket in debt (paid off by refilling,
        before the next hit is allowed). For costs only known afterwards, like time spent."""
        self._take(client, name, rate, cost, force=True)

    def _take(self, client: str, name: str, rate: Rate, cost: float, force: bool) -> float:
        now = time.monotonic()
        key = (client, name)
        with self._lock:
            if now - self._pruned >= self.PRUNE_EVERY:
                self._prune(now)
            old = self._buckets.get(key)
            tokens = rate.burst if old is None else min(rate.burst, old[0] + (now - old[1]) * rate.per_second)
            if force or tokens >= cost:
                self._buckets[key] = (tokens - cost, now, rate)
                return 0.0
            self._buckets[key] = (tokens, now, rate)
            return (cost - tokens) / rate.per_second

    def check(self, client: str, name: str, rate: Rate, message: str, cost: float = 1.0) -> None:
        wait = self.hit(client, name, rate, cost)
        if wait:
            raise Limited(message, wait)

    def _prune(self, now: float) -> None:
        # A bucket that has refilled is the same as no bucket at all.
        self._buckets = {
            k: v for k, v in self._buckets.items() if v[0] + (now - v[1]) * v[2].per_second < v[2].burst
        }
        if len(self._buckets) > self.MAX_BUCKETS:
            self._buckets.clear()
        self._pruned = now

    def reset(self) -> None:
        with self._lock:
            self._buckets.clear()


class BusyLimiter:
    def __init__(self, slots: int, per_client: int, wait: float):
        self.configure(slots, per_client, wait)
        self._active: dict[str, int] = {}
        self._lock = threading.Lock()

    def configure(self, slots: int, per_client: int, wait: float) -> None:
        self.slots, self.per_client, self.wait = max(1, slots), max(1, per_client), wait
        self._sem = threading.BoundedSemaphore(self.slots)

    @contextmanager
    def slot(self, client: str):
        with self._lock:
            n = self._active.get(client, 0)
            if n >= self.per_client:
                raise Limited("Still working on your last request. Try again in a moment.", 2)
            self._active[client] = n + 1
        try:
            sem = self._sem
            if not sem.acquire(timeout=self.wait):
                raise ServerBusy("The server is busy right now. Try again in a minute.", 30)
            try:
                yield
            finally:
                sem.release()
        finally:
            with self._lock:
                n = self._active[client] - 1
                if n:
                    self._active[client] = n
                else:
                    del self._active[client]
