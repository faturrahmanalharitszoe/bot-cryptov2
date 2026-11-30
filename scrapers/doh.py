"""
DNS over HTTPS (DoH) resolver for Binance endpoints.

Why: on some networks (e.g. Indonesian ISPs) plain DNS is poisoned — queries
to the system resolver *and* to 1.1.1.1/8.8.8.8 are rewritten to block-page
IPs, so TCP to Binance fails even though the API itself is reachable. DoH
sends DNS queries over HTTPS, which those networks do not rewrite.

Scope: only hostnames listed in `scraping.doh.hosts` are resolved via DoH;
every other hostname keeps using the system resolver. The patch is
process-wide (socket.getaddrinfo) and therefore also benefits ccxt/requests
elsewhere in the same process.

Config (config.yaml):

    scraping:
      doh:
        enabled: true
        resolver: google        # google | cloudflare
        ttl_sec: 300
        timeout_sec: 8
        hosts: [api.binance.com, fapi.binance.com, ...]

Usage:
    from scrapers.doh import install_from_config
    install_from_config(config.scraping)     # returns DoHResolver | None
"""

from __future__ import annotations

import socket
import threading
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Optional

import requests

from monitoring.logger import get_logger

logger = get_logger("scrapers.doh")

# Endpoint URL per resolver. Both speak the JSON DNS API.
DOH_ENDPOINTS = {
    "google": "https://dns.google/resolve",
    "cloudflare": "https://cloudflare-dns.com/dns-query",
}

DEFAULT_HOSTS = [
    "api.binance.com",
    "api1.binance.com",
    "api2.binance.com",
    "api3.binance.com",
    "api-gcp.binance.com",
    "fapi.binance.com",
    "fapi1.binance.com",
    "dapi.binance.com",
    "papi.binance.com",
    "data-api.binance.vision",
]


@dataclass
class DoHConfig:
    """Configuration for the DoH resolver."""

    enabled: bool = True
    resolver: str = "google"
    hosts: list[str] = field(default_factory=lambda: list(DEFAULT_HOSTS))
    ttl_sec: int = 300
    timeout_sec: float = 8.0

    @classmethod
    def from_config(cls, cfg: Optional[dict[str, Any]]) -> "DoHConfig":
        """Build from the `scraping.doh` mapping (missing keys use defaults)."""
        cfg = cfg or {}
        hosts = cfg.get("hosts") or list(DEFAULT_HOSTS)
        return cls(
            enabled=bool(cfg.get("enabled", True)),
            resolver=str(cfg.get("resolver", "google")),
            hosts=[str(h) for h in hosts],
            ttl_sec=int(cfg.get("ttl_sec", 300)),
            timeout_sec=float(cfg.get("timeout_sec", 8.0)),
        )


class DoHResolver:
    """Resolve configured hostnames via DoH and patch socket.getaddrinfo."""

    def __init__(
        self,
        config: DoHConfig,
        resolve_fn: Optional[Callable[[str], list[str]]] = None,
    ):
        self.config = config
        self._resolve_fn = resolve_fn or self._doh_query
        self._hosts = set(config.hosts)
        self._cache: dict[str, tuple[float, list[str]]] = {}
        self._lock = threading.Lock()
        self._orig_getaddrinfo: Optional[Callable] = None
        self._patched = False

    # ------------------------------------------------------------------
    # Resolution
    # ------------------------------------------------------------------

    def _doh_query(self, host: str) -> list[str]:
        """Query the configured DoH endpoint for A records."""
        endpoint = DOH_ENDPOINTS.get(self.config.resolver)
        if endpoint is None:
            raise ValueError(f"Unknown DoH resolver: {self.config.resolver}")

        response = requests.get(
            endpoint,
            params={"name": host, "type": "A"},
            headers={"accept": "application/dns-json"},
            timeout=self.config.timeout_sec,
        )
        response.raise_for_status()
        data = response.json()
        return [
            answer["data"]
            for answer in data.get("Answer", [])
            if answer.get("type") == 1
        ]

    def resolve(self, host: str) -> list[str]:
        """Return cached (or freshly resolved) A records for host."""
        now = time.time()
        with self._lock:
            cached = self._cache.get(host)
            if cached and cached[0] > now:
                return list(cached[1])

        try:
            ips = [ip for ip in self._resolve_fn(host) if ip]
        except Exception as e:
            logger.warning("DoH lookup failed for %s: %s", host, e)
            return []

        if ips:
            with self._lock:
                self._cache[host] = (now + self.config.ttl_sec, list(ips))
            logger.debug("DoH resolved %s -> %s", host, ips)
        return ips

    # ------------------------------------------------------------------
    # socket.getaddrinfo patching
    # ------------------------------------------------------------------

    def _patched_getaddrinfo(self, host, port, family=0, type=0, proto=0, flags=0):
        if isinstance(host, str) and host in self._hosts:
            ips = self.resolve(host)
            if ips:
                results = []
                for ip in ips:
                    fam = socket.AF_INET6 if ":" in ip else socket.AF_INET
                    if family not in (0, fam):
                        continue
                    results.append((
                        fam,
                        type or socket.SOCK_STREAM,
                        proto or socket.IPPROTO_TCP,
                        "",
                        (ip, port),
                    ))
                if results:
                    return results
        return self._orig_getaddrinfo(host, port, family, type, proto, flags)

    def start(self) -> None:
        """Install the getaddrinfo patch (idempotent)."""
        if self._patched:
            return
        self._orig_getaddrinfo = socket.getaddrinfo
        socket.getaddrinfo = self._patched_getaddrinfo
        self._patched = True
        logger.info(
            "DoH enabled: resolver=%s, hosts=%d, ttl=%ds",
            self.config.resolver, len(self._hosts), self.config.ttl_sec,
        )

    def stop(self) -> None:
        """Restore the original getaddrinfo (idempotent)."""
        if not self._patched:
            return
        if self._orig_getaddrinfo is not None:
            socket.getaddrinfo = self._orig_getaddrinfo
        self._patched = False
        self._orig_getaddrinfo = None

    def __enter__(self) -> "DoHResolver":
        self.start()
        return self

    def __exit__(self, *exc_info) -> None:
        self.stop()


# ----------------------------------------------------------------------
# Process-wide singleton (safe to call from multiple components)
# ----------------------------------------------------------------------

_ACTIVE: Optional[DoHResolver] = None
_ACTIVE_LOCK = threading.Lock()


def install_from_config(scraping_cfg: Optional[dict[str, Any]]) -> Optional[DoHResolver]:
    """Install DoH from `scraping` config (singleton per process)."""
    global _ACTIVE
    cfg = DoHConfig.from_config((scraping_cfg or {}).get("doh"))
    if not cfg.enabled:
        return None
    with _ACTIVE_LOCK:
        if _ACTIVE is None:
            _ACTIVE = DoHResolver(cfg)
            _ACTIVE.start()
        return _ACTIVE


def shutdown_doh() -> None:
    """Stop and clear the process-wide resolver (mainly for tests)."""
    global _ACTIVE
    with _ACTIVE_LOCK:
        if _ACTIVE is not None:
            _ACTIVE.stop()
            _ACTIVE = None
