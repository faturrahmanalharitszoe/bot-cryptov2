"""
Tests for the DoH resolver (no network — resolver function is injected).
"""

import socket

import pytest

from scrapers.doh import (
    DoHConfig,
    DoHResolver,
    install_from_config,
    shutdown_doh,
)


class TestDoHConfig:
    def test_defaults(self):
        cfg = DoHConfig.from_config(None)
        assert cfg.enabled is True
        assert cfg.resolver == "google"
        assert "api.binance.com" in cfg.hosts
        assert cfg.ttl_sec == 300
        assert cfg.timeout_sec == 8.0

    def test_overrides(self):
        cfg = DoHConfig.from_config({
            "enabled": False,
            "resolver": "cloudflare",
            "hosts": ["example.com"],
            "ttl_sec": 10,
            "timeout_sec": 3,
        })
        assert cfg.enabled is False
        assert cfg.resolver == "cloudflare"
        assert cfg.hosts == ["example.com"]
        assert cfg.ttl_sec == 10
        assert cfg.timeout_sec == 3


class TestDoHResolver:
    def test_cache_avoids_repeat_lookups(self):
        calls = []

        def fake(host):
            calls.append(host)
            return ["1.2.3.4"]

        resolver = DoHResolver(DoHConfig(ttl_sec=300), resolve_fn=fake)
        assert resolver.resolve("api.binance.com") == ["1.2.3.4"]
        assert resolver.resolve("api.binance.com") == ["1.2.3.4"]
        assert calls == ["api.binance.com"]

    def test_cache_expiry(self, monkeypatch):
        calls = []

        def fake(host):
            calls.append(host)
            return ["1.2.3.4"]

        resolver = DoHResolver(DoHConfig(ttl_sec=0), resolve_fn=fake)
        resolver.resolve("api.binance.com")
        resolver.resolve("api.binance.com")
        assert len(calls) == 2

    def test_lookup_failure_returns_empty(self):
        def fake(host):
            raise RuntimeError("boom")

        resolver = DoHResolver(DoHConfig(), resolve_fn=fake)
        assert resolver.resolve("api.binance.com") == []

    def test_patch_is_scoped_to_configured_hosts(self):
        orig = socket.getaddrinfo
        try:
            resolver = DoHResolver(
                DoHConfig(hosts=["api.binance.com"]),
                resolve_fn=lambda h: ["1.2.3.4"],
            )
            resolver.start()
            patched = socket.getaddrinfo("api.binance.com", 443)
            assert patched[0][4][0] == "1.2.3.4"
            assert patched[0][1] == socket.SOCK_STREAM

            # Hosts that are not configured keep the system resolver
            local = socket.getaddrinfo("localhost", 80)
            assert local[0][4][0] in ("127.0.0.1", "::1")

            resolver.stop()
            assert socket.getaddrinfo is orig
        finally:
            socket.getaddrinfo = orig

    def test_context_manager_restores_getaddrinfo(self):
        orig = socket.getaddrinfo
        with DoHResolver(
            DoHConfig(hosts=["api.binance.com"]),
            resolve_fn=lambda h: ["1.2.3.4"],
        ):
            assert socket.getaddrinfo is not orig
        assert socket.getaddrinfo is orig


class TestInstallSingleton:
    def test_disabled_returns_none(self):
        shutdown_doh()
        assert install_from_config({"doh": {"enabled": False}}) is None

    def test_singleton_installs_and_shuts_down(self):
        shutdown_doh()
        orig = socket.getaddrinfo
        try:
            first = install_from_config({
                "doh": {"enabled": True, "hosts": ["api.binance.com"]}
            })
            second = install_from_config({"doh": {"enabled": True}})
            assert first is second
            assert socket.getaddrinfo is not orig
        finally:
            shutdown_doh()
        assert socket.getaddrinfo is orig
