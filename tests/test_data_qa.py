"""
Tests for data QA (coverage/gap/duplicate detection) and the 1h→4h resampler.
"""

from datetime import datetime, timedelta

import numpy as np
import pandas as pd
import pytest

from tools.data_qa import analyze_ohlcv
from scrapers.ohlcv_scraper import _resample_ohlcv


def _make_ohlcv(n=100, tf_minutes=5, start=datetime(2026, 11, 1)):
    """Continuous, valid OHLCV series with `n` bars."""
    ts = [start + timedelta(minutes=tf_minutes * i) for i in range(n)]
    close = 100.0 + np.arange(n) * 0.1
    return pd.DataFrame({
        "timestamp": ts,
        "open": close - 0.05,
        "high": close + 0.1,
        "low": close - 0.1,
        "close": close,
        "volume": np.full(n, 1000.0),
    })


# ---------------------------------------------------------------------------
# analyze_ohlcv
# ---------------------------------------------------------------------------


class TestAnalyzeOHLCV:
    def test_clean_series_passes(self):
        m = analyze_ohlcv(_make_ohlcv(100), "5m")
        assert m["rows"] == 100
        assert m["expected_bars"] == 100
        assert m["coverage_pct"] == 100.0
        assert m["duplicate_timestamps"] == 0
        assert m["max_consecutive_gap_bars"] == 0
        assert m["invalid_price_rows"] == 0
        assert m["passed"] is True

    def test_large_gap_fails_gate(self):
        df = _make_ohlcv(100)
        # Remove 5 consecutive bars (bars 40..44)
        df = df.drop(index=range(40, 45)).reset_index(drop=True)
        m = analyze_ohlcv(df, "5m")
        assert m["max_consecutive_gap_bars"] == 5
        assert m["missing_bars"] == 5
        assert m["gap_count"] == 1
        assert m["coverage_pct"] < 100.0
        assert m["passed"] is False

    def test_small_gap_within_tolerance_passes(self):
        df = _make_ohlcv(100).drop(index=[40, 41]).reset_index(drop=True)  # gap of 2
        m = analyze_ohlcv(df, "5m")
        assert m["max_consecutive_gap_bars"] == 2
        assert m["passed"] is True  # <= 3 bars tolerated

    def test_duplicate_timestamp_fails(self):
        df = pd.concat([_make_ohlcv(100), _make_ohlcv(1)], ignore_index=True)
        m = analyze_ohlcv(df, "5m")
        assert m["duplicate_timestamps"] >= 1
        assert m["passed"] is False

    def test_invalid_price_fails(self):
        df = _make_ohlcv(100)
        df.loc[10, "high"] = df.loc[10, "low"] - 1.0   # high < low
        m = analyze_ohlcv(df, "5m")
        assert m["invalid_price_rows"] >= 1
        assert m["passed"] is False

    def test_negative_volume_fails(self):
        df = _make_ohlcv(100)
        df.loc[5, "volume"] = -10.0
        m = analyze_ohlcv(df, "5m")
        assert m["negative_volume_rows"] == 1
        assert m["passed"] is False

    def test_empty_dataframe_fails(self):
        m = analyze_ohlcv(pd.DataFrame(), "5m")
        assert m["passed"] is False

    def test_unknown_timeframe_fails(self):
        m = analyze_ohlcv(_make_ohlcv(100), "7m")
        assert m["passed"] is False

    def test_15m_interval_detects_gap(self):
        df = _make_ohlcv(50, tf_minutes=15)
        df = df.drop(index=range(10, 14)).reset_index(drop=True)
        m = analyze_ohlcv(df, "15m")
        assert m["max_consecutive_gap_bars"] == 4
        assert m["passed"] is False


class TestSpanGate:
    """Span check catches silent truncation (e.g. a shorter-history source)."""

    def test_short_span_fails_when_lookback_requested(self):
        # 100 bars of 5m ≈ 0.35 days, but 2 days were requested
        m = analyze_ohlcv(_make_ohlcv(100), "5m", expected_days=2)
        assert m["span_pct"] < 95
        assert m["passed"] is False

    def test_span_matching_lookback_passes(self):
        m = analyze_ohlcv(_make_ohlcv(100), "5m", expected_days=0.35)
        assert m["span_pct"] >= 95
        assert m["passed"] is True

    def test_no_expected_days_skips_span_check(self):
        m = analyze_ohlcv(_make_ohlcv(100), "5m")
        assert m["span_pct"] is None
        assert m["passed"] is True


# ---------------------------------------------------------------------------
# Known-gap allowlist (documented source outages)
# ---------------------------------------------------------------------------


class TestKnownGaps:
    def _gapped(self):
        """100 bars with 5 missing (03:20–03:40 on 2026-11-01)."""
        df = _make_ohlcv(100)
        return df.drop(index=range(40, 45)).reset_index(drop=True)

    def test_gap_fully_inside_known_window_passes(self):
        known = [{
            "pair": "*", "timeframe": "5m",
            "start": "2026-11-01T03:20:00", "end": "2026-11-01T03:40:00",
            "reason": "test outage",
        }]
        m = analyze_ohlcv(self._gapped(), "5m", known_gaps=known,
                          symbol="BTC/USDT")
        assert m["gap_count"] == 1
        assert m["max_consecutive_gap_bars"] == 5      # info only
        assert m["unknown_gap_count"] == 0
        assert m["unknown_max_consecutive_gap_bars"] == 0
        assert len(m["known_gaps_applied"]) == 1
        assert m["passed"] is True

    def test_gap_outside_known_window_still_fails(self):
        known = [{
            "pair": "*", "timeframe": "5m",
            "start": "2026-11-01T04:00:00", "end": "2026-11-01T05:00:00",
        }]
        m = analyze_ohlcv(self._gapped(), "5m", known_gaps=known,
                          symbol="BTC/USDT")
        assert m["unknown_gap_count"] == 1
        assert m["passed"] is False

    def test_known_window_must_cover_whole_gap(self):
        known = [{
            "pair": "*", "timeframe": "5m",
            "start": "2026-11-01T03:20:00", "end": "2026-11-01T03:30:00",
        }]
        m = analyze_ohlcv(self._gapped(), "5m", known_gaps=known,
                          symbol="BTC/USDT")
        assert m["unknown_gap_count"] == 1
        assert m["passed"] is False

    def test_known_window_is_pair_specific(self):
        known = [{
            "pair": "ETH/USDT", "timeframe": "5m",
            "start": "2026-11-01T03:20:00", "end": "2026-11-01T03:40:00",
        }]
        m = analyze_ohlcv(self._gapped(), "5m", known_gaps=known,
                          symbol="BTC/USDT")
        assert m["unknown_gap_count"] == 1
        assert m["passed"] is False

    def test_known_window_is_timeframe_specific(self):
        known = [{
            "pair": "*", "timeframe": "15m",
            "start": "2026-11-01T03:20:00", "end": "2026-11-01T03:40:00",
        }]
        m = analyze_ohlcv(self._gapped(), "5m", known_gaps=known,
                          symbol="BTC/USDT")
        assert m["unknown_gap_count"] == 1
        assert m["passed"] is False

    def test_load_known_gaps_file(self, tmp_path):
        from tools.data_qa import load_known_gaps
        p = tmp_path / "known.json"
        p.write_text('{"gaps": [{"pair": "*", "timeframe": "5m", '
                     '"start": "2026-01-01T00:00:00", '
                     '"end": "2026-01-01T01:00:00"}]}', encoding="utf-8")
        gaps = load_known_gaps(p)
        assert len(gaps) == 1

    def test_missing_known_gaps_file_is_empty(self, tmp_path):
        from tools.data_qa import load_known_gaps
        assert load_known_gaps(tmp_path / "nope.json") == []



class TestResample:
    def test_4h_from_1h_aggregates_ohlcv(self):
        n = 12  # 12 × 1h = 3 × 4h bars
        start = datetime(2026, 11, 1, 0, 0)
        ts = [start + timedelta(hours=i) for i in range(n)]
        base = 100.0 + np.arange(n)
        df = pd.DataFrame({
            "timestamp": ts,
            "open": base,
            "high": base + 2,
            "low": base - 2,
            "close": base + 1,
            "volume": np.full(n, 10.0),
        })

        out = _resample_ohlcv(df, "1h", "4h")

        assert len(out) == 3
        # First 4h bar aggregates hours 0..3
        first = out.iloc[0]
        assert first["open"] == pytest.approx(df.iloc[0]["open"])
        assert first["close"] == pytest.approx(df.iloc[3]["close"])
        assert first["high"] == pytest.approx(df.iloc[:4]["high"].max())
        assert first["low"] == pytest.approx(df.iloc[:4]["low"].min())
        assert first["volume"] == pytest.approx(40.0)
        # Bars aligned to epoch (4h boundaries)
        assert first["timestamp"] == pd.Timestamp(start)

    def test_same_timeframe_is_identity(self):
        df = _make_ohlcv(10)
        out = _resample_ohlcv(df, "5m", "5m")
        pd.testing.assert_frame_equal(out, df)

    def test_empty_stays_empty(self):
        out = _resample_ohlcv(pd.DataFrame(columns=["timestamp", "open", "high",
                                                    "low", "close", "volume"]),
                              "1h", "4h")
        assert out.empty
