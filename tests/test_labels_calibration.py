"""Tests for label modes (return / triple-barrier) and confidence calibration."""

import numpy as np

from features.labels import future_return_labels, triple_barrier_labels
from models.calibration import (
    expected_calibration_error,
    fit_temperature,
    softmax,
    top_confidence_metrics,
)


# ---------------------------------------------------------------------------
# Labels
# ---------------------------------------------------------------------------

def test_future_return_labels_thresholds():
    close = np.array([100.0, 100.0, 103.0, 100.0, 100.0])
    d, m, c = future_return_labels(close, horizon=1, threshold=0.02)
    assert d[0] == 2          # 100 -> 100 = 0%
    assert d[1] == 0          # 100 -> 103 = +3% long
    assert d[2] == 1          # 103 -> 100 = -2.9% short
    assert d[3] == 2          # 0%
    assert len(d) == len(m) == len(c)


def test_triple_barrier_long_then_short():
    # 10 bars; at t=0 price rises over +0.5% in bar 2 -> long
    close = np.array([100.0, 100.2, 100.6, 100.1, 99.9, 99.4, 100.0, 100.0, 100.0, 100.0])
    high = close + 0.05
    low = close - 0.05
    d, m, _ = triple_barrier_labels(close, high, low, 0.005, 0.003, horizon=3)
    assert d[0] == 0
    assert m[0] == np.float32(0.005)
    # t=4: price falls through -0.3% within 3 bars -> short
    assert d[4] == 1
    assert m[4] == np.float32(0.003)


def test_triple_barrier_timeout_is_neutral():
    close = np.full(10, 100.0)
    high = close + 0.01
    low = close - 0.01
    d, m, _ = triple_barrier_labels(close, high, low, 0.005, 0.003, horizon=3)
    assert (d[:7] == 2).all()
    assert (m[:7] == 0).all()


def test_triple_barrier_ambiguous_bar_is_neutral():
    close = np.array([100.0, 100.0, 100.0, 100.0])
    high = np.array([100.0, 101.0, 100.0, 100.0])   # hits +1% in bar1
    low = np.array([100.0, 99.0, 100.0, 100.0])     # and -1% in same bar
    d, _, _ = triple_barrier_labels(close, high, low, 0.005, 0.003, horizon=3)
    assert d[0] == 2


# ---------------------------------------------------------------------------
# Calibration
# ---------------------------------------------------------------------------

def test_temperature_reduces_nll_on_overconfident_logits():
    rng = np.random.default_rng(0)
    n = 2000
    targets = rng.integers(0, 3, n)
    # sharp logits but random targets (~33% accuracy) -> overconfident model
    logits = rng.normal(0, 1, size=(n, 3)) * 5.0

    before = -np.mean(np.log(softmax(logits, 1.0)[np.arange(n), targets]))
    t = fit_temperature(logits, targets)
    after = -np.mean(np.log(softmax(logits, t)[np.arange(n), targets]))
    assert t > 1.0
    assert after < before


def test_ece_zero_for_perfectly_calibrated_one_hot():
    probs = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
    targets = np.array([0, 1])
    assert expected_calibration_error(probs, targets) < 1e-9


def test_top_confidence_metrics_selects_best_rows():
    preds = np.array([0, 0, 1, 1])
    targets = np.array([0, 1, 1, 1])
    conf = np.array([0.9, 0.8, 0.2, 0.1])
    out = top_confidence_metrics(preds, targets, conf, fractions=(0.5,))
    assert out["top50pct"]["accuracy"] == 0.5
    assert out["top50pct"]["signal_precision"] == 0.5
