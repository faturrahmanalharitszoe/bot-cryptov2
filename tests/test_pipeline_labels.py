"""
Regression tests for training label alignment (compute_for_training).

The label horizon comes from config (model.labels.horizon_bars); these tests
guard against the None-horizon crash that froze the Kaggle run.
"""

from datetime import datetime, timedelta

import numpy as np
import pandas as pd

from features.pipeline import FeaturePipeline
from storage.parquet_store import ParquetStore


def _ohlcv(n: int, tf_minutes: int) -> pd.DataFrame:
    rng = np.random.default_rng(0)
    ts = [datetime(2026, 1, 1) + timedelta(minutes=tf_minutes * i) for i in range(n)]
    close = 100.0 + np.cumsum(rng.normal(0, 0.2, n))
    return pd.DataFrame({
        "timestamp": ts,
        "open": close - 0.05,
        "high": close + 0.2,
        "low": close - 0.2,
        "close": close,
        "volume": np.full(n, 1000.0),
    })


def _pipeline(tmp_path) -> FeaturePipeline:
    store = ParquetStore(base_dir=str(tmp_path / "data"))
    store.save_ohlcv("BTC/USDT", "5m", _ohlcv(240, 5), append=False)
    store.save_ohlcv("BTC/USDT", "15m", _ohlcv(80, 15), append=False)
    return FeaturePipeline(parquet_store=store, base_timeframe="5m")


def test_compute_for_training_uses_config_horizon(tmp_path):
    pipeline = _pipeline(tmp_path)
    features, direction, magnitude, confidence = pipeline.compute_for_training(
        "BTC/USDT", ["5m", "15m"],
    )
    assert len(features) > 0
    # Labels must align 1:1 with rows after the horizon tail is dropped
    assert len(features) == len(direction) == len(magnitude) == len(confidence)
    assert set(direction.unique()).issubset({0, 1, 2})


def test_compute_for_training_explicit_horizon(tmp_path):
    pipeline = _pipeline(tmp_path)
    features, direction, _, _ = pipeline.compute_for_training(
        "BTC/USDT", ["5m", "15m"], prediction_horizon=3,
    )
    assert len(features) == len(direction)
    assert len(features) > 0


def test_training_features_are_normalized_only(tmp_path):
    """Raw features with a `_norm` twin must be dropped (train/serve skew)."""
    pipeline = _pipeline(tmp_path)
    features, *_ = pipeline.compute_for_training("BTC/USDT", ["5m", "15m"])
    cols = set(features.columns)
    raw_dupes = [c for c in cols if f"{c}_norm" in cols]
    assert raw_dupes == []
