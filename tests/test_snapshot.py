"""
Tests for the data snapshot (reproducibility manifest).
"""

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd

from storage.parquet_store import ParquetStore
from storage.snapshot import create_snapshot


def _make_ohlcv(n=10):
    ts = [pd.Timestamp("2026-11-01") + pd.Timedelta(minutes=5 * i) for i in range(n)]
    close = 100.0 + np.arange(n) * 0.1
    return pd.DataFrame({
        "timestamp": ts,
        "open": close - 0.05,
        "high": close + 0.1,
        "low": close - 0.1,
        "close": close,
        "volume": np.full(n, 1000.0),
    })


def _config(pairs, timeframes, context=None):
    return SimpleNamespace(trading={
        "pairs": pairs,
        "timeframes": timeframes,
        "context_timeframes": context or [],
    })


def test_snapshot_writes_config_and_manifest(tmp_path):
    store = ParquetStore(base_dir=str(tmp_path / "data"))
    store.save_ohlcv("BTC/USDT", "5m", _make_ohlcv(), append=False)
    store.save_ohlcv("BTC/USDT", "1h", _make_ohlcv(), append=False)

    cfg = _config(["BTC/USDT"], ["5m"], ["1h"])
    dest = create_snapshot(cfg, store, dest_root=tmp_path / "snapshots", label="train")

    assert dest.exists()
    assert (dest / "config.yaml").exists()

    manifest = json.loads((dest / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["label"] == "train"
    assert manifest["pairs"] == ["BTC/USDT"]
    assert manifest["timeframes"] == ["5m"]
    assert manifest["context_timeframes"] == ["1h"]

    by_tf = {f["timeframe"]: f for f in manifest["files"]}
    assert set(by_tf) == {"5m", "1h"}
    assert by_tf["5m"]["rows"] == 10
    assert by_tf["5m"]["sha256"]
    assert by_tf["5m"]["path"].endswith("ohlcv/BTC_USDT/5m.parquet")
    assert by_tf["5m"]["start"] < by_tf["5m"]["end"]


def test_snapshot_handles_missing_files(tmp_path):
    """Missing pairs/timeframes must not crash the snapshot."""
    store = ParquetStore(base_dir=str(tmp_path / "data"))
    cfg = _config(["BTC/USDT"], ["5m"], ["4h"])
    dest = create_snapshot(cfg, store, dest_root=tmp_path / "snapshots")
    manifest = json.loads((dest / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["files"] == []


def test_store_features_path_is_inside_base_dir(tmp_path):
    """Features live under <base>/features, not <base>/../features."""
    store = ParquetStore(base_dir=str(tmp_path / "data"))
    store.save_features("BTC/USDT", "5m", _make_ohlcv())
    assert (tmp_path / "data" / "features" / "technical" / "BTC_USDT" / "5m.parquet").exists()
    loaded = store.load_features("BTC/USDT", "5m")
    assert loaded is not None
    assert len(loaded) == 10
