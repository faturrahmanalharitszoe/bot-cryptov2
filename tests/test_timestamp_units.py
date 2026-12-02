"""Timestamp dtype normalization across parquet loads and multi-TF merges."""

import pandas as pd

from features.multi_timeframe import MultiTimeframeFeatures
from storage.parquet_store import ParquetStore


def test_merge_handles_ms_and_ns_timestamps(tmp_path):
    base = pd.DataFrame({
        "timestamp": pd.to_datetime(
            ["2026-01-01 00:00", "2026-01-01 00:05", "2026-01-01 00:10"]
        ).astype("datetime64[ns]"),
        "close": [100.0, 101.0, 102.0],
        "f_base": [1.0, 2.0, 3.0],
    })
    # higher timeframe comes back as ms precision (older parquet/pandas)
    tf = pd.DataFrame({
        "timestamp": pd.to_datetime(
            ["2026-01-01 00:00", "2026-01-01 01:00"]
        ).astype("datetime64[ms]"),
        "f_1h": [10.0, 11.0],
    })

    merged = MultiTimeframeFeatures(base_timeframe="5m").merge(
        {"5m": base, "1h": tf}
    )
    assert not merged.empty
    assert merged["timestamp"].dtype == "datetime64[ns]"
    assert "1h_f_1h" in merged.columns


def test_parquet_store_loads_timestamps_as_ns(tmp_path):
    store = ParquetStore(base_dir=str(tmp_path / "data"))
    df = pd.DataFrame({
        "timestamp": pd.to_datetime(
            ["2026-01-01 00:00", "2026-01-01 00:05"]
        ),
        "open": [1.0, 2.0],
        "high": [1.0, 2.0],
        "low": [1.0, 2.0],
        "close": [1.0, 2.0],
        "volume": [10.0, 20.0],
    })
    store.save_ohlcv("BTC/USDT", "5m", df, append=False)
    loaded = store.load_ohlcv("BTC/USDT", "5m")
    assert loaded is not None
    assert loaded["timestamp"].dtype == "datetime64[ns]"
