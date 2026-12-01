"""
Class balance for triple-barrier configurations (no training).

Loads the configured pairs' 5m OHLCV and counts long/short/neutral labels for
several TP/SL/horizon combinations. Use to pick balanced barriers before a
walk-forward run.

Usage:
    python experiments/barrier_balance.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from features.labels import triple_barrier_labels
from storage.config import get_config
from storage.parquet_store import ParquetStore

VARIANTS = [
    (0.005, 0.003, 12),   # current asymmetric
    (0.003, 0.003, 12),
    (0.004, 0.004, 12),
    (0.005, 0.005, 12),
    (0.003, 0.002, 12),
    (0.004, 0.003, 12),
]


def main() -> int:
    config = get_config()
    store = ParquetStore(config.storage.get("data_dir", "data"))
    pairs = config.trading.get("pairs", [])

    data = {}
    for symbol in pairs:
        safe = symbol.replace("/", "_")
        path = store.base_dir / "ohlcv" / safe / "5m.parquet"
        if not path.exists():
            continue
        df = pd.read_parquet(path)
        data[symbol] = (
            df["close"].values.astype(np.float64),
            df["high"].values.astype(np.float64),
            df["low"].values.astype(np.float64),
        )

    print(f"{'TP/SL/H':<16} {'long%':>7} {'short%':>7} {'neutral%':>9} {'L/S':>6}")
    for tp, sl, horizon in VARIANTS:
        counts = np.zeros(3, dtype=np.int64)
        for close, high, low in data.values():
            d, _, _ = triple_barrier_labels(close, high, low, tp, sl, horizon)
            counts += np.bincount(d, minlength=3)
        total = counts.sum()
        ratio = counts[0] / max(counts[1], 1)
        print(
            f"{tp:.3f}/{sl:.3f}/{horizon:<3} "
            f"{100 * counts[0] / total:>6.1f}% {100 * counts[1] / total:>6.1f}% "
            f"{100 * counts[2] / total:>8.1f}% {ratio:>6.2f}"
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
