"""
Data Snapshot — freeze the exact data + config used for a training run.

A snapshot is a folder under data/snapshots/<UTC timestamp>[-label]/ that
contains:

    config.yaml     — copy of the config that produced the run
    manifest.json   — per-file stats (rows, date range, bytes, sha256),
                      git commit, python version, pairs/timeframes

This makes a trained checkpoint reproducible: the same data (verified by
hash) and the same config can be replayed later.

Usage:
    from storage.snapshot import create_snapshot
    path = create_snapshot(config, store, label="train")
"""

from __future__ import annotations

import hashlib
import json
import shutil
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Optional

import pandas as pd

from monitoring.logger import get_logger

logger = get_logger("storage.snapshot")

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def _sha256(path: Path) -> str:
    """Hash a file in chunks (safe for large parquet files)."""
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _git_commit() -> Optional[str]:
    """Return the current git commit, or None when not in a git checkout."""
    try:
        out = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=PROJECT_ROOT,
            capture_output=True,
            text=True,
            timeout=5,
        )
        return out.stdout.strip() or None
    except Exception:
        return None


def _file_entry(path: Path, store_root: Path,
                symbol: str, timeframe: Optional[str]) -> dict[str, Any]:
    """Build a manifest entry for one parquet file."""
    df = pd.read_parquet(path, columns=["timestamp"])
    ts = pd.to_datetime(df["timestamp"])
    return {
        "path": str(path.relative_to(store_root)).replace("\\", "/"),
        "symbol": symbol,
        "timeframe": timeframe,
        "rows": int(len(df)),
        "start": str(ts.min()),
        "end": str(ts.max()),
        "bytes": int(path.stat().st_size),
        "sha256": _sha256(path),
    }


def _iter_data_files(store, symbols: Iterable[str],
                     timeframes: Iterable[str]) -> Iterable[tuple]:
    """Yield (path, symbol, timeframe) for OHLCV + per-symbol orderbook files."""
    for symbol in symbols:
        safe = symbol.replace("/", "_").replace(":", "_")
        for tf in timeframes:
            p = store.base_dir / "ohlcv" / safe / f"{tf}.parquet"
            if p.exists():
                yield p, symbol, tf
        ob = store.base_dir / "orderbook" / f"{safe}.parquet"
        if ob.exists():
            yield ob, symbol, None


def create_snapshot(
    config,
    store,
    dest_root: Optional[str | Path] = None,
    label: Optional[str] = None,
) -> Path:
    """Write a data snapshot folder and return its path.

    Args:
        config: Config instance (needs the `.trading` dict).
        store: ParquetStore whose `base_dir` holds the data files.
        dest_root: Parent directory for snapshots (default: data/snapshots).
        label: Optional suffix, e.g. "train".
    """
    now = datetime.now(timezone.utc)
    name = now.strftime("%Y%m%d-%H%M%S")
    if label:
        name = f"{name}-{label}"

    dest = Path(dest_root) if dest_root else (PROJECT_ROOT / "data" / "snapshots")
    dest = dest / name
    dest.mkdir(parents=True, exist_ok=True)

    # 1. Freeze the config that produced this run
    config_src = PROJECT_ROOT / "config.yaml"
    if config_src.exists():
        shutil.copy2(config_src, dest / "config.yaml")

    # 2. Manifest of every stored data file
    pairs = list(config.trading.get("pairs", []))
    timeframes = list(config.trading.get("timeframes", []))
    context_timeframes = list(config.trading.get("context_timeframes", []))
    all_tfs = list(dict.fromkeys([*timeframes, *context_timeframes]))

    files: list[dict[str, Any]] = []
    for path, symbol, tf in _iter_data_files(store, pairs, all_tfs):
        try:
            files.append(_file_entry(path, store.base_dir, symbol, tf))
        except Exception as e:  # pragma: no cover - corrupt parquet edge case
            logger.warning("Snapshot: skipping unreadable file %s (%s)", path, e)

    manifest = {
        "created_at": now.isoformat(),
        "label": label,
        "git_commit": _git_commit(),
        "python": sys.version.split()[0],
        "pairs": pairs,
        "timeframes": timeframes,
        "context_timeframes": context_timeframes,
        "files": files,
    }
    (dest / "manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )

    logger.info("Snapshot written: %s (%d data files)", dest, len(files))
    return dest
