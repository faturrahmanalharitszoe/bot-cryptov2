"""
One-off maintenance: merge legacy data/raw/{ohlcv,orderbook} into the
canonical data/ tree (data/ohlcv, data/orderbook).

Historical runs used ParquetStore() with its old default base_dir="data/raw",
while main.py used base_dir="data" — producing two copies of the same data.
This script merges both (dedup by timestamp), verifies the canonical tree is
a superset of every legacy file, and only then removes the legacy folders.

Usage:
    python tools/migrate_data_tree.py            # dry run
    python tools/migrate_data_tree.py --apply    # merge + delete legacy
"""

from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


def _merge_parquet(src: Path, dest: Path) -> tuple[int, int]:
    """Merge src into dest (dedup by timestamp, keep last). Returns (before, after)."""
    new = pd.read_parquet(src)
    if "timestamp" in new.columns:
        new["timestamp"] = pd.to_datetime(new["timestamp"])

    if dest.exists():
        old = pd.read_parquet(dest)
        if "timestamp" in old.columns:
            old["timestamp"] = pd.to_datetime(old["timestamp"])
        before = len(old)
        combined = pd.concat([old, new], ignore_index=True)
        if "timestamp" in combined.columns:
            combined = combined.drop_duplicates(subset=["timestamp"], keep="last")
            combined = combined.sort_values("timestamp").reset_index(drop=True)
        dest.parent.mkdir(parents=True, exist_ok=True)
        combined.to_parquet(dest, engine="pyarrow", compression="snappy", index=False)
        return before, len(combined)

    dest.parent.mkdir(parents=True, exist_ok=True)
    new.to_parquet(dest, engine="pyarrow", compression="snappy", index=False)
    return 0, len(new)


def _superset(dest: Path, src: Path) -> bool:
    """True when every timestamp in src exists in dest."""
    a = pd.read_parquet(src, columns=["timestamp"])
    b = pd.read_parquet(dest, columns=["timestamp"])
    return set(pd.to_datetime(a["timestamp"])) <= set(pd.to_datetime(b["timestamp"]))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", default=str(PROJECT_ROOT / "data"))
    parser.add_argument("--apply", action="store_true",
                        help="Merge and delete legacy folders (default: dry run)")
    args = parser.parse_args()

    data = Path(args.data_dir)
    legacy = data / "raw"
    merged = 0

    # ---- OHLCV: data/raw/ohlcv/<SYM>/<tf>.parquet → data/ohlcv/<SYM>/<tf>.parquet
    for src in sorted((legacy / "ohlcv").glob("*/*.parquet")):
        rel = src.relative_to(legacy / "ohlcv")
        dest = data / "ohlcv" / rel
        if args.apply:
            before, after = _merge_parquet(src, dest)
        else:
            before, after = (len(pd.read_parquet(dest)) if dest.exists() else 0), -1
        merged += 1
        print(f"[ohlcv] {rel}: existing={before} -> {after if args.apply else '?'}")

    # ---- Orderbook: data/raw/orderbook/<SYM>.parquet → data/orderbook/<SYM>.parquet
    for src in sorted((legacy / "orderbook").glob("*.parquet")):
        dest = data / "orderbook" / src.name
        if args.apply:
            before, after = _merge_parquet(src, dest)
        else:
            before, after = (len(pd.read_parquet(dest)) if dest.exists() else 0), -1
        merged += 1
        print(f"[orderbook] {src.name}: existing={before} -> {after if args.apply else '?'}")

    print(f"\n{merged} files {'merged' if args.apply else 'would be merged'}")

    if not args.apply:
        print("Dry run - re-run with --apply to merge and delete legacy folders.")
        return 0

    # ---- Verify canonical is a superset of every legacy file before deleting
    failures = []
    for src in sorted((legacy / "ohlcv").glob("*/*.parquet")):
        dest = data / "ohlcv" / src.relative_to(legacy / "ohlcv")
        if not _superset(dest, src):
            failures.append(str(src))
    for src in sorted((legacy / "orderbook").glob("*.parquet")):
        dest = data / "orderbook" / src.name
        if not _superset(dest, src):
            failures.append(str(src))

    if failures:
        print("\nABORT: canonical tree is missing rows from:")
        for f in failures:
            print("  " + f)
        return 1

    for folder in (legacy / "ohlcv", legacy / "orderbook"):
        if folder.exists():
            shutil.rmtree(folder)
            print(f"Removed legacy folder: {folder}")

    print("Migration complete - single data tree under data/ohlcv, data/orderbook.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
