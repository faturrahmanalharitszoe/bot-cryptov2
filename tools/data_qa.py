"""
Data QA — coverage, gaps, duplicates, and invalid bars for stored OHLCV.

Gate (Fase 1 roadmap):
    - coverage >= 95% of expected bars per pair/timeframe
    - no gap longer than 3 consecutive missing bars
    - no duplicate timestamps
    - no invalid OHLC rows (high<low, close outside range, non-positive prices)

Usage:
    python tools/data_qa.py                 # gate + report
    python tools/data_qa.py --no-fail       # report only
    python tools/data_qa.py --json-out data/qa_report.json
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Optional

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from storage.config import get_config
from storage.parquet_store import ParquetStore
from monitoring.logger import get_logger

logger = get_logger("tools.data_qa")

# Bars per timeframe → milliseconds per bar
INTERVAL_MS = {
    "1m": 60_000,
    "3m": 180_000,
    "5m": 300_000,
    "15m": 900_000,
    "30m": 1_800_000,
    "1h": 3_600_000,
    "2h": 7_200_000,
    "4h": 14_400_000,
    "6h": 21_600_000,
    "8h": 28_800_000,
    "12h": 43_200_000,
    "1d": 86_400_000,
}

MIN_COVERAGE_PCT = 95.0
MAX_CONSECUTIVE_GAP_BARS = 3
MIN_SPAN_PCT = 95.0  # actual data span vs requested lookback (catches truncation)
EXTREME_RETURN_THRESHOLD = 0.15  # |return| > 15% is flagged (report only)

KNOWN_GAPS_PATH = PROJECT_ROOT / "data" / "known_gaps.json"


def load_known_gaps(path: Optional[str | Path] = None) -> list[dict[str, Any]]:
    """Load documented source-outage windows (see data/known_gaps.json)."""
    p = Path(path) if path else KNOWN_GAPS_PATH
    if not p.exists():
        return []
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
        return list(data.get("gaps", []))
    except Exception as e:
        logger.warning("Could not read known gaps file %s: %s", p, e)
        return []


def _gap_is_known(gap: dict[str, Any], symbol: str, timeframe: str,
                  known_gaps: list[dict[str, Any]]) -> Optional[dict[str, Any]]:
    """Return the matching known-gap entry when the whole gap is documented."""
    gap_start = pd.Timestamp(gap["start"])
    gap_end = pd.Timestamp(gap["end"])
    for entry in known_gaps:
        if entry.get("timeframe") != timeframe:
            continue
        pair = entry.get("pair", "*")
        if pair not in ("*", symbol):
            continue
        if (pd.Timestamp(entry["start"]) <= gap_start
                and gap_end <= pd.Timestamp(entry["end"])):
            return entry
    return None



def analyze_ohlcv(
    df: pd.DataFrame,
    timeframe: str,
    known_gaps: Optional[list[dict[str, Any]]] = None,
    symbol: str = "",
    expected_days: Optional[float] = None,
) -> dict[str, Any]:
    """Compute QA metrics for one OHLCV DataFrame.

    Expected columns: timestamp, open, high, low, close, volume.
    The function never raises on bad data — problems land in the metrics.

    Gaps that are fully contained in a documented outage window
    (`data/known_gaps.json`) are reported separately and do NOT fail the gate;
    every other gap > MAX_CONSECUTIVE_GAP_BARS does.
    """
    interval_ms = INTERVAL_MS.get(timeframe)
    metrics: dict[str, Any] = {
        "rows": 0,
        "start": None,
        "end": None,
        "expected_bars": 0,
        "coverage_pct": 0.0,
        "duplicate_timestamps": 0,
        "missing_bars": 0,
        "gap_count": 0,
        "max_consecutive_gap_bars": 0,
        "unknown_gap_count": 0,
        "unknown_missing_bars": 0,
        "unknown_max_consecutive_gap_bars": 0,
        "known_gaps_applied": [],
        "invalid_price_rows": 0,
        "negative_volume_rows": 0,
        "null_rows": 0,
        "extreme_return_rows": 0,
    }

    if df is None or df.empty or interval_ms is None:
        metrics["passed"] = False
        return metrics

    df = df.copy()
    if "timestamp" not in df.columns:
        metrics["passed"] = False
        return metrics

    ts = pd.to_datetime(df["timestamp"], errors="coerce")
    metrics["rows"] = int(len(df))
    metrics["duplicate_timestamps"] = int(ts.duplicated().sum())

    valid_ts = ts.dropna().sort_values().unique()
    if len(valid_ts) == 0:
        metrics["passed"] = False
        return metrics

    start = pd.Timestamp(valid_ts[0])
    end = pd.Timestamp(valid_ts[-1])
    metrics["start"] = str(start)
    metrics["end"] = str(end)

    interval = pd.Timedelta(milliseconds=interval_ms)
    expected = int(round((end - start) / interval)) + 1
    metrics["expected_bars"] = max(expected, 0)

    # Actual span vs the requested lookback (catches silent truncation when a
    # shorter-history source such as yfinance is used).
    span_days = ((end - start) + interval).total_seconds() / 86_400
    metrics["span_days"] = round(span_days, 2)
    if expected_days is not None and expected_days > 0:
        metrics["expected_days"] = float(expected_days)
        metrics["span_pct"] = round(100.0 * span_days / expected_days, 2)
    else:
        metrics["expected_days"] = None
        metrics["span_pct"] = None

    unique_bars = len(valid_ts)
    metrics["coverage_pct"] = round(
        min(100.0, 100.0 * unique_bars / max(expected, 1)), 2
    )

    diffs_ms = (pd.Series(valid_ts).diff().dropna() / pd.Timedelta(milliseconds=1))
    gap_bars = (diffs_ms / interval_ms - 1).round().astype(int)

    gaps: list[dict[str, Any]] = []
    for idx, bars in gap_bars.items():
        if bars <= 0:
            continue
        prev_ts = pd.Timestamp(valid_ts[idx - 1])
        next_ts = pd.Timestamp(valid_ts[idx])
        gaps.append({
            "start": str(prev_ts + interval),
            "end": str(next_ts - interval),
            "bars": int(bars),
            "prev": str(prev_ts),
            "next": str(next_ts),
        })

    metrics["gap_count"] = int(len(gaps))
    metrics["missing_bars"] = int(sum(g["bars"] for g in gaps))
    metrics["max_consecutive_gap_bars"] = max((g["bars"] for g in gaps), default=0)

    # Split documented source outages from real holes in the data.
    known: list[dict[str, Any]] = []
    unknown: list[dict[str, Any]] = []
    for gap in gaps:
        match = _gap_is_known(gap, symbol, timeframe, known_gaps or [])
        if match is not None:
            known.append({**gap, "reason": match.get("reason", "")})
        else:
            unknown.append(gap)

    metrics["known_gaps_applied"] = known
    metrics["unknown_gap_count"] = int(len(unknown))
    metrics["unknown_missing_bars"] = int(sum(g["bars"] for g in unknown))
    metrics["unknown_max_consecutive_gap_bars"] = max(
        (g["bars"] for g in unknown), default=0
    )

    # Price integrity
    for col in ("open", "high", "low", "close", "volume"):
        if col not in df.columns:
            metrics["passed"] = False
            return metrics

    o, h, l, c = (pd.to_numeric(df[k], errors="coerce")
                  for k in ("open", "high", "low", "close"))
    v = pd.to_numeric(df["volume"], errors="coerce")

    invalid = (
        h.isna() | l.isna() | o.isna() | c.isna()
        | (h < l) | (c > h) | (c < l)
        | (o <= 0) | (h <= 0) | (l <= 0) | (c <= 0)
    )
    metrics["invalid_price_rows"] = int(invalid.sum())
    metrics["negative_volume_rows"] = int((v < 0).sum())
    metrics["null_rows"] = int(df[["open", "high", "low", "close", "volume"]]
                               .isna().any(axis=1).sum())

    # Outlier returns (report-only, not a gate)
    returns = c.pct_change().replace([float("inf"), float("-inf")], float("nan"))
    metrics["extreme_return_rows"] = int(
        (returns.abs() > EXTREME_RETURN_THRESHOLD).fillna(False).sum()
    )

    span_ok = (
        metrics["span_pct"] is None
        or metrics["span_pct"] >= MIN_SPAN_PCT
    )
    metrics["passed"] = bool(
        metrics["rows"] > 0
        and metrics["coverage_pct"] >= MIN_COVERAGE_PCT
        and metrics["unknown_max_consecutive_gap_bars"] <= MAX_CONSECUTIVE_GAP_BARS
        and metrics["duplicate_timestamps"] == 0
        and metrics["invalid_price_rows"] == 0
        and metrics["negative_volume_rows"] == 0
        and span_ok
    )
    return metrics


def run_qa(
    config=None,
    pairs: Optional[Iterable[str]] = None,
    timeframes: Optional[Iterable[str]] = None,
    store: Optional[ParquetStore] = None,
    known_gaps_path: Optional[str | Path] = None,
    use_known_gaps: bool = True,
) -> tuple[dict[str, Any], bool]:
    """Analyze every configured pair/timeframe. Returns (report, all_passed)."""
    config = config or get_config()
    store = store or ParquetStore(config.storage.get("data_dir", "data"))
    known_gaps = load_known_gaps(known_gaps_path) if use_known_gaps else []

    pairs = list(pairs or config.trading.get("pairs", []))
    tfs = list(timeframes or [
        *config.trading.get("timeframes", []),
        *config.trading.get("context_timeframes", []),
    ])
    tfs = list(dict.fromkeys(tfs))

    ohlcv_cfg = config.scraping.get("ohlcv", {}) or {}
    default_days = float(ohlcv_cfg.get("history_days", 55))
    days_by_tf = ohlcv_cfg.get("history_days_by_timeframe", {}) or {}

    results: list[dict[str, Any]] = []
    for symbol in pairs:
        safe = symbol.replace("/", "_").replace(":", "_")
        for tf in tfs:
            path = store.base_dir / "ohlcv" / safe / f"{tf}.parquet"
            entry: dict[str, Any] = {
                "pair": symbol,
                "timeframe": tf,
                "path": str(path),
                "exists": path.exists(),
            }
            if not path.exists():
                entry["passed"] = False
                entry["error"] = "file missing"
                results.append(entry)
                continue

            df = pd.read_parquet(path, engine="pyarrow")
            expected_days = float(days_by_tf.get(tf, default_days))
            entry.update(analyze_ohlcv(
                df, tf, known_gaps=known_gaps, symbol=symbol,
                expected_days=expected_days,
            ))
            results.append(entry)

    report = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "gate": {
            "min_coverage_pct": MIN_COVERAGE_PCT,
            "max_consecutive_gap_bars": MAX_CONSECUTIVE_GAP_BARS,
            "min_span_pct": MIN_SPAN_PCT,
            "known_gaps_file": str(known_gaps_path or KNOWN_GAPS_PATH),
            "known_gap_windows": len(known_gaps),
        },
        "results": results,
        "all_passed": all(r.get("passed", False) for r in results) and bool(results),
    }
    return report, bool(report["all_passed"])


def format_report(report: dict[str, Any]) -> str:
    """Plain-text table (ASCII only — safe on Windows consoles)."""
    gate = report["gate"]
    lines = [
        "DATA QA REPORT",
        f"gate: coverage >= {gate['min_coverage_pct']}%, "
        f"unknown max gap <= {gate['max_consecutive_gap_bars']} bars, "
        f"span >= {gate.get('min_span_pct', MIN_SPAN_PCT)}% of requested days, "
        "no duplicates, no invalid bars",
        f"known gaps allowed: {gate['known_gap_windows']} window(s) "
        f"from {gate['known_gaps_file']}",
        "",
        f"{'PAIR':<12} {'TF':<4} {'ROWS':>7} {'COV%':>7} {'SPAN%':>7} {'GAPS':>5} "
        f"{'MAXGAP':>7} {'KNOWN':>5} {'DUP':>4} {'INVALID':>8} {'STATUS':<8}",
    ]
    for r in report["results"]:
        if not r.get("exists", False):
            lines.append(f"{r['pair']:<12} {r['timeframe']:<4} {'-':>7} {'-':>7} "
                         f"{'-':>7} {'-':>5} {'-':>7} {'-':>5} {'-':>4} {'-':>8} MISSING")
            continue
        span = r.get("span_pct")
        span_s = f"{span:.2f}" if span is not None else "-"
        lines.append(
            f"{r['pair']:<12} {r['timeframe']:<4} {r['rows']:>7} "
            f"{r['coverage_pct']:>7.2f} {span_s:>7} {r['gap_count']:>5} "
            f"{r['unknown_max_consecutive_gap_bars']:>7} "
            f"{len(r.get('known_gaps_applied', [])):>5} "
            f"{r['duplicate_timestamps']:>4} "
            f"{r['invalid_price_rows']:>8} "
            f"{'PASS' if r['passed'] else 'FAIL':<8}"
        )

    total = len(report["results"])
    passed = sum(1 for r in report["results"] if r.get("passed"))
    lines.append("")
    lines.append(f"{passed}/{total} pair-timeframe combinations passed")
    return "\n".join(lines)


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Data QA for stored OHLCV")
    parser.add_argument("--config", default=None, help="Path to config.yaml")
    parser.add_argument("--json-out", default="data/qa_report.json")
    parser.add_argument("--pairs", nargs="+", default=None)
    parser.add_argument("--timeframes", nargs="+", default=None)
    parser.add_argument("--known-gaps", default=str(KNOWN_GAPS_PATH),
                        help="Documented outage windows JSON")
    parser.add_argument("--no-known-gaps", action="store_true",
                        help="Ignore the known-gap allowlist (strict mode)")
    parser.add_argument("--no-fail", action="store_true",
                        help="Always exit 0 (report only)")
    args = parser.parse_args(argv)

    config = get_config(config_path=args.config)
    report, all_passed = run_qa(
        config,
        pairs=args.pairs,
        timeframes=args.timeframes,
        known_gaps_path=args.known_gaps,
        use_known_gaps=not args.no_known_gaps,
    )

    print(format_report(report))

    out_path = Path(args.json_out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nJSON report: {out_path}")

    if all_passed:
        return 0
    return 0 if args.no_fail else 1


if __name__ == "__main__":
    sys.exit(main())
