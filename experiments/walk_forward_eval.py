"""
Walk-forward evaluation + signal precision + momentum baseline (Fase 2 gate).

For each candidate label config (horizon, threshold) and each walk-forward fold:
    train -> validate -> test (time-ordered, no shuffle across folds)
and report:
    macro-F1, accuracy, per-class precision/recall
    signal precision  (precision among actionable / non-neutral predictions)
    coverage          (fraction of actionable predictions)

Baselines evaluated on the same test windows:
    always-neutral, momentum (past k-bar return > threshold)

Usage (local):
    python experiments/walk_forward_eval.py --pairs BTC/USDT --epochs 2 \
        --train-days 10 --val-days 2 --test-days 3 --step-days 3
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from features.pipeline import FeaturePipeline, drop_unscaled_raw_features
from models.ensemble import EnsembleModel
from models.predictor import Predictor
from models.trainer import Trainer, TrainerConfig
from monitoring.logger import get_logger
from storage.config import get_config
from storage.parquet_store import ParquetStore

logger = get_logger("experiments.walk_forward")

SKIP_COLS = {"timestamp", "open", "high", "low", "close", "volume"}
CLASSES = ("long", "short", "neutral")


# ---------------------------------------------------------------------------
# Metrics (pure functions — unit tested)
# ---------------------------------------------------------------------------

def classification_metrics(preds, targets) -> dict:
    """Accuracy, macro-F1, per-class precision/recall, signal precision, coverage."""
    preds = np.asarray(preds, dtype=np.int64)
    targets = np.asarray(targets, dtype=np.int64)
    n = len(preds)

    per_class = {}
    f1s = []
    for c, name in enumerate(CLASSES):
        tp = float(((preds == c) & (targets == c)).sum())
        fp = float(((preds == c) & (targets != c)).sum())
        fn = float(((preds != c) & (targets == c)).sum())
        precision = tp / (tp + fp) if (tp + fp) else 0.0
        recall = tp / (tp + fn) if (tp + fn) else 0.0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
        f1s.append(f1)
        per_class[name] = {
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "support": int((targets == c).sum()),
        }

    actionable = preds != 2
    n_actionable = int(actionable.sum())
    signal_precision = (
        float(((preds == targets) & actionable).sum()) / n_actionable
        if n_actionable else 0.0
    )
    return {
        "n": int(n),
        "accuracy": float((preds == targets).mean()) if n else 0.0,
        "macro_f1": float(np.mean(f1s)),
        "per_class": per_class,
        "coverage": float(n_actionable / n) if n else 0.0,
        "signal_precision": signal_precision,
    }


def momentum_predictions(close, end_idx, lookback=12, threshold=0.0) -> np.ndarray:
    """Direction from the past `lookback`-bar return (0=long,1=short,2=neutral)."""
    close = np.asarray(close, dtype=np.float64)
    end_idx = np.asarray(end_idx, dtype=np.int64)
    past = close[np.clip(end_idx - lookback, 0, len(close) - 1)]
    ret = close[end_idx] / past - 1.0
    preds = np.full(len(end_idx), 2, dtype=np.int64)
    preds[ret > threshold] = 0
    preds[ret < -threshold] = 1
    return preds


def make_folds(
    t_min: pd.Timestamp,
    t_max: pd.Timestamp,
    train_days: float,
    val_days: float,
    test_days: float,
    step_days: float,
) -> list[dict]:
    """Rolling time folds; only folds whose test window fits in the data."""
    day = pd.Timedelta(days=1)
    folds = []
    start = pd.Timestamp(t_min)
    t_max = pd.Timestamp(t_max)
    while True:
        train_end = start + day * train_days
        val_end = train_end + day * val_days
        test_end = val_end + day * test_days
        if test_end > t_max:
            break
        folds.append({
            "train": (start, train_end),
            "val": (train_end, val_end),
            "test": (val_end, test_end),
        })
        start = start + day * step_days
    return folds


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------

def load_windows(config, pairs, timeframes, input_window, stride):
    """Compute windows once per pair; keep end timestamps, close and end indices."""
    store = ParquetStore(config.storage.get("data_dir", "data"))
    pipeline = FeaturePipeline(
        parquet_store=store,
        base_timeframe=config.trading.get("base_timeframe", "5m"),
    )

    per_pair = []
    for symbol in pairs:
        df = pipeline.compute(symbol, timeframes)
        if df is None or df.empty:
            continue
        df = drop_unscaled_raw_features(df)

        cols = [
            c for c in df.columns
            if c not in SKIP_COLS and df[c].dtype in (np.float64, np.int64, float, int)
        ]
        X = np.nan_to_num(
            df[cols].values.astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0,
        )
        timestamps = pd.to_datetime(df["timestamp"]).values
        close = df["close"].values.astype(np.float64)

        windows = Predictor.create_sliding_windows(X, window_size=input_window)[::stride]
        end_idx = np.arange(input_window - 1, len(close))[::stride]

        per_pair.append({
            "symbol": symbol,
            "windows": windows,
            "end_idx": end_idx,
            "end_ts": pd.to_datetime(timestamps[end_idx]),
            "close": close,
        })
        logger.info("%s: %d windows", symbol, len(windows))

    if not per_pair:
        raise SystemExit("no features built")
    return per_pair


def make_labels(close, horizon, threshold, window, stride):
    future = np.full(len(close), np.nan, dtype=np.float64)
    future[:-horizon] = close[horizon:] / close[:-horizon] - 1.0
    direction = np.full(len(close), 2, dtype=np.int64)
    direction[future > threshold] = 0
    direction[future < -threshold] = 1
    magnitude = np.nan_to_num(
        np.abs(future), nan=0.0, posinf=0.0, neginf=0.0,
    ).astype(np.float32)
    confidence = np.full(len(close), 0.5, dtype=np.float32)
    return (
        direction[window - 1:][::stride],
        magnitude[window - 1:][::stride],
        confidence[window - 1:][::stride],
    )


# ---------------------------------------------------------------------------
# Model helpers
# ---------------------------------------------------------------------------

def build_model(config, in_features):
    m = config.model
    return EnsembleModel(
        in_features=in_features,
        cnn_filters=m.get("cnn", {}).get("filters"),
        cnn_kernel_sizes=m.get("cnn", {}).get("kernel_sizes"),
        lstm_hidden=m.get("lstm", {}).get("hidden_size", 128),
        lstm_layers=m.get("lstm", {}).get("num_layers", 2),
        lstm_bidirectional=m.get("lstm", {}).get("bidirectional", True),
        lstm_attention=m.get("lstm", {}).get("attention", True),
        transformer_d_model=m.get("transformer", {}).get("d_model", 128),
        transformer_nhead=m.get("transformer", {}).get("nhead", 8),
        transformer_layers=m.get("transformer", {}).get("num_layers", 4),
        transformer_ff_dim=m.get("transformer", {}).get("dim_feedforward", 256),
        dropout=m.get("cnn", {}).get("dropout", 0.3),
        transformer_dropout=m.get("transformer", {}).get("dropout", 0.1),
    )


def balanced_sampler(y_dir, n_classes=3):
    import torch
    from torch.utils.data import WeightedRandomSampler

    counts = np.bincount(y_dir, minlength=n_classes).astype(float)
    counts = np.where(counts == 0, 1, counts)
    weights = torch.tensor(
        [len(y_dir) / (n_classes * counts[label]) for label in y_dir],
        dtype=torch.float32,
    )
    return WeightedRandomSampler(weights, num_samples=len(y_dir), replacement=True)


def make_loader(X, y_dir, y_mag, y_conf, batch_size, sampler=None):
    import torch
    from torch.utils.data import DataLoader, TensorDataset

    ds = TensorDataset(
        torch.from_numpy(np.ascontiguousarray(X)),
        torch.from_numpy(np.ascontiguousarray(y_dir)),
        torch.from_numpy(np.ascontiguousarray(y_mag)).unsqueeze(1),
        torch.from_numpy(np.ascontiguousarray(y_conf)).unsqueeze(1),
    )
    pin = torch.cuda.is_available()
    kwargs = dict(batch_size=batch_size, num_workers=0, pin_memory=pin)
    if sampler is not None:
        return DataLoader(ds, sampler=sampler, **kwargs)
    return DataLoader(ds, shuffle=False, **kwargs)


def predict_loader(model, loader, device):
    import torch

    model.eval()
    preds, targets = [], []
    with torch.no_grad():
        for X, y_dir, _, _ in loader:
            logits = model(X.to(device))["direction_logits"]
            preds.append(logits.argmax(dim=1).cpu().numpy())
            targets.append(y_dir.numpy())
    return np.concatenate(preds), np.concatenate(targets)


def concat_slice(per_pair, key, mask):
    return np.concatenate([p[key][mask(p)] for p in per_pair])


# ---------------------------------------------------------------------------
# Main evaluation
# ---------------------------------------------------------------------------

def evaluate_candidate(config, per_pair, horizon, threshold, folds, args,
                       scratch: Path) -> dict:
    labels = []
    for pair in per_pair:
        d, m, c = make_labels(pair["close"], horizon, threshold,
                              args.input_window, args.stride)
        labels.append((d, m, c))

    fold_results = []
    for fi, fold in enumerate(folds, start=1):
        def idx_for(window):
            return [
                np.where((p["end_ts"] >= window[0]) & (p["end_ts"] < window[1]))[0]
                for p in per_pair
            ]

        tr_idx = idx_for(fold["train"])
        va_idx = idx_for(fold["val"])
        te_idx = idx_for(fold["test"])

        def gather(idx_list, which):
            Xs, ds, ms, cs = [], [], [], []
            for p, (d, m, c), idx in zip(per_pair, labels, idx_list):
                if len(idx) == 0:
                    continue
                Xs.append(p["windows"][idx])
                ds.append(d[idx])
                ms.append(m[idx])
                cs.append(c[idx])
            if not Xs:
                return None
            return (
                np.concatenate(Xs), np.concatenate(ds),
                np.concatenate(ms), np.concatenate(cs),
            )

        train = gather(tr_idx, "train")
        val = gather(va_idx, "val")
        test = gather(te_idx, "test")
        if train is None or val is None or test is None:
            continue
        if min(len(train[1]), len(val[1]), len(test[1])) < 100:
            continue

        model_cfg = dict(config.model)
        train_cfg = dict(model_cfg.get("training", {}))
        train_cfg.update({"epochs": args.epochs,
                          "early_stopping_patience": max(3, min(6, args.epochs // 3))})
        tcfg = TrainerConfig.from_config_dict({**model_cfg, "training": train_cfg})

        model = build_model(config, train[0].shape[2])
        trainer = Trainer(model=model, config=tcfg)
        train_loader = make_loader(*train, batch_size=tcfg.batch_size,
                                   sampler=balanced_sampler(train[1]))
        val_loader = make_loader(*val, batch_size=tcfg.batch_size)
        test_loader = make_loader(*test, batch_size=tcfg.batch_size)

        trainer.fit(train_loader, val_loader,
                    save_path=str(scratch / f"wf_{horizon}_{threshold}_{fi}.pt"))

        preds, targets = predict_loader(model, test_loader, trainer.device)
        metrics = classification_metrics(preds, targets)

        # Baselines on the same windows
        neutral_preds = np.full(len(targets), 2, dtype=np.int64)
        momentum_k = np.concatenate([
            momentum_predictions(p["close"], p["end_idx"][te_idx[i]])
            for i, p in enumerate(per_pair) if len(te_idx[i]) > 0
        ]) if len(targets) else np.array([], dtype=np.int64)

        metrics["fold"] = fi
        metrics["test_start"] = str(fold["test"][0])
        metrics["test_end"] = str(fold["test"][1])
        metrics["train_samples"] = int(len(train[1]))
        metrics["baseline_neutral"] = classification_metrics(neutral_preds, targets)
        metrics["baseline_momentum"] = classification_metrics(momentum_k, targets)
        fold_results.append(metrics)

        logger.info(
            "fold %d: F1=%.3f acc=%.3f signal_precision=%.3f coverage=%.2f "
            "(neutral F1=%.3f momentum F1=%.3f)",
            fi, metrics["macro_f1"], metrics["accuracy"],
            metrics["signal_precision"], metrics["coverage"],
            metrics["baseline_neutral"]["macro_f1"],
            metrics["baseline_momentum"]["macro_f1"],
        )

    if not fold_results:
        return {"horizon_bars": horizon, "neutral_threshold": threshold,
                "folds": [], "error": "no complete folds"}

    def agg(key):
        vals = [r["macro_f1"] if key == "macro_f1" else r[key] for r in fold_results]
        return {"mean": float(np.mean(vals)), "std": float(np.std(vals)), "n": len(vals)}

    aggregate = {
        "macro_f1": agg("macro_f1"),
        "accuracy": agg("accuracy"),
        "signal_precision": agg("signal_precision"),
        "coverage": agg("coverage"),
        "baseline_neutral_f1": {
            "mean": float(np.mean([r["baseline_neutral"]["macro_f1"] for r in fold_results])),
        },
        "baseline_momentum_f1": {
            "mean": float(np.mean([r["baseline_momentum"]["macro_f1"] for r in fold_results])),
        },
        "baseline_momentum_signal_precision": {
            "mean": float(np.mean([r["baseline_momentum"]["signal_precision"] for r in fold_results])),
        },
    }
    return {
        "horizon_bars": horizon,
        "neutral_threshold": threshold,
        "folds": fold_results,
        "aggregate": aggregate,
    }


def main(argv: list[str] | None = None) -> int:
    import logging
    logging.basicConfig(level=logging.INFO,
                        format="%(levelname)s %(name)s: %(message)s", force=True)

    parser = argparse.ArgumentParser(description="Walk-forward + signal precision")
    parser.add_argument("--pairs", nargs="+", default=None)
    parser.add_argument("--candidate", nargs=2, type=float, action="append",
                        default=None, metavar=("HORIZON", "THRESHOLD"))
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--stride", type=int, default=2)
    parser.add_argument("--train-days", type=float, default=45)
    parser.add_argument("--val-days", type=float, default=7)
    parser.add_argument("--test-days", type=float, default=15)
    parser.add_argument("--step-days", type=float, default=15)
    parser.add_argument("--out", default="data/experiments/walk_forward.json")
    args = parser.parse_args(argv)

    config = get_config()
    pairs = args.pairs or config.trading.get("pairs", [])
    timeframes = config.trading.get("timeframes", ["5m", "15m"])
    args.input_window = int(config.model.get("input_window", 30))
    args.stride = max(1, args.stride)

    candidates = ([(int(h), float(t)) for h, t in args.candidate]
                  if args.candidate
                  else [(24, 0.005), (6, 0.002), (12, 0.008)])

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    scratch = out.parent / "ckpt_wf"
    scratch.mkdir(parents=True, exist_ok=True)

    started = datetime.now(timezone.utc)
    per_pair = load_windows(config, pairs, timeframes, args.input_window, args.stride)

    t_min = min(p["end_ts"].min() for p in per_pair)
    t_max = max(p["end_ts"].max() for p in per_pair)
    folds = make_folds(t_min, t_max, args.train_days, args.val_days,
                       args.test_days, args.step_days)
    logger.info("data %s -> %s | %d folds", t_min, t_max, len(folds))
    if not folds:
        raise SystemExit("no complete folds — reduce train/val/test days")

    results = []
    for horizon, threshold in candidates:
        logger.info("=== candidate H=%d T=%.4f ===", horizon, threshold)
        results.append(evaluate_candidate(
            config, per_pair, horizon, threshold, folds, args, scratch,
        ))

    report = {
        "generated_at": started.isoformat(),
        "pairs": pairs,
        "timeframes": timeframes,
        "windows": int(sum(len(p["windows"]) for p in per_pair)),
        "features": int(per_pair[0]["windows"].shape[2]),
        "input_window": args.input_window,
        "stride": args.stride,
        "epochs": args.epochs,
        "fold_config": {
            "train_days": args.train_days, "val_days": args.val_days,
            "test_days": args.test_days, "step_days": args.step_days,
        },
        "folds": [{"train": [str(f["train"][0]), str(f["train"][1])],
                   "val": [str(f["val"][0]), str(f["val"][1])],
                   "test": [str(f["test"][0]), str(f["test"][1])]} for f in folds],
        "candidates": results,
    }
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print("\nWALK-FORWARD (mean +/- std across folds, test windows)")
    print(f"{'H':>3} {'T':>6} {'F1':>12} {'signal_prec':>12} {'coverage':>10} "
          f"{'momF1':>8} {'neutralF1':>10}")
    for r in results:
        a = r.get("aggregate")
        if not a:
            print(f"{r['horizon_bars']:>3} {r['neutral_threshold']:>6.4f} "
                  f"{'no complete folds':>12}")
            continue
        print(f"{r['horizon_bars']:>3} {r['neutral_threshold']:>6.4f} "
              f"{a['macro_f1']['mean']:>6.3f}+/-{a['macro_f1']['std']:.3f} "
              f"{a['signal_precision']['mean']:>6.3f}+/-{a['signal_precision']['std']:.3f} "
              f"{a['coverage']['mean']:>9.2f} "
              f"{a['baseline_momentum_f1']['mean']:>8.3f} "
              f"{a['baseline_neutral_f1']['mean']:>10.3f}")
    print(f"\nreport: {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
