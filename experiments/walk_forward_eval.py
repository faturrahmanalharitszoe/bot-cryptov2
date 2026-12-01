"""
Walk-forward evaluation: labels (return / triple-barrier), signal precision,
confidence calibration, and baselines.

For each label spec and each walk-forward fold (train -> val -> test, time
ordered):
    * train the model
    * fit a temperature on the validation logits
    * evaluate raw vs calibrated confidence:
        - macro-F1 / accuracy / per-class precision-recall
        - signal precision (precision among actionable predictions)
        - ECE (expected calibration error)
        - precision in the top-X% most confident predictions

Baselines on the same test windows: always-neutral, momentum.

Usage (local smoke):
    python experiments/walk_forward_eval.py --pairs BTC/USDT --epochs 1 \
        --train-days 10 --val-days 2 --test-days 3 --step-days 30 \
        --label-spec return:6:0.002 --label-spec triple:0.005:0.003:12
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from features.labels import make_labels as build_labels
from features.pipeline import FeaturePipeline, drop_unscaled_raw_features
from models.calibration import (
    expected_calibration_error,
    fit_temperature,
    softmax,
    top_confidence_metrics,
)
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
# Specs & metrics
# ---------------------------------------------------------------------------

def parse_label_spec(spec: str) -> dict:
    """Parse 'return:H:T' or 'triple:TP:SL:H' into a dict."""
    parts = spec.split(":")
    if parts[0] == "return" and len(parts) == 3:
        return {"mode": "return", "horizon_bars": int(parts[1]),
                "neutral_threshold": float(parts[2])}
    if parts[0] == "triple" and len(parts) == 4:
        return {"mode": "triple", "take_profit": float(parts[1]),
                "stop_loss": float(parts[2]), "horizon_bars": int(parts[3])}
    raise ValueError(f"invalid label spec: {spec}")


def classification_metrics(preds, targets) -> dict:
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
        per_class[name] = {"precision": precision, "recall": recall,
                           "f1": f1, "support": int((targets == c).sum())}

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
    close = np.asarray(close, dtype=np.float64)
    end_idx = np.asarray(end_idx, dtype=np.int64)
    past = close[np.clip(end_idx - lookback, 0, len(close) - 1)]
    ret = close[end_idx] / past - 1.0
    preds = np.full(len(end_idx), 2, dtype=np.int64)
    preds[ret > threshold] = 0
    preds[ret < -threshold] = 1
    return preds


def make_folds(t_min, t_max, train_days, val_days, test_days, step_days) -> list[dict]:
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
        folds.append({"train": (start, train_end), "val": (train_end, val_end),
                      "test": (val_end, test_end)})
        start = start + day * step_days
    return folds


# ---------------------------------------------------------------------------
# Data & model helpers
# ---------------------------------------------------------------------------

def load_windows(config, pairs, timeframes, input_window, stride):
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
        cols = [c for c in df.columns
                if c not in SKIP_COLS and df[c].dtype in (np.float64, np.int64, float, int)]
        X = np.nan_to_num(df[cols].values.astype(np.float32),
                          nan=0.0, posinf=0.0, neginf=0.0)
        timestamps = pd.to_datetime(df["timestamp"]).values
        windows = Predictor.create_sliding_windows(X, window_size=input_window)[::stride]
        end_idx = np.arange(input_window - 1, len(df))[::stride]
        per_pair.append({
            "symbol": symbol,
            "windows": windows,
            "end_idx": end_idx,
            "end_ts": pd.to_datetime(timestamps[end_idx]),
            "close": df["close"].values.astype(np.float64),
            "high": df["high"].values.astype(np.float64),
            "low": df["low"].values.astype(np.float64),
        })
        logger.info("%s: %d windows", symbol, len(windows))
    if not per_pair:
        raise SystemExit("no features built")
    return per_pair


def labels_for_pair(pair, spec, window, stride):
    d, m, c = build_labels(
        pair["close"], pair["high"], pair["low"], spec["mode"],
        spec["horizon_bars"],
        threshold=spec.get("neutral_threshold", 0.0),
        take_profit=spec.get("take_profit", 0.0),
        stop_loss=spec.get("stop_loss", 0.0),
    )
    return d[window - 1:][::stride], m[window - 1:][::stride], c[window - 1:][::stride]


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


def predict_logits(model, loader, device):
    import torch

    model.eval()
    logits, targets = [], []
    with torch.no_grad():
        for X, y_dir, _, _ in loader:
            logits.append(model(X.to(device))["direction_logits"].cpu().numpy())
            targets.append(y_dir.numpy())
    return np.concatenate(logits), np.concatenate(targets)


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------

def evaluate_spec(config, per_pair, spec, folds, args, scratch: Path) -> dict:
    labels = [labels_for_pair(p, spec, args.input_window, args.stride) for p in per_pair]

    fold_results = []
    for fi, fold in enumerate(folds, start=1):
        def idx_for(window):
            return [np.where((p["end_ts"] >= window[0]) & (p["end_ts"] < window[1]))[0]
                    for p in per_pair]

        tr_idx, va_idx, te_idx = idx_for(fold["train"]), idx_for(fold["val"]), idx_for(fold["test"])

        def gather(idx_list):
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
            return (np.concatenate(Xs), np.concatenate(ds),
                    np.concatenate(ms), np.concatenate(cs))

        train, val, test = gather(tr_idx), gather(va_idx), gather(te_idx)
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
        trainer.fit(
            make_loader(*train, batch_size=tcfg.batch_size,
                        sampler=balanced_sampler(train[1])),
            make_loader(*val, batch_size=tcfg.batch_size),
            save_path=str(scratch / f"wf_{spec['mode']}_{spec['horizon_bars']}_{fi}.pt"),
        )

        val_logits, val_targets = predict_logits(
            model, make_loader(*val, batch_size=tcfg.batch_size), trainer.device)
        temperature = fit_temperature(val_logits, val_targets)

        test_logits, test_targets = predict_logits(
            model, make_loader(*test, batch_size=tcfg.batch_size), trainer.device)
        preds = test_logits.argmax(axis=1)
        raw_probs = softmax(test_logits, 1.0)
        cal_probs = softmax(test_logits, temperature)

        metrics = classification_metrics(preds, test_targets)
        metrics["temperature"] = float(temperature)
        metrics["ece_raw"] = expected_calibration_error(raw_probs, test_targets)
        metrics["ece_cal"] = expected_calibration_error(cal_probs, test_targets)
        metrics["top_raw"] = top_confidence_metrics(preds, test_targets, raw_probs.max(axis=1))
        metrics["top_cal"] = top_confidence_metrics(preds, test_targets, cal_probs.max(axis=1))

        neutral_preds = np.full(len(test_targets), 2, dtype=np.int64)
        momentum_preds = np.concatenate([
            momentum_predictions(p["close"], p["end_idx"][te_idx[i]])
            for i, p in enumerate(per_pair) if len(te_idx[i]) > 0
        ])
        metrics["fold"] = fi
        metrics["test_start"] = str(fold["test"][0])
        metrics["test_end"] = str(fold["test"][1])
        metrics["train_samples"] = int(len(train[1]))
        metrics["baseline_neutral"] = classification_metrics(neutral_preds, test_targets)
        metrics["baseline_momentum"] = classification_metrics(momentum_preds, test_targets)
        fold_results.append(metrics)

        logger.info(
            "fold %d: F1=%.3f sig_prec=%.3f cov=%.2f | ECE %.3f->%.3f | "
            "top20 sig_prec %.3f->%.3f (T=%.2f)",
            fi, metrics["macro_f1"], metrics["signal_precision"], metrics["coverage"],
            metrics["ece_raw"], metrics["ece_cal"],
            metrics["top_raw"]["top20pct"]["signal_precision"],
            metrics["top_cal"]["top20pct"]["signal_precision"],
            temperature,
        )

    if not fold_results:
        return {"spec": spec, "folds": [], "error": "no complete folds"}

    def mean(key):
        return float(np.mean([r[key] for r in fold_results]))

    def mean_std(key):
        vals = [r[key] for r in fold_results]
        return {"mean": float(np.mean(vals)), "std": float(np.std(vals))}

    aggregate = {
        "macro_f1": mean_std("macro_f1"),
        "accuracy": mean_std("accuracy"),
        "signal_precision": mean_std("signal_precision"),
        "coverage": {"mean": mean("coverage")},
        "temperature": {"mean": mean("temperature")},
        "ece_raw": {"mean": mean("ece_raw")},
        "ece_cal": {"mean": mean("ece_cal")},
        "top20_signal_precision_raw": {
            "mean": float(np.mean([r["top_raw"]["top20pct"]["signal_precision"] for r in fold_results]))},
        "top20_signal_precision_cal": {
            "mean": float(np.mean([r["top_cal"]["top20pct"]["signal_precision"] for r in fold_results]))},
        "top10_signal_precision_cal": {
            "mean": float(np.mean([r["top_cal"]["top10pct"]["signal_precision"] for r in fold_results]))},
        "top30_signal_precision_cal": {
            "mean": float(np.mean([r["top_cal"]["top30pct"]["signal_precision"] for r in fold_results]))},
        "baseline_neutral_f1": {"mean": float(np.mean(
            [r["baseline_neutral"]["macro_f1"] for r in fold_results]))},
        "baseline_momentum_f1": {"mean": float(np.mean(
            [r["baseline_momentum"]["macro_f1"] for r in fold_results]))},
        "baseline_momentum_signal_precision": {"mean": float(np.mean(
            [r["baseline_momentum"]["signal_precision"] for r in fold_results]))},
    }
    return {"spec": spec, "folds": fold_results, "aggregate": aggregate}


def main(argv: list[str] | None = None) -> int:
    import logging
    logging.basicConfig(level=logging.INFO,
                        format="%(levelname)s %(name)s: %(message)s", force=True)

    parser = argparse.ArgumentParser(description="Walk-forward + calibration")
    parser.add_argument("--pairs", nargs="+", default=None)
    parser.add_argument("--label-spec", action="append", default=None,
                        help="return:H:T or triple:TP:SL:H (repeatable)")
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
    timeframes = config.feature_timeframes()
    args.input_window = int(config.model.get("input_window", 30))
    args.stride = max(1, args.stride)
    specs = ([parse_label_spec(s) for s in args.label_spec]
             if args.label_spec else [parse_label_spec("return:6:0.002"),
                                     parse_label_spec("triple:0.005:0.003:12")])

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
    logger.info("data %s -> %s | %d folds | %d specs", t_min, t_max, len(folds), len(specs))
    if not folds:
        raise SystemExit("no complete folds")

    results = []
    for spec in specs:
        logger.info("=== spec %s ===", spec)
        results.append(evaluate_spec(config, per_pair, spec, folds, args, scratch))

    report = {
        "generated_at": started.isoformat(),
        "pairs": pairs,
        "timeframes": timeframes,
        "features": int(per_pair[0]["windows"].shape[2]),
        "windows": int(sum(len(p["windows"]) for p in per_pair)),
        "input_window": args.input_window,
        "stride": args.stride,
        "epochs": args.epochs,
        "fold_config": {"train_days": args.train_days, "val_days": args.val_days,
                        "test_days": args.test_days, "step_days": args.step_days},
        "folds": [{"train": [str(f["train"][0]), str(f["train"][1])],
                   "val": [str(f["val"][0]), str(f["val"][1])],
                   "test": [str(f["test"][0]), str(f["test"][1])]} for f in folds],
        "results": results,
    }
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print("\nWALK-FORWARD (mean across folds)")
    print(f"{'SPEC':<24} {'F1':>6} {'SigPrec':>8} {'Cov':>5} {'ECEraw':>7} "
          f"{'ECEcal':>7} {'Top20raw':>9} {'Top20cal':>9} {'Top10cal':>9}")
    for r in results:
        a = r.get("aggregate")
        if not a:
            print(f"{str(r['spec']):<24} no complete folds")
            continue
        print(f"{str(r['spec']):<24} "
              f"{a['macro_f1']['mean']:>6.3f} "
              f"{a['signal_precision']['mean']:>8.3f} "
              f"{a['coverage']['mean']:>5.2f} "
              f"{a['ece_raw']['mean']:>7.3f} "
              f"{a['ece_cal']['mean']:>7.3f} "
              f"{a['top20_signal_precision_raw']['mean']:>9.3f} "
              f"{a['top20_signal_precision_cal']['mean']:>9.3f} "
              f"{a['top10_signal_precision_cal']['mean']:>9.3f}")
    print(f"\nreport: {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
