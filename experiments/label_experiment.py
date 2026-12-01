"""
Label-design experiment: sweep direction labels (horizon, neutral threshold).

Features are computed ONCE per pair and reused for every variant, so the
experiment only varies the labels. Each variant trains a fresh model on the
same time-ordered split and reports:

    neutral share / actionable share  -> how balanced the labels are
    val macro-F1 (early-stopping metric)
    test macro-F1, accuracy
    majority-class baseline accuracy  -> the bar a model must beat
    per-class accuracy (long/short/neutral)

Usage (local CPU):
    python experiments/label_experiment.py --pairs BTC/USDT --epochs 2 --stride 8

Usage (Kaggle GPU kernel): see kaggle/experiment/
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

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

logger = get_logger("experiments.labels")

SKIP_COLS = {"timestamp", "open", "high", "low", "close", "volume"}

# (horizon_bars, neutral_threshold) — 5m bars
DEFAULT_VARIANTS = [
    (6, 0.002),    # 30 min, 0.2%
    (6, 0.003),    # 30 min, 0.3%
    (12, 0.003),   # 60 min, 0.3%
    (12, 0.005),   # 60 min, 0.5%
    (24, 0.005),   # 120 min, 0.5%
    (12, 0.008),   # 60 min, 0.8% (status quo / baseline v2)
]


def load_features(config, pairs, timeframes, input_window, stride):
    """Compute feature windows once; return (X, [(symbol, windows, close), ...])."""
    store = ParquetStore(config.storage.get("data_dir", "data"))
    pipeline = FeaturePipeline(
        parquet_store=store,
        base_timeframe=config.trading.get("base_timeframe", "5m"),
    )

    per_pair = []
    for symbol in pairs:
        logger.info("computing features: %s", symbol)
        df = pipeline.compute(symbol, timeframes)
        if df is None or df.empty:
            logger.warning("no features for %s — skipping", symbol)
            continue

        # Same feature selection as training/inference: normalized columns only.
        df = drop_unscaled_raw_features(df)

        feature_cols = [
            c for c in df.columns
            if c not in SKIP_COLS and df[c].dtype in (np.float64, np.int64, float, int)
        ]
        # Explicit inf→0 (np.nan_to_num default posinf is huge and overflows
        # float32, which poisons the loss with NaN on GPU).
        X = np.nan_to_num(
            df[feature_cols].values.astype(np.float32),
            nan=0.0, posinf=0.0, neginf=0.0,
        )
        close = df["close"].values.astype(np.float64)
        bad_close = int((close <= 0).sum())
        if bad_close:
            logger.warning("  %s: %d non-positive close values", symbol, bad_close)
        windows = Predictor.create_sliding_windows(X, window_size=input_window)[::stride]
        per_pair.append((symbol, windows, close))
        logger.info("  %s: %d windows", symbol, len(windows))

    if not per_pair:
        raise SystemExit("no features built — run scrape first")

    X = np.concatenate([p[1] for p in per_pair], axis=0)
    logger.info("total: %d windows, %d features", X.shape[0], X.shape[2])
    return X, per_pair


def make_labels(close, horizon, threshold, window, stride):
    """Direction/magnitude/confidence labels aligned to window ends."""
    future = np.full(len(close), np.nan, dtype=np.float64)
    future[:-horizon] = close[horizon:] / close[:-horizon] - 1.0

    direction = np.full(len(close), 2, dtype=np.int64)      # neutral
    direction[future > threshold] = 0                       # long
    direction[future < -threshold] = 1                      # short

    # inf→0 explicitly: a single inf in the magnitude target turns the whole
    # MSE loss (and then the weights) into NaN.
    magnitude = np.nan_to_num(
        np.abs(future), nan=0.0, posinf=0.0, neginf=0.0,
    ).astype(np.float32)
    confidence = np.full(len(close), 0.5, dtype=np.float32)

    # window i covers rows [i, i+window-1] → label sits at row i+window-1
    return (
        direction[window - 1:][::stride],
        magnitude[window - 1:][::stride],
        confidence[window - 1:][::stride],
    )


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


def run_variant(config, X, per_pair, horizon, threshold, epochs,
                input_window, stride, ckpt_path):
    dirs, mags, confs = [], [], []
    for symbol, windows, close in per_pair:
        d, m, c = make_labels(close, horizon, threshold, input_window, stride)
        if len(d) != len(windows):
            raise RuntimeError(
                f"label/window mismatch for {symbol}: {len(d)} vs {len(windows)}"
            )
        dirs.append(d)
        mags.append(m)
        confs.append(c)

    y_dir = np.concatenate(dirs)
    y_mag = np.concatenate(mags)
    y_conf = np.concatenate(confs)

    model_cfg = dict(config.model)
    train_cfg = dict(model_cfg.get("training", {}))
    train_cfg.update({
        "epochs": epochs,
        "early_stopping_patience": max(3, min(6, epochs // 4)),
    })
    tcfg = TrainerConfig.from_config_dict({**model_cfg, "training": train_cfg})

    trainer = Trainer(model=build_model(config, X.shape[2]), config=tcfg)
    train_loader, val_loader, test_loader = Trainer.prepare_datasets(
        features=X,
        direction_labels=y_dir,
        magnitude_labels=y_mag,
        confidence_labels=y_conf,
        val_split=tcfg.validation_split,
        test_split=tcfg.test_split,
        batch_size=tcfg.batch_size,
        use_weighted_sampler=tcfg.use_weighted_sampler,
    )

    fit = trainer.fit(train_loader, val_loader, save_path=str(ckpt_path))
    test = trainer.evaluate(test_loader)
    fit_dict = asdict(fit)

    n_test = max(1, int(len(y_dir) * tcfg.test_split))
    counts = np.bincount(y_dir[-n_test:], minlength=3)
    total = int(counts.sum())

    return {
        "horizon_bars": int(horizon),
        "neutral_threshold": float(threshold),
        "class_counts": {
            "long": int(counts[0]),
            "short": int(counts[1]),
            "neutral": int(counts[2]),
        },
        "neutral_share": float(counts[2] / total),
        "actionable_share": float((counts[0] + counts[1]) / total),
        "val_macro_f1": float(fit_dict["best_macro_f1"]),
        "best_epoch": int(fit_dict["best_epoch"]),
        "epochs_trained": int(fit_dict["epochs_trained"]),
        "test_macro_f1": float(test.get("test_macro_f1", 0.0)),
        "test_accuracy": float(test.get("test_accuracy", 0.0)),
        "majority_baseline_acc": float(counts.max() / total),
        "long_acc": float(test.get("long_acc", 0.0)),
        "short_acc": float(test.get("short_acc", 0.0)),
        "neutral_acc": float(test.get("neutral_acc", 0.0)),
    }


def debug_checks(config, X, per_pair, input_window, stride):
    """Print data/label stats and run one CUDA forward+backward batch."""
    import torch
    from models.trainer import MultiTaskLoss

    puts = lambda *a: print(*a, flush=True)  # noqa: E731

    version_file = PROJECT_ROOT / "VERSION"
    if version_file.exists():
        puts("bundle VERSION:", version_file.read_text().strip())

    puts("X shape=%s nan=%d inf=%d max=%.3f" % (
        X.shape, int(np.isnan(X).sum()), int(np.isinf(X).sum()),
        float(np.nanmax(X)),
    ))
    col_max = X.max(axis=(0, 1))
    top = np.argsort(col_max)[-5:][::-1]
    puts("top feature maxima:", [(int(i), float(col_max[i])) for i in top])

    dirs, mags = [], []
    for symbol, windows, close in per_pair:
        d, m, _ = make_labels(close, 12, 0.008, input_window, stride)
        dirs.append(d)
        mags.append(m)
    y_dir = np.concatenate(dirs)
    y_mag = np.concatenate(mags)
    puts("labels n=%d dir_counts=%s mag_max=%.6f mag_nan=%d mag_inf=%d" % (
        len(y_dir), np.bincount(y_dir, minlength=3).tolist(),
        float(np.nanmax(y_mag)),
        int(np.isnan(y_mag).sum()), int(np.isinf(y_mag).sum()),
    ))

    device = "cuda" if torch.cuda.is_available() else "cpu"
    puts("device=%s", device)
    model = build_model(config, X.shape[2]).to(device)
    idx = np.arange(256)

    xb = torch.from_numpy(X[idx].copy()).float().to(device)
    yb = torch.from_numpy(y_dir[idx].copy()).long().to(device)
    mb = torch.from_numpy(y_mag[idx].copy()).float().unsqueeze(1).to(device)
    cb = torch.full((256, 1), 0.5, dtype=torch.float32, device=device)

    out = model(xb)
    logits = out["direction_logits"]
    puts("logits nan=%s max_abs=%.3f" % (
        bool(torch.isnan(logits).any()),
        float(logits.detach().abs().max()),
    ))

    criterion = MultiTaskLoss(
        direction_weight=1.0, magnitude_weight=0.5, confidence_weight=0.3,
        label_smoothing=0.1, focal_loss_gamma=2.0,
    )
    losses = criterion(out, {"direction": yb, "magnitude": mb, "confidence": cb})
    puts("losses:", {k: float(v) for k, v in losses.items()})
    losses["total_loss"].backward()
    grad_sum = sum(
        float(p.grad.detach().norm())
        for p in model.parameters() if p.grad is not None
    )
    nan_grads = sum(
        1 for p in model.parameters()
        if p.grad is not None and torch.isnan(p.grad).any()
    )
    puts("grad_norm_sum=%.6f nan_grad_tensors=%d" % (grad_sum, nan_grads))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Label-design sweep")
    parser.add_argument("--pairs", nargs="+", default=None)
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--stride", type=int, default=2)
    parser.add_argument("--variant", nargs=2, type=float, action="append",
                        default=None, metavar=("HORIZON", "THRESHOLD"))
    parser.add_argument("--debug", action="store_true",
                        help="Data/label stats + one CUDA forward/backward batch")
    parser.add_argument("--out", default="data/experiments/label_experiment.json")
    args = parser.parse_args(argv)

    config = get_config()
    pairs = args.pairs or config.trading.get("pairs", [])
    timeframes = config.trading.get("timeframes", ["5m", "15m"])
    input_window = int(config.model.get("input_window", 30))
    stride = max(1, args.stride)
    variants = ([(int(h), float(t)) for h, t in args.variant]
                if args.variant else DEFAULT_VARIANTS)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    scratch = out.parent / "ckpt"
    scratch.mkdir(parents=True, exist_ok=True)

    try:
        import torch
        device = "cuda" if torch.cuda.is_available() else "cpu"
    except Exception:
        device = "unknown"
    logger.info("device=%s pairs=%d variants=%d epochs=%d stride=%d",
                device, len(pairs), len(variants), args.epochs, stride)

    started = datetime.now(timezone.utc)
    X, per_pair = load_features(config, pairs, timeframes, input_window, stride)

    if args.debug:
        debug_checks(config, X, per_pair, input_window, stride)
        return 0

    results = []
    for i, (horizon, threshold) in enumerate(variants, start=1):
        logger.info("=== variant %d/%d: horizon=%d threshold=%.4f ===",
                    i, len(variants), horizon, threshold)
        r = run_variant(
            config, X, per_pair, horizon, threshold, args.epochs,
            input_window, stride,
            scratch / f"variant_{horizon}_{threshold:.4f}.pt",
        )
        results.append(r)
        print(json.dumps(r), flush=True)

    report = {
        "generated_at": started.isoformat(),
        "device": device,
        "pairs": pairs,
        "timeframes": timeframes,
        "windows": int(X.shape[0]),
        "features": int(X.shape[2]),
        "input_window": input_window,
        "stride": stride,
        "epochs": args.epochs,
        "variants": results,
    }
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print("\nLABEL SWEEP (test split)")
    print(f"{'H':>3} {'T':>6} {'neutral%':>9} {'action%':>8} {'valF1':>7} "
          f"{'testF1':>7} {'acc':>7} {'majority':>8}")
    for r in results:
        print(
            f"{r['horizon_bars']:>3} {r['neutral_threshold']:>6.4f} "
            f"{100 * r['neutral_share']:>8.1f}% {100 * r['actionable_share']:>7.1f}% "
            f"{r['val_macro_f1']:>7.4f} {r['test_macro_f1']:>7.4f} "
            f"{r['test_accuracy']:>7.4f} {r['majority_baseline_acc']:>8.4f}"
        )
    print(f"\nreport: {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
