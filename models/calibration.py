"""
Post-hoc confidence calibration and signal-quality metrics.

The model's confidence head is not calibrated (avg confidence for correct and
incorrect predictions are nearly identical). Instead of trusting it, we
calibrate the direction probabilities with temperature scaling on the
validation split, then use max(calibrated prob) as the confidence for
signal filtering.

Functions are numpy-only so they are cheap to run in walk-forward folds.
"""

from __future__ import annotations

import numpy as np


def softmax(logits: np.ndarray, temperature: float = 1.0) -> np.ndarray:
    z = np.asarray(logits, dtype=np.float64) / max(temperature, 1e-6)
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def nll(probs: np.ndarray, targets: np.ndarray) -> float:
    p = probs[np.arange(len(targets)), targets]
    return float(-np.mean(np.log(np.clip(p, 1e-12, 1.0))))


def fit_temperature(
    logits: np.ndarray,
    targets: np.ndarray,
    grid: np.ndarray | None = None,
) -> float:
    """Grid-search temperature minimising NLL on a validation split."""
    if len(targets) == 0:
        return 1.0
    grid = grid if grid is not None else np.linspace(0.5, 5.0, 91)
    best_t, best_nll = 1.0, float("inf")
    for t in grid:
        value = nll(softmax(logits, t), targets)
        if value < best_nll:
            best_t, best_nll = float(t), value
    return best_t


def expected_calibration_error(
    probs: np.ndarray,
    targets: np.ndarray,
    n_bins: int = 10,
) -> float:
    """ECE using max probability as confidence."""
    conf = probs.max(axis=1)
    pred = probs.argmax(axis=1)
    correct = pred == targets
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for i in range(n_bins):
        mask = (conf > edges[i]) & (conf <= edges[i + 1])
        if mask.sum() == 0:
            continue
        ece += (mask.sum() / len(conf)) * abs(correct[mask].mean() - conf[mask].mean())
    return float(ece)


def top_confidence_metrics(
    preds: np.ndarray,
    targets: np.ndarray,
    confidence: np.ndarray,
    fractions=(0.05, 0.10, 0.20, 0.30),
) -> dict:
    """Metrics for the top-X% most confident predictions.

    signal_precision = among actionable (non-neutral) predictions in the
    selected subset, how many are correct.
    """
    preds = np.asarray(preds)
    targets = np.asarray(targets)
    confidence = np.asarray(confidence)
    order = np.argsort(confidence)[::-1]
    n = len(confidence)
    out = {}
    for f in fractions:
        k = max(1, int(n * f))
        idx = order[:k]
        actionable = preds[idx] != 2
        acc = float((preds[idx] == targets[idx]).mean()) if k else 0.0
        sig_prec = (
            float((preds[idx] == targets[idx])[actionable].mean())
            if actionable.sum() else 0.0
        )
        out[f"top{int(f * 100)}pct"] = {
            "accuracy": acc,
            "signal_precision": sig_prec,
            "actionable_share": float(actionable.mean()),
        }
    return out
