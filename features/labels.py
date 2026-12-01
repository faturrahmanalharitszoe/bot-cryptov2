"""
Label construction for training and experiments.

Two modes:
    return: direction from the sign of the forward return over `horizon` bars
            (neutral if |return| <= threshold).
    triple: triple-barrier (Lopez de Prado) — first barrier hit within
            `horizon` bars decides the direction:
                close[t] * (1 + tp) touched first -> long
                close[t] * (1 - sl) touched first -> short
                neither within horizon            -> neutral (timeout)
            Barriers are tested against intrabar high/low, matching how TP/SL
            actually trigger.

All functions return (direction, magnitude, confidence) aligned to the input
rows. Direction: 0=long, 1=short, 2=neutral.
"""

from __future__ import annotations

import numpy as np


def future_return_labels(close: np.ndarray, horizon: int, threshold: float):
    close = np.asarray(close, dtype=np.float64)
    future = np.full(len(close), np.nan, dtype=np.float64)
    future[:-horizon] = close[horizon:] / close[:-horizon] - 1.0

    direction = np.full(len(close), 2, dtype=np.int64)
    direction[future > threshold] = 0
    direction[future < -threshold] = 1

    magnitude = np.nan_to_num(
        np.abs(future), nan=0.0, posinf=0.0, neginf=0.0,
    ).astype(np.float32)
    confidence = np.full(len(close), 0.5, dtype=np.float32)
    return direction, magnitude, confidence


def triple_barrier_labels(
    close: np.ndarray,
    high: np.ndarray,
    low: np.ndarray,
    take_profit: float,
    stop_loss: float,
    horizon: int,
):
    close = np.asarray(close, dtype=np.float64)
    high = np.asarray(high, dtype=np.float64)
    low = np.asarray(low, dtype=np.float64)
    n = len(close)

    direction = np.full(n, 2, dtype=np.int64)
    magnitude = np.zeros(n, dtype=np.float32)
    confidence = np.full(n, 0.5, dtype=np.float32)

    never = 10 ** 9
    for i in range(n - horizon):
        upper = close[i] * (1.0 + take_profit)
        lower = close[i] * (1.0 - stop_loss)
        h = high[i + 1: i + horizon + 1]
        l = low[i + 1: i + horizon + 1]

        hit_up = h >= upper
        hit_dn = l <= lower
        idx_up = int(np.argmax(hit_up)) if hit_up.any() else never
        idx_dn = int(np.argmax(hit_dn)) if hit_dn.any() else never

        if idx_up < idx_dn:
            direction[i] = 0
            magnitude[i] = take_profit
        elif idx_dn < idx_up:
            direction[i] = 1
            magnitude[i] = stop_loss
        # equal index (both in the same bar) or no hit -> neutral

    return direction, magnitude, confidence


def make_labels(
    close,
    high,
    low,
    mode: str,
    horizon: int,
    threshold: float = 0.0,
    take_profit: float = 0.0,
    stop_loss: float = 0.0,
):
    """Dispatch to the requested label mode."""
    if mode == "triple":
        return triple_barrier_labels(close, high, low, take_profit, stop_loss, horizon)
    return future_return_labels(close, horizon, threshold)
