"""Tests for walk-forward helpers: metrics, momentum baseline, fold splitting."""

import numpy as np
import pandas as pd

from experiments.walk_forward_eval import (
    classification_metrics,
    make_folds,
    momentum_predictions,
)


class TestClassificationMetrics:
    def test_known_predictions(self):
        preds = [0, 0, 1, 2]
        targets = [0, 1, 1, 2]
        m = classification_metrics(preds, targets)
        assert m["n"] == 4
        assert m["accuracy"] == 0.75
        # actionable predictions: indices 0,1,2 -> correct at 0 and 2
        assert m["coverage"] == 0.75
        assert m["signal_precision"] == 2 / 3
        assert m["per_class"]["long"]["precision"] == 0.5
        assert m["per_class"]["long"]["recall"] == 1.0
        assert m["per_class"]["short"]["precision"] == 1.0
        assert m["per_class"]["short"]["recall"] == 0.5
        assert m["per_class"]["neutral"]["precision"] == 1.0

    def test_all_neutral_baseline(self):
        targets = [2, 2, 0]
        m = classification_metrics([2, 2, 2], targets)
        assert m["coverage"] == 0.0
        assert m["signal_precision"] == 0.0
        assert m["accuracy"] == 2 / 3
        # macro F1 = f1_neutral/3, f1_neutral = 2*P*R/(P+R), P=2/3, R=1
        expected = (2 * (2 / 3) * 1.0 / (2 / 3 + 1.0)) / 3
        assert abs(m["macro_f1"] - expected) < 1e-9

    def test_empty(self):
        m = classification_metrics([], [])
        assert m["n"] == 0
        assert m["accuracy"] == 0.0


class TestMomentum:
    def test_up_down(self):
        close = np.array([100, 101, 102, 103, 102, 101])
        end_idx = np.array([1, 2, 3, 4, 5])
        preds = momentum_predictions(close, end_idx, lookback=1, threshold=0.0)
        assert preds[0] == 0   # 101 > 100
        assert preds[1] == 0
        assert preds[3] == 1   # 102 < 103
        assert preds[4] == 1

    def test_threshold_creates_neutral(self):
        close = np.array([100, 100.1, 100.2])
        end_idx = np.array([1, 2])
        preds = momentum_predictions(close, end_idx, lookback=1, threshold=0.01)
        assert (preds == 2).all()


class TestMakeFolds:
    def test_fold_count_and_bounds(self):
        t_min = pd.Timestamp("2026-01-01")
        t_max = t_min + pd.Timedelta(days=120)
        folds = make_folds(t_min, t_max, 45, 7, 15, 15)
        assert len(folds) == 4
        first, last = folds[0], folds[-1]
        assert first["train"][0] == t_min
        assert last["test"][1] <= t_max
        # test window starts right after val window
        assert first["test"][0] == first["val"][1]

    def test_no_fold_when_data_too_short(self):
        t_min = pd.Timestamp("2026-01-01")
        folds = make_folds(t_min, t_min + pd.Timedelta(days=10), 45, 7, 15, 15)
        assert folds == []
