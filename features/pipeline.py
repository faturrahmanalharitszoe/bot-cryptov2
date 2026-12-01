"""
Feature Pipeline — Orchestrates all feature engineering.

Coordinates:
1. Technical indicators from OHLCV data
2. Sentiment features from sentiment DB
3. Orderbook features from orderbook snapshots
4. Multi-timeframe merging
5. Cross-timeframe features
6. Normalization and scaling
"""

import pandas as pd
import numpy as np
from typing import Dict, List, Optional, Tuple
from pathlib import Path

from features.technical import TechnicalFeatures
from features.sentiment_features import SentimentFeatures
from features.orderbook_features import OrderbookFeatures
from features.multi_timeframe import MultiTimeframeFeatures
from storage.config import get_config
from storage.parquet_store import ParquetStore
from storage.sqlite_store import SQLiteStore
from monitoring.logger import get_logger

logger = get_logger("features.pipeline")


def drop_unscaled_raw_features(df: pd.DataFrame) -> pd.DataFrame:
    """Drop raw features that have a `_norm` twin (single source of truth).

    Training, backtest prediction, and experiments must all feed the model
    the same columns. Raw features can be huge (OBV/VWAP ~1e9) and either
    explode gradients on CUDA (NaN loss) or silently mismatch what Predictor
    feeds at inference time.
    """
    cols_to_drop = [c.replace("_norm", "") for c in df.columns if c.endswith("_norm")]
    return df.drop(columns=cols_to_drop, errors="ignore")


class FeaturePipeline:
    """
    Full feature engineering pipeline.
    
    Takes raw OHLCV + orderbook + sentiment data and produces
    a normalized feature matrix ready for model input.
    """

    def __init__(
        self,
        parquet_store: Optional[ParquetStore] = None,
        sqlite_store: Optional[SQLiteStore] = None,
        base_timeframe: str = "5m",
        timeframes: Optional[List[str]] = None,
    ):
        self.parquet = parquet_store or ParquetStore()
        self.sqlite = sqlite_store or SQLiteStore()
        self.base_timeframe = base_timeframe
        self.timeframes = timeframes or ["5m", "15m"]

        # Label definition comes from config.yaml (model.labels) — single source
        # of truth shared by training, backtest, and evaluation.
        _cfg = get_config()
        labels_cfg = _cfg.model.get("labels", {}) if hasattr(_cfg, "model") else {}
        self.label_horizon: int = int(labels_cfg.get("horizon_bars", 12))
        self.label_threshold: float = float(labels_cfg.get("neutral_threshold", 0.008))
        self.label_mode: str = str(labels_cfg.get("mode", "return"))
        triple_cfg = labels_cfg.get("triple", {}) or {}
        self.triple_take_profit: float = float(triple_cfg.get("take_profit", 0.005))
        self.triple_stop_loss: float = float(triple_cfg.get("stop_loss", 0.003))
        self.triple_horizon: int = int(triple_cfg.get("horizon_bars", self.label_horizon))

        self.technical = TechnicalFeatures()
        self.sentiment = SentimentFeatures(self.sqlite)
        self.orderbook = OrderbookFeatures()
        self.multi_tf = MultiTimeframeFeatures(base_timeframe)

    def compute(
        self,
        symbol: str,
        timeframes: Optional[List[str]] = None,
        include_sentiment: bool = True,
        include_orderbook: bool = True,
        normalize: bool = True,
    ) -> pd.DataFrame:
        """
        Run the full feature pipeline for a symbol.
        
        Args:
            symbol: Trading pair (e.g., 'BTC/USDT')
            timeframes: List of timeframes to process (default: self.timeframes)
            include_sentiment: Whether to include sentiment features
            include_orderbook: Whether to include orderbook features
            normalize: Whether to normalize features (z-score)
            
        Returns:
            Feature matrix DataFrame aligned to base_timeframe
        """
        timeframes = timeframes or self.timeframes
        logger.info(f"Computing features for {symbol} across {timeframes}")

        # Step 1: Compute technical features for each timeframe
        features_by_tf = {}
        for tf in timeframes:
            ohlcv = self.parquet.load_ohlcv(symbol, tf)
            if ohlcv is None or ohlcv.empty:
                logger.warning(f"No OHLCV data for {symbol} {tf}")
                continue

            tech_features = self.technical.compute(ohlcv)
            features_by_tf[tf] = tech_features
            logger.debug(f"  {tf}: {len(tech_features)} rows, {len(tech_features.columns)} columns")

        if not features_by_tf:
            logger.error(f"No data available for any timeframe of {symbol}")
            return pd.DataFrame()

        # Step 2: Merge multi-timeframe features
        merged = self.multi_tf.merge(features_by_tf)
        if merged.empty:
            return merged

        # Step 3: Add cross-timeframe features
        merged = self.multi_tf.compute_cross_tf_features(merged)

        # Step 4: Add sentiment features
        if include_sentiment:
            try:
                base_symbol = symbol.split("/")[0] if "/" in symbol else symbol
                sent_features = self.sentiment.compute(
                    base_symbol,
                    merged["timestamp"],
                    lookback_hours=24,
                )
                # Merge by index (timestamps should align)
                for col in sent_features.columns:
                    merged[col] = sent_features[col].values
                logger.debug(f"  Added {len(sent_features.columns)} sentiment features")
            except Exception as e:
                logger.warning(f"Failed to compute sentiment features: {e}")

        # Step 5: Add orderbook features
        if include_orderbook:
            try:
                ob_data = self.parquet.load_orderbook(symbol, limit=1000)
                if ob_data is not None and not ob_data.empty:
                    ob_features = self.orderbook.compute(ob_data)
                    if not ob_features.empty:
                        # Ensure both timestamps have same precision (ns)
                        merged["timestamp"] = pd.to_datetime(merged["timestamp"]).astype("datetime64[ns]")
                        ob_features["timestamp"] = pd.to_datetime(ob_features["timestamp"]).astype("datetime64[ns]")
                        
                        # Merge with asof for time alignment
                        merged = pd.merge_asof(
                            merged.sort_values("timestamp"),
                            ob_features.sort_values("timestamp"),
                            on="timestamp",
                            direction="backward",
                        )
                        logger.debug(f"  Added orderbook features")
            except Exception as e:
                logger.warning(f"Failed to compute orderbook features: {e}")

        # Step 6: Normalize
        if normalize:
            merged = self._normalize(merged)

        # Step 7: Final cleanup
        # Drop rows with too many NaN (from indicator warmup)
        threshold = 0.5  # Drop rows with >50% NaN
        nan_ratio = merged.isna().sum(axis=1) / len(merged.columns)
        merged = merged[nan_ratio <= threshold].reset_index(drop=True)

        # Fill remaining NaN with 0
        merged = merged.fillna(0)

        # Drop infinite values
        merged = merged.replace([np.inf, -np.inf], 0)

        logger.info(f"Feature pipeline complete: {len(merged)} rows, {len(merged.columns)} columns")
        return merged

    def _normalize(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Normalize features using rolling z-score normalization.
        
        Uses expanding window for training data (avoiding look-ahead bias)
        and rolling window for live data.
        """
        df = df.copy()
        
        # Columns to normalize (exclude timestamp and OHLCV)
        skip_cols = {"timestamp", "open", "high", "low", "close", "volume"}
        feature_cols = [c for c in df.columns if c not in skip_cols and df[c].dtype in [np.float64, np.int64, float, int]]
        
        if not feature_cols:
            return df
        
        # Build all normalized columns in a dict, then concat once to avoid
        # DataFrame fragmentation (pandas PerformanceWarning on repeated inserts).
        norm_dict: dict[str, pd.Series] = {}
        for col in feature_cols:
            expanding_mean = df[col].expanding(min_periods=20).mean()
            expanding_std = df[col].expanding(min_periods=20).std()
            
            # Avoid division by zero
            expanding_std = expanding_std.replace(0, 1)
            
            norm_dict[f"{col}_norm"] = ((df[col] - expanding_mean) / expanding_std).clip(-5, 5)
        
        # Single concat instead of per-column assignment
        if norm_dict:
            norm_df = pd.DataFrame(norm_dict, index=df.index)
            df = pd.concat([df, norm_df], axis=1)
        
        logger.debug(f"Normalized {len(feature_cols)} features")
        return df

    def compute_for_training(
        self,
        symbol: str,
        timeframes: Optional[List[str]] = None,
        prediction_horizon: Optional[int] = None,
    ) -> Tuple[pd.DataFrame, pd.Series, pd.Series, pd.Series]:
        """
        Compute features and labels for model training.

        Args:
            symbol: Trading pair
            timeframes: List of timeframes
            prediction_horizon: Number of candles ahead to predict.
                None = use config.yaml `model.labels.horizon_bars`.

        Returns:
            Tuple of (features_df, direction_labels, magnitude_labels, confidence_labels)
        """
        horizon = prediction_horizon if prediction_horizon is not None else self.label_horizon
        threshold = self.label_threshold

        features = self.compute(
            symbol, timeframes,
            include_sentiment=True,
            include_orderbook=True,
            normalize=True,
        )

        if features.empty:
            return pd.DataFrame(), pd.Series(), pd.Series(), pd.Series()

        # Create labels (mode: return | triple) — features/labels.py is the
        # single source of truth for training and experiments.
        from features.labels import make_labels

        close = features["close"].to_numpy(dtype=np.float64)
        high = features["high"].to_numpy(dtype=np.float64)
        low = features["low"].to_numpy(dtype=np.float64)

        if self.label_mode == "triple":
            tail = self.triple_horizon if prediction_horizon is None else horizon
            direction_np, magnitude_np, confidence_np = make_labels(
                close, high, low, "triple", tail,
                take_profit=self.triple_take_profit,
                stop_loss=self.triple_stop_loss,
            )
        else:
            tail = horizon
            direction_np, magnitude_np, confidence_np = make_labels(
                close, high, low, "return", tail,
                threshold=threshold,
            )

        direction = pd.Series(direction_np, index=features.index)
        magnitude = pd.Series(magnitude_np, index=features.index)
        confidence = pd.Series(confidence_np, index=features.index)

        # Remove last `tail` rows (no future data for labels)
        features = features.iloc[:-tail]
        direction = direction.iloc[:-tail]
        magnitude = magnitude.iloc[:-tail]
        confidence = confidence.iloc[:-tail]

        # Drop unscaled raw features so the model only sees normalized inputs
        # (same selection Predictor uses at inference).
        features = drop_unscaled_raw_features(features)

        # Log class distribution so imbalance is always visible
        n_total = len(direction)
        n_long    = int((direction == 0).sum())
        n_short   = int((direction == 1).sum())
        n_neutral = int((direction == 2).sum())
        logger.info(
            "Training labels: %d samples | "
            "Long=%d (%.1f%%) | Short=%d (%.1f%%) | Neutral=%d (%.1f%%)",
            n_total,
            n_long,    100.0 * n_long    / max(n_total, 1),
            n_short,   100.0 * n_short   / max(n_total, 1),
            n_neutral, 100.0 * n_neutral / max(n_total, 1),
        )
        if n_neutral / max(n_total, 1) > 0.60:
            logger.warning(
                "High class imbalance detected: Neutral=%.1f%% of labels. "
                "Enable use_class_weights and use_weighted_sampler in config.",
                100.0 * n_neutral / max(n_total, 1),
            )

        return features, direction, magnitude, confidence

    def save_features(self, symbol: str, timeframe: str, features: pd.DataFrame) -> int:
        """Save computed features to storage."""
        return self.parquet.save_features(symbol, timeframe, features)

    def load_features(self, symbol: str, timeframe: str) -> Optional[pd.DataFrame]:
        """Load previously computed features."""
        return self.parquet.load_features(symbol, timeframe)
