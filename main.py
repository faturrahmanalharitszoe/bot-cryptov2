"""
Bot-CryptoV2 — Main Entry Point / Orchestrator

Usage:
    python main.py --mode backtest          # Run backtesting
    python main.py --mode testnet           # Run on Binance testnet
    python main.py --mode live              # Run live trading
    python main.py --mode train             # Train/retrain model only
    python main.py --mode scrape            # Scrape data only
"""

from __future__ import annotations

import argparse
import signal as sig_module
import sys
from pathlib import Path

# Add project root to path
PROJECT_ROOT = Path(__file__).parent.resolve()
sys.path.insert(0, str(PROJECT_ROOT))

from storage.config import Config, get_config
from monitoring.logger import setup_logger


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description="Bot-CryptoV2 — Deep Learning Scalping Bot",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--mode",
        type=str,
        choices=["backtest", "testnet", "live", "signal", "train", "scrape"],
        default="backtest",
        help="Operating mode (default: backtest)",
    )
    parser.add_argument(
        "--config",
        type=str,
        default=None,
        help="Path to config.yaml (default: ./config.yaml)",
    )
    parser.add_argument(
        "--pairs",
        type=str,
        nargs="+",
        default=None,
        help="Override trading pairs (e.g., BTC/USDT ETH/USDT)",
    )
    parser.add_argument(
        "--log-level",
        type=str,
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
        default=None,
        help="Override log level",
    )
    parser.add_argument(
        "--symbols",
        type=str,
        nargs="+",
        default=None,
        help="Override symbols for training/scraping",
    )
    return parser.parse_args()


# -----------------------------------------------------------------------
# Mode handlers
# -----------------------------------------------------------------------

def run_backtest(config: Config, logger) -> None:
    """Run the backtesting engine with analytics."""
    logger.info("=" * 60)
    logger.info("MODE: BACKTESTING")
    logger.info("=" * 60)

    import pandas as pd
    from storage.parquet_store import ParquetStore
    from features.pipeline import FeaturePipeline
    from models.predictor import Predictor
    from models.ensemble import EnsembleModel
    from backtest.engine import BacktestEngine, BacktestConfig
    from backtest.analytics import Analytics
    from backtest.monte_carlo import MonteCarloSimulator, MonteCarloConfig
    from execution.risk_manager import RiskConfig
    from signals.filters import FilterConfig

    bt_cfg = BacktestConfig.from_config_dict(config.backtest)
    pairs = config.trading.get("pairs", ["BTC/USDT"])
    timeframes = config.feature_timeframes()
    # Base timeframe = timeframe di mana fitur disimpan dan sinyal dibuat.
    # Harus sama dengan yang dipakai training (fitur dihitung dari base_timeframe).
    primary_tf = config.trading.get("base_timeframe", "5m")
    if primary_tf not in timeframes:
        logger.warning(
            "base_timeframe %s tidak ada di trading.timeframes %s — ditambahkan.",
            primary_tf, timeframes,
        )
        timeframes = [primary_tf, *timeframes]
    input_window = config.model.get("input_window", 30)

    store = ParquetStore(config.storage.get("data_dir", "data"))
    pipeline = FeaturePipeline(parquet_store=store)

    # Load data for all pairs
    ohlcv_data: dict = {}
    feature_data: dict = {}

    for symbol in pairs:
        # Load OHLCV
        df = store.load_ohlcv(symbol, primary_tf)
        if df is None or df.empty:
            logger.warning("No OHLCV data for %s %s. Run 'scrape' mode first.", symbol, primary_tf)
            continue

        # Filter to date range (timestamp is a column, not the index)
        start = pd.Timestamp(bt_cfg.start_date)
        end = pd.Timestamp(bt_cfg.end_date)
        if "timestamp" in df.columns:
            mask = (df["timestamp"] >= start) & (df["timestamp"] <= end)
            filtered = df[mask]
            if filtered.empty:
                # Config date range doesn't match data — use all available data
                data_start = df["timestamp"].min()
                data_end = df["timestamp"].max()
                logger.warning(
                    "Config date range %s–%s has no overlap with data %s–%s. Using all available data.",
                    start.date(), end.date(), data_start.date(), data_end.date(),
                )
                # Update bt_cfg to match actual data range so the engine doesn't re-filter
                bt_cfg.start_date = str(data_start.date())
                bt_cfg.end_date = str(data_end.date())
                df = df  # keep all rows
            else:
                df = filtered
        if df.empty:
            continue

        ohlcv_data[symbol] = df

        # Compute features using ALL timeframes (must match training)
        logger.info("Computing features for %s (%d bars)...", symbol, len(df))
        features = pipeline.compute(symbol, timeframes)
        if features is not None and not features.empty:
            feature_data[symbol] = features

    if not ohlcv_data:
        logger.error("No data available. Run 'python main.py --mode scrape' first.")
        return

    # Set timestamp as DatetimeIndex for the backtest engine (expects datetime-indexed DataFrames)
    for sym in ohlcv_data:
        if "timestamp" in ohlcv_data[sym].columns:
            ohlcv_data[sym] = ohlcv_data[sym].set_index("timestamp").sort_index()
    for sym in feature_data:
        if "timestamp" in feature_data[sym].columns:
            feature_data[sym] = feature_data[sym].set_index("timestamp").sort_index()

    # Backtest requires an explicitly trained checkpoint — it must NOT train silently.
    model_path = config.get_model_path("ensemble_best.pt")
    load_path = EnsembleModel.find_latest_checkpoint(model_path.parent)
    if load_path is None and model_path.exists():
        load_path = model_path

    if load_path is None:
        logger.error(
            "Tidak ada checkpoint model di %s. Jalankan 'python main.py --mode train' "
            "dulu (atau salin checkpoint hasil training Colab). Backtest tidak akan "
            "melatih model diam-diam.",
            model_path.parent,
        )
        sys.exit(1)

    try:
        model_obj, _ = EnsembleModel.load(str(load_path))
        predictor = Predictor(model=model_obj, input_window=input_window)
    except Exception as e:
        logger.error("Gagal memuat model dari %s: %s", load_path, e)
        return
    logger.info("Loaded model from %s (input_window=%d)", load_path, input_window)

    # Build predictor function
    def model_predictor(features_df: pd.DataFrame, symbol: str):
        pred = predictor.predict_from_dataframe(features_df, symbol)
        # Override the learned confidence head with max direction probability.
        # The confidence head requires many more training epochs to calibrate;
        # max(direction_probs) is immediately meaningful (0.33 = random, 1.0 = certain).
        pred.confidence = max(pred.direction_probs.values())
        return pred

    # Run backtest
    engine = BacktestEngine(
        config=bt_cfg,
        risk_config=RiskConfig.from_config_dict(config.risk),
        signal_config=config.signal,
        filter_config=FilterConfig(
            cooldown_minutes=config.signal.get("cooldown_minutes", 15),
            min_confidence=config.signal.get("confidence_threshold", 0.50),
            min_magnitude=config.signal.get("magnitude_threshold", 0.002),
            trend_alignment_enabled=False,   # disabled for backtest — too aggressive with limited data
            volatility_filter_enabled=False,  # disabled for backtest — ATR unreliable in short windows
            volume_filter_enabled=False,      # disabled for backtest — volume data may be incomplete
        ),
    )

    result = engine.run(
        ohlcv_data=ohlcv_data,
        feature_data=feature_data,
        model_predictor=model_predictor,
    )

    # Analytics
    analytics = Analytics()
    metrics = analytics.compute(result)
    try:
        print(metrics.summary())
    except UnicodeEncodeError:
        print(metrics.summary().encode("ascii", errors="replace").decode("ascii"))

    # Monte Carlo
    if result.closed_trades and len(result.closed_trades) >= 10:
        logger.info("Running Monte Carlo simulation...")
        mc_sim = MonteCarloSimulator(MonteCarloConfig(
            num_simulations=1000,
            random_seed=42,
        ))
        mc_result = mc_sim.run(result)
        try:
            print(mc_result.summary())
        except UnicodeEncodeError:
            print(mc_result.summary().encode("ascii", errors="replace").decode("ascii"))
    else:
        logger.info("Skipping Monte Carlo (need >= 10 trades, got %d)", len(result.closed_trades))

    logger.info("Backtest complete!")


def run_train(config: Config, logger) -> None:
    """Train or retrain the deep learning model."""
    logger.info("=" * 60)
    logger.info("MODE: MODEL TRAINING")
    logger.info("=" * 60)

    import numpy as np
    from storage.parquet_store import ParquetStore
    from features.pipeline import FeaturePipeline
    from models.trainer import Trainer, TrainerConfig
    from models.ensemble import EnsembleModel
    from models.predictor import Predictor

    pairs = config.trading.get("pairs", ["BTC/USDT"])
    timeframes = config.feature_timeframes()
    input_window = config.model.get("input_window", 30)
    base_timeframe = config.trading.get("base_timeframe", "5m")
    train_cfg = config.model.get("training", {}) or {}
    # Window stride: 1 = every bar, 2 = every other bar. Keeps the window
    # tensor small enough for CPU/GPU RAM on 100k+ window datasets.
    window_stride = max(1, int(train_cfg.get("window_stride", 1)))

    store = ParquetStore(config.storage.get("data_dir", "data"))
    pipeline = FeaturePipeline(parquet_store=store, base_timeframe=base_timeframe)

    # Snapshot data + config for reproducibility (Fase 1 roadmap).
    from storage.snapshot import create_snapshot
    snapshot_dir = create_snapshot(config, store)
    logger.info("Data snapshot: %s", snapshot_dir)

    # Columns to exclude from model input (raw OHLCV + timestamp)
    skip_cols = {"timestamp", "open", "high", "low", "close", "volume"}

    # Collect features and labels for all pairs
    all_features_list = []
    all_direction_list = []
    all_magnitude_list = []
    all_confidence_list = []

    for symbol in pairs:
        logger.info("Computing training data for %s...", symbol)
        features_df, direction, magnitude, confidence = pipeline.compute_for_training(
            symbol, timeframes
        )
        if features_df.empty:
            logger.warning("No training data for %s. Skipping.", symbol)
            continue

        # Extract numeric feature columns (exclude OHLCV + timestamp)
        feature_cols = [
            c for c in features_df.columns
            if c not in skip_cols and features_df[c].dtype in [np.float64, np.int64, float, int]
        ]
        numeric_features = features_df[feature_cols].values.astype(np.float32)
        numeric_features = np.nan_to_num(numeric_features, nan=0.0, posinf=0.0, neginf=0.0)

        # Create sliding windows
        try:
            windows = Predictor.create_sliding_windows(numeric_features, window_size=input_window)
        except ValueError as e:
            logger.warning("Cannot create windows for %s: %s", symbol, e)
            continue

        # Align labels: last N windows correspond to the end of the series
        n_windows = windows.shape[0]
        dir_vals = direction.values[-n_windows:].astype(np.int64)
        mag_vals = magnitude.values[-n_windows:].astype(np.float32)
        conf_vals = confidence.values[-n_windows:].astype(np.float32)

        # Optional stride to reduce memory (windows share the same source bars)
        if window_stride > 1:
            windows = windows[::window_stride]
            dir_vals = dir_vals[::window_stride]
            mag_vals = mag_vals[::window_stride]
            conf_vals = conf_vals[::window_stride]

        all_features_list.append(windows)
        all_direction_list.append(dir_vals)
        all_magnitude_list.append(mag_vals)
        all_confidence_list.append(conf_vals)

        logger.info(
            "  %s: %d windows (stride %d), %d features per timestep",
            symbol, windows.shape[0], window_stride, numeric_features.shape[1],
        )

    if not all_features_list:
        logger.error("No training data available. Run 'python main.py --mode scrape' first.")
        return

    # Concatenate all symbols
    all_features = np.concatenate(all_features_list, axis=0)
    all_direction = np.concatenate(all_direction_list, axis=0)
    all_magnitude = np.concatenate(all_magnitude_list, axis=0)
    all_confidence = np.concatenate(all_confidence_list, axis=0)

    logger.info(
        "Total training samples: %d, features: %d, window: %d",
        all_features.shape[0], all_features.shape[2], input_window,
    )

    # Determine in_features from data
    in_features = all_features.shape[2]

    # Create EnsembleModel from config
    model_cfg = config.model
    ensemble_model = EnsembleModel(
        in_features=in_features,
        cnn_filters=model_cfg.get("cnn", {}).get("filters"),
        cnn_kernel_sizes=model_cfg.get("cnn", {}).get("kernel_sizes"),
        lstm_hidden=model_cfg.get("lstm", {}).get("hidden_size", 128),
        lstm_layers=model_cfg.get("lstm", {}).get("num_layers", 2),
        lstm_bidirectional=model_cfg.get("lstm", {}).get("bidirectional", True),
        lstm_attention=model_cfg.get("lstm", {}).get("attention", True),
        transformer_d_model=model_cfg.get("transformer", {}).get("d_model", 128),
        transformer_nhead=model_cfg.get("transformer", {}).get("nhead", 8),
        transformer_layers=model_cfg.get("transformer", {}).get("num_layers", 4),
        transformer_ff_dim=model_cfg.get("transformer", {}).get("dim_feedforward", 256),
        dropout=model_cfg.get("cnn", {}).get("dropout", 0.3),
        transformer_dropout=model_cfg.get("transformer", {}).get("dropout", 0.1),
    )

    # Create TrainerConfig from config.yaml
    trainer_config = TrainerConfig.from_config_dict(model_cfg)

    # Compute class weights (inverse-frequency) to handle Long/Short/Neutral imbalance
    class_weights = None
    if trainer_config.use_class_weights:
        class_weights = Trainer.compute_class_weights(all_direction)
        logger.info("Class weights computed: %s", class_weights.tolist())

    # Create Trainer with model, config, and optional class weights
    trainer = Trainer(model=ensemble_model, config=trainer_config, class_weights=class_weights)

    # Prepare DataLoaders (static method — takes numpy arrays)
    train_loader, val_loader, test_loader = Trainer.prepare_datasets(
        features=all_features,
        direction_labels=all_direction,
        magnitude_labels=all_magnitude,
        confidence_labels=all_confidence,
        val_split=trainer_config.validation_split,
        test_split=trainer_config.test_split,
        batch_size=trainer_config.batch_size,
        use_weighted_sampler=trainer_config.use_weighted_sampler,
    )

    # Train  (use .pt extension — Windows Defender may block .pth writes)
    save_path = str(config.get_model_path("ensemble_best.pt"))
    try:
        result = trainer.fit(
            train_loader=train_loader,
            val_loader=val_loader,
            save_path=save_path,
        )
        logger.info("Training complete: %s", result)

        # Evaluate on test set
        eval_result = trainer.evaluate(test_loader)
        logger.info("Test evaluation: %s", eval_result)
    except KeyboardInterrupt:
        logger.warning("Training interrupted by user — checkpoint saved by trainer.")


def run_scrape(config: Config, logger) -> None:
    """Run data scraping for all configured pairs."""
    logger.info("=" * 60)
    logger.info("MODE: DATA SCRAPING")
    logger.info("=" * 60)

    from datetime import datetime, timedelta, timezone
    from storage.parquet_store import ParquetStore
    from storage.sqlite_store import SQLiteStore
    from scrapers.ohlcv_scraper import OHLCVScraper
    from scrapers.sentiment_scraper import SentimentScraper

    pairs = config.trading.get("pairs", ["BTC/USDT"])
    signal_timeframes = config.trading.get("timeframes", ["5m", "15m"])
    context_timeframes = config.trading.get("context_timeframes", [])
    # Base + konteks, tanpa duplikat. Konteks disimpan untuk fitur saat retrain.
    all_timeframes = list(dict.fromkeys([*signal_timeframes, *context_timeframes]))

    ohlcv_cfg = config.scraping.get("ohlcv", {})
    history_days = ohlcv_cfg.get("history_days", 55)
    history_by_tf = ohlcv_cfg.get("history_days_by_timeframe", {})

    store = ParquetStore(config.storage.get("data_dir", "data"))
    db = SQLiteStore()  # uses default path: data/raw/sentiment/bot_data.db

    # Expected bar counts (sanity check)
    bars_per_day = {"1m": 1440, "3m": 480, "5m": 288, "15m": 96, "30m": 48,
                    "1h": 24, "2h": 12, "4h": 6, "6h": 4, "8h": 3, "12h": 2, "1d": 1}

    ohlcv_scraper = OHLCVScraper(testnet=False, store=store)  # mainnet for historical data

    logger.info(
        "Full rebuild: %d pairs × %d timeframes (%s) — file lama diganti, "
        "bukan di-append (supaya tidak ada gap antar periode).",
        len(pairs), len(all_timeframes), ", ".join(all_timeframes),
    )

    for symbol in pairs:
        for tf in all_timeframes:
            days = int(history_by_tf.get(tf, history_days))
            since_dt = datetime.now(timezone.utc).replace(tzinfo=None) - timedelta(days=days)
            expected_bars = bars_per_day.get(tf, 24) * days
            logger.info(
                "Scraping %s %s (history=%d days, ~%d bars expected)...",
                symbol, tf, days, expected_bars,
            )
            try:
                # append=False → parquet ditimpa dengan window kontinu sejak
                # `since`, sehingga sisa data lama tidak menimbulkan gap.
                df = ohlcv_scraper.scrape(
                    symbol, tf, since=since_dt, limit=None, append=False,
                )
                if df is not None and not df.empty:
                    pct = 100.0 * len(df) / max(expected_bars, 1)
                    logger.info(
                        "  %s %s: %d bars fetched (%.0f%% of expected %d)",
                        symbol, tf, len(df), pct, expected_bars,
                    )
                    if len(df) < expected_bars * 0.5:
                        logger.warning(
                            "  WARNING: Only %.0f%% of expected bars. "
                            "Possible testnet/API issue or exchange outage.",
                            pct,
                        )
                else:
                    logger.warning("  No data returned for %s %s", symbol, tf)
            except Exception as e:
                logger.error("Failed to scrape %s %s: %s", symbol, tf, e)

    # Sentiment scraping
    logger.info("Scraping sentiment data...")
    try:
        sentiment_scraper = SentimentScraper()
        count = sentiment_scraper.scrape()
        logger.info("Saved %d sentiment items", count)
    except Exception as e:
        logger.error("Sentiment scraping failed: %s", e)

    logger.info("Scraping complete!")


def run_live(config: Config, logger, mode: str = "testnet") -> None:
    """Run live/testnet trading with the orchestrator."""
    logger.info("=" * 60)
    logger.info("MODE: %s TRADING", mode.upper())
    logger.info("=" * 60)

    from orchestrator import LiveOrchestrator

    orch = LiveOrchestrator(config, mode=mode)

    # Signal mode without a checkpoint would silently produce no signals.
    if mode == "signal" and orch.predictor is None:
        logger.error(
            "Tidak ada checkpoint di models/saved/. Salin ensemble_best.pt hasil "
            "training Kaggle/lokal ke models/saved/ sebelum menjalankan --mode signal."
        )
        sys.exit(1)

    # Graceful shutdown
    def shutdown_handler(signum, frame):
        logger.info("Shutdown signal received. Stopping orchestrator...")
        orch.stop()
        sys.exit(0)

    sig_module.signal(sig_module.SIGINT, shutdown_handler)
    sig_module.signal(sig_module.SIGTERM, shutdown_handler)

    orch.start()


# -----------------------------------------------------------------------
# Main
# -----------------------------------------------------------------------

def main():
    """Main entry point."""
    args = parse_args()

    # Load config
    config = get_config(config_path=args.config)

    # Setup logger
    log_level = args.log_level or config.monitoring.get("logging", {}).get("level", "INFO")
    log_file = config.monitoring.get("logging", {}).get("file", "logs/bot.log")
    max_bytes = config.monitoring.get("logging", {}).get("max_bytes", 10_485_760)
    backup_count = config.monitoring.get("logging", {}).get("backup_count", 5)

    logger = setup_logger(
        level=log_level,
        log_file=log_file,
        max_bytes=max_bytes,
        backup_count=backup_count,
    )

    # Override pairs if specified
    if args.pairs:
        config._config["trading"]["pairs"] = args.pairs

    # Runtime constraints (VPS 1 core): cap torch threads, keep training on Kaggle.
    runtime_cfg = config._config.get("runtime", {}) or {}
    try:
        import torch
        threads = int(runtime_cfg.get("torch_threads", 0) or 0)
        if threads > 0:
            torch.set_num_threads(threads)
            logger.info("torch threads capped at %d", threads)
    except Exception:
        pass

    if args.mode == "train" and not runtime_cfg.get("allow_local_training", True):
        logger.error(
            "Local training disabled (runtime.allow_local_training=false, VPS 1 core). "
            "Train on Kaggle: 'python kaggle/build_bundle.py --run', then copy the "
            "checkpoint to models/saved/ensemble_best.pt. Set "
            "runtime.allow_local_training: true to override."
        )
        sys.exit(1)

    # Banner
    logger.info("╔══════════════════════════════════════════════╗")
    logger.info("║       Bot-CryptoV2 — DL Scalping Trading     ║")
    logger.info("║   CNN-LSTM + Transformer Ensemble Model       ║")
    logger.info("╚══════════════════════════════════════════════╝")
    logger.info(f"Config: {config}")
    logger.info(f"Mode: {args.mode}")

    # Route to appropriate mode
    mode_handlers = {
        "backtest": run_backtest,
        "testnet": lambda c, l: run_live(c, l, mode="testnet"),
        "live": lambda c, l: run_live(c, l, mode="live"),
        "signal": lambda c, l: run_live(c, l, mode="signal"),
        "train": run_train,
        "scrape": run_scrape,
    }

    handler = mode_handlers.get(args.mode)
    if handler:
        handler(config, logger)
    else:
        logger.error(f"Unknown mode: {args.mode}")
        sys.exit(1)


if __name__ == "__main__":
    main()
