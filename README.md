# Bot-CryptoV2 — Deep Learning Scalping Trading Bot

A modular crypto scalping bot powered by a **CNN-LSTM + Transformer ensemble** deep learning model. It scrapes multi-source data (5m/15m OHLCV, order book depth, news sentiment), generates trade signals, executes them on Binance **spot and futures**, and replays the whole pipeline in an event-driven backtester.

> **Status: prototype — belum layak live.** Model aktif (2026-12-01) dilatih
> dengan **triple-barrier labels** (TP 0.3% / SL 0.3% / 12 bar) + fitur
> konteks 1h/4h: test macro-F1 0.591; walk-forward presisi sinyal **0.666**
> (top-20% confidence ≈ 0.89). Masih di bawah gate trading, jadi **belum
> untuk uang nyata**. Panduan kerja: [`AGENT.md`](AGENT.md). Rencana:
> [`plans/roadmap.md`](plans/roadmap.md). Hasil evaluasi:
> [`plans/eval/`](plans/eval/).

---

## Table of Contents

- [Features](#features)
- [Architecture Overview](#architecture-overview)
- [Tech Stack](#tech-stack)
- [Project Structure](#project-structure)
- [Quick Start](#quick-start)
- [Configuration Guide](#configuration-guide)
  - [Environment Variables](#environment-variables)
  - [config.yaml Reference](#configyaml-reference)
- [Usage](#usage)
  - [Backtest Mode](#backtest-mode)
  - [Train Mode](#train-mode)
  - [Scrape Mode](#scrape-mode)
  - [Data QA](#data-qa)
  - [Testnet Mode](#testnet-mode)
  - [Signal Mode](#signal-mode-telegram-only--no-orders)
  - [Deployment (VPS 1 core + Kaggle)](#deployment-vps-1-core--kaggle)
  - [Live Mode](#live-mode)
- [Module Documentation](#module-documentation)
  - [Storage Layer](#storage-layer)
  - [Scrapers](#scrapers)
  - [Feature Engineering](#feature-engineering)
  - [Deep Learning Models](#deep-learning-models)
  - [Labels & Confidence](#labels--confidence)
  - [Signal Generation](#signal-generation)
  - [Execution & Risk Management](#execution--risk-management)
  - [Backtesting](#backtesting)
  - [Orchestrator](#orchestrator)
  - [Monitoring](#monitoring)
- [Testing](#testing)
- [Workflow](#workflow)
- [Troubleshooting](#troubleshooting)
- [License](#license)

---

## Features

| Category | Description |
|----------|-------------|
| **Multi-Source Scraping** | OHLCV klines 5m/15m (base 5m) + 1h/4h konteks, order book depth, news sentiment, on-chain whale data |
| **Deep Learning Ensemble** | CNN-LSTM (local patterns + temporal deps) + Transformer (complex relationships) → multi-task head |
| **Spot & Futures Switching** | Spot long for moderate confidence; Futures long for high confidence (>0.85); Futures short always; leverage up to 5x |
| **Risk Management** | Position sizing (15% max), trailing stop-loss (0.3%), scaled take-profit (0.3% / 0.5% / 0.8%), drawdown halts (5% daily / 10% weekly) |
| **Triple-Barrier Labels** | Label training = barrier TP/SL/horizon (bukan sekadar return), selaras dengan cara trade dikelola |
| **Signal-Only Mode** | `--mode signal`: kirim sinyal Telegram + log SQLite, **tanpa order**, filter max-prob |
| **Backtesting** | Event-driven simulation with slippage, commissions, walk-forward validation, Monte Carlo simulation |
| **Monitoring** | Real-time Streamlit dashboard + Telegram notifications for trades and alerts |
| **Extensible** | Modular architecture — swap models, add scrapers, customize filters independently |

---

## Architecture Overview

The bot follows an **event-driven pipeline**:

```
┌─────────────┐    ┌──────────────┐    ┌──────────────┐    ┌──────────┐
│  Scrapers    │───▶│  Feature     │───▶│  ML Models   │───▶│  Signal  │
│  (OHLCV,     │    │  Engineering │    │  (CNN-LSTM + │    │  Gen +   │
│  Orderbook,  │    │  Pipeline    │    │  Transformer)│    │  Filters │
│  Sentiment)  │    │              │    │              │    │          │
└─────────────┘    └──────────────┘    └──────────────┘    └────┬─────┘
                                                                │
                                                                ▼
┌─────────────┐    ┌──────────────┐    ┌──────────────────────────────┐
│  Monitoring  │◀──│  Orchestrator│◀──▶│  Risk Manager → Execution    │
│  (Dashboard, │    │  (APScheduler│    │  (Position Tracker → ccxt)   │
│  Telegram)   │    │  event loop) │    │                              │
└─────────────┘    └──────────────┘    └──────────────────────────────┘
```

**Flow**: Scrapers collect data → Feature pipeline computes indicators → Model predicts direction/magnitude/confidence → Signal generator creates trade signals with filters → Risk manager approves/sizes positions → Execution layer places orders via ccxt → Orchestrator schedules everything → Monitoring displays dashboard and sends alerts.

For detailed architecture diagrams and module descriptions, see [`plans/architecture.md`](plans/architecture.md).

---

## Tech Stack

| Component | Technology | Purpose |
|-----------|-----------|---------|
| Exchange API | [ccxt](https://github.com/ccxt/ccxt) | Unified Binance spot + futures interface |
| Connectivity | DoH resolver ([dns.google](https://dns.google) / Cloudflare) | Bypass DNS poisoning ISP untuk host Binance; fallback yfinance |
| Deep Learning | [PyTorch](https://pytorch.org/) | CNN-LSTM + Transformer ensemble model |
| Technical Analysis | [`ta`](https://github.com/bukosabino/ta) + pandas | Advanced indicators (ADX, Aroon, Ichimoku, CCI, MFI, VWAP); core indicators dihitung manual dengan pandas |
| Data Storage | [PyArrow](https://arrow.apache.org/) + [SQLite](https://docs.python.org/3/library/sqlite3.html) | Parquet for time-series, SQLite for sentiment/trades |
| Scheduling | [APScheduler](https://apscheduler.readthedocs.io/) | Orchestrating live scraping and signal generation |
| Dashboard | [Streamlit](https://streamlit.io/) | Real-time monitoring dashboard |
| Notifications | Telegram Bot API via `requests` | Trade alerts and daily summaries (tanpa library tambahan) |
| Configuration | [PyYAML](https://pyyaml.org/) + [python-dotenv](https://github.com/theskumar/python-dotenv) | YAML config + .env secrets |
| Logging | [Rich](https://github.com/Textualize/rich) | Beautiful terminal logging with rotation |
| Testing | [pytest](https://docs.pytest.org/) | Unit and integration tests |

---

## Project Structure

```
bot-cryptov2/
├── main.py                    # CLI entry point (backtest/testnet/live/signal/train/scrape)
├── orchestrator.py            # LiveOrchestrator — APScheduler event loop (signal mode included)
├── config.yaml                # All trading, model, risk, and scraping parameters
├── .env.example               # Template for API keys and secrets
├── requirements.txt           # Python dependencies (dev)
├── requirements-vps.txt       # Pinned dependencies untuk VPS Python 3.9
├── AGENT.md                   # Panduan operasional untuk AI agent / developer baru
├── tools/                     # Maintenance tooling
│   ├── data_qa.py             # Data quality gate (coverage/gaps/duplikat)
│   └── migrate_data_tree.py   # One-off merge data/raw legacy (dry-run default)
├── experiments/               # Riset label & evaluasi (bukan produksi)
│   ├── label_experiment.py    # Sweep horizon/threshold
│   ├── walk_forward_eval.py   # Walk-forward + presisi sinyal + kalibrasi
│   └── barrier_balance.py     # Cek keseimbangan kelas triple-barrier
├── kaggle/                    # GPU training di Kaggle (tanpa Colab manual)
│   ├── build_bundle.py        # Build bundle (kode+data) + upload dataset + push kernel
│   ├── kernel/                # Training kernel + metadata (GPU T4)
│   ├── walkforward/           # Walk-forward kernel
│   ├── experiment/            # Label sweep kernel
│   ├── diag/                  # Diagnostik GPU
│   └── dataset/               # dataset-metadata.json (bundle.zip di-ignore)
├── requirements-kaggle.txt    # Deps tambahan untuk image Kaggle (tanpa torch)
│
├── storage/                   # Data access layer
│   ├── config.py              # Config singleton (loads config.yaml + .env)
│   ├── parquet_store.py       # OHLCV, orderbook, features in Parquet files
│   └── sqlite_store.py        # Sentiment, trade logs, signals in SQLite
│
├── scrapers/                  # Data collection modules
│   ├── base_scraper.py        # Abstract base with rate limiting
│   ├── doh.py                 # DoH resolver (bypass DNS poisoning host Binance)
│   ├── ohlcv_scraper.py       # Binance kline scraper (5m/15m; fallback yfinance)
│   ├── orderbook_scraper.py   # Order book depth scraper
│   ├── sentiment_scraper.py   # News/reddit sentiment scraper
│   └── onchain_scraper.py     # Whale alert / on-chain data scraper
│
├── features/                  # Feature engineering
│   ├── technical.py           # Technical indicators (RSI, MACD, ATR, BB, etc.)
│   ├── labels.py              # Label modes: future-return & triple-barrier
│   ├── sentiment_features.py  # Sentiment score aggregation
│   ├── orderbook_features.py  # Order book imbalance, spread features
│   ├── multi_timeframe.py     # Multi-TF merge with forward-fill alignment
│   └── pipeline.py            # FeaturePipeline — orchestrates all feature computation
│
├── models/                    # Deep learning models (PyTorch)
│   ├── cnn_lstm.py            # CNN branch + BiLSTM+Attention branch
│   ├── transformer_branch.py  # Transformer encoder branch
│   ├── ensemble.py            # EnsembleModel — combines all branches + multi-task head
│   ├── trainer.py             # Training loop with early stopping, LR scheduling
│   ├── predictor.py           # Predictor — high-level inference wrapper
│   └── calibration.py         # Temperature scaling, ECE, top-confidence precision
│
├── signals/                   # Signal generation & filtering
│   ├── filters.py             # SignalFilter — cooldown, trend, volatility, volume checks
│   ├── generator.py           # SignalGenerator — prediction → TradeSignal pipeline
│   └── formatting.py          # Telegram message formatter (HTML)
│
├── execution/                 # Trade execution & risk management
│   ├── exchange.py            # ExchangeClient — ccxt wrapper for Binance
│   ├── position_tracker.py    # PositionTracker — open/close positions, PnL tracking
│   └── risk_manager.py        # RiskManager — sizing, stop-loss, drawdown, TP management
│
├── backtest/                  # Backtesting engine
│   ├── engine.py              # BacktestEngine — event-driven bar-by-bar simulation
│   ├── analytics.py           # Analytics — Sharpe, Sortino, drawdown, monthly returns
│   ├── walk_forward.py        # WalkForwardValidator — rolling train/test windows
│   └── monte_carlo.py         # MonteCarloSimulator — trade resampling for confidence intervals
│
├── monitoring/                # Observability
│   ├── logger.py              # setup_logger() with Rich console + rotating file handler
│   ├── dashboard.py           # Streamlit dashboard (positions, trades, equity, predictions)
│   └── notifier.py            # TelegramNotifier — trade alerts, daily summaries
│
├── tests/                     # Test suite (205 tests)
│   ├── conftest.py            # Shared fixtures (sample DataFrames, predictions)
│   ├── test_position_tracker.py
│   ├── test_risk_manager.py
│   ├── test_signal_filters.py
│   ├── test_signal_generator.py
│   ├── test_signal_formatting.py
│   ├── test_backtest_analytics.py
│   ├── test_integration.py    # Full pipeline integration tests
│   ├── test_data_qa.py        # QA gate + resample
│   ├── test_snapshot.py       # Snapshot manifest
│   ├── test_doh.py            # DoH resolver
│   ├── test_config_features.py
│   ├── test_pipeline_labels.py
│   ├── test_labels_calibration.py
│   └── test_walk_forward_eval.py
│
├── data/                      # Data directories (git-ignored contents)
│   ├── ohlcv/                 # OHLCV Parquet per pair per timeframe
│   ├── orderbook/             # Order book snapshots
│   ├── raw/                   # Sentiment SQLite (+ legacy, dimigrasi)
│   ├── snapshots/             # Snapshot config+manifest per training run
│   ├── known_gaps.json        # Allowlist outage sumber data (di-track)
│   ├── qa_report.json         # Output gate QA (git-ignored)
│   └── state.json             # Runtime state (git-ignored)
│
├── models/saved/              # Saved model checkpoints (.pt files, git-ignored)
├── logs/                      # Rotating log files (git-ignored)
└── plans/                     # Architecture, roadmap & evaluation artifacts
    ├── architecture.md
    ├── roadmap.md
    └── eval/                  # hasil label sweep, walk-forward, barrier sweep
```

---

## Quick Start

### Prerequisites

- **Python 3.9+** (VPS memakai 3.9; dev disarankan 3.12)
- **Git** (for cloning)
- **CUDA GPU** (optional, for faster training — CPU works but is slower)

### 1. Clone & Setup

```bash
cd bot-cryptov2
python -m venv venv
venv\Scripts\activate        # Windows
# source venv/bin/activate  # Linux/Mac

# Dev / lokal:
pip install -r requirements.txt

# VPS Python 3.9 (runtime bot saja, 1 core, hemat disk <2.5 GB):
# pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu
# pip install --no-cache-dir -r requirements-vps-runtime.txt
# Detail & alur checkpoint: plans/deployment.md
# (JANGAN pakai requirements-vps.txt di VPS — memuat streamlit/pytest)
```

### 2. Configure Environment

```bash
copy .env.example .env       # Windows
# cp .env.example .env       # Linux/Mac
```

Edit `.env` with your API keys (see [Environment Variables](#environment-variables)).

### 3. Configure Trading Parameters

Edit `config.yaml` to set your trading pairs, risk parameters, and model settings (see [config.yaml Reference](#configyaml-reference)).

### 4. Scrape Historical Data & Run QA

```bash
python main.py --mode scrape
python tools/data_qa.py
```

Scrape rebuilds a **continuous** window per pair/timeframe (file lama ditimpa,
bukan di-append): 5m/15m ~120 hari, 1h/4h ~365 hari, dengan Binance sebagai
sumber utama (via DoH) dan yfinance sebagai fallback. QA memeriksa coverage,
gap, span lookback, duplikat, dan bar tidak valid; exit code 1 kalau gate gagal.

### 5. Train the Model

```bash
python main.py --mode train
```

> Di VPS 1 core, training **diblokir** (`runtime.allow_local_training: false`).
> Latih di Kaggle GPU (`python kaggle/build_bundle.py --run`), lalu salin
> checkpoint ke `models/saved/` — lihat [`plans/deployment.md`](plans/deployment.md).

### 6. Run Backtest

```bash
python main.py --mode backtest
```

### 7. Run on Testnet (Optional)

```bash
python main.py --mode testnet
```

---

## Configuration Guide

### Environment Variables

All secrets are stored in `.env` (never committed to git). See [`.env.example`](.env.example) for the template.

| Variable | Required | Description |
|----------|----------|-------------|
| `BINANCE_TESTNET_API_KEY` | Yes (for testnet/live) | Binance testnet API key |
| `BINANCE_TESTNET_API_SECRET` | Yes (for testnet/live) | Binance testnet API secret |
| `BINANCE_LIVE_API_KEY` | Yes (for live only) | Binance production API key |
| `BINANCE_LIVE_API_SECRET` | Yes (for live only) | Binance production API secret |
| `TELEGRAM_BOT_TOKEN` | Optional | Telegram bot token for notifications |
| `TELEGRAM_CHAT_ID` | Optional | Telegram chat ID for notifications |
| `CRYPTOPANIC_API_KEY` | Optional | CryptoPanic API key for news sentiment |
| `CUDA_VISIBLE_DEVICES` | Optional | GPU device ID (default: `0`) |

**Getting Binance Testnet Keys:**
1. Spot: [testnet.binance.vision](https://testnet.binance.vision) · Futures (mock): [demo.binance.com](https://demo.binance.com)
2. Log in with GitHub
3. Generate API key and secret
4. Copy them to your `.env` file

### config.yaml Reference

#### `trading` — Trading Parameters

```yaml
trading:
  mode: backtest          # backtest | testnet | live
  pairs:                  # 6 pair likuid (fokus sampai edge terbukti)
    - BTC/USDT
    - ETH/USDT
    - SOL/USDT
    - BNB/USDT
    - XRP/USDT
    - DOGE/USDT
  timeframes:             # 5m = base; 15m = konteks tren
    - 5m
    - 15m
  context_timeframes:     # disimpan untuk fitur konteks (aktif saat retrain Fase 2)
    - 1h
    - 4h
  base_timeframe: 5m      # timeframe fitur/sinyal/backtest (harus ada di timeframes)
  default_market: futures # spot | futures — default market
  max_leverage: 5         # Maximum leverage for futures
```

#### `model` — Deep Learning Model

```yaml
model:
  input_window: 30             # Harus sama dengan checkpoint yang dipakai
  labels:                      # Sumber tunggal label training/backtest
    mode: triple               # return | triple
    horizon_bars: 6            # mode return: 6 bar (30 menit @5m)
    neutral_threshold: 0.002   # mode return: |future_return| ≤ 0.2% → Neutral
    triple:                    # mode triple: barrier pertama yang tersentuh
      take_profit: 0.003       # +0.3% (dipilih dari barrier sweep)
      stop_loss: 0.003         # -0.3% (simetris → kelas long/short seimbang)
      horizon_bars: 12         # vertical barrier 60 menit @5m
  retrain_interval_hours: 24   # Retrain model every N hours
  # CNN-LSTM branch — versi ringan untuk training CPU
  cnn:
    filters: [32, 64]
    kernel_sizes: [3, 5]
    dropout: 0.3
  lstm:
    hidden_size: 64
    num_layers: 1
    dropout: 0.2
    bidirectional: false
    attention: false
  transformer:
    d_model: 64
    nhead: 4
    num_layers: 2
    dim_feedforward: 128
    dropout: 0.1
  training:
    batch_size: 256
    epochs: 50
    window_stride: 2            # every other window (halves RAM on 100k+ windows)
    learning_rate: 0.001
    weight_decay: 0.0001
    scheduler: cosine           # cosine | step | plateau
    early_stopping_patience: 10
    validation_split: 0.15
    test_split: 0.10
    use_class_weights: false
    use_weighted_sampler: true  # balanced mini-batches
    label_smoothing: 0.1
    focal_loss_gamma: 2.0
    early_stopping_metric: macro_f1
```

#### `signal` — Signal Generation

```yaml
signal:
  confidence_threshold: 0.35    # Sedikit di atas random (0.33) — lebih banyak sinyal scalp
  magnitude_threshold: 0.0003   # 0.03% minimum expected price move
  cooldown_minutes: 5           # 1 bar (5m) — high-frequency scalp signals
  position_size_pct: 0.15       # harus sama dengan risk.max_position_pct
  notify_min_prob: 0.60         # --mode signal: kirim Telegram hanya jika max-prob ≥ ini
  check_interval_sec: 900       # siklus sinyal (VPS 1 core: 15 menit)
```

#### `runtime` — Runtime Constraints (VPS)

```yaml
runtime:
  torch_threads: 1              # VPS 1 core: batasi thread inference
  allow_local_training: false   # --mode train diblokir; training di Kaggle
```

#### `risk` — Risk Management

```yaml
risk:
  max_position_pct: 0.15        # Max 15% of portfolio per scalp trade
  max_concurrent_positions: 8   # Maximum simultaneous open positions
  stop_loss_pct: 0.003          # 0.3% trailing stop-loss (tight scalp risk)
  take_profit_levels: [0.003, 0.005, 0.008]  # TP1 0.3% selaras label triple-barrier
  take_profit_weights: [0.5, 0.3, 0.2]       # % of position to close at each TP
  max_daily_drawdown_pct: 0.05  # 5% daily drawdown halts trading
  max_weekly_drawdown_pct: 0.10 # 10% weekly drawdown halts trading
```

#### `exchange` — Exchange Configuration

```yaml
exchange:
  testnet: true                 # Spot: testnet.binance.vision; Futures: demo.binance.com (mock)
  rate_limit_per_minute: 1200   # API rate limit
  order_type: limit             # limit | market
  slippage_pct: 0.001           # Expected slippage (0.1%)
```

#### `scraping` — Data Collection

```yaml
scraping:
  doh:                        # DNS over HTTPS untuk host Binance
    enabled: true
    resolver: google          # google | cloudflare
    ttl_sec: 300
    timeout_sec: 8
    hosts: [api.binance.com, api1.binance.com, api2.binance.com,
            api3.binance.com, api-gcp.binance.com, fapi.binance.com,
            dapi.binance.com, papi.binance.com, data-api.binance.vision]
  ohlcv:
    history_days: 55            # default bila TF tidak ada di map
    history_days_by_timeframe:  # lookback per TF (Binance tidak dibatasi 60d)
      5m: 120
      15m: 120
      1h: 365
      4h: 365
    update_interval_sec: 60     # Scrape every minute
  orderbook:
    depth: 20                   # Order book levels
    update_interval_sec: 60     # Scrape every minute
  sentiment:
    sources: [cryptopanic, reddit]
    update_interval_sec: 900    # Scrape every 15 minutes
  onchain:
    sources: [whale_alert]
    update_interval_sec: 1800   # Scrape every 30 minutes
```

#### `backtest` — Backtesting Configuration

```yaml
backtest:
  start_date: "2026-04-01"      # Backtest start date
  end_date: "2026-06-08"        # Backtest end date
  initial_capital: 10000.0      # Starting capital in USDT
  commission_spot: 0.001        # Spot commission (0.1%)
  commission_futures: 0.0004    # Futures taker (0.04%)
  slippage: 0.0003              # Simulated slippage (0.03%)
  walk_forward:                 # Walk-forward validation
    train_months: 1
    test_months: 1
    step_months: 1
```

#### `monitoring` — Dashboard & Notifications

```yaml
monitoring:
  dashboard:
    enabled: true
    port: 8501
  telegram:
    enabled: false
    bot_token: ""
    chat_id: ""
  logging:
    level: INFO                 # DEBUG | INFO | WARNING | ERROR
    file: logs/bot.log
    max_bytes: 10485760         # 10MB per log file
    backup_count: 5             # Keep 5 rotated log files
```

---

## Usage

### CLI Commands

```bash
python main.py --mode <MODE> [OPTIONS]
```

| Option | Description |
|--------|-------------|
| `--mode` | Operating mode: `backtest`, `testnet`, `live`, `signal`, `train`, `scrape` |
| `--config` | Path to custom config.yaml (default: `./config.yaml`) |
| `--pairs` | Override trading pairs (e.g., `BTC/USDT ETH/USDT`) |
| `--symbols` | Override symbols for training/scraping |
| `--log-level` | Override log level: `DEBUG`, `INFO`, `WARNING`, `ERROR` |

### Backtest Mode

Replays the pipeline over historical data using an **explicitly trained checkpoint**
(`models/saved/ensemble_best.pt`). Backtest **tidak** akan melatih model diam-diam —
jika checkpoint tidak ada, proses berhenti dengan pesan error.

```bash
python main.py --mode backtest
```

**What it does:**
1. Loads historical OHLCV data from Parquet files
2. Computes features for each bar
3. Generates predictions using the trained model
4. Simulates signal → risk → execution pipeline
5. Outputs performance metrics (Sharpe, Sortino, drawdown, win rate, etc.)

**Output includes:**
- Total return, annualized return
- Sharpe ratio, Sortino ratio, Calmar ratio
- Maximum drawdown, daily/weekly drawdown
- Win rate, profit factor, average win/loss
- Monthly returns breakdown
- Per-symbol performance stats

### Train Mode

Trains or retrains the deep learning model:

```bash
python main.py --mode train
```

**What it does:**
1. Loads and prepares features from historical data
2. Creates sliding windows for time-series input (`model.input_window`)
3. Builds direction/magnitude labels dari `model.labels` (horizon & threshold)
4. Trains the CNN-LSTM + Transformer ensemble
5. Uses cosine annealing LR scheduler with early stopping (metric: macro F1)
6. Saves the best model checkpoint to `models/saved/`

**Training tips:**
- Ensure you have at least 90 days of scraped data
- Training on GPU is ~10x faster than CPU
- Adjust `model.training.epochs` and `early_stopping_patience` in config

### Training on Kaggle GPU (tanpa buka Colab manual)

Repo ini membundel kode + parquet (~12 MB) menjadi dataset privat Kaggle,
lalu kernel GPU menjalankan `python main.py --mode train`:

```bash
# 1) build bundle, upload dataset (create/version), push kernel
python kaggle/build_bundle.py --run

# 2) pantau & ambil output
kaggle kernels status faturahmanalul/bot-cryptov2-train
kaggle kernels output faturahmanalul/bot-cryptov2-train -p kaggle_out
```

Auth: set `KAGGLE_API_TOKEN` (token `KGAT_...` dari Kaggle → Settings → API)
atau simpan di `kaggle.json` (gitignored). Output kernel berisi checkpoint
`models/saved/*.pt`, manifest snapshot, dan log training.

> **GPU butuh verifikasi nomor telepon.** Akun Kaggle yang belum diverifikasi
> tetap bisa push kernel, tapi runtime-nya **CPU** — metadata di sisi Kaggle
> tetap menunjukkan `enable_gpu: true` + `machine_shape: NvidiaTeslaT4`, jadi
> status metadata bukan bukti. Cek dengan kernel diagnostik:
>
> ```bash
> kaggle kernels push -p kaggle/diag
> kaggle kernels output faturahmanalul/gpu-diag -p gpu_diag_out
> ```
>
> Output GPU yang sehat: `nvidia-smi` ada, `/dev/nvidia*` ada, dan
> `torch ... cuda build: 12.x`. Kalau `nvidia-smi: not found` dan
> `torch ...+cpu`, akun belum eligible — verifikasi nomor telepon di
> Kaggle → Settings → Phone Verification, lalu push ulang kernel training.
> Kernel berjalan tanpa internet (deps di-vendor), jadi tidak perlu enable
> internet.

### Scrape Mode

Fetches historical and real-time data:

```bash
python main.py --mode scrape
```

**What it does:**
1. Scrapes OHLCV klines for all pairs (5m/15m + 1h/4h konteks, full rebuild; Binance primary via DoH, yfinance fallback)
2. Fetches order book snapshots
3. Collects news sentiment from CryptoPanic/Reddit
4. Retrieves on-chain whale alert data
5. Stores everything in Parquet/SQLite

### Data QA

```bash
python tools/data_qa.py            # gate (exit 1 kalau gagal)
python tools/data_qa.py --no-fail  # laporan saja
```

Checks per pair/timeframe: coverage vs expected bars (≥95%), gap interior
(maks 3 bar berturut-turut), **span lookback ≥95% dari yang diminta**
(mendeteksi sumber dengan history lebih pendek), duplikat timestamp, dan bar
harga tidak valid. Gap dari outage sumber data yang terdokumentasi
(`data/known_gaps.json`) dilaporkan terpisah dan tidak menggagalkan gate —
data **tidak** diisi secara sintetis. Output: `data/qa_report.json`.

### Testnet Mode

Runs live trading on Binance testnet:

```bash
python main.py --mode testnet
```

**What it does:**
1. Connects to Binance testnet (spot: `testnet.binance.vision`, futures: `demo.binance.com` mock)
2. Starts the LiveOrchestrator with APScheduler
3. Periodically scrapes data, computes features, generates signals
4. Executes trades on testnet with simulated money
5. Sends Telegram notifications (if configured)
6. Runs the Streamlit dashboard on port 8501

### Signal Mode (Telegram only — no orders)

```bash
python main.py --mode signal
```

Runs the same scrape → feature → prediction loop, but **never places orders**.
It logs signals to SQLite and sends Telegram alerts for signals whose
max direction probability is at least `signal.notify_min_prob` (default 0.60).
Use this to collect forward-test signal precision before enabling any
execution. Requires only `monitoring.telegram` credentials (no API keys).

### Deployment (VPS 1 core + Kaggle)

VPS produksi hanya **1 core**: bot berjalan di sana, sedangkan training dan
eksperimen berat dijalankan di **Kaggle GPU**. Detail lengkap (alur checkpoint,
PM2, checklist) ada di [`plans/deployment.md`](plans/deployment.md).

Ringkasan:
- VPS: `python main.py --mode signal` (atau `--mode testnet`), `--pairs` 3 pair,
  `runtime.torch_threads: 1`, `signal.check_interval_sec: 900`, dashboard off.
- Kaggle: `python kaggle/build_bundle.py --run` → unduh
  `models_saved/ensemble_best.pt` → `scp` ke `models/saved/` di VPS.
- `--mode train` sengaja diblokir di VPS (`runtime.allow_local_training: false`).

### Live Mode

⚠️ **Use with extreme caution — trades real money!**

```bash
python main.py --mode live
```

Same as testnet mode but connects to production Binance API. Requires `BINANCE_LIVE_API_KEY` and `BINANCE_LIVE_API_SECRET` in `.env`.

**Safety checklist before going live:**
- [ ] Backtested extensively with positive results
- [ ] Walk-forward validation shows consistent performance
- [ ] Monte Carlo simulation shows acceptable risk
- [ ] Risk parameters are conservative
- [ ] Tested on testnet for at least 1 week
- [ ] Telegram notifications are working
- [ ] You understand you can lose money

---

## Module Documentation

### Storage Layer

**[`storage/config.py`](storage/config.py)** — Singleton configuration manager that loads `config.yaml` and `.env`. Access via `get_config()`.

```python
from storage.config import get_config
config = get_config()
api_key, api_secret = config.get_api_keys("testnet")
```

**[`storage/parquet_store.py`](storage/parquet_store.py)** — Manages Parquet file storage for OHLCV, orderbook, and feature data.

```python
from storage.parquet_store import ParquetStore
store = ParquetStore(base_dir="data")
store.save_ohlcv(df, "BTC/USDT", "1h")
df = store.load_ohlcv("BTC/USDT", "1h", start=start_dt, end=end_dt)
```

**[`storage/sqlite_store.py`](storage/sqlite_store.py)** — Manages SQLite database for sentiment, trade logs, and signals.

```python
from storage.sqlite_store import SQLiteStore
store = SQLiteStore(db_path="data/raw/sentiment/bot_data.db")
store.save_sentiment("BTC/USDT", "positive", 0.85, "cryptopanic", "Title", "url")
store.save_trade("BTC/USDT", "spot", "buy", 50000.0, 0.001)
```

### Scrapers

All scrapers inherit from [`scrapers/base_scraper.py`](scrapers/base_scraper.py) which provides rate limiting and retry logic.

| Scraper | File | Data |
|---------|------|------|
| OHLCV | [`scrapers/ohlcv_scraper.py`](scrapers/ohlcv_scraper.py) | Binance klines 5m/15m (fallback yfinance) |
| Order Book | [`scrapers/orderbook_scraper.py`](scrapers/orderbook_scraper.py) | Bid/ask depth snapshots |
| Sentiment | [`scrapers/sentiment_scraper.py`](scrapers/sentiment_scraper.py) | CryptoPanic + Reddit news |
| On-Chain | [`scrapers/onchain_scraper.py`](scrapers/onchain_scraper.py) | Whale alerts and large transfers |

### Feature Engineering

**[`features/pipeline.py`](features/pipeline.py)** — [`FeaturePipeline`](features/pipeline.py:29) orchestrates all feature computation:

1. **Technical indicators** ([`features/technical.py`](features/technical.py)): RSI, MACD, ATR, Bollinger Bands, EMA/SMA, Stochastic, OBV, MFI, ADX, CCI, Williams %R, Ichimoku
2. **Sentiment features** ([`features/sentiment_features.py`](features/sentiment_features.py)): Aggregated sentiment scores, news volume
3. **Order book features** ([`features/orderbook_features.py`](features/orderbook_features.py)): Bid/ask imbalance, spread, depth pressure
4. **Multi-timeframe merge** ([`features/multi_timeframe.py`](features/multi_timeframe.py)): Merges fitur per timeframe (5m base + 15m konteks) dengan forward-fill alignment

### Deep Learning Models

The ensemble model ([`models/ensemble.py`](models/ensemble.py)) combines three branches:

```
Input Features (30 timesteps × N features)
        │
        ├─── CNN Branch ──────────────▶ [Local patterns]
        │    (Conv1D layers)                │
        │                                  │
        ├─── BiLSTM + Attention ──────▶ [Temporal dependencies]
        │    (Bidirectional LSTM)           │
        │                                  ├─── Concatenate ──▶ Multi-Task Head
        └─── Transformer ─────────────▶ [Complex relationships]     │
             (Transformer Encoder)            │                     ├── Direction (3-class softmax)
                                              │                     ├── Magnitude (linear)
                                              │                     └── Confidence (sigmoid)
```

**Multi-task output:**
- **Direction**: Long / Short / Neutral (3-class softmax)
- **Magnitude**: Expected % price move (linear regression)
- **Confidence**: Prediction confidence 0-1 (sigmoid)

**Key files:**
- [`models/cnn_lstm.py`](models/cnn_lstm.py) — CNN and BiLSTM+Attention branches
- [`models/transformer_branch.py`](models/transformer_branch.py) — Transformer encoder branch
- [`models/ensemble.py`](models/ensemble.py) — Combines branches with multi-task head
- [`models/trainer.py`](models/trainer.py) — Training loop with early stopping
- [`models/predictor.py`](models/predictor.py) — [`Prediction`](models/predictor.py:29) dataclass and [`Predictor`](models/predictor.py:78) inference wrapper
- [`features/labels.py`](features/labels.py) — label modes (`return`, `triple` barrier)
- [`models/calibration.py`](models/calibration.py) — temperature scaling, ECE, top-confidence precision

### Labels & Confidence

- **Label modes** (`model.labels.mode`): `return` (sign of forward return) or
  `triple` (first barrier hit: TP/SL/vertical horizon). The active model uses
  `triple` with **TP 0.3% / SL 0.3% / 12 bars**, which keeps long/short classes
  balanced and matches how the risk manager actually exits.
- **Confidence**: the trained confidence head is constant (~0.5), so it is
  **not** usable as a filter. Filtering uses `max(direction_probs)` instead;
  on walk-forward, the top-20% most confident predictions reached ~0.89 signal
  precision (vs ~0.67 average).
- **Calibration**: temperature scaling is available
  ([`models/calibration.py`](models/calibration.py)) but adds no ranking value
  here (ECE is already ~0.04); it is kept for monitoring and future work.

### Signal Generation

**[`signals/generator.py`](signals/generator.py)** — [`SignalGenerator`](signals/generator.py:123) converts model predictions into [`TradeSignal`](signals/generator.py:49) objects:

| Model Output | Signal Decision |
|-------------|-----------------|
| Long + High confidence (>0.85) | LONG via **futures** with leverage (up to 5x) |
| Long + Moderate confidence | LONG via **spot** |
| Short | SHORT via **futures** (always) |
| Neutral or Low confidence | HOLD (no trade) |

Threshold confidence/magnitude berasal dari `config.yaml` (`signal.confidence_threshold`,
`signal.magnitude_threshold`). Untuk mode sinyal Telegram, alert hanya dikirim
jika `max(direction_probs) ≥ signal.notify_min_prob` (default 0.60).

**[`signals/formatting.py`](signals/formatting.py)** — format pesan Telegram
(HTML): pair, aksi, market, confidence, entry, SL, TP, probabilitas per kelas.

**[`signals/filters.py`](signals/filters.py)** — [`SignalFilter`](signals/filters.py:56) applies pre-trade filters:

- **Cooldown**: Minimum time between signals per pair
- **Trend alignment**: Signal must align with EMA trend
- **Volatility**: Reject signals during extreme volatility
- **Volume**: Reject signals with insufficient volume
- **Confidence/Magnitude**: Minimum thresholds

### Execution & Risk Management

**[`execution/position_tracker.py`](execution/position_tracker.py)** — [`PositionTracker`](execution/position_tracker.py:167) manages all open positions and trade history. Tracks stop-loss and take-profit levels with partial close support.

**[`execution/risk_manager.py`](execution/risk_manager.py)** — [`RiskManager`](execution/risk_manager.py:54) is the central authority:

- **Position sizing**: Max 15% of portfolio per trade
- **Concurrent positions**: Max 8 simultaneous
- **Stop-loss**: 0.3% trailing stop-loss
- **Take-profit**: Scaled TP at 0.3%, 0.5%, 0.8% (closes 50%, 30%, 20%)
- **Drawdown limits**: 5% daily / 10% weekly halts all trading
- **Commission tracking**: Spot (0.1%) and futures (0.04% taker)

**[`execution/exchange.py`](execution/exchange.py)** — [`ExchangeClient`](execution/exchange.py:63) wraps ccxt for Binance spot and futures with order management.

### Backtesting

**[`backtest/engine.py`](backtest/engine.py)** — [`BacktestEngine`](backtest/engine.py:99) simulates the full pipeline bar-by-bar with:
- Slippage simulation (0.03% default)
- Commission simulation (spot/futures rates)
- Signal → Risk → Execution pipeline replay
- Equity curve tracking with [`EquityPoint`](backtest/engine.py:62)

**[`backtest/analytics.py`](backtest/analytics.py)** — [`Analytics`](backtest/analytics.py:135) computes comprehensive [`PerformanceMetrics`](backtest/analytics.py:32):
- Sharpe, Sortino, Calmar ratios
- Maximum drawdown, daily/weekly drawdown
- Win rate, profit factor, average win/loss
- Monthly returns, per-symbol stats
- Total commission and slippage costs

**[`backtest/walk_forward.py`](backtest/walk_forward.py)** — Rolling train/test window validation (default 1-month train, 1-month test).

**[`backtest/monte_carlo.py`](backtest/monte_carlo.py)** — Trade resampling for confidence intervals on equity, drawdown, and Sharpe.

### Orchestrator

**[`orchestrator.py`](orchestrator.py)** — [`LiveOrchestrator`](orchestrator.py) uses APScheduler to:
1. Scrape data at configured intervals
2. Compute features and generate signals
3. Execute approved trades (**disabled in `--mode signal`**)
4. Update portfolio tracking
5. Send notifications (signal mode: Telegram-only, max-prob filtered)

Modes:
- `testnet` / `live`: full loop with exchange connection and order execution
- `signal`: no exchange connection, no orders; logs signals to SQLite and sends
  Telegram alerts above `signal.notify_min_prob`, price read from the latest
  stored close

### Monitoring

**[`monitoring/dashboard.py`](monitoring/dashboard.py)** — Streamlit dashboard showing:
- Real-time portfolio value and equity curve
- Open positions with PnL
- Recent trade history
- Signal log with model predictions
- Risk metrics and drawdown status

```bash
streamlit run monitoring/dashboard.py --server.port 8501
```

**[`monitoring/notifier.py`](monitoring/notifier.py)** — [`TelegramNotifier`](monitoring/notifier.py) sends:
- Trade entry/exit alerts
- Daily P&L summaries
- Drawdown warnings
- Model retrain notifications

---

## Testing

### Run All Tests

```bash
cd bot-cryptov2
pytest tests/ -v
```

### Run with Coverage

```bash
pytest tests/ -v --cov=. --cov-report=term-missing
```

### Run Specific Test File

```bash
pytest tests/test_position_tracker.py -v
pytest tests/test_integration.py -v
```

### Test Suite Overview

| Test File | Coverage | Tests |
|-----------|----------|-------|
| [`test_position_tracker.py`](tests/test_position_tracker.py) | Position, ClosedTrade, PositionTracker | 30+ tests |
| [`test_risk_manager.py`](tests/test_risk_manager.py) | RiskConfig, RiskManager | 20+ tests |
| [`test_signal_filters.py`](tests/test_signal_filters.py) | FilterConfig, SignalFilter | 25+ tests |
| [`test_signal_generator.py`](tests/test_signal_generator.py) | TradeSignal, SignalGenerator | 30+ tests |
| [`test_signal_formatting.py`](tests/test_signal_formatting.py) | Telegram HTML formatting | 2 tests |
| [`test_backtest_analytics.py`](tests/test_backtest_analytics.py) | PerformanceMetrics, Analytics | 15+ tests |
| [`test_integration.py`](tests/test_integration.py) | Full pipeline (prediction → signal → risk → position → analytics) | 12+ tests |
| [`test_data_qa.py`](tests/test_data_qa.py) | QA gate, known gaps, 1h→4h resample | 15 tests |
| [`test_snapshot.py`](tests/test_snapshot.py) | Snapshot manifest + feature paths | 3 tests |
| [`test_doh.py`](tests/test_doh.py) | DoH resolver, caching, getaddrinfo patch | 9 tests |
| [`test_config_features.py`](tests/test_config_features.py) | base + context timeframe selection | 4 tests |
| [`test_pipeline_labels.py`](tests/test_pipeline_labels.py) | label/horizon alignment, norm-only features | 4 tests |
| [`test_labels_calibration.py`](tests/test_labels_calibration.py) | return/triple labels, temperature, ECE | 7 tests |
| [`test_walk_forward_eval.py`](tests/test_walk_forward_eval.py) | metrics, momentum baseline, folds | 7 tests |

**Total: 205 tests passing.**

### Shared Fixtures

[`tests/conftest.py`](tests/conftest.py) provides:
- `sample_ohlcv_df` — 100-bar random walk OHLCV DataFrame
- `sample_features_df` — Features with atr, rsi, ema_20, ema_50
- `sample_prediction` — Long prediction (conf=0.88)
- `sample_short_prediction` — Short prediction (conf=0.90)
- `sample_neutral_prediction` — Neutral prediction (conf=0.45)

---

## Workflow

### Typical Development Workflow

```
1. Scrape data          →  python main.py --mode scrape
2. QA data              →  python tools/data_qa.py
3. Train model          →  python main.py --mode train
4. Backtest strategy    →  python main.py --mode backtest
5. Analyze results      →  Review analytics output
6. Adjust config        →  Tune risk/signal/model parameters
7. Re-backtest          →  Validate improvements
8. Signal-only paper    →  python main.py --mode signal   (Telegram, no orders)
9. Test on testnet      →  python main.py --mode testnet
10. Monitor dashboard   →  streamlit run monitoring/dashboard.py
11. Go live (carefully) →  python main.py --mode live
```

### Spot vs Futures Decision Logic

```
Model Prediction → Direction + Confidence + Magnitude
                          │
                    ┌─────┴─────┐
                    │  Neutral   │──▶ HOLD (no trade)
                    └─────┬─────┘
                          │
                    ┌─────┴─────┐
                    │   Long    │──▶ conf > 0.85? ──▶ YES ──▶ Futures LONG (leverage 1-5x)
                    │           │                   └─ NO  ──▶ Spot LONG
                    └─────┬─────┘
                          │
                    ┌─────┴─────┐
                    │   Short   │──▶ Futures SHORT (always, leverage 1-5x)
                    └───────────┘
```

---

## Troubleshooting

### Common Issues

**`ModuleNotFoundError` when running tests:**
```bash
# Ensure you're in the bot-cryptov2 directory
cd bot-cryptov2
pytest tests/ -v
```

**`ccxt` connection errors:**
- Check your API keys in `.env`
- Ensure testnet keys are untuk spot (`testnet.binance.vision`) / futures mock (`demo.binance.com`)
- Check if Binance testnet is available (sometimes down for maintenance)

**Exchange API unreachable padahal internet jalan (DNS poisoning):**
- Gejala: `ConnectionError`/`SSLError` ke Binance; `api.binance.com` resolve ke IP milik ISP (bukan CloudFront Binance)
- Pastikan `scraping.doh.enabled: true` dan resolver (`google`/`cloudflare`) reachable
- Cek log saat scraper start: `DoH enabled: resolver=..., hosts=...`
- Di jaringan bersih (mis. VPS luar negeri) DoH tetap aman — hanya host Binance yang diresolve via DoH

**Model training is very slow:**
- Install CUDA-enabled PyTorch: `pip install torch --index-url https://download.pytorch.org/whl/cu121`
- Reduce `model.training.epochs` or `model.input_window` in config
- Use fewer trading pairs during development

**Backtest shows no trades:**
- Pastikan model sudah ada: `python main.py --mode train` (backtest tidak auto-train)
- Ensure you have scraped data: `python main.py --mode scrape`
- Check `signal.confidence_threshold` — try lowering it (e.g., 0.35)
- Check `signal.magnitude_threshold` — try lowering it (e.g., 0.0003)
- Pastikan `trading.base_timeframe` sama dengan timeframe yang dipakai training

**Telegram notifications not working:**
- Verify `TELEGRAM_BOT_TOKEN` and `TELEGRAM_CHAT_ID` in `.env`
- Set `monitoring.telegram.enabled: true` in `config.yaml`
- Start a conversation with your bot on Telegram first

**`--mode signal` tidak mengirim apa pun ke Telegram:**
- Pastikan `monitoring.telegram.enabled: true` + token/chat_id terisi
- Alert hanya dikirim jika `max(direction_probs) ≥ signal.notify_min_prob`
  (default 0.60) — turunkan sementara ke 0.45 untuk uji
- Sinyal tetap tercatat di SQLite (`save_signal`) walau Telegram mati

**Training lambat / GPU tidak ada di mesin lokal:**
- Pakai kernel Kaggle GPU: `python kaggle/build_bundle.py --run`
  (akun Kaggle perlu verifikasi nomor telepon untuk akses GPU)

---

## License

MIT
