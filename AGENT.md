# AGENT.md — Panduan Operasional untuk AI Agent di Repo Ini

> Dokumen ini untuk AI coding agent (atau manusia baru) yang akan bekerja di
> `bot-cryptov2`. Baca sampai selesai sebelum mengubah apa pun. Kondisi repo
> berubah → update file ini juga. Terakhir diperbarui: 2026-11-30 (Fase 0 + Fase 1 selesai).

---

## 1. Apa Proyek Ini

Bot trading crypto berbasis deep learning (ensemble CNN-LSTM + Transformer)
dengan pipeline end-to-end:

1. **Data** — scrape OHLCV (5m/15m), orderbook, sentiment berita, on-chain
2. **Fitur** — ~254 fitur (indikator teknikal, multi-timeframe, sentiment, orderbook)
3. **Model** — ensemble PyTorch, output multi-task: direction (Long/Short/Neutral), magnitude, confidence
4. **Sinyal** — prediksi → `TradeSignal` + filter (cooldown, confidence, magnitude)
5. **Eksekusi** — risk manager → order via ccxt ke Binance (spot + futures)
6. **Evaluasi** — backtest engine event-driven, walk-forward, Monte Carlo

Target jangka panjang: **bot sinyal trading** + **auto-trade**. Urutan kerja
selanjutnya ada di [`plans/roadmap.md`](plans/roadmap.md) — mulai dari sana.

## 2. Status Saat Ini (jujur — baca dulu)

- **Kode: lengkap dan modular.** Semua modul ada dan jalan: `storage/`, `scrapers/`,
  `features/`, `models/`, `signals/`, `execution/`, `backtest/`, `monitoring/`,
  `orchestrator.py`, `main.py` (5 mode). Test suite: 6 file di `tests/`.
- **Model: triple-barrier + konteks 1h/4h (2026-12-01).** `model.labels.mode:
  triple`, kini **TP 0.3% / SL 0.3% / H=12** (symmetric → kelas long/short
  seimbang 35.8%/36.9%, sebelumnya 19.9%/41.1%), 245 fitur `_norm`.
  Walk-forward asimetris lama: F1 0.595 / presisi sinyal 0.633 / top-20%
  confidence 0.883. Walk-forward **indikatif** symmetric 0.3/0.3: F1 0.522 /
  presisi sinyal 0.551, lebih baik dari 0.5/0.3 (0.488/0.485).
  **Retrain balanced selesai (CPU):** val F1 **0.656** (epoch 11, stop 21),
  test F1 **0.591** / acc 0.625; recall long 0.649 / short 0.580 / neutral
  0.706 dengan distribusi test **long 43.1% / short 44.9% / neutral 12.0%**
  (bias short hilang; test F1 turun dari 0.638 asimetris).
  **Konfirmasi 6-pair/4-fold selesai:** presisi sinyal 0.3/0.3 = **0.666**
  (coverage 0.67) vs asimetris 0.651 (0.61), 0.4/0.4 = 0.621, 0.5/0.5 =
  0.556 → barrier seimbang dikonfirmasi yang terbaik untuk sinyal.
  Detail: `plans/eval/2026-12-01-barrier-balance.md`,
  `plans/eval/2026-12-01-walk-forward-barrier-sweep.md`,
  `plans/eval/2026-12-01-walk-forward-triple-calibration.md`,
  `plans/eval/2026-12-01-final-retrain-triple.md`.
  Backup checkpoint: `ensemble_best_2026-06-18.pt`,
  `ensemble_best_2026-12-01_noctx.pt`, `..._return.pt`, `..._triple_asym.pt`,
  `..._triple_cpu.pt`.
- **Data: siap untuk retrain (rebuild 2026-11-30).** 6 pair likuid (BTC, ETH,
  SOL, BNB, XRP, DOGE) × 5m/15m **120 hari** + 1h/4h **365 hari**; konteks
  1h/4h kini **aktif** di feature pipeline (`Config.feature_timeframes()`).
  Sumber **Binance spot via DoH** (USDT asli, 4h native). QA gate
  **24/24 PASS** (coverage & span 100%); tree tunggal `data/ohlcv/`.
  `data/known_gaps.json` hanya relevan kalau jatuh ke fallback yfinance.
- **Live loop: pernah jalan di testnet** (Juni 2026, selalu beberapa menit
  lalu dimatikan). `data/state.json` mencatat 74 trades dengan PnL 0.0 semua
  dan durasi rata-rata <1 detik — kemungkinan besar jejak rollback
  `close_reason="execution_failed"` (order gagal, tapi tetap tercatat
  sebagai trade tertutup). **Posisi belum pernah direkonsiliasi dengan fill
  exchange yang sebenarnya.**
- **Proyek dorman sejak Juni 2026.** Git remote:
  `github.com/faturrahmanalharitszoe/bot-cryptov2`.
- **Fase 0 roadmap selesai (2026-11-30):** label/window/timeframe kini satu
  sumber di `config.yaml` (`model.labels`, `trading.base_timeframe`), quick-train
  di backtest dihapus, path log diperbaiki, requirements dev/VPS dipisah,
  README + arsitektur disinkronkan, `data/state.json` di-ignore.
  Test suite: **163 passed**.
- **Fase 1 roadmap selesai (2026-11-30):** dataset bersih 6 pair, QA otomatis
  (`tools/data_qa.py`), snapshot reproducibility (`storage/snapshot.py`),
  feature pipeline deterministik (hash identik pada 2× run).
- **DoH addendum (2026-11-30):** Binance kini reachable lewat DoH
  (`scrapers/doh.py` + `scraping.doh` di config). Dataset direbuild dari
  Binance: 5m/15m 120 hari (~34.6k bar/pair), USDT asli, 4h native.
  yfinance tetap fallback. Test suite: **182 passed**.

## 3. Perintah

```bash
cd bot-cryptov2
python -m venv venv
venv\Scripts\activate              # Windows (Linux: source venv/bin/activate)
pip install -r requirements.txt    # dev
# VPS Python 3.9: pip install -r requirements-vps.txt

# Alur kerja utama
python main.py --mode scrape       # ambil/refresh data historis (full rebuild)
python tools/data_qa.py            # gate kualitas data (exit 1 jika gagal)
python main.py --mode train        # latih ulang ensemble
python main.py --mode backtest     # simulasi + analytics + Monte Carlo
python main.py --mode testnet      # live loop di Binance testnet/demo
python main.py --mode signal       # Telegram-only signals, NO orders (max-prob filter)
python main.py --mode live         # UANG NYATA — jangan dijalankan (lihat §7)

# Maintenance
python tools/migrate_data_tree.py  # one-off merge data/raw legacy (dry-run default)

# Training GPU di Kaggle (tanpa buka Colab manual)
python kaggle/build_bundle.py --run          # bundle + upload dataset + push kernel
kaggle kernels status faturahmanalul/bot-cryptov2-train
kaggle kernels output faturahmanalul/bot-cryptov2-train -p kaggle_out

# Test
pytest tests/ -v
pytest tests/test_risk_manager.py -v

# Dashboard
streamlit run monitoring/dashboard.py

# Deploy VPS (yang pernah dipakai, via PM2)
pm2 start ecosystem.config.js
```

Secret (API key) hanya di `.env` — template di `.env.example`.

## 4. Peta Kode (alur data)

```
scrapers/ ──▶ data/ (parquet + sqlite) ──▶ features/pipeline.py ──▶ models/predictor.py
                                          │
                                          ▼
                              signals/generator.py + filters.py
                                          │
                                          ▼
                    execution/risk_manager.py ──▶ execution/exchange.py (ccxt)
                                          │
                                          ▼
                            orchestrator.py (APScheduler) ──▶ monitoring/
```

| File | Peran |
|---|---|
| `main.py` | CLI entry: 5 mode (backtest/testnet/live/train/scrape) |
| `orchestrator.py` | Loop live: scrape → sinyal → eksekusi → trailing stop → save state |
| `config.yaml` | SEMUA parameter trading/risk/model/sinyal. Jangan hardcode |
| `storage/config.py` | Singleton `Config` — gabungan `config.yaml` + `.env` |
| `features/pipeline.py` | Semua feature engineering + normalisasi z-score (kolom `_norm`) |
| `features/technical.py` | Indikator dihitung manual dengan pandas/numpy (BUKAN pandas_ta) |
| `models/ensemble.py` | EnsembleModel 3 cabang + head multi-task + load checkpoint |
| `models/trainer.py` | Training loop (focal loss, sampler, early stopping, checkpoint) |
| `signals/generator.py` | Prediksi → `TradeSignal` (BUY/SELL/LONG/SHORT/CLOSE/HOLD) |
| `execution/risk_manager.py` | Sizing, SL/TP, drawdown halt — otoritas utama sebelum order |
| `backtest/engine.py` | Simulasi bar-by-bar dengan komisi + slippage |
| `tools/data_qa.py` | Gate data: coverage, gap, span, duplikat, bar invalid |
| `storage/snapshot.py` | Snapshot config + manifest hash data per training run |
| `scrapers/doh.py` | DoH resolver (patch `socket.getaddrinfo`) untuk host Binance |

## 5. Konvensi

- **Python: target 3.9** (VPS `/usr/local/bin/python3.9`; pins ada di
  `requirements-vps.txt`). Venv lokal saat ini Python 3.12.9 — waspadai
  dependency yang beda perilaku antar versi.
- **Config**: parameter apa pun masuk `config.yaml`; secret masuk `.env`.
  Akses via `get_config()`, jangan pernah hardcode angka trading di kode.
- **Checkpoint model** (`models/saved/*.pt`) **tidak ikut git** (di-ignore).
  Deploy: training di **Kaggle GPU** (`python kaggle/build_bundle.py --run`),
  unduh `ensemble_best.pt`, `scp` ke `models/saved/` di VPS. Detail:
  `plans/deployment.md`.
- **VPS 1 core**: bot saja (`--mode signal`, lalu `testnet`). Wajib
  `runtime.torch_threads: 1`, `signal.check_interval_sec: 900`, pair dibatasi
  3, dashboard dimatikan. `--mode train` diblokir (`allow_local_training:
  false`) — jangan training/backtest penuh di VPS. Install pakai
  `requirements-vps-runtime.txt` + torch CPU wheel (bukan `requirements-vps.txt`).
- **Test dulu**: setiap ubah modul, jalankan test terkait sebelum lanjut.
  Minimum untuk area eksekusi:
  `pytest tests/test_risk_manager.py tests/test_position_tracker.py -v`.
- **Log**: `monitoring/logger.py` (Rich + rotating file). Format konsisten,
  jangan `print()`.

## 6. Gotchas (jebakan yang sudah ketahuan)

1. **Train/serve skew — SUDAH DIPERBAIKI di Fase 0.** Definisi label & window
   sekarang satu sumber di `config.yaml`:
   - `model.labels.horizon_bars: 12` (60 menit @5m) & `neutral_threshold: 0.008`
     → dibaca `features/pipeline.py::compute_for_training`
   - `model.input_window: 30` → harus sama dengan checkpoint yang dipakai
   - `trading.base_timeframe: 5m` → dipakai backtest & orchestrator (bukan
     `timeframes[-1]` lagi)
   - quick-train diam-diam di `run_backtest` sudah dihapus; backtest gagal
     dengan pesan jelas kalau checkpoint tidak ada.
   Jangan reintroduksi label/window hardcode — ubah lewat config.
2. **Orchestrator tidak pernah save features.** `_job_generate_signals`
   memanggil `load_features()` (hampir selalu kosong) lalu compute ulang
   seluruh pipeline tiap siklus — berat di CPU. Compute hasilnya juga tidak
   di-persist.
3. **Windows Defender kadang karantina file `.pt`** saat trainer menyimpan
   checkpoint — makanya ada `EnsembleModel.find_latest_checkpoint()` dan
   ekstensi `.pt` bukan `.pth`. Kalau model "hilang" setelah training,
   cek quarantine Defender dulu.
4. **DNS poisoning ISP → pakai DoH.** Di jaringan build, query DNS biasa
   (termasuk ke 1.1.1.1/8.8.8.8) dikembalikan ke IP blokir ISP, jadi Binance
   tidak konek walau TCP/TLS + HTTP ke IP asli sebenarnya bisa. `scrapers/doh.py`
   me-resolve host Binance via DoH (`scraping.doh`, default dns.google) lalu
   patch `socket.getaddrinfo` (singleton proses). Kalau DoH gagal → fallback
   yfinance (5m/15m ≤60 hari, 1h ≤730 hari; 4h di-resample dari 1h) dan gap
   outage Yahoo dicatat di `data/known_gaps.json` — jangan diisi data sintetis.
5. **Path log dobel — SUDAH DIPERBAIKI.** `monitoring/logger.py` sekarang
   menulis ke `PROJECT_ROOT / log_file` (config `logging.file: logs/bot.log`
   → `logs/bot.log`, bukan `logs/logs/bot.log`).
6. **Dokumentasi sempat OUTDATED — sudah disinkronkan (2026-11-30).**
   README & `plans/architecture.md` kini mengikuti mode scalping 5m/15m,
   indikator manual + `ta`, window 30, dan demo.binance.com. Tetap periksa
   ulang kalau parameter config berubah.
7. **`data/state.json` — SUDAH di-ignore** (state runtime, bukan kode).
8. **`ecosystem.config.js` — SUDAH ter-track.** Catatan: path
   `/usr/local/bin/python3.9` masih hardcode dan hanya jalan di VPS Linux.
9. **Tree data — SUDAH tunggal (Fase 1).** `ParquetStore` default `base_dir`
   sekarang `data/`; legacy `data/raw/{ohlcv,orderbook}` dimigrasi & dihapus
   oleh `tools/migrate_data_tree.py`. Fitur disimpan di
   `data/features/technical/` (sebelumnya salah tulis ke `<repo>/features/`).
10. **`context_timeframes` (1h/4h) baru disimpan, belum masuk feature
    pipeline.** Menambahkannya sekarang mengubah jumlah fitur dan membuat
    checkpoint lama tidak cocok (`Predictor` memotong fitur ekstra secara
    buta berdasarkan urutan kolom). Aktifkan bersamaan dengan retrain Fase 2.
11. **ccxt wajib dibatasi ke spot** (`options.fetchMarkets: ["spot"]`).
    Tanpa itu ccxt ikut memuat market dapi/fapi (`dapi.binance.com`) yang
    tidak ada di allowlist DoH → NetworkError → scraper jatuh ke yfinance
    untuk seluruh sesi. DoH patch bersifat singleton proses (dipasang dari
    OHLCV scraper, orderbook scraper, atau exchange client).
12. **Kaggle bundle/kernel.** Kaggle **auto-extract** zip dataset, dan
    `/kaggle/input` read-only → kernel menyalin repo ke `/kaggle/working`
    sebelum training. Image Kaggle sudah punya torch/pandas/pyarrow (jangan
    pasang torch di `requirements-kaggle.txt`); `ta` di-vendor ke bundle
    (`vendor/ta` + `PYTHONPATH`) karena kernel bisa jalan tanpa internet.
    Token Kaggle baru berformat `KGAT_...` → set env `KAGGLE_API_TOKEN`
    (bukan `kaggle.json` username/key lama). `kaggle/dataset/bundle.zip`
    di-generate dan di-ignore git. **GPU hanya tersedia untuk akun yang
    sudah verifikasi nomor telepon** — kalau tidak, kernel jalan CPU dan
    script fail-fast (exit 2, pesan "GPU not available"). Verifikasi di
    https://www.kaggle.com/settings → Phone Verification. Cek juga kuota
    GPU mingguan (30 jam). Memori: `model.training.window_stride: 2`
    memangkas jumlah window jadi separuh — wajib untuk dataset 100k+ window.
13. **Cek GPU sebelum percaya metadata.** Metadata Kaggle bisa menampilkan
    `enable_gpu: true` + `machine_shape: NvidiaTeslaT4` padahal runtime-nya
    CPU. Bukti diagnostik (`kaggle/diag/gpu_diag.py`): `nvidia-smi` not found,
    `/dev/nvidia*` tidak ada, `torch ...+cpu`. Artinya akun belum eligible
    (verifikasi telepon / kuota). Jalankan `kaggle kernels push -p kaggle/diag`
    lalu cek output sebelum menjalankan kernel training.
14. **Fitur training WAJIB `_norm`-only.** `compute_for_training` membuang
    kolom raw yang punya pasangan `_norm`, dan `Predictor` juga hanya memakai
    `_norm` saat inference. Kode yang memanggil `pipeline.compute()` langsung
    (mis. eksperimen) harus memakai
    `features.pipeline.drop_unscaled_raw_features`. Kalau tidak: model melihat
    fitur raw hingga ~1e9 → **loss NaN di GPU** dan train/serve skew.
    `Trainer` sekarang abort kalau loss non-finite (tidak menyimpan model NaN).
    Eksperimen label: `experiments/label_experiment.py`.

## 7. Safety (WAJIB)

- **JANGAN jalankan `--mode live`.** Model belum profitable (lihat §2) dan
  eksekusi belum direkonsiliasi dengan fill exchange. Live hanya setelah
  semua gate di `plans/roadmap.md` Fase 4 terpenuhi.
- **Jangan commit** `.env`, API key, atau checkpoint `.pt`.
- Sebelum menyentuh `execution/`, `risk_manager.py`, atau `orchestrator.py`:
  jalankan test risk + position tracker, dan pastikan `trading.mode` tetap
  `backtest`/`testnet` di `config.yaml`.
- Ubah parameter risk hanya via `config.yaml` — angka di sana sudah
  konsisten antara `signal.position_size_pct` dan `risk.max_position_pct`;
  jangan ubah satu tanpa yang lain.

## 8. Dokumen Terkait

| File | Isi |
|---|---|
| [`plans/roadmap.md`](plans/roadmap.md) | **Rencana ke depan** — dari kondisi sekarang ke bot sinyal + auto-trade. Mulai dari sini untuk "apa selanjutnya" |
| [`plans/deployment.md`](plans/deployment.md) | Deployment VPS 1 core + alur training/checkpoint dari Kaggle |
| [`plans/architecture.md`](plans/architecture.md) | Desain arsitektur awal (sebagian outdated) |
| `README.md` | Referensi cepat (outdated di beberapa bagian, lihat §6) |
| `train_output.txt` | Log training Juni 2026 (historis) |
