# Roadmap: Dari Prototype ke Bot Sinyal + Auto-Trade

> Dokumen planning — **bukan** rencana implementasi per-task. Saat satu fase
> mau dikerjakan, fase itu dibuatkan detail rencana eksekusi sendiri
> (task-by-task, test-first) yang merefer ke dokumen ini.
>
> Dibuat: 2026-11-30 · Sumber review kondisi repo: `AGENT.md` §2 dan §6.

---

## Tujuan Jangka Panjang

1. **Bot sinyal trading** — bot memantau pasar secara kontinu dan mengirim
   sinyal **ENTRY/EXIT via Telegram** lengkap dengan pair, arah, confidence,
   entry, SL, TP, dan alasannya. User yang memutuskan eksekusi manual.
   Ini goal pertama karena bisa dievaluasi **murah, cepat, dan tanpa risiko**.
2. **Bot auto-trade** — bot mengeksekusi sendiri dengan manajemen risiko
   ketat, dijalankan bertahap: testnet → uang nyata dalam jumlah kecil.
   Ini hanya setelah bot sinyal terbukti punya edge.

## Non-Goals / Anti-Goals

Hal-hal yang membuat proyek ini **gagal meski technically jalan**:

- Auto-trade uang nyata dengan model yang belum beat baseline.
- Menambah pair / menaikkan leverage / memperbesar posisi sebelum edge
  terbukti di paper trading.
- Menambah kompleksitas baru (indikator baru, model baru, exchange baru)
  sebelum fondasi (data + label + eksekusi) beres.

## Prinsip Pengambilan Keputusan

1. **Sinyal dulu, eksekusi belakangan.** Sinyal bisa diukur presisinya tanpa
   risiko; order nyata tidak bisa di-undo.
2. **Satu sumber kebenaran untuk label & threshold.** Semua skew
   train/serve (lihat `AGENT.md` §6.1) dihapus di Fase 0.
3. **Baseline dulu, baru model.** Model DL wajib mengalahkan baseline
   sederhana (always-neutral, momentum naif, buy-and-hold) di data
   out-of-sample. Kalau tidak, lanjut berarti buang waktu.
4. **Gate per fase.** Tidak naik fase sebelum kriteria keluar terpenuhi.
   Gate yang di-skip = risiko uang nyata.

## Kondisi Awal (ringkasan review Nov 2026)

- Kode lengkap dan modular; test suite ada; backtest/orchestrator/testnet jalan.
- Model terakhir degenerate: test accuracy ~20% vs baseline ~63%, magnitude
  MAE 1.9% vs target TP 0.5–1.2% — **belum ada edge**.
- Data cuma ~55 hari (5m/15m) untuk 17 pair, banyak meme coin.
- Eksekusi live belum pernah direkonsiliasi dengan fill exchange
  (74 trades tercatat PnL 0.0).
- Ada beberapa skew label/window/TF antara training, backtest, dan
  orchestrator; README sebagian outdated.
- Proyek dorman sejak Juni 2026.

---

## Fase 0 — Stabilisasi & Housekeeping · ~1–2 hari · ✅ SELESAI (2026-11-30)

**Tujuan: repo jujur dan konsisten sebelum kerja serius dimulai.**

- [x] Commit yang belum ter-commit: `ecosystem.config.js`, `requirements.txt`;
      `data/state.json` dipindah ke `.gitignore` (state runtime, bukan kode).
- [x] Hapus jalur quick-train di `main.py::run_backtest` — backtest memakai
      checkpoint eksplisit dan gagal jelas kalau tidak ada.
- [x] Satu-kan definisi label & window ke **satu blok config**
      (`model.labels: {horizon_bars, neutral_threshold}`, `model.input_window`,
      `trading.base_timeframe`) yang dibaca training, backtest, dan orchestrator.
- [x] Fix `orchestrator.py` `primary_tf` → `trading.base_timeframe` (5m).
- [x] Fix path log dobel `logs/logs/` → `logs/`.
- [x] Sync `README.md` dan `plans/architecture.md` ke realitas.
- [x] Pisahkan requirements dev (`requirements.txt`) vs VPS py3.9
      (`requirements-vps.txt`); buang dependency yang tidak di-import.

**Gate Fase 0 — terpenuhi:**
- `pytest tests/ -v` → **148 passed**
- backtest tanpa checkpoint → error jelas, exit 1, tanpa training diam-diam
- backtest dengan checkpoint → load model dan selesai (uji 2 hari, 1 pair)
- tidak ada lagi dua definisi label; README/arsitektur match kode

## Fase 1 — Fondasi Data · ~1–2 minggu · ✅ SELESAI (2026-11-30)

**Tujuan: data cukup panjang, bersih, dan reproducible.**

- [x] Scrape ulang penuh dengan **rebuild** (file lama ditimpa, bukan append):
      5m/15m **120 hari** + **1h/4h 365 hari** sebagai konteks, sumber
      **Binance spot via DoH** (USDT asli, 4h native).
- [x] Kurangi pair 13 → **6 pair likuid** (BTC, ETH, SOL, BNB, XRP, DOGE).
- [x] Data QA otomatis (`tools/data_qa.py`): coverage, gap, duplikat,
      bar invalid, outlier return (report-only) → `data/qa_report.json`.
- [x] Hapus duplikasi pohon data (`data/raw/{ohlcv,orderbook}`) →
      tree tunggal `data/` via `tools/migrate_data_tree.py` (dry-run +
      verifikasi superset sebelum hapus).
- [x] Snapshot reproducibility: `storage/snapshot.py` menulis
      `data/snapshots/<ts>[-label]/{config.yaml,manifest.json}`
      (hash sha256 per file), dipanggil otomatis di awal `--mode train`.

**Gate Fase 1 — terpenuhi:**
- QA: **24/24 pair-timeframe PASS** (coverage 99.59–100%)
- Gap: tidak ada gap **tak dikenal** > 3 bar; gap outage sumber
  terdokumentasi di `data/known_gaps.json` dan dilaporkan terpisah
- Duplikat 0, bar invalid 0
- Feature pipeline deterministik: hash identik pada dua run

**Deviasi dari draft awal (dicatat):**
1. **1h/4h belum masuk feature pipeline.** Data sudah disimpan sebagai
   `trading.context_timeframes`, tetapi mengaktifkannya sekarang mengubah
   jumlah fitur dan merusak checkpoint lama (Predictor memotong kolom
   secara buta). Aktivasi dilakukan bersamaan dengan retrain Fase 2.
2. **Sumber data: Binance via DoH.** Jaringan build mem-poison DNS biasa
   (queries ke 1.1.1.1/8.8.8.8 dikembalikan ke IP blokir ISP), tapi
   TCP/TLS/HTTP ke IP asli Binance bisa. Solusi: `scrapers/doh.py`
   (DoH + patch getaddrinfo, allowlist host). yfinance tetap fallback;
   `data/known_gaps.json` hanya relevan untuk fallback itu.
3. Gate gap dipertajam: gap >3 bar hanya gagal kalau **tidak** tercakup
   allowlist outage. Coverage tetap ≥95%. Ditambah **span gate**: span data
   harus ≥95% dari lookback yang diminta (mendeteksi truncation diam-diam
   saat fallback ke sumber ber-history pendek).
4. Lookback 5m/15m dinaikkan 55 → **120 hari** setelah Binance (via DoH)
   menghapus batas 60 hari yfinance → ~34.6k bar/pair untuk 5m.

## Fase 2 — Signal Engine MVP · ~2–4 minggu · **GOAL #1: BOT SINYAL**

**Tujuan: bot mengirim sinyal Telegram yang kualitasnya TERUKUR — tanpa
satu pun order dikirim.**

- [x] **Infra training GPU (prasyarat):** Kaggle bundle+kernel otomatis
      (`python kaggle/build_bundle.py --run`, GPU T4). Menghindari Colab
      manual; checkpoint diunduh via `kaggle kernels output`. **GPU butuh
      verifikasi nomor telepon akun** — cek `kaggle/diag` sebelum training.
- [x] **Baseline v2 retrained (2026-12-01, CPU)** pada dataset Binance 120
      hari: test macro-F1 **0.553** (checkpoint lama 0.204). Catatan: label
      masih **90% neutral** → akurasi 0.811 di bawah baseline 0.90;
      redesign label wajib sebelum klaim edge.
- [x] **Label sweep (Kaggle T4, 2026-12-01):** 6 varian horizon × threshold,
      fitur `_norm`-only. Semua varian F1 test ≈ 0.47–0.52 (baseline trivial
      ≈ 0.21–0.30). Kandidat: **H=24 bar / 0.5%** (val 0.516 / test 0.501,
      kelas seimbang) atau H=6 / 0.2% (actionable 55%). Detail:
      `plans/eval/2026-12-01-label-sweep.md`.
- [x] **Walk-forward + presisi + momentum baseline (2026-12-01):** 4 fold
      (train 45d / val 7d / test 15d, step 15d), 15 epoch. Hasil terbaik
      H=6/0.2%: F1 **0.399**, presisi sinyal **0.308**, coverage 0.69;
      H=24/0.5%: F1 0.350 / presisi 0.219; baseline momentum F1 0.202 /
      presisi 0.218, neutral F1 0.236–0.313. **Gate Fase 2 BELUM lolos** —
      presisi masih di bawah breakeven (~47% untuk TP 0.5% / SL 0.3% +
      fee). Detail: `plans/eval/2026-12-01-walk-forward.md`.
- [x] **Fitur konteks 1h/4h aktif (2026-12-01):** `Config.feature_timeframes()`
      (base + context) dipakai training/backtest/orchestrator/eksperimen →
      139 → **245 fitur `_norm`**. Walk-forward ulang: F1 **0.565**
      (sebelumnya 0.350–0.399), presisi sinyal **0.496** (H=6/0.2%,
      coverage 0.61) dan 0.476 (H=24/0.5%). Masih tipis vs breakeven ~0.55
      (dengan slippage). Detail: `plans/eval/2026-12-01-walk-forward-context.md`.
- [x] **Retrain final H=6/0.2% + konteks (kernel v7, 2026-12-01):** val
      macro-F1 0.664, **test F1 0.656** / acc 0.653; recall long 0.68 /
      short 0.66 / neutral 0.63. **Confidence head belum terkalibrasi**
      (avg conf benar 0.617 vs salah 0.621) → filter confidence belum bisa
      dipakai. Detail: `plans/eval/2026-12-01-final-retrain-context.md`.
- [x] **Triple-barrier + kalibrasi (walk-forward 2026-12-01):** triple
      TP 0.5%/SL 0.3%/H=12 mengalahkan return: F1 **0.595 vs 0.579**,
      presisi sinyal **0.633 vs 0.517** (di atas breakeven ~0.55).
      Presisi top-20% confidence **0.883** (top-10% 0.927) vs momentum 0.320.
      Temperature scaling tidak menambah nilai (ECE mentah sudah ±0.04;
      ranking tidak berubah) — filter max-prob mentah sudah efektif.
      Detail: `plans/eval/2026-12-01-walk-forward-triple-calibration.md`.
- [x] **Adopsi label triple-barrier** (`model.labels.mode: triple`).
- [x] **Retrain final triple labels (2026-12-01, kernel GPU v8):** val
      macro-F1 **0.679** (epoch 13), test F1 **0.638** / acc 0.654;
      recall long 0.54 / short 0.66 / neutral 0.78. Fallback CPU: val 0.673 /
      test 0.636 (pembanding). Catatan: barrier asimetris → **short 51.5% vs
      long 25.9%** (bias kelas); confidence head konstan 0.5 (pakai
      max-prob, bukan head). Detail:
      `plans/eval/2026-12-01-final-retrain-triple.md`.
- [x] **Seimbangkan barrier (2026-12-01):** symmetric **TP 0.3%/SL 0.3%/H12**
      → long 35.8% / short 36.9% (rasio 0.97, sebelumnya 0.48). Walk-forward
      indikatif 2 pair/3 fold: F1 **0.522** / presisi sinyal **0.551** vs
      asimetris 0.488/0.485. Config diubah.
      **Retrain balanced selesai (CPU):** val F1 **0.656** (epoch 11, stop 21),
      test F1 **0.591** / acc 0.625; distribusi test **long 43.1% / short
      44.9% / neutral 12.0%** (bias short hilang; F1 test turun dari 0.638
      asimetris). **Konfirmasi 6-pair/4-fold:** presisi sinyal **0.666**
      (coverage 0.67) — tertinggi vs asimetris 0.651, 0.4/0.4 0.621,
      0.5/0.5 0.556. Detail:
      `plans/eval/2026-12-01-barrier-balance.md` dan
      `plans/eval/2026-12-01-walk-forward-barrier-sweep.md`.
- [ ] Ritual evaluasi tiap retrain: walk-forward + Monte Carlo + laporan
      per-pair; simpan hasil di `plans/eval/` sebagai jejak keputusan.
- [x] **Mode `python main.py --mode signal` (2026-12-01):** orchestrator
      jalan normal tapi **HANYA mengirim Telegram** (pair, arah, confidence,
      entry, SL, TP, probabilitas) + log semua sinyal ke SQLite. Tidak ada
      order; exchange tidak dikoneksikan. Filter: hanya kirim jika
      max-prob ≥ `signal.notify_min_prob` (0.60). `risk.take_profit_levels`
      diselaraskan ke [0.3%, 0.5%, 0.8%]. Smoke test 1 pair OK.
      **Belum** dijalankan 3–4 minggu untuk mengukur presisi forward.
- [ ] Evaluasi retrospective otomatis: bandingkan sinyal terkirim vs harga
      aktual N-menit kemudian → hitung presisi & profit factor sinyal.

**Gate Fase 2 (wajib sebelum lanjut):**
- Model beat baseline di walk-forward out-of-sample (accuracy & macro F1).
- ≥3–4 minggu sinyal berjalan dan tercatat; profit factor sinyal >1.3
  pada evaluasi paper, atau presisi arah terukur konsisten.
- Sinyal tidak spam: jumlah sinyal per hari masuk akal, cooldown bekerja.
- Jika setelah 2–3 iterasi model masih kalah dari baseline → **decision
  point**: pivot ke timeframe lebih tinggi (15m/1h), fitur lebih
  sederhana, atau model lebih sederhana (mis. gradient boosting di atas
  fitur yang sama). Jangan memaksakan DL kalau datanya memang belum cukup.

## Fase 3 — Paper Trading End-to-End · ~2–4 minggu

**Tujuan: mesin eksekusi terbukti BENAR — masih tanpa uang nyata
(testnet spot / demo futures `demo.binance.com`).**

- [ ] **Rekonsiliasi posisi**: sumber kebenaran status posisi = fill
      exchange (fetch open orders/positions tiap siklus), bukan asumsi
      in-memory. Bug "74 trades PnL 0.0" harus tuntas di sini.
- [ ] Verifikasi partial take-profit & trailing stop terhadap harga
      testnet nyata, bukan harga asumsi.
- [ ] Ukur slippage nyata (market order di testnet) dan bandingkan dengan
      asumsi `backtest.slippage` — kalau beda jauh, backtest diperbaiki.
- [ ] Dashboard menampilkan posisi & PnL langsung dari exchange.
- [ ] **Kill switch manual via Telegram command**: `/stop` (halt sinyal
      baru) dan `/flatten` (tutup semua posisi). Wajib teruji.
- [ ] Orchestrator persist features (fix recompute tiap siklus —
      `AGENT.md` §6.2) supaya loop live hemat CPU di VPS.

**Gate Fase 3:** ≥4 minggu paper trading tanpa mismatch posisi; hasil
paper (PF, win rate, drawdown) konsisten dengan backtest — degradasi
<30%; drawdown terkendali di batas config; kill switch teruji berkali
kali.

## Fase 4 — Auto-Trade Dana Kecil · ~2–4 minggu · **GOAL #2: AUTO-TRADE**

**Hanya setelah Gate Fase 3. Tidak bisa dinegosiasikan.**

- [ ] Checklist go-live (ditulis di README + harus dicentang semua):
  model beat baseline · paper trading 4 minggu sehat · notifikasi jalan ·
  kill switch teruji · retrain terjadwal jalan.
- [ ] Hard caps konservatif di `config.yaml` (lebih ketat dari sekarang):
  ≤1–2% equity per posisi, leverage ≤2x, maksimal 3 posisi concurrent,
  daily drawdown 3% → halt, weekly 6% → halt + alert Telegram.
- [ ] Dana kecil yang **siap hilang 100%** (mis. $100–200).
- [ ] Audit log setiap order (alasan sinyal, fitur saat entry, harga fill
  vs sinyal) + notifikasi Telegram untuk semua event.
- [ ] Review harian minggu pertama — auto-trade diberhentikan jika
  perilaku menyimpang dari paper trading.

**Gate Fase 4:** 2–4 minggu live kecil dengan perilaku sesuai paper
(eksekusi, PnL, drawdown) tanpa insiden.

## Fase 5 — Operasional & Skalabilitas · berkelanjutan

- [ ] Docker + CI (pytest + lint di setiap push).
- [ ] Retraining terjadwal otomatis + **monitor drift** (bandingkan
  performa model di window data terbaru vs saat dilatih; drift besar →
  alert + auto-halt sinyal).
- [ ] Deployment PM2/Docker yang tidak hardcode path python3.9.
- [ ] Tambah pair **satu per satu**, hanya di fase ini, dengan evaluasi
  sinyal per pair dulu (bukan langsung auto-trade).
- [ ] (Opsional) Registry strategi: >1 model/timeframe dengan alokasi.

---

## Ringkasan & Estimasi

| Fase | Keluaran | Estimasi* |
|---|---|---|
| 0 Stabilisasi | Repo konsisten, skew label hilang | 1–2 hari |
| 1 Fondasi Data | Dataset bersih + QA | 1–2 minggu |
| 2 Signal MVP | **Bot sinyal Telegram** ✅ Goal #1 | 2–4 minggu |
| 3 Paper Trading | Eksekusi terverifikasi + kill switch | 2–4 minggu |
| 4 Live Kecil | **Auto-trade** ✅ Goal #2 | 2–4 minggu |
| 5 Operasional | Maintainable & bisa dikembangkan | berkelanjutan |

\* Estimasi mengasumsikan kerja sampingan (beberapa jam per hari di
akhir pekan + bot berjalan background). Total realistis **~2–3 bulan**
sampai live kecil. Kalau dikerjakan full-time bisa dipersingkat —
yang tidak boleh dipersingkat adalah **durasi observasi** di Gate
Fase 2 dan 3 (butuh minggu berjalan sungguhan, bukan jam kerja).

## Risiko Utama & Mitigasi

1. **Model mungkin tidak akan beat baseline di 5m** (noise sangat tinggi,
   data cuma ~60 hari). Mitigasi: decision point di Gate Fase 2 — pivot
   timeframe/fitur/model. Ini hasil normal, bukan kegagalan proyek.
2. **Slippage + fee memakan edge kecil** di scalping. Mitigasi: diukur
   nyata di Fase 3; kalau PF anjlok vs backtest, naikkan target timeframe.
3. **Fill exchange ≠ asumsi internal** (bug 74 trades). Mitigasi:
   rekonsiliasi jadi item pertama Fase 3, bukan tambahan belakangan.
4. **Overfitting ritual**: semua keputusan threshold diambil dari
   walk-forward out-of-sample, bukan dari hasil test set yang sama
   berkali-kali.

## Cara Fase Dieksekusi

Saat sebuah fase mau dikerjakan:

1. Buat rencana implementasi detail **khusus fase itu** (task-by-task,
   test-first, checkbox) yang merefer ke dokumen ini.
2. Kerjakan task demi task dengan test hijau per task, commit sering.
3. Cek Gate sebelum menyatakan fase selesai.
4. Update `AGENT.md` §2 (status) dan tabel di atas saat fase tuntas.
