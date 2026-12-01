# Deployment: VPS 1-core (bot) + Kaggle (training)

Konteks: VPS produksi hanya **1 core**, tanpa GPU. Semua pekerjaan berat
(training, sweep label, walk-forward, backtest besar) dijalankan di **Kaggle
GPU (T4)**, lalu hasilnya (checkpoint) dipindahkan ke VPS. VPS hanya
menjalankan bot: scrape ringan, inference, log sinyal, dan Telegram.

## Pembagian peran

| Lingkungan | Peran | Yang dijalankan |
|---|---|---|
| **Kaggle GPU** | Training & eksperimen | `python kaggle/build_bundle.py --run`, kernel `bot-cryptov2-train`, `walkforward-eval`, `label-experiment` |
| **VPS 1 core** | Bot runtime | `python main.py --mode signal` (lalu testnet), Streamlit opsional |
| **Lokal/dev** | Coding & tes | `pytest`, backtest kecil, smoke test |

## Instalasi di VPS (disk 20 GB)

Estimasi setelah install (venv, tanpa cache pip):

| Komponen | Ukuran |
|---|---|
| Python 3.9 + venv | ~50 MB |
| torch CPU + deps | ~1.0–1.5 GB |
| pandas / numpy / pyarrow | ~300–500 MB |
| ccxt + scraper deps | ~150–250 MB |
| kode + data parquet | ~100–200 MB |
| **Total** | **~2–2.5 GB** |

20 GB aman. Yang membuat bengkak adalah **torch CUDA dari PyPI** (~2–3 GB)
dan **pip cache** — hindari keduanya. VPS hanya butuh torch CPU.

```bash
sudo apt-get update
sudo apt-get install -y python3.9 python3.9-venv git

cd /opt
git clone https://github.com/faturrahmanalharitszoe/bot-cryptov2.git
cd bot-cryptov2
python3.9 -m venv venv
source venv/bin/activate
python -m pip install --upgrade pip

# 1) torch CPU-only DULU (jangan dari PyPI biasa — itu menarik CUDA)
pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu

# 2) runtime deps saja (tanpa streamlit/pytest/torch)
pip install --no-cache-dir -r requirements-vps-runtime.txt

# kalau resolver memilih torch yang tidak mendukung py3.9:
# pip install --no-cache-dir "torch==2.4.1" --index-url https://download.pytorch.org/whl/cpu

# opsional: buang cache pip
pip cache purge
```

Verifikasi:

```bash
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
# harus berakhiran +cpu dan False
df -h
du -sh venv
```

**Jangan** install `requirements-vps.txt` (memuat streamlit/pytest) atau
`requirements.txt` (dev) di VPS 1 core. Kalau butuh dashboard, install
`streamlit` terpisah dan jalankan manual.

## Aturan runtime VPS

- `runtime.torch_threads: 1` — inference tidak memakai lebih dari 1 thread.
- `runtime.allow_local_training: false` — `--mode train` **diblokir** dan
  memberi pesan untuk memakai Kaggle. Jangan pernah training di VPS.
- `signal.check_interval_sec: 900` — siklus sinyal tiap 15 menit, bukan tiap
  bar 5 menit. Feature pipeline (245 fitur × 4 timeframe) terlalu berat untuk
  1 core kalau dijalankan tiap menit.
- Kurangi pair: jalankan `python main.py --mode signal --pairs BTC/USDT ETH/USDT SOL/USDT`
  (3 pair) sampai terbukti stabil.
- Dashboard Streamlit: matikan pada VPS 1 core (`monitoring.dashboard.enabled:
  false`) atau jalankan manual saat perlu; ia proses terpisah dan berebut CPU.

## Alur training → VPS

```bash
# 1) di mesin dev: build bundle, upload dataset, push kernel
python kaggle/build_bundle.py --run

# 2) pantau & unduh hasil kernel
kaggle kernels status faturahmanalul/bot-cryptov2-train
kaggle kernels output faturahmanalul/bot-cryptov2-train -p kaggle_out

# 3) kirim checkpoint ke VPS
scp kaggle_out/output/models_saved/ensemble_best.pt user@vps:/path/bot-cryptov2/models/saved/

# 4) restart service di VPS
pm2 restart bot-crypto        # atau systemctl restart bot-crypto
```

Verifikasi setelah copy: model harus punya `in_features=245` (245 fitur
`_norm`). Log startup akan menampilkan `Loaded model ... (input_window=30)`.

### Tanpa Kaggle: salin checkpoint dari mesin lokal

Kalau checkpoint sudah ada di laptop (mis. hasil training lokal), cukup
`scp`. Di **Windows PowerShell**:

```powershell
scp "C:\Personal Project\bot-cryptov2\models\saved\ensemble_best.pt" `
    root@<IP-VPS>:/home/bot-cryptov2/models/saved/
```

Di VPS (pastikan folder ada):

```bash
mkdir -p models/saved
ls -lh models/saved/ensemble_best.pt

# verifikasi kompatibilitas (harus in_features=245)
python -c "from models.ensemble import EnsembleModel; m,_=EnsembleModel.load('models/saved/ensemble_best.pt'); print('in_features', m.in_features)"
```

`models/saved/` sengaja di-gitignore — checkpoint tidak pernah ikut git,
jadi harus disalin manual.

## Environment (.env) di VPS

Telegram dibaca dari `config.yaml` **atau** `.env` (fallback). Minimal:

```bash
cd /home/bot-cryptov2
cp .env.example .env
nano .env
# isi:
#   TELEGRAM_BOT_TOKEN=123456:ABC...
#   TELEGRAM_CHAT_ID=123456789
chmod 600 .env
```

`monitoring.telegram.enabled` boleh tetap `false` — notifier otomatis aktif
jika token dan chat_id tersedia.

## Headless di VPS (PM2 atau systemd)

`ecosystem.config.js` sudah disetel untuk VPS 1 core: `cwd`
`/home/bot-cryptov2`, python dari `venv`, argumen
`--mode signal --pairs BTC/USDT ETH/USDT SOL/USDT`, `OMP/MKL_NUM_THREADS=1`,
`max_memory_restart: 800M`, dan dashboard tidak dijalankan.

### Opsi A — PM2

```bash
cd /home/bot-cryptov2
git pull origin master
npm install -g pm2        # sekali saja
pm2 start ecosystem.config.js --only bot-crypto
pm2 save
pm2 startup               # jalankan perintah sudo yang dicetak

pm2 status
pm2 logs bot-crypto --lines 50
```

Setelah `git pull` berikutnya: `pm2 restart bot-crypto`.

### Opsi B — systemd (tanpa Node)

Buat `/etc/systemd/system/bot-crypto.service`:

```ini
[Unit]
Description=bot-cryptov2 (signal mode)
After=network-online.target
Wants=network-online.target

[Service]
Type=simple
User=root
WorkingDirectory=/home/bot-cryptov2
Environment=PYTHONUNBUFFERED=1
Environment=OMP_NUM_THREADS=1
Environment=MKL_NUM_THREADS=1
ExecStart=/home/bot-cryptov2/venv/bin/python main.py --mode signal --pairs BTC/USDT ETH/USDT SOL/USDT
Restart=always
RestartSec=10
KillSignal=SIGINT

[Install]
WantedBy=multi-user.target
```

```bash
sudo systemctl daemon-reload
sudo systemctl enable --now bot-crypto
systemctl status bot-crypto
journalctl -u bot-crypto -f
```

**Jangan jalankan PM2 dan systemd bersamaan** — satu proses saja. Hentikan
dashboard (`bot-dashboard`) di VPS 1 core; jalankan manual dengan
`nice -n 19` hanya saat dibutuhkan.

## Checklist go-live sinyal (bukan order)

- [ ] Checkpoint hasil Kaggle/lokal sudah di VPS (`in_features=245`)
- [ ] `.env` berisi `TELEGRAM_BOT_TOKEN` + `TELEGRAM_CHAT_ID` (chmod 600)
- [ ] `signal.notify_min_prob` sesuai selera (0.60 default; 0.45 untuk uji)
- [ ] `runtime.allow_local_training: false`, `torch_threads: 1`
- [ ] `signal.check_interval_sec: 900`, pairs dibatasi 3
- [ ] Log & SQLite sinyal terisi setelah 1–2 siklus
- [ ] Monitor load VPS (`top`/`htop`) minimal 24 jam sebelum menambah pair

## Batasan yang perlu diingat

- Inference masih menghitung ulang fitur per siklus; pada 1 core ini
  beberapa detik–belasan detik per pair. Interval 15 menit dan 3 pair dipilih
  agar aman.
- Backtest penuh 6 pair juga berat — jalankan di dev/Kaggle, bukan VPS.
- Jangan menaikkan pair/frekuensi sebelum load VPS terukur stabil.
