# Final retrain triple-barrier (CPU fallback) — 2026-12-01

Checkpoint: `models/saved/ensemble_best.pt` (3.25 MB, 245 fitur `_norm`).
Label: triple-barrier TP 0.5% / SL 0.3% / horizon 12 bar.
Retrain dijalankan di **GPU Kaggle (kernel v8)**; fallback CPU juga selesai
(val 0.673 / test 0.636) dan disimpan sebagai `ensemble_best_2026-12-01_triple_cpu.pt`.

## Hasil (GPU)

| Split | Metrik | Nilai |
|---|---|---|
| Val (best, epoch 13) | macro-F1 | **0.6789** |
| Test | macro-F1 | **0.6382** |
| Test | accuracy | 0.6542 |
| Test | magnitude MAE | 0.00147 (0.147%) |
| Test | long recall | 0.544 (n=2.690, 25.9%) |
| Test | short recall | 0.655 (n=5.347, 51.5%) |
| Test | neutral recall | 0.780 (n=2.338, 22.5%) |

Early stopping epoch 23 (best epoch 13).

## Temuan

1. **Class skew dari barrier asimetris**: SL 0.3% lebih mudah tersentuh
   daripada TP 0.5%, sehingga label short (51.5%) jauh lebih banyak dari
   long (25.9%) di test split. Model ikut bias short; recall neutral tinggi
   (0.795) karena kelas ini paling mudah.
2. **Confidence head konstan 0.5** (`avg_conf_correct ≈ avg_conf_incorrect
   ≈ 0.5`) — memang dilatih dengan target konstan 0.5. Jangan pakai head
   confidence; filter sinyal pakai **max(softmax direction)** seperti di
   walk-forward (top-20% confidence → presisi 0.88).
3. Test F1 0.636 konsisten dengan walk-forward triple (0.595) — tidak ada
   kejutan. Backtest smoke (2 hari BTC/ETH) hanya memastikan model load
   dengan 245 fitur (2 trade, -0.05%).

## Berikutnya

1. **Mode `--mode signal`** dengan filter max-prob (threshold dari kuantil
   val) + cooldown; target presisi > breakeven + margin.
2. **Seimbangkan barrier**: pertimbangkan TP 0.3% / SL 0.3% atau TP 0.4% /
   SL 0.4% agar kelas long/short seimbang, lalu walk-forward ulang.
3. Evaluasi paper 3–4 minggu sebelum gate auto-trade.
