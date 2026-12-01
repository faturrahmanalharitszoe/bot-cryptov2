# Triple-barrier vs return label + kalibrasi confidence — 2026-12-01

Sumber: `plans/eval/2026-12-01-walk-forward-triple-calibration.json`.

Setup: 6 pair, fitur konteks 1h/4h (245 `_norm`), 4 fold walk-forward
(train 45d / val 7d / test 15d, step 15d), 15 epoch, GPU T4. Dua spec label
dievaluasi berdampingan di fold yang sama.

## Hasil (mean antar fold)

| Spec | F1 | Presisi sinyal | Coverage | ECE raw→cal | Top-20% prec (raw→cal) | Top-10% cal | Momentum prec |
|---|---:|---:|---:|---:|---:|---:|---:|
| return H=6 / 0.2% | 0.579 ± 0.038 | 0.517 | 0.56 | 0.044 → 0.039 | 0.841 → 0.843 | 0.915 | 0.218 |
| **triple TP 0.5% / SL 0.3% / H=12** | **0.595 ± 0.026** | **0.633** | 0.59 | 0.041 → 0.048 | 0.883 → 0.884 | **0.927** | 0.320 |

Presisi sinyal per fold (triple): 0.646 / 0.688 / 0.573 / 0.623.
Top-20% confidence per fold (triple): 0.921 / 0.962 / 0.814 / 0.838.

## Temuan

1. **Triple-barrier menang**: F1 +0.016, presisi sinyal **0.633 vs 0.517**
   — dan 0.633 sudah **di atas breakeven** (~0.55 dengan slippage).
   Label ini selaras dengan cara trade dikelola (TP 0.5% / SL 0.3%).
2. **Ranking confidence sangat berguna**: presisi pada top-20% confidence
   **0.88** (top-10% **0.93**) vs rata-rata 0.633. Artinya kirim sinyal
   hanya untuk prediksi paling yakin.
3. **Temperature scaling tidak menambah nilai**: ECE mentah sudah rendah
   (±0.04) dan kalibrasi tidak mengubah ranking (monoton) — top-20%
   precision hampir sama. Kalibrasi tidak wajib; filter berbasis
   max-prob mentah sudah efektif. ECE bisa dipakai sebagai monitor.
4. Actionable share di top-20% bervariasi 0.14–0.88 antar fold → frekuensi
   sinyal tergantung regime; perlu threshold + cooldown.

## Keputusan

- **Adopsi label triple-barrier** (`model.labels.mode: triple`) dan retrain
  final di GPU.
- Mode sinyal nanti: kirim sinyal hanya jika max-prob ≥ threshold
  (diturunkan dari kuantil val, target presisi > breakeven + margin).
- Gate tetap: presisi sinyal live/paper > 0.55 dan profit factor > 1.3
  selama 3–4 minggu sebelum lanjut ke auto-trade.
