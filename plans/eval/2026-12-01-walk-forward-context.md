# Walk-forward dengan fitur konteks 1h/4h — 2026-12-01

Sumber: `plans/eval/2026-12-01-walk-forward-context.json`.
Pembanding: `plans/eval/2026-12-01-walk-forward.md` (tanpa konteks).

Setup identik: 6 pair, fold train 45d / val 7d / test 15d, step 15d, 4 fold,
15 epoch, GPU T4, stride 2, 103.788 window. Bedanya: **fitur konteks 1h/4h
diaktifkan** → 139 → **245 fitur `_norm`**.

## Hasil (mean ± std antar fold)

| Kandidat | F1 konteks | F1 tanpa konteks | Presisi sinyal konteks | Presisi tanpa konteks | Coverage |
|---|---:|---:|---:|---:|---:|
| H=24 / 0.5% | 0.565 ± 0.076 | 0.350 | **0.476** ± 0.079 | 0.219 | 0.47 |
| **H=6 / 0.2%** | **0.565 ± 0.055** | 0.399 | **0.496** ± 0.061 | 0.308 | 0.61 |
| H=12 / 0.8% (lama) | 0.566 ± 0.036 | 0.360 | 0.354 ± 0.087 | 0.100 | 0.19 |

Baseline (sama untuk semua kandidat): momentum F1 0.072–0.202 / presisi
0.059–0.218; always-neutral F1 0.236–0.313.

## Interpretasi

- Fitur konteks 1h/4h adalah **lever terbesar sejauh ini**: macro-F1 naik
  ~0.17–0.21 dan presisi sinyal naik ~0.15–0.25 poin.
- Kandidat terbaik sekarang **H=6 / 0.2%**: presisi sinyal **0.496** dengan
  coverage 0.61 (≈61% bar menghasilkan sinyal arah).
- **Masih tipis untuk trading**: dengan TP 0.5% / SL 0.3% dan fee futures
  0.04% per sisi, breakeven precision ≈ 0.475 (tanpa slippage) dan ≈ 0.55
  dengan slippage 0.03%. Presisi 0.496 belum cukup margin.
- Label 0.8% lama tetap buruk (coverage 0.19, presisi 0.354).

## Status gate Fase 2

Belum lolos (margin terlalu tipis), tapi arahnya jelas: konteks timeframe
bekerja. Berikutnya:
1. Triple-barrier labels (TP/SL/horizon) — label selaras dengan eksekusi.
2. Kalibrasi confidence + filter threshold (presisi pada threshold tinggi,
   bukan rata-rata), agar sinyal yang dikirim hanya yang ber-confidence tinggi.
3. Retrain final dengan H=6/0.2% + konteks, lalu ukur presisi pada
   threshold confidence (mis. top-20% confidence) — target >0.55.
