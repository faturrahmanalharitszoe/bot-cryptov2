# Walk-forward + signal precision + baseline momentum — 2026-12-01

Sumber: `plans/eval/2026-12-01-walk-forward.json`.

Setup: 6 pair × 5m/15m, 139 fitur `_norm`, window 30, stride 2, 103.788
window. Fold rolling: train 45 hari → val 7 hari → test 15 hari, step 15
hari → **4 fold** (test Sep 23–Okt 8, Okt 8–23, Okt 23–Nov 7, Nov 7–22).
15 epoch per fold, GPU T4. Metrik = mean ± std antar fold.

## Hasil (test window)

| Kandidat | macro-F1 | Presisi sinyal | Coverage | Momentum F1 | Neutral F1 |
|---|---:|---:|---:|---:|---:|
| H=24 / 0.5% | 0.350 ± 0.030 | 0.219 ± 0.040 | 0.49 | 0.179 | 0.257 |
| **H=6 / 0.2%** | **0.399 ± 0.057** | **0.308 ± 0.017** | **0.69** | 0.202 | 0.236 |
| H=12 / 0.8% (lama) | 0.360 ± 0.021 | 0.100 ± 0.014 | 0.26 | 0.072 | 0.313 |

- **Presisi sinyal** = dari semua prediksi actionable (long/short), berapa
  persen yang benar. Baseline momentum: 0.18–0.22 dengan coverage ~100%;
  baseline always-neutral: 0 (tidak pernah actionable).
- Model **mengalahkan kedua baseline** di macro-F1 untuk kandidat H=6/0.2%
  dan H=24/0.5%, tapi **tidak dengan margin yang cukup untuk trading**.

## Verdict jujur

**Gate Fase 2 BELUM terpenuhi.** Presisi sinyal terbaik 0.308 (H=6/0.2%)
jauh di bawah titik impas. Dengan TP 0.5% / SL 0.3% dan fee futures ~0.04%
per sisi, breakeven win-rate ≈ 47%; presisi 31% artinya strategi ini masih
rugi. Label 0.8% lama jelas menipu: akurasi 0.71 tapi presisi sinyal 0.10.

Catatan metodologis penting: angka single-split sebelumnya (F1 0.47–0.52)
**optimistis** — walk-forward turun ke 0.35–0.40. Jangan pakai single split
sebagai dasar keputusan.

## Urutan perbaikan berikutnya (sebelum mode sinyal)

1. **Aktifkan fitur konteks 1h/4h** (data sudah ada, belum masuk pipeline) —
   lever terbesar yang belum dicoba.
2. **Triple-barrier labels** (TP/SL/horizon) supaya label selaras dengan
   cara trade dikelola, bukan sekadar return ±x%.
3. **Kalibrasi confidence** + filter sinyal berdasarkan confidence
   terkalibrasi; ukur presisi pada threshold (bukan rata-rata).
4. Per-pair model atau fitur regime (volatilitas, funding) kalau masih kurang.
5. Evaluasi ulang dengan walk-forward yang sama; gate tetap:
   presisi sinyal actionable > breakeven + margin, profit factor > 1.3.
