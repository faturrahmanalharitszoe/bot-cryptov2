# Barrier sweep walk-forward — 2026-12-01 (6 pair, 4 fold)

Sumber: `plans/eval/2026-12-01-walk-forward-barrier-sweep.json`.
Setup: 6 pair, 245 fitur `_norm` (5m/15m/1h/4h), 4 fold (train 45d / val 7d /
test 15d, step 15d), 15 epoch, GPU T4.

## Hasil (mean antar fold)

| Barrier | F1 | Presisi sinyal | Coverage | Top-20% prec | Top-10% cal | Momentum prec |
|---|---:|---:|---:|---:|---:|---:|
| TP 0.5% / SL 0.3% (asimetris) | 0.595 | 0.651 | 0.61 | 0.901 | 0.941 | 0.320 |
| **TP 0.3% / SL 0.3% (balanced)** | 0.587 | **0.666** | **0.67** | 0.889 | 0.922 | 0.371 |
| TP 0.4% / SL 0.4% | **0.611** | 0.621 | 0.61 | 0.887 | 0.940 | 0.303 |
| TP 0.5% / SL 0.5% | 0.601 | 0.556 | 0.56 | 0.839 | 0.896 | 0.245 |

## Interpretasi

- **Presisi sinyal tertinggi: 0.3/0.3 (0.666)** + coverage tertinggi (0.67)
  — metrik paling relevan untuk bot sinyal.
- 0.4/0.4 punya F1 tertinggi (0.611) tapi presisi lebih rendah (0.621).
- Asimetris 0.5/0.3 presisi 0.651 tapi kelas short 51.5% vs long 25.9%
  (bias eksekusi).
- 0.5/0.5 paling buruk (presisi 0.556, coverage 0.56).

## Keputusan

**Tetap pakai TP 0.3% / SL 0.3% / H=12.** Konfirmasi penuh ini menutup
kekhawatiran bahwa penurunan test F1 model balanced (0.591 vs 0.638) berarti
kualitas sinyal turun — justru presisi sinyalnya paling tinggi.

Model balanced (`models/saved/ensemble_best.pt`) sudah dilatih dengan label
ini. Sisa pekerjaan: selaraskan `risk.take_profit_levels` (masih 0.5/0.8/1.2)
dengan TP label 0.3%, lalu bangun `--mode signal` dengan filter max-prob
(top-20% confidence → presisi ~0.89).
