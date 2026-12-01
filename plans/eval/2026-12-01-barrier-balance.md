# Penyeimbangan barrier — 2026-12-01

## Keseimbangan kelas (6 pair, 5m 120 hari, tanpa training)

| TP / SL / H | long | short | neutral | rasio L/S |
|---|---:|---:|---:|---:|
| 0.5% / 0.3% / 12 (lama) | 19.9% | **41.1%** | 38.9% | **0.48** |
| **0.3% / 0.3% / 12** | **35.8%** | **36.9%** | 27.3% | **0.97** |
| 0.4% / 0.4% / 12 | 28.7% | 29.9% | 41.4% | 0.96 |
| 0.5% / 0.5% / 12 | 22.8% | 23.7% | 53.5% | 0.96 |
| 0.3% / 0.2% / 12 | 30.9% | 49.9% | 19.2% | 0.62 |
| 0.4% / 0.3% / 12 | 26.5% | 39.6% | 33.9% | 0.67 |

Barrier asimetris (TP > SL) membuat kelas short jauh lebih dominan.
Simetris 0.3%/0.3% paling seimbang (0.97) dengan neutral hanya 27%.

## Walk-forward indikatif (2 pair, 3 fold, 8 epoch — CPU)

| Spec | F1 | Presisi sinyal | Coverage | Top-20% prec |
|---|---:|---:|---:|---:|
| 0.5% / 0.3% | 0.488 | 0.485 | 0.78 | 0.760 |
| **0.3% / 0.3%** | **0.522** | **0.551** | 0.83 | **0.793** |

Symmetric 0.3/0.3 lebih baik di F1 dan presisi sinyal (di semua fold:
0.530 / 0.538 / 0.555 / 0.582 vs 0.493 / 0.462 / 0.496 / 0.487).

## Keputusan

- Config triple diubah ke **TP 0.3% / SL 0.3% / H=12**
  (`model.labels.triple`).
- Retrain final dijalankan (CPU background; GPU walk-forward 6-pair
  4-fold dengan sweep barrier masih antre di Kaggle untuk konfirmasi).

## Catatan

1. Angka walk-forward di atas **indikatif** (2 pair, 3 fold, 8 epoch) —
   konfirmasi penuh menunggu kernel Kaggle.
2. `risk.take_profit_levels` masih [0.5%, 0.8%, 1.2%] sementara label baru
   memakai TP 0.3%. Untuk konsistensi train↔eksekusi, TP/SL eksekusi perlu
   diselaraskan (mis. TP 0.3% / SL 0.3%) saat masuk Fase 3.

## Retrain balanced (2026-12-01, CPU)

- Val F1 **0.656** (epoch 11; early stop epoch 21)
- Test: acc **0.625**, macro-F1 **0.591**, magnitude MAE 0.00097
- Distribusi test: long **43.1%** (recall 0.649) / short **44.9%** (recall 0.580) / neutral **12.0%** (recall 0.706)
- Bias short hilang; test F1 turun dari 0.638 (asimetris) � metrik utama tetap presisi sinyal walk-forward 6-pair/4-fold (pending GPU).

