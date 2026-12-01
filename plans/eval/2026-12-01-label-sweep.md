# Label sweep — 2026-12-01 (Kaggle T4)

Sumber data mentah: `plans/eval/2026-12-01-label-sweep.json`.

Setup: 6 pair × 5m/15m, 120 hari, 139 fitur `_norm` (raw dibuang — sama
dengan yang dilihat model saat inference), window 30, stride 2, 103.788
window, split time-ordered (15% val, 10% test), 20 epoch, GPU T4.

| H (bar) | threshold | neutral | actionable | val F1 | test F1 | test acc | majority acc | long recall | short recall | neutral recall |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 6 | 0.2% | 45.2% | 54.8% | 0.509 | 0.474 | 0.478 | 0.452 | 0.41 | 0.66 | 0.41 |
| 6 | 0.3% | 60.4% | 39.6% | 0.492 | 0.475 | 0.494 | 0.604 | 0.54 | 0.59 | 0.45 |
| 12 | 0.3% | 47.4% | 52.6% | 0.480 | 0.468 | 0.470 | 0.474 | 0.47 | 0.63 | 0.37 |
| 12 | 0.5% | 66.7% | 33.3% | 0.479 | 0.488 | 0.545 | 0.667 | 0.49 | 0.56 | 0.55 |
| **24** | **0.5%** | **53.4%** | **46.6%** | **0.516** | **0.501** | **0.530** | **0.534** | **0.45** | **0.48** | **0.59** |
| 12 | 0.8% (status quo) | 83.0% | 17.0% | 0.506 | 0.523 | 0.776 | 0.830 | 0.39 | 0.35 | 0.86 |

## Interpretasi

- Training **sekarang benar-benar belajar** (sebelumnya NaN/collapse karena
  fitur raw 1e9 ikut masuk; lihat `AGENT.md` gotcha #14).
- Model **mengalahkan baseline trivial "selalu neutral"** secara macro-F1:
  baseline = `2a/(1+a)/3` ≈ 0.21–0.30, model ≈ 0.47–0.52.
- Tapi **akurasi tidak mengalahkan majority** di sebagian besar varian —
  wajar karena label diseimbangkan; accuracy bukan metrik utama.
- Threshold 0.8% (status quo) menipu: 83% neutral, recall long/short rendah
  (0.39/0.35). Label ini yang membuat model lama terlihat "akurat".
- Varian dengan kelas seimbang: H=6/T=0.2% (actionable 55%, short recall 0.66)
  dan H=24/T=0.5% (val/test F1 tertinggi, actionable 47%).

## Rekomendasi

**Kandidat utama: H=24 bar (2 jam) / threshold 0.5%.** F1 val/test tertinggi
(0.516 / 0.501) di antara varian seimbang, horizon lebih panjang = sinyal
lebih sedikit tapi lebih bermakna untuk bot sinyal.

**Kandidat agresif: H=6 / 0.2%** kalau ingin frekuensi sinyal tinggi.

Sebelum dipakai produksi, masih perlu:
1. Walk-forward out-of-sample (bukan satu split) + baseline momentum/EMA.
2. Metrik presisi pada sinyal actionable (precision long/short), bukan recall.
3. Kalibrasi confidence.
