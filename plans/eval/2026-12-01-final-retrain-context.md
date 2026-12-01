# Final retrain dengan konteks 1h/4h — 2026-12-01 (Kaggle T4)

Checkpoint: `models/saved/ensemble_best.pt` (lokal, gitignored).
Konfigurasi: 6 pair, 5m/15m + konteks 1h/4h → **245 fitur `_norm`**,
label **H=6 bar (30 menit) / threshold 0.2%**, window 30, stride 2,
103.788 window, batch 256, early stopping patience 10.

## Hasil

| Split | Metrik | Nilai |
|---|---|---|
| Val (best, epoch 8) | macro-F1 | **0.6643** |
| Val | accuracy | 0.6660 |
| Test | macro-F1 | **0.6561** |
| Test | accuracy | 0.6534 |
| Test | magnitude MAE | 0.0021 (0.21%) |
| Test | long recall | 0.681 (n=2.810) |
| Test | short recall | 0.662 (n=2.876) |
| Test | neutral recall | 0.631 (n=4.691) |

- Training berhenti di epoch 18 (best epoch 8); 18 epoch × ~7–8 detik
  (GPU T4).
- Distribusi test seimbang: long 27.1% / short 27.7% / neutral 45.2%.

## Temuan penting: confidence head belum terkalibrasi

`avg_confidence_correct = 0.6167` vs `avg_confidence_incorrect = 0.6206`
— praktis tidak ada pemisahan. Artinya **filter "hanya kirim sinyal
confidence tinggi" belum bisa dipakai**; confidence head perlu dilatih ulang
/ dikalibrasi (temperature scaling) atau diganti proxy (mis. margin antara
probabilitas kelas).

## Catatan metodologis

- Angka test di sini berasal dari **10% terakhir** data (satu split), bukan
  gate. Gate tetap **walk-forward 4 fold**: F1 0.565, presisi sinyal 0.496
  (H=6/0.2%, konteks) — masih tipis vs breakeven ~0.55 dengan slippage.
- Backtest smoke (2 hari, BTC/ETH) hanya memastikan checkpoint load dengan
  245 fitur dan pipeline konsisten — bukan ukuran performa.

## Berikutnya

1. **Kalibrasi confidence** (temperature scaling pada val set) lalu ukur
   presisi sinyal pada top-X% confidence.
2. **Triple-barrier labels** (TP/SL/horizon) agar label selaras eksekusi.
3. Walk-forward ulang setelah keduanya.
