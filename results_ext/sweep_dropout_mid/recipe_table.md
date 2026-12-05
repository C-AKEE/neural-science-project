# Recipe sweep (paper protocol fixed: 100 epochs, Adam 1e-4, L2 1e-4)

| variant | override | final acc | best acc | Fano L2..L6 | eig1 L6 | noise L6 | I L6 | dI L6 | c_eff L6 | minutes |
|---|---|---|---|---|---|---|---|---|---|---|
| p70 | `{"data": {"batch_size": 32}, "model": {"dropout_mode": "classic", "keep_prob": 0.7}}` | 0.8916 | 0.8922 | 0.18 0.34 0.48 0.61 0.67 | 20.2% | 0.0249 | 4.21 | -0.002 | +0.06 | 38.2 |
| p60 | `{"data": {"batch_size": 32}, "model": {"dropout_mode": "classic", "keep_prob": 0.6}}` | 0.8840 | 0.8840 | 0.21 0.38 0.52 0.63 0.70 | 21.4% | 0.0292 | 3.86 | -0.010 | +0.13 | 41.3 |

Paper: Fano L2..L6 = 0.16/0.42/0.48/0.60/0.67, eig1 L6 = 24.6%, noise L6 = 0.0195, best acc ≈ 0.90.
