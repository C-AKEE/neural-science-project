# Recipe sweep (paper protocol fixed: 100 epochs, Adam 1e-4, L2 1e-4)

| variant | override | final acc | best acc | Fano L2..L6 | eig1 L6 | noise L6 | I L6 | dI L6 | c_eff L6 | minutes |
|---|---|---|---|---|---|---|---|---|---|---|
| p70 | `{"data": {"batch_size": 32}, "model": {"dropout_mode": "classic", "keep_prob": 0.7}}` | 0.8938 | 0.8947 | 0.18 0.33 0.48 0.59 0.66 | 20.3% | 0.0267 | 4.43 | -0.001 | +0.07 | 37.8 |
| p60 | `{"data": {"batch_size": 32}, "model": {"dropout_mode": "classic", "keep_prob": 0.6}}` | 0.8777 | 0.8848 | 0.21 0.37 0.52 0.62 0.69 | 21.3% | 0.0305 | 3.73 | -0.003 | +0.11 | 37.5 |

Paper: Fano L2..L6 = 0.16/0.42/0.48/0.60/0.67, eig1 L6 = 24.6%, noise L6 = 0.0195, best acc ≈ 0.90.
