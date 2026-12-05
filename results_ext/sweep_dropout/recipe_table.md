# Recipe sweep (paper protocol fixed: 100 epochs, Adam 1e-4, L2 1e-4)

| variant | override | final acc | best acc | Fano L2..L6 | eig1 L6 | noise L6 | minutes |
|---|---|---|---|---|---|---|---|
| p80 | `{"data": {"batch_size": 32}, "model": {"dropout_mode": "classic", "keep_prob": 0.8}}` | 0.8945 | 0.8988 | 0.15 0.27 0.40 0.52 0.60 | 20.1% | 0.0246 | 14.6 |
| p40 | `{"data": {"batch_size": 32}, "model": {"dropout_mode": "classic", "keep_prob": 0.4}}` | 0.8302 | 0.8350 | 0.24 0.40 0.51 0.57 0.65 | 21.7% | 0.0311 | 14.6 |

Paper: Fano L2..L6 = 0.16/0.42/0.48/0.60/0.67, eig1 L6 = 24.6%, noise L6 = 0.0195, best acc ≈ 0.90.

Analysis problems:
- `p80`: TypeError: delta_i_bounded() got an unexpected keyword argument 'S'
- `p40`: TypeError: delta_i_bounded() got an unexpected keyword argument 'S'
