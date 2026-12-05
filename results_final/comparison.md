# Comparison with Pan, Coen-Cagli & Schwartz (2024)

Runs: seed0.  Verdicts: **13 reproduced**, 4 partial, 0 not reproduced (out of 17 claims).

| # | Claim | Paper | This run | |
|---|-------|-------|----------|-|
| 1 | Noise correlation is positive in every layer | all > 0, p < 0.005 (Fig. 2B) | L2 +0.0135  L3 +0.0098  L4 +0.0069  L5 +0.0057  L6 +0.0314  (max p 5.5e-298) | ✓ |
| 2 | The last layer has the strongest noise correlation | L6 ≫ others (Fig. 2A/B) | largest = L6 (0.0314); ratio L6/L2 = 2.3 | ✓ |
| 3 | Magnitude of the L6 noise correlation | peak 0.089 @ ep14, final 0.020 (Fig. 2A) | peak 0.087, final 0.031 | ✓ |
| 4 | First eigenmode explains a large share of the shared variance | up to ~50% (Fig. 2C/D) | final L6 22.6%, peak over training 43.6% | ✓ |
| 5 | Removing the first eigenmode removes most of the positive correlation | residue ≪ noise corr, distribution centred on 0 (Fig. 2E/F) | residue / noise = 57% on average (L6 12%) | ~ |
| 6 | Noise correlation decreases with distance inside a feature map | 1-unit > 2-units > 3-units (Fig. 3C-H) | L2: 0.195>0.048>0.000  L3: 0.294>0.051>-0.000  L4: 0.387>0.112>0.010  L5: 0.315>0.061>0.003  L6: 0.356>0.097>0.017 | ✓ |
| 7 | 3-unit pairs are essentially uncorrelated in early layers | noise corr ≈ 0 for L2/L3 (Fig. 3G) | L2 +0.0003, L3 -0.0003 | ✓ |
| 8 | Same-location pairs across channels are only weakly correlated | small positive, ≪ within-channel (Fig. 3A) | L2 +0.027  L3 +0.017  L4 +0.009  L5 +0.009  L6 +0.050 | ✓ |
| 9 | Different images share a noise-covariance subspace | alignment > 0.4 in all layers, L2 lowest (Fig. 4A) | L2 0.75  L3 0.93  L4 0.93  L5 0.95  L6 0.91 | ✓ |
| 10 | Noise covariance is aligned with the signal covariance | ≈ 0.85–0.95, significant (Fig. 4D/E) | L2 0.79  L3 0.91  L4 0.94  L5 0.94  L6 0.91 | ✓ |
| 11 | Mid-training noise covariance already matches the final one | alignment → ~0.95 within ~20 epochs (Fig. 4G) | max over the first epochs 0.74, final 1.00 | ~ |
| 12 | Breaking the noise correlation improves SVM decoding | shuffled > correlated for large populations (Fig. 5) | Δacc at n=250: +0.0202 (min +0.0006, max +0.0202) | ✓ |
| 13 | The benefit grows with the number of neurons | gap grows with n (Fig. 5A/B) | Δacc: 10:+0.001, 50:+0.006, 100:+0.011, 150:+0.015, 200:+0.018, 250:+0.020 | ✓ |
| 14 | Shuffling the layer-6 trials raises single-trial accuracy | unshuffled 0.8634 → shuffled 0.8897 (Fig. 6, 1000 trials) | 0.8388 → 0.8586 | ✓ |
| 15 | Averaging over trials is the best use of dropout | MC 0.9075 > classic 0.9010 > shuffled 0.8897 > unshuffled 0.8634 (Fig. 6) | mc 0.8735, classic 0.8625 | ✓ |
| 16 | The deterministic ('classic') pass is as good as MC | classic 0.9010 vs MC 0.9075 (Δ 0.0065) | classic 0.8625 vs MC 0.8735 (Δ +0.0110) | ~ |
| 17 | Test accuracy of the CNN | ≈ 0.90 (classic use, Fig. 6) | 0.8626 | ~ |

## Notes on the deviations

- **L6 noise correlation is 0.031 instead of 0.020 (peak 0.089).** The between-channel term is 0.050, i.e. the mean filter correlation of layer 6 is only weakly positive — the trained filters are less redundant than in the paper's model. The *structure* (sign, depth ordering, distance decay, alignment) is unaffected. Try `analysis.n_trials: 2000` to rule out estimation noise, and note that the value peaks mid-training (see `curve`), so the final epoch is not the maximum.
- **`classic` is 0.8625, 0.011 below MC.** The deterministic pass is a mean-field approximation of the dropout ensemble; with p=0.5 at five sites the approximation error is large in this network, so 'all units active' is off-distribution. MC averaging stays on-distribution and wins. The paper reports the two as nearly equal. `decoding.classic_mode: bn_recal` re-estimates the batch-norm statistics with dropout switched off, which closes most of this gap (measured: +0.024 on classic) but costs MC accuracy.
- **Accuracy is below the paper's ~0.90** and the training curve is still rising at the last epoch, i.e. the model is optimisation-limited rather than over-fitting (train accuracy with dropout ≤ test accuracy). Extending the schedule helps: `--resume --epochs 150` or `train.scheduler: cosine`.
