# Reproduction summary — dropout-induced correlated variability

Model: six-layer CNN, channels [64, 64, 128, 128, 256, 256], MC dropout p=0.5, CIFAR-10.

## 1. Training

| tag | epochs | final test acc | best test acc | params |
|-----|--------|----------------|---------------|--------|
| seed0 | 100 | 0.8626 | 0.8659 | 1.19 M |

## 2. Variability statistics (final model)

| layer | noise corr | p | eig1 (%) | residue | 1-unit | 2-units | 3-units | between ch. | align(im,im) | align(noise,signal) |
|-------|-----------|---|----------|---------|--------|---------|---------|-------------|--------------|---------------------|
| L2 | 0.0135 | 0.0e+00 | 18.8 | 0.0047 | 0.1947 | 0.0480 | 0.0003 | 0.0270 | 0.746 | 0.786 |
| L3 | 0.0098 | 0.0e+00 | 16.1 | 0.0058 | 0.2935 | 0.0510 | -0.0003 | 0.0172 | 0.929 | 0.906 |
| L4 | 0.0069 | 5.5e-298 | 17.0 | 0.0069 | 0.3868 | 0.1117 | 0.0097 | 0.0094 | 0.927 | 0.941 |
| L5 | 0.0057 | 0.0e+00 | 15.8 | 0.0043 | 0.3151 | 0.0608 | 0.0032 | 0.0091 | 0.946 | 0.941 |
| L6 | 0.0314 | 0.0e+00 | 22.6 | 0.0038 | 0.3557 | 0.0974 | 0.0170 | 0.0498 | 0.913 | 0.914 |

## 3. SVM decoder (Fig. 5)

| neurons | accuracy (correlated) | accuracy (shuffled) | Δ acc | d' (correlated) | d' (shuffled) | Δ d' |
|---------|----------------------|---------------------|-------|-----------------|---------------|------|
| 10 | 0.2894 | 0.2900 | +0.0006 | 0.903 | 0.915 | +0.011 |
| 50 | 0.4997 | 0.5054 | +0.0057 | 1.359 | 1.402 | +0.043 |
| 100 | 0.5794 | 0.5904 | +0.0110 | 1.560 | 1.627 | +0.067 |
| 150 | 0.6225 | 0.6375 | +0.0150 | 1.695 | 1.782 | +0.087 |
| 200 | 0.6448 | 0.6626 | +0.0178 | 1.752 | 1.854 | +0.102 |
| 250 | 0.6579 | 0.6781 | +0.0202 | 1.802 | 1.918 | +0.116 |

## 4. Four uses of dropout (Fig. 6)

| trials | unshuffled | shuffled | mc | classic |
|--------|------|------|------|------|
| 1 | 0.8335 | 0.8335 | 0.8335 | 0.8625 |
| 2 | 0.8387 | 0.8445 | 0.8550 | 0.8625 |
| 5 | 0.8375 | 0.8519 | 0.8630 | 0.8625 |
| 10 | 0.8359 | 0.8534 | 0.8645 | 0.8625 |
| 20 | 0.8368 | 0.8573 | 0.8710 | 0.8625 |
| 50 | 0.8370 | 0.8588 | 0.8725 | 0.8625 |
| 100 | 0.8386 | 0.8591 | 0.8735 | 0.8625 |
| 200 | 0.8384 | 0.8587 | 0.8755 | 0.8625 |
| 500 | 0.8386 | 0.8586 | 0.8735 | 0.8625 |
| 1000 | 0.8388 | 0.8586 | 0.8735 | 0.8625 |

## 5. What to compare with the paper

| quantity | paper |
|----------|-------|
| noise correlation | small, positive, all layers; largest in L6 (~0.1) |
| first eigenmode | up to ~50% of the shared variance |
| distance dependence | 1-unit > 2-units > 3-units (3-unit not significant in L2/L3) |
| alignment (image-image) | significant in all layers; ~0.4 in L2, 0.8–1.0 later |
| alignment (noise-signal) | ~0.85–0.95, significant |
| SVM accuracy | shuffled > correlated, gap grows with neuron count (~0.48 → 0.51) |
| four dropout usages | unshuffled < shuffled < classic ≈ Monte-Carlo |

