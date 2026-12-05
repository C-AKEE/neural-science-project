"""Project held-out within-image dropout variance onto training class directions."""
import argparse
import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from sklearn.preprocessing import StandardScaler

from directional_noise_experiment import class_signal_basis, random_basis, write_csv


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("results_ext/l6_natural_alignment"))
    parser.add_argument("--seed", type=int, default=20261126)
    parser.add_argument("--draws", type=int, default=1000)
    args = parser.parse_args()
    if args.draws < 1:
        parser.error("--draws must be positive")
    # Use the actual assignments, including the exact model-specific splits.
    assignments = {}
    source = Path("results_ext/directional_noise_multiseed/directional_noise_image_scores.csv")
    with source.open(encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            if row["layer"] == "L6" and row["condition"] == "intact":
                key = (row["archive"], int(row["image_index"]))
                if key in assignments:
                    raise ValueError(f"Duplicated fold assignment for {key}")
                assignments[key] = int(row["fold"]), int(row["label"])
    folds, models = [], []
    for model in range(5):
        name = f"activations_seed{model}"
        path = Path("results_ext/directional_noise_inputs") / f"{name}.npz"
        with np.load(path, allow_pickle=False) as z:
            data = z["act_L6"].astype(np.float32)
            labels = z["labels"]
            capture_seed = int(z["seed"])
            if len(np.unique(z["image_indices"])) != len(labels):
                raise ValueError("Repeated image in archive")
        n_images, n_trials, n_units = data.shape
        indices, archived_labels = np.array([assignments[name, i] for i in range(n_images)]).T
        if not np.array_equal(archived_labels, labels) or set(indices) != set(range(5)):
            raise ValueError(f"Image or fold mismatch in {name}")
        pairs = []
        for fold in range(5):
            train = data[indices != fold].reshape(-1, n_units)
            scaler = StandardScaler().fit(train)
            means = scaler.transform(train, copy=False).reshape(-1, n_trials, n_units).mean(axis=1)
            basis = class_signal_basis(means, labels[indices != fold]).astype(np.float64)
            residual = scaler.transform(data[indices == fold].reshape(-1, n_units)).astype(np.float64)
            residual = residual.reshape(-1, n_trials, n_units)
            residual -= residual.mean(axis=1, keepdims=True)
            df = len(residual) * (n_trials - 1)
            flat = residual.reshape(-1, n_units)
            cov = flat.T @ flat / df
            rank = basis.shape[1]
            if rank != 9 or not np.isfinite(cov).all() or cov.trace() <= 0:
                raise ValueError(f"Invalid covariance or basis in {name}, fold {fold}")
            def fraction(q):
                return np.sum(q * (cov @ q)) / cov.trace()
            task = fraction(basis)
            rng = np.random.default_rng([args.seed, model, fold])
            controls = [fraction(random_basis(n_units, rank, rng)) for _ in range(args.draws)]
            control = np.mean(controls)
            pairs.append((task, control))
            folds.append(dict(model=model, fold=fold, heldout_images=len(residual),
                              trials=n_trials, units=n_units, rank=rank, total_variance=cov.trace(),
                              class_fraction=task, random_fraction=control, random_sd=np.std(controls),
                              draws=args.draws, rng_seed=args.seed, activation_seed=capture_seed))
        task, control = np.mean(pairs, axis=0)
        models.append(dict(model=model, class_fraction=task, random_fraction=control,
                           class_minus_random_pp=100 * (task-control)))
    args.out.mkdir(parents=True, exist_ok=True)
    write_csv(args.out / "folds.csv", folds)
    write_csv(args.out / "models.csv", models)
    fig, ax = plt.subplots(figsize=(8, 4), layout="constrained")
    for i, row in enumerate(models):
        lo, hi = (100 * row[key] for key in ("random_fraction", "class_fraction"))
        ax.plot([lo, hi], [i, i], color="#afc0c5", zorder=0)
        ax.scatter(lo, i, color="#667988", label="Random 9D" if i == 0 else None)
        ax.scatter(hi, i, color="#00766f", label="Class 9D" if i == 0 else None)
        ax.annotate(f"+{hi-lo:.2f} pp" if hi>=lo else f"{hi-lo:.2f} pp",
                    (max(lo, hi), i), xytext=(9, 0), textcoords="offset points", va="center")
    ax.set(yticks=range(5), yticklabels=[f"Seed {i}" for i in range(5)],
           xlabel="Share of within-image L6 noise variance (%)", title="Natural dropout noise in five CNNs")
    ax.invert_yaxis()
    ax.margins(x=0.20, y=0.20)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.07), ncol=2, frameon=False)
    ax.spines[["top","right"]].set_visible(False)
    fig.savefig(args.out / "paired_variance.png", dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    main()
