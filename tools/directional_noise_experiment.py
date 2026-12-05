"""Directional-noise extension using archived Monte Carlo activation trials.

The analysis keeps every image in exactly one cross-validation fold.  Noise
directions are learned from training images only, then tested on held-out
images.  No model training or original result files are modified.
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC


def trial_shuffle(x: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Independently permute each unit's trials within each image."""
    out = np.empty_like(x)
    for i in range(x.shape[0]):
        for j in range(x.shape[2]):
            out[i, :, j] = x[i, rng.permutation(x.shape[1]), j]
    return out


def class_signal_basis(image_means: np.ndarray, labels: np.ndarray) -> np.ndarray:
    classes = np.unique(labels)
    centroids = np.stack([image_means[labels == c].mean(axis=0) for c in classes])
    centered = centroids - centroids.mean(axis=0, keepdims=True)
    _, singular, vt = np.linalg.svd(centered, full_matrices=False)
    rank = min(len(classes) - 1, int(np.sum(singular > singular[0] * 1e-8)))
    if rank < 1:
        raise ValueError("Training images do not define a nonzero class-signal subspace")
    return vt[:rank].T.copy()


def projected_noise(n: int, basis: np.ndarray, norm: float,
                    rng: np.random.Generator) -> np.ndarray:
    """Draw unit directions in a subspace and give every row equal energy."""
    noise = rng.standard_normal((n, basis.shape[1])) @ basis.T
    lengths = np.linalg.norm(noise, axis=1, keepdims=True)
    if np.any(lengths <= 0):
        raise ValueError("A projected noise sample had zero length")
    return noise * (float(norm) / lengths)


def random_basis(n_units: int, rank: int,
                 rng: np.random.Generator) -> np.ndarray:
    """Create a data-independent orthonormal control with matched rank."""
    q, _ = np.linalg.qr(rng.standard_normal((n_units, rank)), mode="reduced")
    return q[:, :rank]


def validate_controls() -> None:
    rng = np.random.default_rng(12)
    x = rng.normal(size=(4, 19, 8))
    shuffled = trial_shuffle(x, np.random.default_rng(13))
    for image in range(x.shape[0]):
        for unit in range(x.shape[2]):
            if not np.array_equal(np.sort(x[image, :, unit]),
                                  np.sort(shuffled[image, :, unit])):
                raise AssertionError("Trial shuffling changed a unit's marginal samples")

    raw = rng.normal(size=(7, 8))
    task = np.linalg.qr(raw.T)[0][:, :3]
    complete, _ = np.linalg.qr(task, mode="complete")
    orthogonal = complete[:, 3:]
    if not np.allclose(task.T @ orthogonal, 0.0, atol=1e-12):
        raise AssertionError("Task and orthogonal subspaces are not orthogonal")
    target_norm = 3.7
    for basis in (task, orthogonal, np.eye(8)):
        noise = projected_noise(50, basis, target_norm, rng)
        if not np.allclose(np.linalg.norm(noise, axis=1), target_norm,
                           rtol=1e-12, atol=1e-12):
            raise AssertionError("Directional conditions do not have matched energy")


def bootstrap_ci(rows: list[dict], rng: np.random.Generator,
                 n_boot: int = 2000) -> tuple[float, float, float]:
    """Class-stratified bootstrap over images, not repeated trials."""
    labels = np.asarray([int(r["label"]) for r in rows])
    values = np.asarray([float(r["image_accuracy"]) for r in rows])
    classes = np.unique(labels)
    point = float(np.mean([values[labels == c].mean() for c in classes]))
    class_values = [values[labels == c] for c in classes]
    class_draws = np.stack([
        rng.choice(v, size=(n_boot, len(v)), replace=True).mean(axis=1)
        for v in class_values
    ])
    draws = class_draws.mean(axis=0)
    lo, hi = np.quantile(draws, [0.025, 0.975])
    return point, float(lo), float(hi)


def run_archive(path: Path, layers: list[str], sigmas: list[float],
                noise_reps: int, seed: int) -> list[dict]:
    z = np.load(path, allow_pickle=False)
    labels = z["labels"].astype(int)
    image_ids = np.arange(len(labels))
    splitter = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    raw_rows: list[dict] = []

    for layer_index, layer in enumerate(layers):
        key = f"act_{layer}"
        if key not in z.files:
            raise KeyError(f"{path.name} does not contain {key}")
        responses = z[key].astype(np.float32, copy=False)
        if responses.ndim != 3 or responses.shape[0] != len(labels):
            raise ValueError(f"Unexpected response shape for {path.name}:{layer}: "
                             f"{responses.shape}")
        n_images, n_trials, n_units = responses.shape

        for fold, (train_ix, test_ix) in enumerate(splitter.split(image_ids, labels)):
            print(f"[directional-noise] {path.name} {layer} fold "
                  f"{fold + 1}/5 ({len(train_ix)} train, {len(test_ix)} held-out images)",
                  flush=True)
            rng = np.random.default_rng(seed + 1009 * layer_index + 97 * fold)
            train_raw = responses[train_ix].reshape(-1, n_units)
            test_raw = responses[test_ix].reshape(-1, n_units)
            scaler = StandardScaler().fit(train_raw)
            train_x = scaler.transform(train_raw).reshape(len(train_ix), n_trials, n_units)
            test_x = scaler.transform(test_raw).reshape(len(test_ix), n_trials, n_units)

            train_image_means = train_x.mean(axis=1)
            task_basis = class_signal_basis(train_image_means, labels[train_ix])
            rank = task_basis.shape[1]
            random_control_basis = random_basis(n_units, rank, rng)
            complete, _ = np.linalg.qr(task_basis, mode="complete")
            orth_basis = complete[:, rank:]

            residuals = train_x - train_image_means[:, None, :]
            noise_power = float(np.mean(np.sum(residuals * residuals, axis=2)))
            if not np.isfinite(noise_power) or noise_power <= 0:
                raise ValueError(f"Non-positive training noise power in {path.name}:{layer}")

            intact_model = LinearSVC(C=1.0, dual="auto", max_iter=5000,
                                     random_state=seed)
            intact_model.fit(train_x.reshape(-1, n_units),
                             np.repeat(labels[train_ix], n_trials))

            shuffled_train = trial_shuffle(train_x, rng)
            shuffled_model = LinearSVC(C=1.0, dual="auto", max_iter=5000,
                                       random_state=seed)
            shuffled_model.fit(shuffled_train.reshape(-1, n_units),
                               np.repeat(labels[train_ix], n_trials))

            fold_results: dict[tuple[str, float], np.ndarray] = {}
            test_labels = labels[test_ix]
            flat_test = test_x.reshape(-1, n_units)

            pred = intact_model.predict(flat_test).reshape(len(test_ix), n_trials)
            fold_results[("intact", 0.0)] = (pred == test_labels[:, None]).mean(axis=1)

            shuffled_scores = []
            for _ in range(noise_reps):
                shuffled_test = trial_shuffle(test_x, rng)
                pred = shuffled_model.predict(shuffled_test.reshape(-1, n_units))
                pred = pred.reshape(len(test_ix), n_trials)
                shuffled_scores.append((pred == test_labels[:, None]).mean(axis=1))
            fold_results[("trial_shuffled", 0.0)] = np.mean(shuffled_scores, axis=0)

            for sigma in sigmas:
                scale = float(sigma) * np.sqrt(noise_power)
                for condition, basis in (("task_aligned", task_basis),
                                         ("random_subspace", random_control_basis),
                                         ("orthogonal", orth_basis),
                                         ("isotropic", np.eye(n_units))):
                    dim = basis.shape[1]
                    per_image = []
                    for _ in range(noise_reps):
                        noise = projected_noise(len(test_ix) * n_trials, basis,
                                                scale, rng)
                        pred = intact_model.predict(flat_test + noise)
                        pred = pred.reshape(len(test_ix), n_trials)
                        per_image.append((pred == test_labels[:, None]).mean(axis=1))
                    fold_results[(condition, float(sigma))] = np.mean(per_image, axis=0)

            for (condition, sigma), image_acc in fold_results.items():
                for image_ix, value in zip(test_ix, image_acc):
                    raw_rows.append({
                        "archive": path.stem,
                        "layer": layer,
                        "fold": fold,
                        "image_index": int(image_ix),
                        "label": int(labels[image_ix]),
                        "condition": condition,
                        "sigma": sigma,
                        "image_accuracy": float(value),
                        "task_subspace_rank": rank,
                        "n_units": n_units,
                        "noise_power_train_zscore": noise_power,
                        "n_trials": n_trials,
                    })

    return raw_rows


def summarize(rows: list[dict], seed: int) -> list[dict]:
    grouped: dict[tuple[str, str, str, float], list[dict]] = {}
    for row in rows:
        key = (row["archive"], row["layer"], row["condition"], float(row["sigma"]))
        grouped.setdefault(key, []).append(row)
    out = []
    for key, group in sorted(grouped.items()):
        point, lo, hi = bootstrap_ci(
            group, np.random.default_rng(seed + sum(ord(c) for c in "|".join(map(str, key)))))
        out.append({"archive": key[0], "layer": key[1], "condition": key[2],
                    "sigma": key[3], "balanced_accuracy": point,
                    "ci95_low": lo, "ci95_high": hi,
                    "n_images": len(group),
                    "task_subspace_rank": group[0]["task_subspace_rank"],
                    "n_units": group[0]["n_units"],
                    "noise_power_train_zscore": group[0]["noise_power_train_zscore"],
                    "n_trials": group[0]["n_trials"]})
    return out


def paired_contrasts(rows: list[dict], seed: int) -> list[dict]:
    lookup = {(r["archive"], r["layer"], float(r["sigma"]), r["condition"],
               int(r["image_index"])): r for r in rows}
    keys = sorted({(r["archive"], r["layer"], float(r["sigma"]))
                   for r in rows if float(r["sigma"]) > 0})
    out = []
    for archive, layer, sigma in keys:
        image_ids = sorted({int(r["image_index"]) for r in rows
                            if r["archive"] == archive and r["layer"] == layer})
        for left, right in (("task_aligned", "orthogonal"),
                            ("task_aligned", "random_subspace"),
                            ("task_aligned", "isotropic"),
                            ("orthogonal", "isotropic")):
            diffs = []
            for image_ix in image_ids:
                a = lookup[(archive, layer, sigma, left, image_ix)]
                b = lookup[(archive, layer, sigma, right, image_ix)]
                diffs.append({"label": a["label"], "image_accuracy":
                              a["image_accuracy"] - b["image_accuracy"]})
            delta, lo, hi = bootstrap_ci(
                diffs, np.random.default_rng(seed + sum(ord(c) for c in
                                                        f"{archive}|{layer}|{sigma}|{left}|{right}")))
            out.append({"archive": archive, "layer": layer, "sigma": sigma,
                        "contrast": f"{left} - {right}", "delta_balanced_accuracy": delta,
                        "ci95_low": lo, "ci95_high": hi, "n_images": len(diffs)})
    return out


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def plot_summary(summary: list[dict], out_path: Path) -> None:
    layers = sorted({r["layer"] for r in summary})
    archives = sorted({r["archive"] for r in summary})
    colors = {"task_aligned": "#c44e52", "random_subspace": "#8172b2",
              "orthogonal": "#4c72b0", "isotropic": "#55a868"}
    fig, axes = plt.subplots(1, len(layers), figsize=(6 * len(layers), 4.4),
                             squeeze=False)
    for ax, layer in zip(axes[0], layers):
        for condition in colors:
            points = []
            for sigma in sorted({r["sigma"] for r in summary
                                 if r["condition"] == condition and r["sigma"] > 0}):
                vals = [r["balanced_accuracy"] for r in summary
                        if r["layer"] == layer and r["condition"] == condition
                        and r["sigma"] == sigma]
                if vals:
                    if len(archives) == 1:
                        matching = next(r for r in summary
                                        if r["layer"] == layer
                                        and r["condition"] == condition
                                        and r["sigma"] == sigma)
                        lower = matching["balanced_accuracy"] - matching["ci95_low"]
                        upper = matching["ci95_high"] - matching["balanced_accuracy"]
                        points.append((sigma, matching["balanced_accuracy"],
                                       (lower, upper)))
                    else:
                        points.append((sigma, float(np.mean(vals)),
                                       float(np.std(vals, ddof=1))))
            if points:
                x, y, errors = zip(*points)
                yerr = (np.asarray(errors, dtype=float).T if len(archives) == 1
                        else np.asarray(errors, dtype=float))
                ax.errorbar(x, y, yerr=yerr, marker="o", capsize=3,
                            color=colors[condition], label=condition.replace("_", " "))
        baselines = [r["balanced_accuracy"] for r in summary
                     if r["layer"] == layer and r["condition"] == "intact"]
        shuffled = [r["balanced_accuracy"] for r in summary
                    if r["layer"] == layer and r["condition"] == "trial_shuffled"]
        if baselines:
            ax.axhline(np.mean(baselines), color="#333333", linestyle="--",
                       linewidth=1, label="intact baseline")
        if shuffled:
            ax.axhline(np.mean(shuffled), color="#8172b2", linestyle=":",
                       linewidth=1.5, label="shuffled baseline")
        ax.set(title=f"{layer}: grouped image holdout", xlabel="Added noise level (sigma)",
               ylabel="Balanced accuracy", ylim=(0, 1))
        ax.grid(alpha=0.2)
        ax.legend(frameon=False, fontsize=8)
    fig.suptitle("Equal-power noise in task, orthogonal, and random directions")
    fig.tight_layout()
    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path,
                        default=Path("results_ext/metrics"))
    parser.add_argument("--out-dir", type=Path,
                        default=Path("results_ext/directional_noise"))
    parser.add_argument("--layers", nargs="+", default=["L4", "L6"])
    parser.add_argument("--sigmas", nargs="+", type=float, default=[0.5, 1.0, 2.0])
    parser.add_argument("--noise-reps", type=int, default=5)
    parser.add_argument("--seed", type=int, default=20261103)
    parser.add_argument("--archives", nargs="+", default=None,
                        help="Optional activation npz filenames; default uses all three archives")
    args = parser.parse_args()
    if args.noise_reps < 1 or any(s < 0 for s in args.sigmas):
        parser.error("noise-reps must be positive and sigmas non-negative")
    paths = ([args.input_dir / name for name in args.archives] if args.archives else
             sorted(args.input_dir.glob("activations_seed*.npz")))
    if not paths or any(not p.is_file() for p in paths):
        parser.error(f"No readable activation archives in {args.input_dir}")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    validate_controls()
    print("[directional-noise] control checks passed: shuffling preserves unit "
          "marginals; signal/orthogonal subspaces are orthogonal; injected "
          "noise energy is exactly matched", flush=True)
    image_rows: list[dict] = []
    for i, path in enumerate(paths):
        print(f"[directional-noise] {path.name}", flush=True)
        image_rows.extend(run_archive(path, args.layers, args.sigmas,
                                      args.noise_reps, args.seed + i * 10007))
    summary = summarize(image_rows, args.seed)
    contrasts = paired_contrasts(image_rows, args.seed)
    write_csv(args.out_dir / "directional_noise_image_scores.csv", image_rows)
    write_csv(args.out_dir / "directional_noise_summary.csv", summary)
    write_csv(args.out_dir / "directional_noise_contrasts.csv", contrasts)
    plot_summary(summary, args.out_dir / "directional_noise_accuracy.png")
    print(f"[directional-noise] wrote {args.out_dir}", flush=True)
    for row in summary:
        print(f"{row['archive']} {row['layer']:>2} {row['condition']:<15} "
              f"sigma={row['sigma']:<3g} balanced_acc={row['balanced_accuracy']:.4f} "
              f"95% image-bootstrap CI [{row['ci95_low']:.4f}, {row['ci95_high']:.4f}]",
              flush=True)
    for row in contrasts:
        print(f"{row['archive']} {row['layer']:>2} {row['contrast']:<30} "
              f"sigma={row['sigma']:<3g} delta={row['delta_balanced_accuracy']:+.4f} "
              f"paired 95% CI [{row['ci95_low']:+.4f}, {row['ci95_high']:+.4f}]",
              flush=True)


if __name__ == "__main__":
    main()
