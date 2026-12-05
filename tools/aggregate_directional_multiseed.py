"""Aggregate directional-noise contrasts at the independent-model level."""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import t


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8-sig") as handle:
        return list(csv.DictReader(handle))


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        raise ValueError(f"No rows to write to {path}")
    with path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def mean_t_interval(values: np.ndarray) -> tuple[float, float, float]:
    mean = float(values.mean())
    if len(values) < 2:
        return mean, float("nan"), float("nan")
    half = float(t.ppf(0.975, len(values) - 1) * values.std(ddof=1)
                 / np.sqrt(len(values)))
    return mean, mean - half, mean + half


def aggregate(rows: list[dict[str, str]], value_key: str,
              group_keys: tuple[str, ...]) -> list[dict]:
    grouped: dict[tuple[str, ...], list[dict[str, str]]] = {}
    for row in rows:
        key = tuple(row[k] for k in group_keys)
        grouped.setdefault(key, []).append(row)
    out = []
    for key, group in sorted(grouped.items()):
        models = [r["archive"] for r in group]
        if len(models) != len(set(models)):
            raise ValueError(f"Duplicate model rows in group {key}: {models}")
        values = np.asarray([float(r[value_key]) for r in group])
        mean, low, high = mean_t_interval(values)
        row = dict(zip(group_keys, key))
        row.update(n_models=len(values), mean=float(mean), ci95_low=low,
                   ci95_high=high, model_sd=(float(values.std(ddof=1))
                                              if len(values) > 1 else float("nan")))
        for model, value in zip(models, values):
            row[model] = float(value)
        out.append(row)
    return out


def plot_contrasts(rows: list[dict], out_path: Path) -> None:
    layers = sorted({r["layer"] for r in rows})
    comparisons = ["task_aligned - random_subspace",
                   "task_aligned - orthogonal",
                   "task_aligned - isotropic"]
    colors = {comparisons[0]: "#8172b2", comparisons[1]: "#4c72b0",
              comparisons[2]: "#55a868"}
    fig, axes = plt.subplots(1, len(layers), figsize=(6.5 * len(layers), 4.8),
                             squeeze=False, sharey=True)
    for ax, layer in zip(axes[0], layers):
        for comparison in comparisons:
            selected = [r for r in rows if r["layer"] == layer
                        and r["contrast"] == comparison]
            selected.sort(key=lambda r: float(r["sigma"]))
            if not selected:
                continue
            x = np.asarray([float(r["sigma"]) for r in selected])
            y = np.asarray([float(r["mean"]) for r in selected])
            low = np.asarray([float(r["ci95_low"]) for r in selected])
            high = np.asarray([float(r["ci95_high"]) for r in selected])
            ax.errorbar(x, y, yerr=np.vstack((y - low, high - y)), marker="o",
                        capsize=4, linewidth=1.8, color=colors[comparison],
                        label=comparison.replace("task_aligned - ", "task - "))
            for item, xpos, ypos in zip(selected, x, y):
                model_vals = [float(item[k]) for k in item
                              if k.startswith("activations_seed")]
                if model_vals:
                    offsets = np.linspace(-0.035, 0.035, len(model_vals))
                    ax.scatter(xpos + offsets, model_vals, s=18, alpha=0.42,
                               color=colors[comparison], edgecolors="none", zorder=2)
        ax.axhline(0, color="#333333", linewidth=1, linestyle="--")
        ax.set(title=f"{layer}: paired accuracy difference",
               xlabel="Added noise level (sigma)")
        ax.grid(alpha=0.22)
        ax.legend(frameon=False, fontsize=8)
    axes[0][0].set_ylabel("Balanced accuracy difference\n(task minus control)")
    fig.suptitle("Directional-noise effect across independently trained models\n"
                 "points: model means; bars: 95% t interval across models")
    fig.tight_layout()
    fig.savefig(out_path, dpi=190, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--minimum-models", type=int, default=5)
    args = parser.parse_args()
    summary = read_csv(args.input_dir / "directional_noise_summary.csv")
    contrasts = read_csv(args.input_dir / "directional_noise_contrasts.csv")
    archives = sorted({row["archive"] for row in summary})
    if len(archives) < args.minimum_models:
        raise SystemExit(f"Need at least {args.minimum_models} independent models; "
                         f"found {len(archives)}")
    image_dir = args.input_dir / ".." / "directional_noise_inputs"
    reference = None
    for archive in archives:
        activation_path = image_dir / f"{archive}.npz"
        if not activation_path.is_file():
            raise SystemExit(f"Missing activation archive: {activation_path}")
        with np.load(activation_path, allow_pickle=False) as data:
            indices = data["image_indices"]
            if reference is None:
                reference = indices.copy()
            elif not np.array_equal(reference, indices):
                raise SystemExit("Model activation archives do not share identical images")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    summaries = aggregate(summary, "balanced_accuracy",
                          ("layer", "condition", "sigma"))
    effects = aggregate(contrasts, "delta_balanced_accuracy",
                        ("layer", "contrast", "sigma"))
    write_csv(args.output_dir / "directional_noise_across_model_summary.csv", summaries)
    write_csv(args.output_dir / "directional_noise_across_model_contrasts.csv", effects)
    plot_contrasts(effects, args.output_dir / "directional_noise_across_models.png")
    print(f"models={len(archives)} shared_images={len(reference)}")
    for row in effects:
        print(f"{row['layer']} {row['contrast']} sigma={row['sigma']}: "
              f"mean={row['mean']:+.4f} CI=[{row['ci95_low']:+.4f}, "
              f"{row['ci95_high']:+.4f}]")


if __name__ == "__main__":
    main()
