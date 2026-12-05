"""Regenerate the two pilot panels from saved per-image and per-seed results."""
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def main():
    root = Path("results_corrected_20261126")
    fig, axes = plt.subplots(1, 3, figsize=(11.6, 3.6), layout="constrained")
    colors = ["#176b87", "#c87928", "#5d8045", "#984873"]
    for i, (folder, title) in enumerate([("cov_legacy", "A   Gaussian recolouring"),
                                         ("cov_marginal", "B   Marginals preserved")]):
        records = json.loads((root / folder / "summary.json").read_text())["L6"]
        for color, (name, r) in zip(colors, records.items()):
            acc = np.asarray(r["accuracy"][1:])
            axes[i].plot(np.linspace(0, .9, 5), 100*(acc-acc[-1]), "-o", ms=4, color=color,
                         label=name.replace("seed", "s").replace("_p", " · keep ") + "%")
        axes[i].axhline(0, color=".75", lw=.8)
        axes[i].set(title=title, xlabel="Off-diagonal covariance multiplier",
                    ylabel="Accuracy gain vs 0.90 (pp)")
        axes[i].set_xticks([0, .45, .9])
    axes[0].legend(frameon=False, fontsize=8)
    d = json.loads((root / "paired_short/summary.json").read_text())
    for k, pair in enumerate(d["scores"]):
        axes[2].plot([.6, .7], 100*np.asarray(pair), "-o", color=".55", lw=1, ms=3)
    axes[2].plot([.6, .7], 100*np.array(d["mean"]), "-o", color="#176b87", lw=3, label="mean")
    axes[2].set(title="C   Five paired training seeds", ylabel="Validation accuracy (%)",
                xlabel="Keep probability (3 epochs)", xticks=[.6, .7], xlim=(.58, .72))
    axes[2].legend(frameon=False)
    for ax in axes:
        ax.spines[["top", "right"]].set_visible(False)
    fig.savefig(root / "pilot_results.png", dpi=180)


if __name__ == "__main__":
    main()
