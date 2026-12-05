"""Plot the existing paired image bootstrap intervals for the L6 shuffle."""
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def main():
    source = Path("results_ext/noise_split_intervention/split_noise_intervention.csv")
    with source.open(encoding="utf-8-sig", newline="") as f:
        rows = [row for row in csv.DictReader(f) if row["condition"] == "trial_shuffled"]
    fig, ax = plt.subplots(figsize=(7.2, 3.8), layout="constrained")
    for i, row in enumerate(rows):
        gain, low, high = (100 * float(row[k]) for k in
                           ("delta_vs_original_noise", "delta_ci95_low", "delta_ci95_high"))
        ax.errorbar(gain, i, xerr=[[gain-low], [high-gain]], fmt="o", color="#00766f", capsize=5)
        ax.text(high + .06, i, f"+{gain:.2f}", va="center")
    ax.axvline(0, color="#6a7980", linestyle="--")
    ax.set(yticks=range(len(rows)), yticklabels=[
        f"Keep {r['keep_prob']}   /   seed {r['model'][4]}" for r in rows],
        xlim=(-0.08, 2.4), xlabel="Single-trial accuracy gain (shuffled minus original, pp)",
        title="Changing trial partners improves the CNN's own readout")
    ax.invert_yaxis()
    ax.margins(y=0.18)
    ax.spines[["right", "top"]].set_visible(False)
    out = Path("results_ext/course_figures")
    out.mkdir(parents=True, exist_ok=True)
    fig.savefig(out / "shuffle_gain.png", dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    main()
