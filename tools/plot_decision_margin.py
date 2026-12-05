"""Render the paired L6 intervention readouts from the result summary."""
import json

import matplotlib.pyplot as plt
import numpy as np

from tools.summarize_decision_margin import OUT


def main():
    result = json.loads((OUT / "summary.json").read_text())
    cond = result["conditions"]
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.5), layout="constrained")
    names = ["native", "pre_b50", "pre_b0", "post_b0"]
    ticks = ["Native", "Pre: 0.5", "Pre: 0", "Post: 0"]
    for ax, field, title, scale in zip(axes, ["acc", "margin", "variance"],
            ["A   Single-trial accuracy (%)", "B   Mean fixed-rival margin", "C   Within-image margin variance"],
            [100, 1, 1]):
        for idx, (color, mark) in enumerate([("#197389", "o"), ("#b56323", "s")]):
            y = [scale * cond[n][field]["by_keep"][idx] for n in names]
            x = np.arange(4)
            ax.plot(x[:3], y[:3], color=color, marker=mark, label=f"Keep {(.6, .7)[idx]}")
            ax.plot(x[3], y[3], color=color, marker=mark, ls="none")
        ax.set(title=title, xticks=range(4), xticklabels=ticks)
        ax.axvline(2.5, ls=":", color=".75")
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].legend(frameon=False)
    fig.savefig(OUT / "decision_margin.png", dpi=180)


if __name__ == "__main__":
    main()
