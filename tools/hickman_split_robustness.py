"""Repeat the nine-session Fig. 6B analysis across grouped train/test splits."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from hickman_fig6b import OUT, WIDTHS, decode_session


SPLIT_SEEDS = (41, 42, 43, 44, 45)
SHUFFLE_SEED = 41
OUTPUT = Path("results_ext/hickman_split_robustness")


def run(job):
    path, seed = job
    return decode_session(path, seed, shuffle_seed=SHUFFLE_SEED)


def aggregate(scores):
    session = scores.groupby(["session", "bin_ms"], as_index=False).agg(
        splits=("split_seed", "nunique"),
        mean_native_f1=("native_f1", "mean"),
        mean_shuffled_f1=("shuffled_f1", "mean"),
        mean_delta=("native_minus_shuffled", "mean"),
        min_delta=("native_minus_shuffled", "min"),
        max_delta=("native_minus_shuffled", "max"),
        splits_shuffled_higher=("native_minus_shuffled", lambda d: (d < 0).sum()),
    )
    by_seed = scores.groupby(["split_seed", "bin_ms"], as_index=False).agg(
        sessions=("session", "nunique"),
        median_delta=("native_minus_shuffled", "median"),
        sessions_shuffled_higher=("native_minus_shuffled", lambda d: (d < 0).sum()),
    )
    by_bin = session.groupby("bin_ms", as_index=False).agg(
        sessions=("session", "nunique"),
        median_session_mean_delta=("mean_delta", "median"),
        q1=("mean_delta", lambda d: d.quantile(0.25)),
        q3=("mean_delta", lambda d: d.quantile(0.75)),
        sessions_shuffled_higher=("mean_delta", lambda d: (d < 0).sum()),
    )
    return session, by_seed, by_bin


def plot(session, by_seed, out):
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.6), sharey=True, layout="constrained")
    for ax, data, value, group, title in [
        (axes[0], session, "mean_delta", "session", "Sessions (each averaged over 5 splits)"),
        (axes[1], by_seed, "median_delta", "split_seed", "Splits (each a median over 9 sessions)"),
    ]:
        ax.axhline(0, color="#535f69", ls="--", lw=1)
        positions = np.arange(len(WIDTHS))
        wide = data.pivot(index=group, columns="bin_ms", values=value)[list(WIDTHS)]
        for i, (_, row) in enumerate(wide.iterrows()):
            offset = (i - (len(wide)-1)/2) * 0.035
            ax.scatter(positions + offset, row, color="#287d84", s=21, alpha=.70)
        ax.plot(positions, wide.median(), "D-", color="#272f40", markersize=4,
                label="Median of displayed points")
        ax.set(xticks=positions, xticklabels=WIDTHS, xlabel="Spike-count bin (ms)", title=title)
        ax.spines[["right", "top"]].set_visible(False)
    axes[0].set_ylabel("Macro-F1 difference (native minus shuffled)")
    axes[1].legend(frameon=False, fontsize=9)
    fig.savefig(out / "split_robustness.png", dpi=180)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")
    paths = sorted((OUT / "inputs").glob("*.npz"))
    baseline = pd.read_csv(OUT / "scores.csv")
    sessions = [p.stem for p in paths]
    keys = ["session", "split_seed", "bin_ms"]
    if len(paths) != 9 or set(baseline.split_seed) != {41}:
        raise ValueError("Expected the original nine sessions and split 41")
    OUTPUT.mkdir(parents=True, exist_ok=True)
    frames = [baseline]
    jobs = [(p, seed) for p in paths for seed in SPLIT_SEEDS[1:]]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for rows in pool.map(run, jobs):
            frames.append(pd.DataFrame(rows))
    scores = pd.concat(frames, ignore_index=True).sort_values(keys)
    expected = pd.MultiIndex.from_product([sessions, SPLIT_SEEDS, WIDTHS], names=keys)
    if not scores.set_index(keys).index.equals(expected):
        raise ValueError("Missing, unexpected or duplicate session/split/bin")
    if not np.allclose(scores.native_f1 - scores.shuffled_f1, scores.native_minus_shuffled):
        raise ValueError("Inconsistent paired differences")
    scores["shuffle_seed"] = SHUFFLE_SEED
    session, by_seed, by_bin = aggregate(scores)
    for name, table in [("scores", scores), ("by_session", session),
                        ("by_split", by_seed), ("by_bin", by_bin)]:
        table.to_csv(OUTPUT / (name + ".csv"), index=False)
    plot(session, by_seed, OUTPUT)


if __name__ == "__main__":
    main()
