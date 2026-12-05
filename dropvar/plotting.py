"""Stage 4 - figures (English labels) that mirror the paper's panels.

Every figure is written to `results/figures/<name>.png` (300 dpi) and `.pdf`.
Inputs are the artefacts written by the previous stages, so figures can be
regenerated without re-running any experiment.
"""
from __future__ import annotations

import csv
import glob
import json
import os
from typing import Dict, List, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Ellipse, FancyArrowPatch, Rectangle
from scipy import stats as st

LAYER_NAMES = ["L2", "L3", "L4", "L5", "L6"]
LAYER_COLORS = {
    "L2": "#2f6db5",
    "L3": "#3fa9c9",
    "L4": "#33a08a",
    "L5": "#e08a3c",
    "L6": "#c0392b",
}

plt.rcParams.update({
    "font.size": 9,
    "axes.linewidth": 0.8,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "xtick.direction": "out",
    "ytick.direction": "out",
    "legend.frameon": False,
    "figure.dpi": 120,
    "savefig.dpi": 300,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})


# --------------------------------------------------------------------------- #
# io helpers
# --------------------------------------------------------------------------- #
def _save(fig, out_dir: str, name: str) -> None:
    os.makedirs(out_dir, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(out_dir, f"{name}.{ext}"), bbox_inches="tight")
    plt.close(fig)
    print(f"[figures] {name}.png / .pdf")


def _read_csv(path: str) -> List[dict]:
    with open(path, "r", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


class Results:
    """Loads every artefact of the pipeline for a set of seeds."""

    def __init__(self, cfg, tags: Sequence[str]):
        base = cfg.output.dir
        self.tags = list(tags)
        self.var = [np.load(os.path.join(base, "metrics", f"variability_{t}.npz"))
                    for t in self.tags
                    if os.path.isfile(os.path.join(base, "metrics", f"variability_{t}.npz"))]
        self.curve = [np.load(os.path.join(base, "metrics", f"curve_{t}.npz"))
                      for t in self.tags
                      if os.path.isfile(os.path.join(base, "metrics", f"curve_{t}.npz"))]
        self.fig5 = []
        self.fig6 = []
        self.log = []
        for t in self.tags:
            p5 = os.path.join(base, "metrics", f"fig5_svm_{t}.csv")
            if os.path.isfile(p5):
                self.fig5.append(_read_csv(p5))
            p6 = os.path.join(base, "metrics", f"fig6_usage_{t}.csv")
            if os.path.isfile(p6):
                self.fig6.append(_read_csv(p6))
            pl = os.path.join(base, "metrics", f"train_log_{t}.csv")
            if os.path.isfile(pl):
                self.log.append(_read_csv(pl))

    # -- scalar curves ---------------------------------------------------- #
    def curve_mean(self, key: str, layer: str):
        vals = [c[f"{key}_{layer}"] for c in self.curve if f"{key}_{layer}" in c]
        if not vals:
            return None, None, None
        epochs = self.curve[0]["epochs"]
        arr = np.vstack([np.asarray(v, dtype=float) for v in vals])
        return epochs, np.nanmean(arr, axis=0), (np.nanstd(arr, axis=0, ddof=1) / np.sqrt(len(arr))
                                                 if len(arr) > 1 else np.zeros(arr.shape[1]))

    def eigspec(self, epoch: int, layer: str):
        vals = [c[f"eigspec_{epoch}_{layer}"] for c in self.curve
                if f"eigspec_{epoch}_{layer}" in c]
        return np.mean(np.vstack(vals), axis=0) if vals else None

    def eig_epochs(self) -> List[int]:
        if not self.curve:
            return []
        eps = set()
        for key in self.curve[0].files:
            if key.startswith("eigspec_"):
                eps.add(int(key.split("_")[1]))
        return sorted(eps)

    # -- distributions ---------------------------------------------------- #
    def hist(self, prefix: str, layer: str) -> np.ndarray:
        key = f"{prefix}_{layer}"
        vals = [np.asarray(v[key], dtype=float) for v in self.var if key in v]
        return np.concatenate(vals) if vals else np.array([])

    def scalar(self, key: str, layer: str) -> float:
        vals = []
        for v in self.var:
            if key in v:
                arr = np.asarray(v[key])
                vals.append(float(arr) if arr.ndim == 0 else float(np.mean(arr)))
        return float(np.mean(vals)) if vals else np.nan

    def cond_hist(self, layer: str, cond: str) -> np.ndarray:
        key = f"cond_hist_{layer}_{cond}"
        vals = [np.asarray(v[key], dtype=float) for v in self.var if key in v]
        return np.concatenate(vals) if vals else np.array([])

    def align(self, kind: str, layer: str) -> np.ndarray:
        key = f"align_{kind}_{layer}"
        vals = [np.asarray(v[key], dtype=float) for v in self.var if key in v]
        return np.concatenate(vals) if vals else np.array([])

    def align_epoch_hist(self, layer: str) -> np.ndarray:
        """Per-image alignment between intermediate epochs and the last one."""
        key = f"align_final_vals_{layer}"
        vals = [np.asarray(c[key], dtype=float) for c in self.curve if key in c]
        return np.concatenate(vals) if vals else np.array([])


# --------------------------------------------------------------------------- #
# small utilities
# --------------------------------------------------------------------------- #
def _sig(values: np.ndarray, alpha: float = 0.005) -> bool:
    v = np.asarray(values, dtype=float)
    v = v[np.isfinite(v)]
    if len(v) < 3:
        return False
    return st.ttest_1samp(v, 0.0).pvalue < alpha


def _xlim(hists: Sequence[np.ndarray], floor: float = 0.05) -> tuple:
    allv = np.concatenate([h for h in hists if len(h)]) if any(len(h) for h in hists) else np.array([-1, 1])
    lo, hi = np.percentile(allv, [0.2, 99.8])
    lim = max(abs(lo), abs(hi), floor) * 1.08
    return (-lim, lim)


def _ridge(ax, hists, xlim, bins=60, show_sig=True, label_side="left"):
    """Stacked histograms (one row per layer), as in the paper's panels B/D/F."""
    edges = np.linspace(xlim[0], xlim[1], bins + 1)
    for i, (name, vals) in enumerate(zip(LAYER_NAMES, hists)):
        vals = np.asarray(vals, dtype=float)
        vals = vals[np.isfinite(vals)]
        base = len(LAYER_NAMES) - 1 - i
        if len(vals) == 0:
            continue
        h, _ = np.histogram(vals, bins=edges, density=True)
        h = h / max(h.max(), 1e-12) * 0.85
        ax.fill_between(edges[:-1], base, base + h, step="post",
                        color=LAYER_COLORS[name], alpha=0.85, lw=0)
        ax.plot(edges[:-1], np.full_like(edges[:-1], base), color="0.75", lw=0.6, zorder=0)
        mean = float(np.mean(vals))
        ax.plot([mean, mean], [base, base + 0.85], color="red", lw=0.9, zorder=4)
        if show_sig and _sig(vals):
            ax.text(xlim[1] * 0.98, base + 0.42, "*", ha="right", va="center", fontsize=11)
        ax.text(-0.02, base + 0.32, name, transform=ax.get_yaxis_transform(),
                ha="right", va="center", fontsize=8.5)
    ax.axvline(0.0, color="k", lw=0.6, ls=(0, (2, 2)))
    ax.set_xlim(*xlim)
    ax.set_ylim(-0.25, len(LAYER_NAMES))
    ax.set_yticks([])
    ax.spines["left"].set_visible(False)


def _line_panel(ax, res: Results, key: str, ylabel: str, xlabel="Epoch",
                sem: bool = True, mark_last: bool = True, ylim=None, xlim=None,
                scale: float = 1.0):
    plotted = False
    for name in LAYER_NAMES:
        epochs, mean, err = res.curve_mean(key, name)
        if epochs is None:
            continue
        good = np.isfinite(mean)
        if not good.any():
            continue
        plotted = True
        ax.plot(np.asarray(epochs)[good], mean[good] * scale, color=LAYER_COLORS[name],
                lw=1.4, label=name)
        if sem and err is not None and np.any(np.isfinite(err)):
            ax.fill_between(np.asarray(epochs)[good], (mean - err)[good] * scale,
                            (mean + err)[good] * scale, color=LAYER_COLORS[name],
                            alpha=0.22, lw=0)
        if mark_last and good.any():
            idx = np.where(good)[0][-1]
            ax.plot(epochs[idx], mean[idx] * scale, "o", ms=3.5,
                    color=LAYER_COLORS[name])
    if not plotted:
        ax.text(0.5, 0.5, "no data", transform=ax.transAxes, ha="center",
                va="center", fontsize=8, color="0.6")
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    if ylim is not None:
        ax.set_ylim(*ylim)
    if xlim is not None:
        ax.set_xlim(*xlim)


# --------------------------------------------------------------------------- #
# Figure 1 - model & trials (schematic)
# --------------------------------------------------------------------------- #
def figure1(cfg, out_dir: str):
    fig = plt.figure(figsize=(7.4, 4.6))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    chans = [int(c) for c in cfg.model.channels]
    sizes = [32, 32, 16, 16, 8, 8]

    def block(x, y, w, h, color, alpha=0.9):
        for k in (2, 1, 0):
            ax.add_patch(Rectangle((x + k * 0.006, y + k * 0.006), w, h,
                                   facecolor=color, edgecolor="0.35", lw=0.6,
                                   alpha=alpha - 0.12 * k, zorder=3 - k))

    def arrow(x0, y0, x1, y1, color="0.35"):
        ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>",
                                     mutation_scale=8, lw=1.0, color=color,
                                     shrinkA=0, shrinkB=0))

    ax.text(0.015, 0.96, "A", fontsize=13, weight="bold", va="top")

    # input image
    rng = np.random.default_rng(1)
    ax.add_patch(Rectangle((0.03, 0.66), 0.08, 0.13, facecolor="#e9e2d0",
                           edgecolor="0.35", lw=0.6))
    ax.imshow(rng.random((8, 8, 3)) * 0.4 + 0.35, extent=[0.03, 0.11, 0.66, 0.79],
              zorder=4, aspect="auto")
    ax.text(0.07, 0.63, "input\n32$\\times$32", ha="center", va="top", fontsize=7)

    x = 0.155
    for i in range(6):
        block(x, 0.655, 0.062, 0.13, "#f0c07a")
        ax.text(x + 0.031, 0.635, f"conv{i+1}\n{chans[i]}ch {sizes[i]}$\\times${sizes[i]}",
                ha="center", va="top", fontsize=6.5)
        if i == 0:
            arrow(0.112, 0.72, x - 0.004, 0.72)
        if i in (1, 3, 5):
            ax.text(x + 0.031, 0.60, "maxpool 2$\\times$2", ha="center", va="top",
                    fontsize=6, color="#8a5a1b")
        if i in (0, 1, 2, 3, 4):
            ax.text(x + 0.031, 0.555, "dropout 0.5", ha="center", va="top",
                    fontsize=6, color="#2f6db5")
        if i < 5:
            arrow(x + 0.068, 0.72, x + 0.098, 0.72)
        x += 0.098

    x_dense = 0.76
    arrow(0.742, 0.72, x_dense - 0.004, 0.72)
    ax.add_patch(Rectangle((x_dense, 0.68), 0.022, 0.08, facecolor="#cfe0ef",
                           edgecolor="0.35", lw=0.6))
    ax.text(x_dense + 0.011, 0.665, "dense\n10", ha="center", va="top", fontsize=6.5)
    arrow(x_dense + 0.026, 0.72, 0.838, 0.72)
    ax.add_patch(Rectangle((0.842, 0.685), 0.03, 0.07, facecolor="#cfe0ef",
                           edgecolor="0.35", lw=0.6))
    ax.text(0.858, 0.665, "softmax", ha="center", va="top", fontsize=6.5)

    # ---------------- panel B -------------------------------------------
    ax.text(0.015, 0.50, "B", fontsize=13, weight="bold", va="top")
    y0 = 0.40
    for trial in range(3):
        y = y0 - trial * 0.115
        ax.add_patch(Rectangle((0.05, y), 0.05, 0.075, facecolor="#e9e2d0",
                               edgecolor="0.35", lw=0.5))
        ax.text(0.045, y + 0.037, f"trial {trial+1}", ha="right", va="center", fontsize=7)
        arrow(0.104, y + 0.037, 0.118, y + 0.037)
        # dropout mask
        mask = rng.random((5, 5)) < 0.6
        for r in range(5):
            for c in range(5):
                ax.add_patch(Rectangle((0.122 + c * 0.010, y + 0.007 + r * 0.012),
                                       0.0092, 0.011, lw=0,
                                       facecolor="#f0c07a" if mask[r, c] else "white",
                                       edgecolor="0.8"))
        ax.text(0.147, y - 0.008, "dropout", ha="center", va="top", fontsize=6)
        arrow(0.176, y + 0.037, 0.19, y + 0.037)
        # activation map
        act = rng.random((5, 5)) * mask
        for r in range(5):
            for c in range(5):
                v = act[r, c]
                ax.add_patch(Rectangle((0.194 + c * 0.011, y + 0.005 + r * 0.0135),
                                       0.0102, 0.0125, lw=0,
                                       facecolor=plt.cm.coolwarm(0.15 + 0.8 * v)))
        ax.text(0.222, y - 0.008, "activation", ha="center", va="top", fontsize=6)
        arrow(0.254, y + 0.037, 0.268, y + 0.037)

    # scatter neuron1 vs neuron2
    ax.text(0.355, 0.185, "neuron 1", fontsize=7, ha="center")
    ax.text(0.292, 0.31, "neuron 2", fontsize=7, rotation=90, va="center", ha="right")
    ax.add_patch(Rectangle((0.30, 0.20), 0.115, 0.19, facecolor="none",
                           edgecolor="0.6", lw=0.6))
    n_trials = 140
    base = rng.normal(0, 1, n_trials)
    other = 0.55 * base + np.sqrt(1 - 0.55 ** 2) * rng.normal(0, 1, n_trials)
    ax.scatter(0.357 + 0.030 * base, 0.295 + 0.030 * other, s=4, color="#2f6db5",
               alpha=0.65, lw=0, zorder=4)
    ax.text(0.357, 0.165, "positive noise correlation", ha="center", va="top", fontsize=6.5)

    ax.text(0.60, 0.03,
            "Dropout is active in training and testing: every draw of masks is one trial,\n"
            "so an identical image yields a distribution of activations.",
            fontsize=7, color="0.3")
    _save(fig, out_dir, "fig1_model_and_trials")


# --------------------------------------------------------------------------- #
# Figure 2 - noise correlation & dimensionality
# --------------------------------------------------------------------------- #
def figure2(res: Results, out_dir: str):
    fig = plt.figure(figsize=(7.6, 4.5))
    gs = fig.add_gridspec(2, 3, height_ratios=[1.0, 1.0], hspace=0.62, wspace=0.42,
                          left=0.07, right=0.98, top=0.93, bottom=0.11)

    ax = fig.add_subplot(gs[0, 0])
    _line_panel(ax, res, "noise_corr", "Noise correlation", ylim=(0.0, 0.10))
    ax.set_title("A", loc="left", fontsize=11, weight="bold")
    ax.legend(fontsize=7, loc="best", handlelength=1.2, labelspacing=0.25,
              framealpha=0.85, frameon=True, edgecolor="none")

    ax = fig.add_subplot(gs[1, 0])
    hists = [res.hist("hist", n) for n in LAYER_NAMES]
    _ridge(ax, hists, (-0.6, 0.6))          # paper Fig. 2B uses the same range
    ax.set_xlabel("Noise correlation")
    ax.set_title("B", loc="left", fontsize=11, weight="bold")

    ax = fig.add_subplot(gs[0, 1])
    # eig1 is stored as a fraction; the axis is in percent (paper: 10-60%)
    _line_panel(ax, res, "eig1", "% of the largest eigenvalue", sem=False,
                ylim=(10.0, 60.0), scale=100.0)
    ax.set_title("C", loc="left", fontsize=11, weight="bold")

    axd = fig.add_subplot(gs[1, 1])
    axd.axis("off")
    axd.set_title("D", loc="left", fontsize=11, weight="bold")
    ep_avail = res.eig_epochs()
    ep_show = ep_avail[-2:] if len(ep_avail) > 2 else ep_avail
    for k, (ep, box) in enumerate(zip(ep_show, ([0.06, 0.12, 0.40, 0.78],
                                               [0.58, 0.12, 0.40, 0.78]))):
        sub = axd.inset_axes(box)
        for name in LAYER_NAMES:
            spec = res.eigspec(int(ep), name)
            if spec is None:
                continue
            sub.plot(np.arange(1, len(spec) + 1), spec, color=LAYER_COLORS[name],
                     lw=1.2, marker="")
        sub.set_xlabel("Eigenmode", fontsize=7, labelpad=1)
        sub.set_xticks([1, 2, 3, 4, 5, 6, 7, 8, 9, 10])
        sub.tick_params(labelsize=6, pad=1)
        sub.set_title(f"Epoch {int(ep)}", fontsize=7, pad=2)
        if k == 0:
            sub.set_ylabel("Normalized eigenvalue", fontsize=6.5, labelpad=1)
        else:
            sub.set_yticklabels([])

    ax = fig.add_subplot(gs[0, 2])
    # same 0-0.1 axis as panel A, exactly like the paper: the point of panel E
    # is that the residue is *tiny* next to the original correlation.  Letting
    # the axis autoscale to the residue range would magnify a 0.005 wiggle into
    # a full-height curve and make the two figures look nothing alike.
    _line_panel(ax, res, "residue", "Residue noise correlation", sem=True,
                ylim=(0.0, 0.10))
    ax.set_title("E", loc="left", fontsize=11, weight="bold")

    ax = fig.add_subplot(gs[1, 2])
    rhists = [res.hist("resid_hist", n) for n in LAYER_NAMES]
    _ridge(ax, rhists, (-0.6, 0.6))         # paper Fig. 2F uses the same range
    ax.set_xlabel("Residue noise correlation")
    ax.set_title("F", loc="left", fontsize=11, weight="bold")
    _save(fig, out_dir, "fig2_noise_correlation")


# --------------------------------------------------------------------------- #
# Figure 3 - distance dependence
# --------------------------------------------------------------------------- #
def figure3(res: Results, out_dir: str):
    fig = plt.figure(figsize=(8.4, 4.2))
    gs = fig.add_gridspec(2, 4, height_ratios=[1.0, 1.0], hspace=0.62, wspace=0.38,
                          left=0.06, right=0.99, top=0.86, bottom=0.11)
    fig.text(0.21, 0.955, "Between channels", ha="center", fontsize=8.5, style="italic")
    fig.text(0.62, 0.955, "Within channels", ha="center", fontsize=8.5, style="italic")

    specs = [("A", "B", "between", "Same location"),
             ("C", "D", "d1", "1-unit apart"),
             ("E", "F", "d2", "2-units apart"),
             ("G", "H", "d3", "3-units apart")]
    for col, (pa, pb, key, title) in enumerate(specs):
        ax = fig.add_subplot(gs[0, col])
        _line_panel(ax, res, f"noise_corr_{key}", "Noise correlation" if col == 0 else "")
        ax.set_title(pa, loc="left", fontsize=11, weight="bold")
        ax.text(0.5, 1.14, title, transform=ax.transAxes, ha="center",
                fontsize=7.5, color="0.25")
        if col == 0:
            ax.legend(fontsize=6.2, loc="upper right", handlelength=1.0, labelspacing=0.2)
        ax.tick_params(labelsize=7.5)

        ax = fig.add_subplot(gs[1, col])
        hists = [res.cond_hist(n, key) for n in LAYER_NAMES]
        _ridge(ax, hists, _xlim(hists, 0.03))
        ax.set_xlabel("Noise correlation", fontsize=8)
        ax.set_title(pb, loc="left", fontsize=11, weight="bold")
        ax.tick_params(labelsize=7.5)

    fig.suptitle("")
    _save(fig, out_dir, "fig3_distance_dependence")


# --------------------------------------------------------------------------- #
# Figure 4 - covariance alignment
# --------------------------------------------------------------------------- #
def _sketch_alignment(ax, mode: str):
    """Schematic of the alignment analysis (paper Fig. 4 C/F/I).

    Same visual grammar as the paper: a cloud of dots plus a two-arrow axis
    bracket showing the orientation of that covariance's main axes, and a label
    saying whose covariance it is.
    """
    ax.set_xticks([])
    ax.set_yticks([])
    for side in ("left", "bottom", "top", "right"):
        ax.spines[side].set_visible(False)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    rng = np.random.default_rng(11)

    def bracket(x0, y0, size, color, lw=1.0):
        for dx, dy in ((size, 0.0), (0.0, size)):
            ax.annotate("", xy=(x0 + dx, y0 + dy), xytext=(x0, y0),
                        arrowprops=dict(arrowstyle="-|>", lw=lw, color=color,
                                        shrinkA=0, shrinkB=0, mutation_scale=7))

    def cloud(cx, cy, color, n=14, sx=0.085, sy=0.105):
        pts = rng.normal(0, 1, (n, 2)) * np.array([sx, sy]) + np.array([cx, cy])
        ax.scatter(pts[:, 0], pts[:, 1], s=22, color=color, lw=0, alpha=0.92)

    if mode == "images":
        cloud(0.42, 0.76, "#e8912a")
        bracket(0.30, 0.60, 0.17, "#8a5a12")
        ax.text(0.10, 0.80, "im1", fontsize=8)
        cloud(0.64, 0.27, "#3f9a68")
        bracket(0.52, 0.11, 0.17, "#2c6e47")
        ax.text(0.32, 0.31, "im2", fontsize=8)
    elif mode == "signal":
        cloud(0.63, 0.76, "#e8912a", n=13)
        bracket(0.51, 0.63, 0.15, "#8a5a12")
        ax.text(0.77, 0.81, "im1", fontsize=8)
        # the crosses are the *other* images' centroids: keep them clear of im1
        ax.scatter(rng.uniform(0.08, 0.46, 12), rng.uniform(0.12, 0.90, 12),
                   marker="x", s=26, color="k", lw=1.2)
        bracket(0.28, 0.20, 0.16, "k")
    else:
        cloud(0.29, 0.52, "#e8912a", n=13)
        bracket(0.18, 0.37, 0.15, "#8a5a12")
        ax.text(0.29, 0.27, "im1 at\nepoch n", fontsize=6.8, ha="center",
                va="top", linespacing=1.25)
        cloud(0.76, 0.52, "#b8501b", n=13)
        bracket(0.65, 0.37, 0.15, "#7d3611")
        ax.text(0.76, 0.27, "im1 at\nepoch 100", fontsize=6.8, ha="center",
                va="top", linespacing=1.25)


def figure4(res: Results, out_dir: str):
    fig = plt.figure(figsize=(7.6, 6.0))
    gs = fig.add_gridspec(3, 3, height_ratios=[1.0, 0.95, 0.85], hspace=0.55, wspace=0.38,
                          left=0.08, right=0.98, top=0.95, bottom=0.05)

    panels = [("A", "align_image", "Alignment", "Cov$_{noise}$(im1) & Cov$_{noise}$(im2)", 0),
              ("D", "align_signal", "Alignment", "Cov$_{noise}$(im) & Cov$_{signal}$", 1),
              ("G", "align_final", "Alignment", "Cov$_{noise}$(im) vs epoch 100", 2)]

    for letter, key, ylabel, title, col in panels:
        ax = fig.add_subplot(gs[0, col])
        _line_panel(ax, res, key, ylabel, sem=True)
        ax.set_title(letter, loc="left", fontsize=11, weight="bold")
        ax.text(0.5, 1.05, title, transform=ax.transAxes, ha="center", fontsize=6.8,
                color="0.25")
        ax.tick_params(labelsize=7.5)
        if col == 0:
            ax.legend(fontsize=6.5, loc="lower right", handlelength=1.0, labelspacing=0.2)

        ax = fig.add_subplot(gs[1, col])
        if key == "align_final":
            hists = [res.align_epoch_hist(n) for n in LAYER_NAMES]
            if not any(len(h) for h in hists):
                hists = [res.align("image", n) for n in LAYER_NAMES]
        else:
            kind = {"align_image": "image", "align_signal": "signal"}[key]
            hists = [res.align(kind, n) for n in LAYER_NAMES]
        _ridge(ax, hists, (-1.05, 1.05), bins=40)
        ax.set_xlabel("Alignment", fontsize=8)
        ax.set_title(chr(ord(letter) + 1), loc="left", fontsize=11, weight="bold")
        ax.tick_params(labelsize=7.5)

        ax = fig.add_subplot(gs[2, col])
        _sketch_alignment(ax, {"A": "images", "D": "signal", "G": "epoch"}[letter])
        ax.set_title(chr(ord(letter) + 2), loc="left", fontsize=11, weight="bold")

    _save(fig, out_dir, "fig4_alignment")


# --------------------------------------------------------------------------- #
# Figure 5 - SVM decoder
# --------------------------------------------------------------------------- #
def figure5(res: Results, out_dir: str, keys=("accuracy", "dprime"),
            labels=("Accuracy", "d'"), name="fig5_svm_decoder"):
    if not res.fig5:
        print("[figures] skip fig5 (no data)")
        return
    rows = [r for run in res.fig5 for r in run]
    fig, axes = plt.subplots(1, 2, figsize=(6.6, 2.8))
    for ax, key, ylab, letter in zip(axes, keys, labels, "AB"):
        for cond, style in (("correlated", "-"), ("shuffled", ":")):
            xs, ys, es = [], [], []
            for n in sorted({int(r["n_neurons"]) for r in rows}):
                vals = [float(r[key]) for r in rows
                        if int(r["n_neurons"]) == n and r["condition"] == cond]
                if not vals:
                    continue
                xs.append(n)
                ys.append(float(np.mean(vals)))
                es.append(float(np.std(vals, ddof=1) / np.sqrt(len(vals))) if len(vals) > 1 else 0.0)
            ax.errorbar(xs, ys, yerr=es, fmt="o" + style, ms=3, lw=1.2, capsize=2,
                        color="k", mfc="white", label=cond)
        ax.set_xlabel("Neurons used in classification")
        ax.set_ylabel(ylab)
        ax.set_title(letter, loc="left", fontsize=11, weight="bold")
        if key == keys[0]:
            ax.legend(fontsize=7, loc="lower right")
    fig.tight_layout()
    _save(fig, out_dir, name)


# --------------------------------------------------------------------------- #
# Figure 6 - four uses of dropout
# --------------------------------------------------------------------------- #
def figure6(res: Results, out_dir: str):
    if not res.fig6:
        print("[figures] skip fig6 (no data)")
        return
    rows = [r for run in res.fig6 for r in run]
    trials = sorted({int(r["n_trials"]) for r in rows})
    usages = [("shuffled", "#2f4b8f", "Shuffled trial accuracy"),
              ("unshuffled", "#2e8b57", "Unshuffled trial accuracy"),
              ("classic", "#2fa4b5", "Classic use of dropout accuracy"),
              ("mc", "#a03a8f", "Monte Carlo dropout accuracy")]

    fig = plt.figure(figsize=(6.6, 5.2))
    gs = fig.add_gridspec(2, 1, height_ratios=[1.45, 1.0], hspace=0.32,
                          left=0.13, right=0.97, top=0.97, bottom=0.03)
    ax = fig.add_subplot(gs[0])
    for key, color, label in usages:
        ys, es = [], []
        for t in trials:
            vals = [float(r["accuracy"]) for r in rows
                    if int(r["n_trials"]) == t and r["usage"] == key]
            ys.append(float(np.mean(vals)))
            es.append(float(np.std(vals, ddof=1) / np.sqrt(len(vals))) if len(vals) > 1 else 0.0)
        ax.plot(trials, ys, color=color, lw=1.6, label=label)
        if any(es):
            ax.fill_between(trials, np.array(ys) - np.array(es), np.array(ys) + np.array(es),
                            color=color, alpha=0.28, lw=0)
    ax.set_xscale("log")
    ax.set_xticks(trials)
    ax.set_xticklabels([str(t) for t in trials], fontsize=7.5)
    ax.minorticks_off()
    ax.set_xlabel("Number of trials")
    ax.set_ylabel("Accuracy")
    # the legend used to sit on top of the (flat) unshuffled curve, so put it in
    # the empty upper-left corner and give it an opaque background
    ax.legend(fontsize=7, loc="upper left", handlelength=1.6, labelspacing=0.3,
              framealpha=0.95, borderpad=0.5)

    # ---- schematic of the decision boundary ------------------------------
    # Semantics follow the paper's Fig. 6 bottom panel: everything BELOW the
    # dashed line is the correct side.  Correlated dropout noise smears the
    # trials ACROSS the boundary (unshuffled worst), trial-averaging shrinks
    # the cloud, and the deterministic pass is a single point at the centroid.
    ax2 = fig.add_subplot(gs[1])
    ax2.set_xlim(0, 1)
    ax2.set_ylim(0, 1)
    ax2.axis("off")
    rng = np.random.default_rng(7)

    # axes of the (hypothetical) two-neuron space
    ax2.annotate("", xy=(0.455, 0.99), xytext=(0.525, 0.855),
                 arrowprops=dict(arrowstyle="-|>", lw=0.8, color="0.25"))
    ax2.annotate("", xy=(0.600, 0.99), xytext=(0.525, 0.855),
                 arrowprops=dict(arrowstyle="-|>", lw=0.8, color="0.25"))
    ax2.text(0.445, 0.845, "neuron 1", fontsize=7, ha="right")
    ax2.text(0.610, 0.845, "neuron 2", fontsize=7)

    ax2.plot([0.03, 0.995], [0.52, 0.52], "k--", lw=1.0)
    ax2.text(0.02, 0.93, "Incorrect class", fontsize=8, ha="left", color="0.2")
    ax2.text(0.02, 0.09, "Correct class", fontsize=8, ha="left", color="0.2")

    # (name, colour, centre-x, sd-x, sd-y, n) -- the centroid sits on the
    # correct side; only the spread decides how many trials cross the line.
    cases = [("unshuffled", "#2e8b57", 0.185, 0.024, 0.200, 26),
             ("shuffled",   "#2f4b8f", 0.430, 0.030, 0.080, 22),
             ("mc",         "#d8a8cf", 0.645, 0.028, 0.090, 20)]
    for name, color, cx, sx, sy, n in cases:
        pts = rng.normal(0, 1, (n, 2)) * np.array([sx, sy]) + np.array([cx, 0.40])
        ax2.scatter(pts[:, 0], pts[:, 1], s=15, color=color, lw=0, alpha=0.95)
        ax2.plot([cx], [0.40], "x", color=color, ms=6, mew=1.5)
    ax2.plot([0.865], [0.40], "x", color="#2fa4b5", ms=7, mew=1.8)
    for x, lab in ((0.185, "unshuffled"), (0.430, "shuffled"),
                   (0.645, "Monte Carlo"), (0.865, "classic")):
        ax2.text(x, 0.01, lab, fontsize=7, ha="center")
    _save(fig, out_dir, "fig6_four_dropout_usages")


# --------------------------------------------------------------------------- #
# Supplementary figures
# --------------------------------------------------------------------------- #
def figureS1(res: Results, out_dir: str):
    if not res.curve:
        return
    # axis ranges copied from the paper's Fig. S1 (0-100 epochs, 0-1.1 Fano,
    # ticks at 0/50/100 and 0/0.5/1) so the two panels can be read side by side
    fig, ax = plt.subplots(figsize=(3.6, 3.0))
    _line_panel(ax, res, "fano", "Fano factor", sem=False,
                xlim=(0.0, 100.0), ylim=(0.0, 1.15))
    ax.set_xticks([0, 50, 100])
    ax.set_yticks([0.0, 0.5, 1.0])
    hand, lab = ax.get_legend_handles_labels()
    ax.legend(hand[::-1], lab[::-1], fontsize=7, loc="upper right",
              handlelength=1.4, labelspacing=0.3, frameon=False)
    fig.tight_layout()
    _save(fig, out_dir, "figS1_fano_factor")


def figureS4(res: Results, out_dir: str):
    fig, axes = plt.subplots(2, 1, figsize=(3.6, 4.2),
                             gridspec_kw=dict(height_ratios=[1.2, 1.0], hspace=0.5))
    ax = axes[0]
    for name in LAYER_NAMES:
        key = f"filter_noise_{name}"
        first = True
        for v in res.var:
            if key not in v:
                continue
            arr = np.asarray(v[key])
            if arr.size == 0:
                continue
            ax.scatter(arr[0], arr[1], s=2, alpha=0.35, color=LAYER_COLORS[name], lw=0,
                       label=name if first else None)
            first = False
    ax.legend(fontsize=6, markerscale=4, handletextpad=0.2, labelspacing=0.2,
              loc="upper left")
    ax.set_xlabel("Filter correlation", fontsize=8)
    ax.set_ylabel("Noise correlation", fontsize=8)
    ax.set_title("A", loc="left", fontsize=11, weight="bold")
    ax.tick_params(labelsize=7)

    ax = axes[1]
    hists = []
    for name in LAYER_NAMES:
        vals = []
        for v in res.var:
            key = f"filter_pairs_{name}"
            if key in v:
                vals.append(np.asarray(v[key], dtype=float))
        hists.append(np.concatenate(vals) if vals else np.array([]))
    _ridge(ax, hists, _xlim(hists, 0.1), bins=50)
    ax.set_xlabel("Filter correlation", fontsize=8)
    ax.set_title("C", loc="left", fontsize=11, weight="bold")
    ax.tick_params(labelsize=7)
    _save(fig, out_dir, "figS4_filter_correlation")


def figureS6(res: Results, out_dir: str):
    """Signal vs noise correlation per layer (paper Fig. S6).

    The paper annotates R^2, not r, so do the same: the two differ by a square
    and mixing them up is exactly the kind of thing a reader will catch.
    """
    fig, axes = plt.subplots(1, len(LAYER_NAMES), figsize=(9.2, 2.2), sharey=False)
    for ax, name in zip(axes, LAYER_NAMES):
        key = f"signal_noise_{name}"
        arr = None
        for v in res.var:
            if key in v and np.asarray(v[key]).size:
                arr = np.asarray(v[key], dtype=float)
                break
        ax.set_title(name, fontsize=8)
        ax.set_xlabel("Signal correlation", fontsize=7)
        ax.tick_params(labelsize=6.5)
        ax.set_xlim(-0.5, 1.0)          # same as the paper
        if arr is None or arr.size == 0:
            continue
        nv, sv = arr[0], arr[1]
        m = np.isfinite(nv) & np.isfinite(sv)
        ax.hexbin(sv[m], nv[m], gridsize=34, cmap="Greys", mincnt=1, linewidths=0)
        r = float(np.corrcoef(nv[m], sv[m])[0, 1])
        ax.text(0.04, 0.95, "$R^2$ = " + f"{r * r:.3f}", transform=ax.transAxes,
                fontsize=6.5, va="top")
        lim = float(np.nanpercentile(np.abs(nv[m]), 99.5)) if m.any() else 1.0
        ax.set_ylim(-lim, lim)
        ax.axhline(0, color="0.6", lw=0.5)
    axes[0].set_ylabel("Noise correlation", fontsize=7)
    fig.tight_layout()
    _save(fig, out_dir, "figS6_signal_vs_noise_correlation")


def training_curve(res: Results, out_dir: str):
    if not res.log:
        return
    fig, ax = plt.subplots(figsize=(3.6, 2.6))
    for i, rows in enumerate(res.log):
        ep = [int(r["epoch"]) for r in rows]
        split = "val" if "val_acc" in rows[0] else "test"
        ax.plot(ep, [float(r[f"{split}_acc"]) for r in rows], lw=1.3,
                label=f"seed {res.tags[i]}" if len(res.log) > 1 else split)
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Accuracy")
    ax.legend(fontsize=7)
    fig.tight_layout()
    _save(fig, out_dir, "fig0_training_curve")


# --------------------------------------------------------------------------- #
def make_all(cfg, tags: Sequence[str]):
    out_dir = os.path.join(cfg.output.dir, "figures")
    os.makedirs(out_dir, exist_ok=True)
    res = Results(cfg, tags)
    figure1(cfg, out_dir)
    jobs = [
        ("fig2", lambda: figure2(res, out_dir)),
        ("fig3", lambda: figure3(res, out_dir)),
        ("fig4", lambda: figure4(res, out_dir)),
        ("fig5", lambda: figure5(res, out_dir)),
        ("fig6", lambda: figure6(res, out_dir)),
        ("figS1", lambda: figureS1(res, out_dir)),
        ("figS4", lambda: figureS4(res, out_dir)),
        ("figS6", lambda: figureS6(res, out_dir)),
        ("train", lambda: training_curve(res, out_dir)),
    ]
    for name, fn in jobs:
        try:
            fn()
        except Exception as exc:  # keep going if one panel lacks data
            print(f"[figures] {name} failed: {type(exc).__name__}: {exc}")
    try:
        from .report import write_summary

        write_summary(cfg, tags)
    except Exception as exc:
        print(f"[report] failed: {type(exc).__name__}: {exc}")
    try:
        from .compare import write_comparison

        write_comparison(cfg, tags)
    except Exception as exc:
        print(f"[compare] failed: {type(exc).__name__}: {exc}")
    return out_dir
