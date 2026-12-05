"""Figures for the information-theoretic extension (stage 5).

Kept in its own module so `plotting.py` stays exactly the paper's panel set.
Style is shared: same layer colours, same `_save` (300 dpi png + pdf), same
rcParams (imported from `plotting`, which sets them at import time).

Every panel reads the CSVs / npz written by `stages.run_information`, so figures
can be regenerated in seconds without a GPU:

    python run_pipeline.py figures --out results_ext --seeds 0

Panel map (one per experiment in `notes/EXTENSION_research_directions.md`):

    figI0  D3  pairwise (signal, noise) phase diagram + quadrant split
    figI1  D1  bits per layer, and c_bar vs c_eff
    figI2  D5  I(N) / I_shuffled(N) / I2(N) on nested subsets
    figI3  D4  collapse test: I(N)/(N I1) against the uniform model 1/(1+x)
    figI4  D7b geometry-preserving sign flip
    figI5  D7a uniform-c sweep, incl. the c > -1/(N-1) feasibility bound
    figI6  D5d subset design contrast (random / between / spread)
    figI7  D6  the same readouts along training time
    figI8  D7c linear-decoder re-check of the geometry
    figI9  D2a/D2c decoder information in bits (needs the decoding stage)
    figI10 D2e titration: accuracy, dI (decoder and model) and I vs added noise
    figI11 D6xD2e: the same cost curve, but along training time

Every information panel now uses the *bounded* estimator (discrete stimulus set,
Gaussian noise), so nothing is drawn above log2 K.  Points that sit exactly on
the ceiling are censored by the stimulus set rather than by the correlations:
they are drawn open, and the ratios built from them are suppressed.
"""
from __future__ import annotations

import os
from typing import Dict, List, Sequence, Tuple

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Patch

from .plotting import LAYER_COLORS, LAYER_NAMES, _read_csv, _save


# --------------------------------------------------------------------------- #
def _rows(cfg, name: str, tag: str) -> List[dict]:
    path = os.path.join(cfg.output.dir, "metrics", f"{name}_{tag}.csv")
    if not os.path.isfile(path):
        return []
    out = []
    for r in _read_csv(path):
        for k, v in list(r.items()):
            try:
                r[k] = float(v)
            except (TypeError, ValueError):
                pass
        out.append(r)
    return out


def _num(x, default=np.nan) -> float:
    try:
        return float(x)
    except (TypeError, ValueError):
        return default


def _flag(x) -> bool:
    """CSV booleans arrive as the strings 'True'/'False'."""
    if isinstance(x, str):
        return x.strip().lower() in ("true", "1", "1.0")
    try:
        return bool(float(x))
    except (TypeError, ValueError):
        return False


def _sem(vals: Sequence[float]) -> float:
    """Standard error of the mean, robust to a single draw."""
    v = np.asarray([_num(x) for x in vals], dtype=float)
    v = v[np.isfinite(v)]
    if v.size == 0:
        return np.nan
    if v.size == 1:
        return 0.0
    return float(np.std(v, ddof=1) / np.sqrt(v.size))


def _layers_present(rows: Sequence[dict]) -> List[str]:
    return [l for l in LAYER_NAMES if any(str(r.get("layer")) == l for r in rows)]


def _mean_by_layer(rows: Sequence[dict], key: str, layers: Sequence[str]) -> np.ndarray:
    return np.array([np.nanmean([_num(r[key]) for r in rows if str(r["layer"]) == l])
                     for l in layers])


def _fig_dir(cfg) -> str:
    return os.path.join(cfg.output.dir, "figures")


# --------------------------------------------------------------------------- #
# D3 - phase diagram
# --------------------------------------------------------------------------- #
def fig_phase(cfg, tags: Sequence[str]) -> None:
    """Per-pair signal vs noise correlation, plus the quadrant split."""
    rows = [r for t in tags for r in _rows(cfg, "information_phase", t)]
    if not rows:
        return
    layers = _layers_present(rows)
    pairs: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}
    for t in tags:
        path = os.path.join(cfg.output.dir, "metrics", f"information_phase_{t}.npz")
        if not os.path.isfile(path):
            continue
        z = np.load(path, allow_pickle=True)
        for l in LAYER_NAMES:
            if f"x_{l}" in z:
                pairs[l] = (np.asarray(z[f"x_{l}"], dtype=float),
                            np.asarray(z[f"y_{l}"], dtype=float))

    ncol = 3
    nrow = int(np.ceil((len(layers) + 1) / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(2.35 * ncol + 0.3, 2.05 * nrow + 0.5),
                             squeeze=False)
    flat = axes.ravel()
    for ax, l in zip(flat, layers):
        if l in pairs:
            x, y = pairs[l]
            ax.hexbin(x, y, gridsize=28, cmap="Greys", mincnt=1, linewidths=0,
                      bins="log")
        row = next((r for r in rows if str(r["layer"]) == l), None)
        if row is not None:
            x = np.asarray([_num(row.get("sig_mean"))])
            slope, icpt = _num(row.get("slope")), _num(row.get("intercept"))
            xs = np.array([-0.6, 1.0])
            ax.plot(xs, icpt + slope * xs, color="#c0392b", lw=1.1)
            ax.text(0.03, 0.96, f"$R^2$ = {_num(row.get('r2')):.3f}\n"
                                f"slope = {slope:.2f}".rstrip(),
                    transform=ax.transAxes, fontsize=6, va="top")
        ax.axhline(0, color="0.55", lw=0.6)
        ax.set_xlim(-0.6, 1.0)
        ax.set_title(l, fontsize=8)
        ax.tick_params(labelsize=6.5)
    for ax in flat[len(layers):]:
        ax.axis("off")

    # last panel: quadrant fractions
    ax = flat[len(layers)] if len(flat) > len(layers) else flat[-1]
    if len(flat) > len(layers):
        x = np.arange(len(layers))
        q = np.array([[_num(next((r for r in rows if str(r["layer"]) == l), {})
                           .get(k)) for l in layers]
                      for k in ("q_pp", "q_pn", "q_np", "q_nn")])
        bottom = np.zeros(len(layers))
        for vals, col, lab in zip(q, ("#c0392b", "#e59866", "#7fb3d5", "#2c6e91"),
                                 ("++", "+-", "-+", "--")):
            ax.bar(x, vals, bottom=bottom, color=col, width=0.65, label=lab)
            bottom += vals
        ax.set_xticks(x, layers, fontsize=7)
        ax.set_ylim(0, 1)
        ax.set_ylabel("fraction of pairs", fontsize=7)
        ax.legend(fontsize=6, ncol=4, loc="upper center", frameon=False,
                  bbox_to_anchor=(0.5, -0.22), handlelength=1.0, columnspacing=0.9)
        ax.set_title("sign quadrants (signal, noise)", fontsize=7)
        ax.tick_params(labelsize=6.5)
    flat[0].set_ylabel("noise correlation", fontsize=7)
    for ax in flat[:len(layers)]:
        ax.set_xlabel("signal correlation", fontsize=7)
    fig.subplots_adjust(left=0.07, right=0.98, top=0.90, bottom=0.12,
                        hspace=0.62, wspace=0.38)
    _save(fig, _fig_dir(cfg), "figI0_phase_diagram")


# --------------------------------------------------------------------------- #
# D1 - bits per layer
# --------------------------------------------------------------------------- #
def fig_information(cfg, tags: Sequence[str]) -> None:
    """Bits per layer, and the two very different "how correlated" numbers."""
    rows = [r for t in tags for r in _rows(cfg, "information_summary", t)]
    if not rows:
        return
    layers = _layers_present(rows)
    x = np.arange(len(layers))
    i_full = _mean_by_layer(rows, "I", layers)
    i_shuf = _mean_by_layer(rows, "I_shuffled", layers)

    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.9))
    ax = axes[0]
    ceiling = _mean_by_layer(rows, "ceiling", layers)
    dec = _mean_by_layer(rows, "I_dec", layers)
    # Lollipops, not bars: every layer is pinned to log2 K, so equal-height bars
    # would fill the panel and say nothing.  The stem keeps the scale visible and
    # the two markers (model / decoder) show that independent routes agree.
    for xi, v, l in zip(x, i_full, layers):
        if np.isfinite(v):
            ax.plot([xi, xi], [0, v], color=LAYER_COLORS[l], lw=2.2, alpha=0.30,
                    solid_capstyle="butt", zorder=1)
    ax.plot(x, i_full, "o", ms=5.5, color="0.25", zorder=6, label="model MI (cross-fitted)")
    ax.plot(x, i_shuf, "o", ms=4.2, mfc="white", mew=1.1, color="0.25", zorder=5,
            label="noise shuffled")
    ax.plot(x, dec, "D", ms=3.6, color="#1f6f3f", zorder=7, label="decoder lower bound")
    if np.isfinite(ceiling).any():
        cap = float(np.nanmax(ceiling))
        ax.axhline(cap, color="#c0392b", ls="--", lw=1.0, zorder=2)
        ax.text(0.5, 0.96, f"$\\log_2 K$ = {cap:.2f} bit", color="#c0392b",
                fontsize=6.2, va="top", ha="center", transform=ax.transAxes)
        ax.set_ylim(0, cap * 1.16)
        # Both markers use the bounded estimator, so neither can cross the
        # ceiling.  Sitting *on* it means the stimulus set ran out of bits and
        # dI is unidentifiable -- that is the honest headline, not "no cost".
        sat = [_flag(r.get("I_saturated")) for r in rows]
        if sat and all(sat):
            ax.set_title(r"pinned at $\log_2 K$: $\Delta I$ not identifiable",
                         fontsize=8)
        else:
            ax.set_title("information per layer (K, T fixed)", fontsize=8)
    else:
        ax.set_title("information per layer", fontsize=8)
    ax.set_xticks(x, layers)
    ax.set_ylabel("I(r; s)   [bit]")
    ax.legend(fontsize=5.8, loc="lower right", framealpha=0.95)
    g = [_num(r.get("I_gauss")) for r in rows]
    g = [v for v in g if np.isfinite(v)]
    if g:
        ax.text(0.02, 0.03, f"continuous-S bound (off scale): {min(g):.0f}-{max(g):.0f} bit",
                transform=ax.transAxes, fontsize=5.5, color="0.45", va="bottom")

    ax = axes[1]
    cbar = _mean_by_layer(rows, "c_bar", layers)
    ceff = _mean_by_layer(rows, "c_eff", layers)
    kappa = _mean_by_layer(rows, "kappa", layers)
    ax.axhline(0.0, color="0.85", lw=0.8, zorder=0)
    for xi, cb, ce in zip(x, cbar, ceff):
        ax.plot([xi, xi], [cb, ce], color="0.75", lw=0.8, zorder=0)
    ax.plot(x, cbar, "o", ms=5, color="0.45", label=r"$\bar c$  (mean pairwise)")
    ax.plot(x, ceff, "s", ms=5, color="#c0392b", label=r"$c_{\rm eff}$ (along $f'$)")
    ax.set_yscale("symlog", linthresh=1e-3)
    ax.set_xticks(x, [f"{l}\n$\\kappa$={k:.2f}" for l, k in zip(layers, kappa)], fontsize=7)
    ax.set_ylabel("signed magnitude (symlog)")
    ax.legend(fontsize=7, loc="upper left")
    ax.set_title(r"$\bar c$ and $c_{\rm eff}$ are different quantities", fontsize=8)
    fig.tight_layout()
    _save(fig, _fig_dir(cfg), "figI1_bits_by_layer")


# --------------------------------------------------------------------------- #
# D5 / D4 - I(N), collapse, subset design
# --------------------------------------------------------------------------- #
def _in_curve(cfg, tags, subset: str = "random"
              ) -> Dict[str, Dict[int, Dict[str, list]]]:
    rows = [r for t in tags for r in _rows(cfg, "information_IN", t)]
    rows = [r for r in rows if str(r.get("subset_type", "random")) == subset]
    acc: Dict[str, Dict[int, Dict[str, list]]] = {}
    for r in rows:
        l, n = str(r["layer"]), int(r["n"])
        d = acc.setdefault(l, {}).setdefault(
            n, {"I": [], "I_shuffled": [], "I2": [], "sat": []})
        d["I"].append(_num(r["I"]))
        d["I_shuffled"].append(_num(r["I_shuffled"]))
        d["I2"].append(_num(r["I2"]))
        # the bounded estimator cannot exceed log2 K, so a point sitting on the
        # ceiling is censored: ratios built from it measure the ceiling, not the
        # correlations, and must not be drawn as if they were data
        d["sat"].append(_flag(r.get("I_saturated")))
    return acc


def _i1(acc_layer: Dict[int, Dict[str, list]]) -> float:
    """I per neuron, read at the smallest N actually computed."""
    n0 = min(acc_layer)
    vals = acc_layer[n0]["I"]
    return float(np.nanmean(vals)) / max(n0, 1) if vals else np.nan


def fig_population(cfg, tags: Sequence[str]) -> None:
    """I(N): three curves per layer, plus the collapse that tests "uniform"."""
    acc = _in_curve(cfg, tags, "random")
    if not acc:
        return
    layers = [l for l in LAYER_NAMES if l in acc]
    fig, axes = plt.subplots(1, len(layers), figsize=(2.05 * len(layers) + 0.5, 2.45),
                             sharex=True)
    axes = np.atleast_1d(axes)
    _sum = [x for t in tags for x in _rows(cfg, "information_summary", t)]
    cap_all = float(np.nanmean([_num(r.get("ceiling")) for r in _sum])) if _sum else np.nan
    for ax, l in zip(axes, layers):
        ns = np.asarray(sorted(acc[l]), dtype=float)
        i1 = _i1(acc[l])
        # the linear reference is drawn only while it stays within reach of the
        # ceiling: at N = 96 it would claim 37 bit and squash the real curve
        ref = ns * i1
        if np.isfinite(cap_all):
            ref = np.where(ref <= 2.4 * cap_all, ref, np.nan)
        ax.plot(ns, ref, color="0.82", lw=1.0, zorder=0)
        for k, style, filled in (("I", "-o", True), ("I_shuffled", "--s", False),
                                 ("I2", ":^", False)):
            y = np.array([np.nanmean(acc[l][int(n)][k]) for n in ns])
            e = np.array([_sem(acc[l][int(n)][k]) for n in ns])
            ax.errorbar(ns, y, yerr=e, fmt=style, ms=2.6, lw=1.2, color=LAYER_COLORS[l],
                        mfc=LAYER_COLORS[l] if filled else "white", capsize=1.5)
        ax.set_xscale("log"); ax.set_yscale("log")
        cap = float(np.nanmean([_num(r.get("ceiling")) for r in
                                [x for t in tags for x in _rows(cfg, "information_summary", t)]
                                if str(r.get("layer")) == l]))
        if np.isfinite(cap):
            ax.axhline(cap, color="#c0392b", ls="--", lw=0.9)
        ax.set_title(l, fontsize=8)
        ax.set_xlabel("neurons  N")
    axes[0].set_ylabel("I(r; s)   [bit]")
    handles = [plt.Line2D([], [], color="0.4", ls="-", marker="o", ms=3, label="intact"),
               plt.Line2D([], [], color="0.4", ls="--", marker="s", ms=3, mfc="white",
                          label="noise shuffled"),
               plt.Line2D([], [], color="0.4", ls=":", marker="^", ms=3, mfc="white",
                          label="pairs only"),
               plt.Line2D([], [], color="0.82", lw=1.2, label="independent (linear)")]
    fig.legend(handles=handles, loc="lower center", ncol=4, fontsize=6.5,
               bbox_to_anchor=(0.5, -0.02))
    fig.tight_layout(rect=(0, 0.09, 1, 1))
    _save(fig, _fig_dir(cfg), "figI2_I_vs_N")

    # ---- collapse: uniform correlation puts every layer on 1/(1+x) -------- #
    fig, ax = plt.subplots(figsize=(3.6, 2.9))
    xs = np.logspace(-2, 3, 120)
    ax.plot(xs, 1.0 / (1.0 + xs), color="0.25", lw=1.2, label=r"uniform $c$:  $1/(1+x)$")
    ax.axhline(1.0, color="0.85", lw=0.8, zorder=0)
    rows = [r for t in tags for r in _rows(cfg, "information_summary", t)]
    cbar = {str(r["layer"]): _num(r["c_bar"]) for r in rows}
    censored = 0
    for l in layers:
        ns = np.asarray(sorted(acc[l]), dtype=float)
        i1 = _i1(acc[l])
        y = np.array([np.nanmean(acc[l][int(n)]["I"]) for n in ns]) / (ns * i1)
        sat = np.array([any(acc[l][int(n)]["sat"]) for n in ns])
        censored += int(sat.sum())
        xv = np.clip(ns * abs(cbar.get(l, np.nan)), 1e-3, None)
        ax.plot(xv[~sat], y[~sat], "o-", ms=3, lw=1.0, color=LAYER_COLORS[l], label=l)
        if sat.any():                              # show where the data runs out
            ax.plot(xv[sat], y[sat], "o", ms=3, mfc="white", mew=1.0,
                    color=LAYER_COLORS[l], ls="none")
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlabel(r"$N\cdot \bar c$")
    ax.set_ylabel(r"$I(N)\,/\,(N I_1)$")
    ax.legend(fontsize=6, ncol=2, loc="lower left")
    ax.set_title("open = censored at $\\log_2 K$", fontsize=7)
    fig.tight_layout()
    _save(fig, _fig_dir(cfg), "figI3_collapse")
    if censored:
        print(f"[figI3] {censored} point(s) sit on log2 K and were drawn open: the "
              f"collapse ratio there measures the ceiling, not the correlations",
              flush=True)


def fig_subset_types(cfg, tags: Sequence[str]) -> None:
    """D5d: the same I(N) with three different ways of choosing the subset."""
    rows = [r for t in tags for r in _rows(cfg, "information_IN", t)]
    types = sorted({str(r.get("subset_type", "random")) for r in rows})
    if len(types) < 2:
        return
    acc = {t: _in_curve(cfg, tags, t) for t in types}
    focus = [l for l in ("L2", "L6") if all(l in a for a in acc.values())]
    focus = focus or [l for l in LAYER_NAMES if all(l in a for a in acc.values())][:1]

    fig, axes = plt.subplots(1, 2, figsize=(6.6, 2.7))
    ax = axes[0]
    styles = {"random": "-o", "between": "-s", "spread": "-^"}
    for t in types:
        if not focus:
            break
        l = focus[-1]
        ns = np.asarray(sorted(acc[t][l]), dtype=float)
        i1 = _i1(acc[t][l])
        y = np.array([np.nanmean(acc[t][l][int(n)]["I"]) for n in ns]) / (ns * i1)
        sat = np.array([any(acc[t][l][int(n)]["sat"]) for n in ns])
        ax.plot(ns[~sat], y[~sat], styles.get(t, "-o"), ms=3, lw=1.1, label=t)
        if sat.any():
            ax.plot(ns[sat], y[sat], "o", ms=3, mfc="white", mew=1.0,
                    color="0.35", ls="none")
    ax.axhline(1.0, color="0.8", lw=0.8, zorder=0)
    ax.set_xscale("log")
    ax.set_xlabel("neurons  N")
    ax.set_ylabel(r"$I(N)\,/\,(N I_1)$")
    ax.set_title(f"{focus[-1] if focus else ''}: subset design (open = censored)",
                 fontsize=7.5)
    ax.legend(fontsize=6.5, loc="lower left")

    ax = axes[1]
    layers = [l for l in LAYER_NAMES if all(l in a for a in acc.values())]
    x = np.arange(len(layers))
    w = 0.8 / max(len(types), 1)
    # one common N per layer: the largest N that is below log2 K for *every*
    # design.  Letting each design pick its own N would compare different
    # population sizes and fake a difference between them.
    n_common = {}
    for l in layers:
        free = []
        for t in types:
            ns_all = sorted(acc[t][l])
            ok = [n for n in ns_all if not any(acc[t][l][n]["sat"])]
            free.append(ok[-1] if ok else ns_all[-1])
        n_common[l] = min(free)
    for k, t in enumerate(types):
        vals = []
        for l in layers:
            n = n_common[l]
            i1 = _i1(acc[t][l])
            vals.append(np.nanmean(acc[t][l][n]["I"]) / (n * i1))
        ax.bar(x - 0.4 + w * (k + 0.5), vals, width=w, label=t)
    ax.axhline(1.0, color="0.8", lw=0.8, zorder=0)
    ax.set_xticks(x, layers, fontsize=7)
    ax.set_ylabel(r"$I(N)\,/\,(N I_1)$")
    ns = sorted(set(n_common.values()))
    ax.set_title("N = " + "/".join(str(n) for n in ns) + f" (largest below $\\log_2 K$)",
                 fontsize=7.5)
    ax.legend(fontsize=6.5)
    fig.tight_layout()
    _save(fig, _fig_dir(cfg), "figI6_subset_types")


# --------------------------------------------------------------------------- #
# D7 - covariance surgery
# --------------------------------------------------------------------------- #
def fig_alpha(cfg, tags: Sequence[str]) -> None:
    """D7b: flip the sign of the measured noise structure and watch d'^2 move."""
    rows = [r for t in tags for r in _rows(cfg, "information_alpha", t)]
    if not rows:
        return
    by: Dict[str, List[dict]] = {}
    for r in rows:
        by.setdefault(str(r["layer"]), []).append(r)
    fig, ax = plt.subplots(figsize=(3.9, 3.0))
    ax.axhline(1.0, color="0.8", lw=0.9, zorder=0)
    ax.axvline(0.0, color="0.8", lw=0.9, zorder=0)
    clipped = False
    for l in [x for x in LAYER_NAMES if x in by]:
        rs = sorted(by[l], key=lambda r: _num(r["alpha"]))
        a = np.array([_num(r["alpha"]) for r in rs])
        y = np.array([_num(r["d2_rel"]) for r in rs])
        ok = np.array([_flag(r["psd_ok"]) for r in rs])
        ax.plot(a, y, "-", color=LAYER_COLORS[l], lw=1.2, label=l)
        ax.plot(a[ok], y[ok], "o", ms=3.4, color=LAYER_COLORS[l])
        if (~ok).any():
            clipped = True
            ax.plot(a[~ok], y[~ok], "o", ms=3.4, mfc="white", color=LAYER_COLORS[l],
                    mew=1.1)
    ax.set_xlabel(r"$\alpha$    (Σ → diag Σ + α·(Σ − diag Σ))")
    ax.set_ylabel(r"$d'^2(\alpha)\,/\,d'^2(0)$")
    if clipped:
        ax.set_title("open marker = Σ not PSD, clipped", fontsize=7)
    ax.legend(fontsize=6, ncol=2, loc="best")
    fig.tight_layout()
    _save(fig, _fig_dir(cfg), "figI4_alpha_sweep")


def fig_uniform(cfg, tags: Sequence[str]) -> None:
    """D7a: uniform c, where the feasibility bound is part of the result."""
    rows = [r for t in tags for r in _rows(cfg, "information_uniform", t)]
    if not rows:
        return
    layers = _layers_present(rows)
    fig, axes = plt.subplots(1, 2, figsize=(6.8, 2.8))
    ax = axes[0]
    cmin = _num(rows[0].get("c_min_uniform"))
    for l in layers:
        rs = sorted([r for r in rows if str(r["layer"]) == l], key=lambda r: _num(r["c"]))
        c = np.array([_num(r["c"]) for r in rs])
        y = np.array([_num(r.get("I_rel_model", r.get("I_rel"))) for r in rs])
        ok = np.array([_flag(r["psd_ok"]) for r in rs])
        ax.plot(c, y, "-", color=LAYER_COLORS[l], lw=1.1, label=l)
        ax.plot(c[ok], y[ok], "o", ms=3.2, color=LAYER_COLORS[l])
        if (~ok).any():
            ax.plot(c[~ok], y[~ok], "o", ms=3.2, mfc="white",
                    color=LAYER_COLORS[l], mew=1.1)
    if np.isfinite(cmin):
        ax.axvline(cmin, color="0.4", ls=":", lw=1.0)
        # keep the annotation inside the axes: a rotated label below the axis is
        # what made tight_layout give up on this figure

    ax.axhline(1.0, color="0.85", lw=0.8, zorder=0)
    ax.set_xlabel("uniform correlation  c")
    ax.set_ylabel(r"$I(c)\,/\,I(0)$")
    title = "positive c is cheap, negative c is bounded"
    if np.isfinite(cmin):
        title = f"dotted: $c_{{\\min}}=-1/(N-1)={cmin:.4f}$"
    # At this SNR I(c=0) is already log2 K, so the ratio has nowhere to go: the
    # flat line is the ceiling, and d'^2 in the right panel carries the trend.
    if all(_flag(r.get("I_saturated")) for r in rows):
        title += "\nflat line = ceiling, not immunity"
    ax.set_title(title, fontsize=7)
    ax.legend(fontsize=6, ncol=2)

    ax = axes[1]
    xs = np.logspace(-2, 1, 80)
    # d'^2 obeys 1/(1+c_eff) exactly (fixed readout); I does not have to, because
    # it also uses the off-diagonal of the between-class scatter.  Plotting both
    # makes the identity checkable by eye instead of by trust.
    ax.plot(xs, 1.0 / (1.0 + xs), color="0.3", lw=1.0, label=r"$1/(1+c_{\rm eff})$")
    for l in layers:
        rs = sorted([r for r in rows if str(r["layer"]) == l and _flag(r["psd_ok"])],
                    key=lambda r: _num(r["c_eff"]))
        ce = np.array([_num(r["c_eff"]) for r in rs])
        ax.plot(ce, [_num(r["d2_rel"]) for r in rs], "s-", ms=3, lw=1.0,
                color=LAYER_COLORS[l], label=l)
        ax.plot(ce, [_num(r.get("I_rel_model", r.get("I_rel"))) for r in rs], "o:", ms=2.8, lw=0.9,
                color=LAYER_COLORS[l], mfc="white")
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlabel(r"$c_{\rm eff}$ along $f'$")
    ax.set_ylabel("relative to c = 0")
    ax.set_title(r"squares $d'^2$ (law), circles $I$", fontsize=7)
    ax.legend(fontsize=5.5, ncol=3, loc="lower left")
    fig.tight_layout()
    _save(fig, _fig_dir(cfg), "figI5_uniform_sweep")


def fig_decoder(cfg, tags: Sequence[str]) -> None:
    """D7c: does a linear SVM see the same sign as the geometry?"""
    rows = [r for t in tags for r in _rows(cfg, "information_decoder", t)]
    if not rows:
        return
    layers = _layers_present(rows)
    fig, axes = plt.subplots(1, 2, figsize=(6.8, 2.8))
    ax = axes[0]
    for l in layers:
        rs = sorted([r for r in rows if str(r["layer"]) == l], key=lambda r: _num(r["alpha"]))
        a = np.array([_num(r["alpha"]) for r in rs])
        ax.plot(a, [_num(r["acc_raw"]) for r in rs], "-o", ms=3, lw=1.0,
                color=LAYER_COLORS[l], label=l)
        ax.plot(a, [_num(r["acc_relu"]) for r in rs], "--s", ms=2.8, lw=1.0,
                color=LAYER_COLORS[l], mfc="white")
    ax.set_xlabel(r"$\alpha$")
    ax.set_ylabel("SVM accuracy")
    ax.set_title("solid = raw activations, dashed = ReLU-clipped", fontsize=7)
    ax.legend(fontsize=6, ncol=2)

    ax = axes[1]
    for l in layers:
        rs = sorted([r for r in rows if str(r["layer"]) == l], key=lambda r: _num(r["alpha"]))
        a = np.array([_num(r["alpha"]) for r in rs])
        ax.plot(a, [_num(r["I_relu"]) for r in rs], "-o", ms=3, lw=1.0,
                color=LAYER_COLORS[l], label=l)
    ax.set_xlabel(r"$\alpha$")
    ax.set_ylabel(r"$I(S;\hat S)$   [bit]")
    ax.set_title("decoder-side information (lower bound)", fontsize=7)
    ax.legend(fontsize=6, ncol=2)
    fig.tight_layout()
    _save(fig, _fig_dir(cfg), "figI8_decoder_alpha")


# --------------------------------------------------------------------------- #
# D6 - training time
# --------------------------------------------------------------------------- #
def fig_epochs(cfg, tags: Sequence[str]) -> None:
    """D6: which quantity moves while the network is being trained.

    The decoder's ``I_dec`` is the headline (it is a proper lower bound); the two
    panels next to it (``dacc_dec``, the paired accuracy gap, and ``c_eff``) are
    the ones that can actually change sign or trend.  ``I``, when it is plotted,
    is the bounded mixture estimator, but at this SNR it sits on log2 K from the
    first epoch on, which is why the decoder panel is the one to read.  Old CSVs
    without the decoder columns fall back to the model pair so the figure never
    disappears.
    """
    rows = [r for t in tags for r in _rows(cfg, "information_epochs", t)]
    if not rows:
        return
    layers = _layers_present(rows)
    has_dec = bool(np.isfinite([_num(r.get("I_dec")) for r in rows]).any())

    fig, axes = plt.subplots(1, 3, figsize=(9.4, 2.55))
    ax = axes[0]
    for l in layers:
        rs = sorted([r for r in rows if str(r["layer"]) == l],
                    key=lambda r: _num(r["epoch"]))
        ax.plot([_num(r["epoch"]) for r in rs],
                [_num(r["I_dec" if has_dec else "I"]) for r in rs],
                "-o", ms=3, lw=1.1, color=LAYER_COLORS[l], label=l)
    if has_dec:
        ceil = float(np.nanmean([_num(r.get("ceiling")) for r in rows]))
        ax.axhline(ceil, color="0.35", ls="--", lw=1.0, zorder=0)
        ax.text(0.985, ceil, rf"ceiling $\log_2 K$ = {ceil:.2f} ", fontsize=5.8,
                va="top", ha="right", color="0.25",
                transform=ax.get_yaxis_transform())
        ax.set_title("decoder information (lower bound)", fontsize=7.5)
    else:
        ax.set_title(r"$I$ per epoch (bounded)", fontsize=7.5)
    ax.set_xlabel("epoch")
    ax.set_ylabel(r"$I(S;\hat S)$   [bit]" if has_dec else r"$I$   [bit]")
    ax.legend(fontsize=6, ncol=2)

    ax = axes[1]
    for l in layers:
        rs = sorted([r for r in rows if str(r["layer"]) == l],
                    key=lambda r: _num(r["epoch"]))
        e = [_num(r["epoch"]) for r in rs]
        if has_dec:
            y = [100.0 * _num(r.get("dacc_dec")) for r in rs]
        else:
            y = [_num(r.get("dI_model", r.get("dI"))) for r in rs]
        ax.plot(e, y, "-o", ms=3, lw=1.1, color=LAYER_COLORS[l], label=l)
    ax.axhline(0, color="0.85", lw=0.8, zorder=0)
    ax.set_xlabel("epoch")
    if has_dec:
        ax.set_ylabel(r"$\Delta$acc (corr $-$ shuf)   [pt]")
        ax.set_title("cost of the correlation", fontsize=7.5)
    else:
        ax.set_ylabel(r"$\Delta I_{\rm shuffled}$   [bit]")
        ax.set_title("cost of the correlation (model)", fontsize=7.5)

    ax = axes[2]
    for l in layers:
        rs = sorted([r for r in rows if str(r["layer"]) == l],
                    key=lambda r: _num(r["epoch"]))
        ax.plot([_num(r["epoch"]) for r in rs], [_num(r["c_eff"]) for r in rs],
                "-o", ms=3, lw=1.1, color=LAYER_COLORS[l], label=l)
    ax.axhline(0, color="0.85", lw=0.8, zorder=0)
    ax.set_xlabel("epoch")
    ax.set_ylabel(r"$c_{\rm eff}$")
    ax.set_title("correlation along the coding direction", fontsize=7.5)

    fig.tight_layout()
    _save(fig, _fig_dir(cfg), "figI7_epochs")


def fig_decoder_info(cfg, tags: Sequence[str]) -> None:
    """D2a/D2c: the decoder's information, in bits, next to its accuracy.

    Reads `fig5_svm_*.csv`, which `decoding` writes into the same folder (run it
    with `--out results_ext`).  Two independent estimates are plotted: the
    confusion-matrix bound `I(S;Ŝ)` and the 2AFC conversion `½log₂(1+d'²/4)`.
    They are not supposed to agree exactly -- the first is a lower bound from a
    10-way decoder, the second is a per-pair figure -- so a shared trend is the
    useful signal, and a disagreement is worth reporting.
    """
    rows = [r for t in tags for r in _rows(cfg, "fig5_svm", t)]
    if not rows:
        return
    ns = sorted({int(_num(r["n_neurons"])) for r in rows})
    fig, axes = plt.subplots(1, 2, figsize=(6.6, 2.7))
    for ax, key, lab in ((axes[0], "I_dec_corrected", r"$I(S;\hat S)$  [bit]"),
                         (axes[1], "dprime_2afc_adj", "2AFC $d'$ (adjacent pairs)")):
        for cond, col, mk in (("correlated", "#c0392b", "o"), ("shuffled", "#2f4b8f", "s")):
            y = [np.nanmean([_num(r[key]) for r in rows
                             if int(_num(r["n_neurons"])) == n
                             and str(r["condition"]) == cond]) for n in ns]
            ax.plot(ns, y, "-" + mk, ms=3.2, lw=1.1, color=col, label=cond)
        ax.set_xlabel("neurons  N")
        ax.set_ylabel(lab)
        ax.legend(fontsize=6.5)
    axes[0].set_title("decoder information (lower bound)", fontsize=8)
    axes[1].set_title("separability of adjacent classes", fontsize=8)
    fig.tight_layout()
    _save(fig, _fig_dir(cfg), "figI9_decoder_info")


def fig_titration(cfg, tags: Sequence[str]) -> None:
    """D2e: what the correlation costs once the population is off the ceiling.

    Three panels, left to right: the psychometric curve that the noise sweep
    traces (so the reader can see the working point move), the quantity we care
    about (``dI = I_intact - I_shuffled``, negative = the correlation costs
    information) with its peak circled, and ``I`` against the stimulus ceiling.
    Panel 2 carries two independent readings: solid is the decoder, dashed is the
    bounded model MI.  They must agree in sign; they differ in size because the
    decoder is an inefficient reader.  Panel 3 shows the same pair once more: the
    dashed curve is the bounded estimator (always <= log2 K), the solid one is
    the continuous-S determinant, which is 3x the ceiling at sigma = 0 and only
    comes back into range in the overlapping regime where the effect is also
    measurable.
    """
    rows = [r for t in tags for r in _rows(cfg, "information_titration", t)]
    if not rows:
        return
    layers = _layers_present(rows)
    fig, axes = plt.subplots(1, 3, figsize=(9.4, 2.55))

    ax = axes[0]
    for l in layers:
        rs = sorted([r for r in rows if str(r["layer"]) == l],
                    key=lambda r: _num(r["sigma"]))
        s = [_num(r["sigma"]) for r in rs]
        ax.plot(s, [_num(r["acc"]) for r in rs], "-o", ms=3, lw=1.0,
                color=LAYER_COLORS[l], label=l)
        ax.plot(s, [_num(r["acc_shuffled"]) for r in rs], "--s", ms=2.6, lw=0.9,
                color=LAYER_COLORS[l], mfc="white")
    ax.set_xlabel(r"added noise $\sigma$  [sd per neuron]")
    ax.set_ylabel("LDA accuracy")
    ax.set_title("solid = intact, dashed = shuffled", fontsize=7)
    ax.legend(fontsize=5.8, ncol=2)

    ax = axes[1]
    # label only the largest peak: five labels at the same sigma would collide,
    # and the circled markers already say where each layer peaks
    pk_all = max(rows, key=lambda r: abs(_num(r["dI"])))
    has_disc = np.isfinite([_num(r.get("dI_model", r.get("dI_disc"))) for r in rows]).any()
    for l in layers:
        rs = sorted([r for r in rows if str(r["layer"]) == l],
                    key=lambda r: _num(r["sigma"]))
        s = np.array([_num(r["sigma"]) for r in rs])
        d = np.array([_num(r["dI"]) for r in rs])
        ax.plot(s, d, "-o", ms=3, lw=1.0, color=LAYER_COLORS[l], label=l)
        if has_disc:                       # same colour, dashed: model-side MI
            ax.plot(s, [_num(r.get("dI_model", r.get("dI_disc"))) for r in rs], "--", lw=0.9,
                    color=LAYER_COLORS[l], alpha=0.85)
        if np.isfinite(d).any():
            j = int(np.nanargmax(np.abs(d)))
            ax.plot(s[j], d[j], "o", ms=6.5, mfc="none", mew=1.0,
                    color=LAYER_COLORS[l])
            if rs[j] is pk_all:
                ax.annotate(f"{d[j]:+.2f} bit", (s[j], d[j]),
                            textcoords="offset points", xytext=(8, 4),
                            fontsize=6.0, color=LAYER_COLORS[l])
    ax.axhline(0.0, color="0.85", lw=0.8, zorder=0)
    ax.set_xlabel(r"added noise $\sigma$  [sd per neuron]")
    ax.set_ylabel(r"$\Delta I = I_{\rm intact} - I_{\rm shuffled}$   [bit]")
    ax.set_title("solid = decoder, dashed = model MI" if has_disc
                 else "cost of the correlation (circled = peak)", fontsize=7)

    ax = axes[2]
    ceil = float(np.nanmean([_num(r["ceiling"]) for r in rows]))
    for l in layers:
        rs = sorted([r for r in rows if str(r["layer"]) == l],
                    key=lambda r: _num(r["sigma"]))
        ax.plot([_num(r["sigma"]) for r in rs], [_num(r["I_gauss"]) for r in rs],
                "-o", ms=3, lw=1.0, color=LAYER_COLORS[l], label=l)
        if has_disc:                       # the bounded estimator, for comparison
            ax.plot([_num(r["sigma"]) for r in rs],
                    [_num(r.get("I_model", r.get("I_disc"))) for r in rs], "--", lw=0.9,
                    color=LAYER_COLORS[l], alpha=0.85)
    ax.axhline(ceil, color="0.35", ls="--", lw=1.0, zorder=0)
    ax.text(0.02, ceil, rf"ceiling $\log_2 K$ = {ceil:.2f}", fontsize=5.8,
            va="bottom", ha="left", color="0.25",
            bbox=dict(facecolor="white", edgecolor="none", alpha=0.75, pad=0.8),
            transform=ax.get_yaxis_transform())
    ax.set_xlabel(r"added noise $\sigma$  [sd per neuron]")
    ax.set_ylabel(r"$I$   [bit]")
    ax.set_title("dashed = bounded $I$, solid = continuous-S bound", fontsize=7)

    fig.tight_layout()
    _save(fig, _fig_dir(cfg), "figI10_titration")


def fig_epoch_titration(cfg, tags: Sequence[str]) -> None:
    """D6 x D2e: how the *price* of the correlation moves during training.

    The D6 panel set can only report an accuracy gap, and an accuracy gap at
    epoch 1 mixes two things: the correlation really costing something, and the
    classifier not being trained yet.  Repeating the sigma-titration on every
    snapshot separates them: at a fixed sigma the classifier is equally (un)trained
    for both conditions, so what is left is the correlation.

    Both readouts are drawn on the same sigma, chosen as the one where the model
    side has the largest mean |dI_model| -- picking a different sigma per layer
    would make the curves incomparable.
    """
    rows = [r for t in tags for r in _rows(cfg, "information_epoch_titration", t)]
    if not rows:
        return
    layers = _layers_present(rows)
    sig = sorted({_num(r["sigma"]) for r in rows})
    score = {v: float(np.nanmean([abs(_num(r.get("dI_model")))
                                  for r in rows if _num(r["sigma"]) == v]))
             for v in sig}
    s_star = max(score, key=lambda v: score[v]) if score else sig[0]

    fig, axes = plt.subplots(1, 2, figsize=(6.9, 2.6))
    for ax, key, lab, title in (
            (axes[0], "dI_model", r"$\Delta I_{\rm model}$   [bit]",
             "model side (like-for-like)"),
            (axes[1], "dI", r"$\Delta I_{\rm dec}$   [bit]",
             "decoder side (lower bound)")):
        for l in layers:
            rs = sorted([r for r in rows
                         if str(r["layer"]) == l and abs(_num(r["sigma"]) - s_star) < 1e-9],
                        key=lambda r: _num(r["epoch"]))
            if not rs:
                continue
            ax.plot([_num(r["epoch"]) for r in rs], [_num(r[key]) for r in rs],
                    "-o", ms=3, lw=1.1, color=LAYER_COLORS[l], label=l)
        ax.axhline(0.0, color="0.85", lw=0.8, zorder=0)
        # log x: the snapshots are 1/2/5/10/20/100, and on a linear axis the
        # early epochs -- the ones where the cost is supposed to be largest --
        # would be crushed into the first few pixels
        ax.set_xscale("log")
        eps = sorted({_num(r["epoch"]) for r in rows})
        ax.set_xticks(eps)
        ax.set_xticklabels([f"{e:g}" for e in eps])
        ax.minorticks_off()
        ax.set_xlabel("epoch (log)")
        ax.set_ylabel(lab)
        ax.set_title(title, fontsize=7.5)
    axes[0].legend(fontsize=6, ncol=2)
    fig.suptitle(rf"cost of the correlation along training,  $\sigma$ = {s_star:g}",
                 fontsize=8)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    _save(fig, _fig_dir(cfg), "figI11_epoch_titration")


def make_all_information(cfg, tags: Sequence[str]) -> None:
    """Entry point; silently does nothing when the stage was never run."""
    fig_phase(cfg, tags)
    fig_information(cfg, tags)
    fig_population(cfg, tags)
    fig_subset_types(cfg, tags)
    fig_alpha(cfg, tags)
    fig_uniform(cfg, tags)
    fig_decoder(cfg, tags)
    fig_decoder_info(cfg, tags)
    fig_epochs(cfg, tags)
    fig_titration(cfg, tags)
    fig_epoch_titration(cfg, tags)
