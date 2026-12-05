"""Writes `results/summary.md`: a compact, human-readable digest of every run.

The tables use exactly the numbers stored in `results/metrics`, so the file can
be regenerated at any time with `python run_pipeline.py figures`.
"""
from __future__ import annotations

import csv
import json
import os
from typing import Dict, List, Sequence

import numpy as np


def _read_csv(path: str) -> List[dict]:
    if not os.path.isfile(path):
        return []
    with open(path, "r", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def _f(value, fmt="{:.4f}") -> str:
    try:
        v = float(value)
    except (TypeError, ValueError):
        return "—"
    if not np.isfinite(v):
        return "—"
    return fmt.format(v)


def write_summary(cfg, tags: Sequence[str]) -> str:
    base = cfg.output.dir
    met = os.path.join(base, "metrics")
    lines: List[str] = []
    lines.append("# Reproduction summary — dropout-induced correlated variability")
    lines.append("")
    lines.append(f"Model: six-layer CNN, channels {list(cfg.model.channels)}, "
                 f"MC dropout p={cfg.model.keep_prob}, CIFAR-10.")
    lines.append("")

    # ---------------------------------------------------------------- training
    lines.append("## 1. Training")
    lines.append("")
    lines.append("| tag | epochs | selection split | final acc | best acc | params |")
    lines.append("|-----|--------|-------|----------------|---------------|--------|")
    for tag in tags:
        info = os.path.join(met, f"train_summary_{tag}.json")
        if os.path.isfile(info):
            d = json.load(open(info, "r", encoding="utf-8"))
            split = "val" if "final_val_acc" in d else "test"
            lines.append(f"| {tag} | {d['epochs']} | {split} | {_f(d[f'final_{split}_acc'])} | "
                         f"{_f(d[f'best_{split}_acc'])} | {d['n_parameters']/1e6:.2f} M |")
    lines.append("")

    # ------------------------------------------------------------ variability
    lines.append("## 2. Variability statistics (final model)")
    lines.append("")
    lines.append("| layer | noise corr | p | eig1 (%) | residue | 1-unit | 2-units | 3-units | "
                 "between ch. | align(im,im) | align(noise,signal) |")
    lines.append("|-------|-----------|---|----------|---------|--------|---------|---------|"
                 "-------------|--------------|---------------------|")
    for tag in tags:
        rows = _read_csv(os.path.join(met, f"variability_summary_{tag}.csv"))
        if not rows:
            continue
        if len(tags) > 1:
            lines.append(f"| **{tag}** | | | | | | | | | | |")
        for r in rows:
            lines.append("| {layer} | {nc} | {p} | {eig} | {res} | {d1} | {d2} | {d3} | "
                         "{btw} | {ai} | {asig} |".format(
                             layer=r["layer"], nc=_f(r["noise_corr"]),
                             p=_f(r["p"], "{:.1e}"),
                             eig=_f(float(r["eig1"]) * 100, "{:.1f}"),
                             res=_f(r["residue"]),
                             d1=_f(r["noise_corr_d1"]), d2=_f(r["noise_corr_d2"]),
                             d3=_f(r["noise_corr_d3"]),
                             btw=_f(r["noise_corr_between"]),
                             ai=_f(r["align_image"], "{:.3f}"),
                             asig=_f(r["align_signal"], "{:.3f}")))
    lines.append("")

    # ------------------------------------------------------------------- fig5
    f5 = [r for tag in tags for r in _read_csv(os.path.join(met, f"fig5_svm_{tag}.csv"))]
    if f5:
        lines.append("## 3. SVM decoder (Fig. 5)")
        lines.append("")
        sizes = sorted({int(r["n_neurons"]) for r in f5})
        lines.append("| neurons | accuracy (correlated) | accuracy (shuffled) | Δ acc | "
                     "d' (correlated) | d' (shuffled) | Δ d' |")
        lines.append("|---------|----------------------|---------------------|-------|"
                     "-----------------|---------------|------|")
        for n in sizes:
            def m(key, cond):
                v = [float(r[key]) for r in f5
                     if int(r["n_neurons"]) == n and r["condition"] == cond]
                return float(np.mean(v)) if v else np.nan

            ac, ash = m("accuracy", "correlated"), m("accuracy", "shuffled")
            dc, dsh = m("dprime", "correlated"), m("dprime", "shuffled")
            lines.append(f"| {n} | {_f(ac)} | {_f(ash)} | {_f(ash-ac, '{:+.4f}')} | "
                         f"{_f(dc, '{:.3f}')} | {_f(dsh, '{:.3f}')} | "
                         f"{_f(dsh-dc, '{:+.3f}')} |")
        lines.append("")

    # ------------------------------------------------------------------- fig6
    f6 = [r for tag in tags for r in _read_csv(os.path.join(met, f"fig6_usage_{tag}.csv"))]
    if f6:
        lines.append("## 4. Four uses of dropout (Fig. 6)")
        lines.append("")
        trials = sorted({int(r["n_trials"]) for r in f6})
        usages = ["unshuffled", "shuffled", "mc", "classic"]
        lines.append("| trials | " + " | ".join(usages) + " |")
        lines.append("|--------|" + "|".join(["------"] * len(usages)) + "|")
        for t in trials:
            cells = []
            for u in usages:
                v = [float(r["accuracy"]) for r in f6
                     if int(r["n_trials"]) == t and r["usage"] == u]
                cells.append(_f(np.mean(v)) if v else "—")
            lines.append(f"| {t} | " + " | ".join(cells) + " |")
        lines.append("")

    lines.append("## 5. What to compare with the paper")
    lines.append("")
    lines.append("| quantity | paper |")
    lines.append("|----------|-------|")
    lines.append("| noise correlation | small, positive, all layers; largest in L6 (~0.1) |")
    lines.append("| first eigenmode | up to ~50% of the shared variance |")
    lines.append("| distance dependence | 1-unit > 2-units > 3-units (3-unit not significant in L2/L3) |")
    lines.append("| alignment (image-image) | significant in all layers; ~0.4 in L2, 0.8–1.0 later |")
    lines.append("| alignment (noise-signal) | ~0.85–0.95, significant |")
    lines.append("| SVM accuracy | shuffled > correlated, gap grows with neuron count (~0.48 → 0.51) |")
    lines.append("| four dropout usages | unshuffled < shuffled < classic ≈ Monte-Carlo |")
    lines.append("")

    os.makedirs(base, exist_ok=True)
    path = os.path.join(base, "summary.md")
    with open(path, "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")
    print(f"[report] wrote {path}")
    return path
