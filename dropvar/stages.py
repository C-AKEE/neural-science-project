"""Stage 2 - variability statistics of a trained model (Figs. 2-4, S1/S4/S6).

Two entry points:

* `run_variability` : full analysis of the final checkpoint (100 images x 1000
  trials), saved as a compressed archive + a tidy CSV summary.
* `run_curve`       : the same analysis, cheaply, at every training snapshot,
  which produces the "during training" panels.
"""
from __future__ import annotations

import csv
import glob
import os
import re
from typing import Dict, List

import numpy as np
import torch

from .analysis import (LAYER_NAMES, analyse_population, alignment, alignment_cached,
                       eig_desc)
from .data import test_images
from .model import build_model
from .utils import ensure_dir, pick_device, save_json, set_seed


def load_model(cfg, ckpt: str, device: torch.device, force_keep_prob: float | None = None):
    """Load a checkpoint; the checkpoint's dropout convention always wins.

    ``force_keep_prob`` is the one deliberate exception: it overrides the
    checkpoint's ``keep_prob`` *for the MC sampling at analysis time only* (the
    weights are untouched).  That turns "how does the mask density set the noise
    geometry" into a controlled experiment -- same weights, different p -- which
    is cheaper and cleaner than retraining three networks, because it isolates
    the mask from the weight adaptation that training would confound it with.
    Training-time p still needs a real retrain (``sweep``).
    """
    blob = torch.load(ckpt, map_location="cpu", weights_only=False)
    # The checkpoint records the config it was trained with.  If a *later* stage
    # is launched without repeating --dropout-mode, the freshly built model would
    # silently use the wrong dropout convention: the weights are the same, but
    # every activation is off by a factor of 1/p, and accuracy collapses (seen
    # in practice: classic 0.8625 -> 0.5965).  Always trust the checkpoint.
    trained = (blob.get("config") or {}).get("model") or {}
    if force_keep_prob is not None:
        # Announce loudly: every subsequent number is then "this network read out
        # with p=X", not "a network trained with p=X".
        print(f"[load_model] keep_prob FORCED to {force_keep_prob:g} at sampling time "
              f"(weights were trained at {trained.get('keep_prob')!r}); "
              f"this is an inference-time mask-density change, not a retrain",
              flush=True)
        cfg["model"]["keep_prob"] = float(force_keep_prob)
    keys = ("dropout_mode",) if force_keep_prob is not None else ("dropout_mode", "keep_prob")
    for key in keys:
        want = trained.get(key)
        if want is None:
            continue
        have = cfg.model[key]
        if str(want) != str(have):
            print(f"[load_model] WARNING: {os.path.basename(ckpt)} was trained with "
                  f"model.{key}={want!r} but the config says {have!r}; "
                  f"using the checkpoint's value (pass --{key.replace('_', '-')} "
                  f"{want} to silence this).", flush=True)
            cfg["model"][key] = want
    model = build_model(cfg)
    model.load_state_dict(blob["model"])
    model.to(device).eval()
    model.set_mc(False)
    return model, int(blob.get("epoch", -1))


def _inventory(cfg) -> str:
    """Human-readable list of what is actually on disk (for error messages)."""
    root = os.path.join(cfg.output.dir, "ckpt")
    if not os.path.isdir(root):
        return f"  (no {root})"
    lines = []
    for name in sorted(os.listdir(root)):
        d = os.path.join(root, name)
        if not os.path.isdir(d):
            continue
        snaps = sorted(int(os.path.basename(p)[6:9])
                       for p in glob.glob(os.path.join(d, "epoch_*.pt"))
                       if os.path.basename(p)[6:9].isdigit())
        bits = []
        if os.path.isfile(os.path.join(d, "last.pt")):
            bits.append("last.pt")
        if snaps:
            bits.append("epochs " + ",".join(str(s) for s in snaps))
        lines.append(f"  ckpt/{name:<14} {'; '.join(bits) if bits else '(empty)'}")
    return "\n".join(lines) or "  (empty)"


def _ckpt_roots(cfg) -> List[str]:
    """Folders that may hold ``ckpt/<tag>/...``, in priority order.

    The extension writes its artefacts into its own folder (``--out results_ext``)
    while the weights stay in the reproduction's folder (``results_final``), so a
    stage must not assume the two are the same.  ``information.source`` already
    names the training run, so every stage reuses it instead of demanding a
    hand-written ``--ckpt`` on each command.
    """
    roots = [str(cfg.output.dir)]
    for key in ("information", "analysis"):
        node = cfg.get(key) or {}
        src = node.get("source") if hasattr(node, "get") else None
        if src:
            roots.append(str(src))
    out, seen = [], set()
    for r in roots:
        if r and r not in seen:
            seen.add(r)
            out.append(r)
    return out


def resolve_ckpt(cfg, tag: str, ckpt: str | None = None) -> str:
    """Path of the checkpoint a stage should analyse.

    Three accepted forms:

    * ``--ckpt path/to/epoch_020.pt`` - explicit file, wins over everything;
    * ``ckpt/<tag>/last.pt`` - the ordinary end-of-training checkpoint, searched
      in the output folder first and then in ``information.source`` (the folder
      the training run actually wrote to);
    * a tag written as ``<base>_ep<N>`` (e.g. ``seed0_ep20``) resolves to
      ``ckpt/<base>/epoch_0NN.pt``, so a training snapshot can be analysed
      without knowing the file name.
    """
    if ckpt:
        if not os.path.isfile(ckpt):
            raise FileNotFoundError(f"--ckpt {ckpt!r} does not exist")
        return ckpt

    roots = _ckpt_roots(cfg)
    cands = [os.path.join(r, "ckpt", tag, "last.pt") for r in roots]
    for c in cands:
        if os.path.isfile(c):
            if c != cands[0]:
                print(f"[ckpt] {tag}: using {os.path.relpath(c, os.getcwd())} "
                      f"(information.source), not {cfg.output.dir}", flush=True)
            return c

    m = re.match(r"^(?P<base>.+)_ep(?P<ep>\d+)$", tag)
    cand = None
    if m:
        for r in roots:
            cand = os.path.join(r, "ckpt", m.group("base"),
                                f"epoch_{int(m.group('ep')):03d}.pt")
            if os.path.isfile(cand):
                print(f"[ckpt] tag {tag!r} -> {os.path.relpath(cand, os.getcwd())}",
                      flush=True)
                return cand
        cand = os.path.join(roots[0], "ckpt", m.group("base"),
                            f"epoch_{int(m.group('ep')):03d}.pt")

    looked = cands + ([cand] if cand else [])
    raise FileNotFoundError(
        f"no checkpoint for tag {tag!r}.\nLooked for:\n"
        + "\n".join(f"  {p}" for p in looked)
        + f"\nAvailable:\n{_inventory(cfg)}\n"
        "Use --tag <name> to pick a training run, --info-source <folder holding "
        "ckpt/> to point at the training output, or --ckpt <file.pt> for one "
        "snapshot (e.g. --ckpt "
        f"{os.path.join(roots[0], 'ckpt', 'seed0', 'epoch_020.pt')})."
    )


def snapshot_list(cfg, tag: str) -> List[str]:
    paths: List[str] = []
    for r in _ckpt_roots(cfg):
        paths += glob.glob(os.path.join(r, "ckpt", tag, "epoch_*.pt"))
    return sorted(set(paths), key=lambda p: int(os.path.basename(p)[6:9]))


# --------------------------------------------------------------------------- #
def run_variability(cfg, tag: str = "seed0", device: torch.device | None = None,
                    ckpt: str | None = None) -> Dict:
    device = device or pick_device()
    set_seed(int(cfg.seed))
    a = cfg.analysis
    path = resolve_ckpt(cfg, tag, ckpt)
    model, epoch = load_model(cfg, path, device)
    images, labels = test_images(cfg, int(a.n_images))
    print(f"[variability] {tag}: epoch {epoch} ({os.path.basename(path)}), "
          f"{len(images)} images x {int(a.n_trials)} trials on {device}", flush=True)

    res = analyse_population(
        model, images, device,
        n_trials=int(a.n_trials), chunk=int(a.chunk), silent_frac=float(a.silent_frac),
        fa_components=int(a.fa_components), n_align=int(a.n_images_align),
        align_pairs=int(a.align_pairs), align_modes=int(a.align_modes),
        hist_max_pairs=int(a.hist_max_pairs), seed=int(cfg.seed),
        desc="variability",
    )
    res["epoch"] = epoch
    res["labels"] = labels.numpy()

    metrics_dir = ensure_dir(os.path.join(cfg.output.dir, "metrics"))
    # ---------------- npz with the raw distributions -------------------- #
    flat: Dict[str, np.ndarray] = {"variability_schema": np.asarray(2)}
    for name in LAYER_NAMES:
        d = res[name]
        flat[f"hist_{name}"] = d["hist"]
        flat[f"resid_hist_{name}"] = d["resid_hist"]
        flat[f"eigspec_{name}"] = d["eigspec"]
        flat[f"align_image_{name}"] = d["align_image"]
        flat[f"align_signal_{name}"] = d["align_signal"]
        flat[f"filter_pairs_{name}"] = res["filter"][name]["pairs"]
        flat[f"filter_noise_{name}"] = d.get("filter_noise_pairs", np.zeros((2, 0), np.float32))
        flat[f"signal_noise_{name}"] = d.get("signal_noise_pairs", np.zeros((2, 0), np.float32))
        for cname, cd in d["conds"].items():
            flat[f"cond_hist_{name}_{cname}"] = cd["hist"]
            flat[f"cond_mean_{name}_{cname}"] = cd["mean_full"]
        flat[f"centroids_{name}"] = d["centroids"]
    np.savez_compressed(os.path.join(metrics_dir, f"variability_{tag}.npz"), **flat)

    # ---------------- tidy CSV summary ---------------------------------- #
    rows = []
    for name in LAYER_NAMES:
        d = res[name]
        rows.append(dict(
            layer=name, epoch=epoch,
            n_neurons=d["n_neurons"], n_pairs=d["n_pairs"],
            noise_corr=d["noise_corr"], noise_corr_sem=d["noise_corr_sem"],
            noise_corr_sem_images=d["noise_corr_sem_images"],
            t=d["t"], p=d["p"], frac_positive=d["frac_positive"],
            eig1=d["eig1"], eig2=float(d["eigspec"][1]) if len(d["eigspec"]) > 1 else np.nan,
            residue=d["resid"], residue_p=d["resid_p"],
            fano=d["fano"],
            # The paper trains with the CLASSIC dropout convention (mask, no 1/p;
            # at test the activation is multiplied by p) -- Methods 4.1 says the
            # testing phase "scales them down via multiplication by the dropout
            # rate", and the supplement derives that a dropout layer "scales
            # covariance down by a factor of the square of the dropout rate",
            # which only holds for that convention.  Since their measurement is
            # taken after ReLU and BEFORE batch-norm, their activations are p x
            # ours, so their Fano is exactly p x ours.  We train inverted (torch
            # default), so report both and compare against `fano_classic`.
            # ... but do NOT double-convert: when the model itself was trained
            # with `--dropout-mode classic`, `fano` is already the classic value.
            fano_classic=(d["fano"] if str(cfg.model.dropout_mode) == "classic"
                          else d["fano"] * float(cfg.model.keep_prob)),
            noise_corr_between=d["conds"]["between"]["mean"],
            noise_corr_d1=d["conds"]["d1"]["mean"],
            noise_corr_d2=d["conds"]["d2"]["mean"],
            noise_corr_d3=d["conds"]["d3"]["mean"],
            align_image=d["align_image_mean"],
            align_signal=d["align_signal_mean"],
            signal_noise_r=d.get("signal_noise_r", np.nan),
            fa_failures=d["fa_fail"],
        ))
    path = os.path.join(metrics_dir, f"variability_summary_{tag}.csv")
    with open(path, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    save_json(dict(tag=tag, epoch=epoch, rows=rows),
              os.path.join(metrics_dir, f"variability_summary_{tag}.json"))
    print(f"[variability] wrote {path}", flush=True)
    return res


# --------------------------------------------------------------------------- #
def run_curve(cfg, tag: str = "seed0", device: torch.device | None = None) -> Dict:
    """Variability statistics at every training snapshot (Figs. 2A/C/E, 4A/D/G)."""
    device = device or pick_device()
    set_seed(int(cfg.seed))
    a = cfg.analysis
    snaps = snapshot_list(cfg, tag)
    if not snaps:
        raise FileNotFoundError(f"no snapshots under {cfg.output.dir}/ckpt/{tag}")
    epochs = [int(os.path.basename(p)[6:9]) for p in snaps]
    images, _ = test_images(cfg, int(a.n_images_curve_align))
    big_images, _ = test_images(cfg, int(a.n_images_curve))
    print(f"[curve] {tag}: {len(snaps)} snapshots {epochs}", flush=True)

    # the last epoch first: it is the reference for the "alignment vs final" panel
    order = list(range(len(snaps)))
    order.sort(key=lambda i: (epochs[i] != max(epochs), epochs[i]))

    records: List[Dict] = []
    final: Dict[str, tuple] = {}
    final_eigs: Dict[str, list] = {n: [] for n in LAYER_NAMES}
    align_final_vals: Dict[str, List[float]] = {n: [] for n in LAYER_NAMES}
    for k in order:
        model, ep = load_model(cfg, snaps[k], device)
        # more images are used for the scalar curves than for the alignment
        res = analyse_population(
            model, big_images, device,
            n_trials=int(a.n_trials_curve), chunk=int(a.chunk),
            silent_frac=float(a.silent_frac), fa_components=int(a.fa_components),
            n_align=int(a.n_images_curve_align), align_pairs=10 ** 6,
            align_modes=int(a.align_modes), hist_max_pairs=20000,
            seed=int(cfg.seed), desc=f"epoch {ep}",
        )
        is_final = ep == max(epochs)
        if is_final:
            final = {n: (res[n]["covs"], res[n]["cov_idx"]) for n in LAYER_NAMES}
            final_eigs = {n: [eig_desc(c) for c in res[n]["covs"]] for n in LAYER_NAMES}
        for name in LAYER_NAMES:
            d = res[name]
            row = dict(epoch=ep, layer=name,
                       noise_corr=d["noise_corr"],
                       noise_corr_sem=d["noise_corr_sem_images"],
                       eig1=d["eig1"], residue=d["resid"],
                       align_image=d["align_image_mean"],
                       align_signal=d["align_signal_mean"],
                       noise_corr_between=d["conds"]["between"]["mean"],
                       noise_corr_d1=d["conds"]["d1"]["mean"],
                       noise_corr_d2=d["conds"]["d2"]["mean"],
                       noise_corr_d3=d["conds"]["d3"]["mean"],
                       fano=d["fano"],
                       eigspec=d["eigspec"],
                       align_final=1.0 if is_final else np.nan)
            if not is_final and final:
                cfin, ifin = final[name]
                eigs = [eig_desc(c) for c in d["covs"]]
                vals = []
                for i in range(min(len(d["covs"]), len(cfin))):
                    v = alignment_cached(eigs[i], d["cov_idx"][i], d["covs"][i],
                                         final_eigs[name][i], ifin[i], cfin[i],
                                         int(a.align_modes))
                    if np.isfinite(v):
                        vals.append(v)
                if vals:
                    row["align_final"] = float(np.mean(vals))
                    align_final_vals[name].extend(vals)
            records.append(row)
        del res

    metrics_dir = ensure_dir(os.path.join(cfg.output.dir, "metrics"))
    epochs_sorted = sorted({r["epoch"] for r in records})
    npz: Dict[str, np.ndarray] = {"epochs": np.asarray(epochs_sorted)}
    keys = ["noise_corr", "noise_corr_sem", "eig1", "residue", "align_image", "align_signal",
            "noise_corr_between", "noise_corr_d1", "noise_corr_d2", "noise_corr_d3",
            "fano", "align_final"]
    for name in LAYER_NAMES:
        for key in keys:
            vals = []
            for ep in epochs_sorted:
                hit = [r for r in records if r["epoch"] == ep and r["layer"] == name]
                vals.append(hit[0][key] if hit else np.nan)
            npz[f"{key}_{name}"] = np.asarray(vals, dtype=np.float32)
        for ep in a.eig_epochs:
            hit = [r for r in records if r["epoch"] == int(ep) and r["layer"] == name]
            if hit:
                npz[f"eigspec_{int(ep)}_{name}"] = np.asarray(hit[0]["eigspec"], np.float32)
        if align_final_vals[name]:
            npz[f"align_final_vals_{name}"] = np.asarray(align_final_vals[name], np.float32)
    np.savez_compressed(os.path.join(metrics_dir, f"curve_{tag}.npz"), **npz)

    csv_path = os.path.join(metrics_dir, f"curve_{tag}.csv")
    with open(csv_path, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=[k for k in records[0] if k != "eigspec"])
        writer.writeheader()
        for r in records:
            writer.writerow({k: v for k, v in r.items() if k != "eigspec"})
    print(f"[curve] wrote {csv_path}", flush=True)
    return npz


# --------------------------------------------------------------------------- #
def _write_rows(path: str, rows: List[Dict]) -> None:
    """CSV writer that keeps the caller's column order (no re-sorting)."""
    if not rows:
        return
    with open(path, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()),
                                extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def _info_paths(cfg, tag: str) -> Dict[str, str]:
    d = ensure_dir(os.path.join(cfg.output.dir, "metrics"))
    return {name: os.path.join(d, f"information_{name}_{tag}.csv")
            for name in ("summary", "IN", "alpha", "uniform", "decoder",
                         "phase", "saturation", "epochs", "titration",
                         "epoch_titration")}


def run_information(cfg, tag: str = "seed0", device: torch.device | None = None,
                    ckpt: str | None = None) -> Dict:
    """Stage 5 - information-theoretic readouts (course extension).

    Everything the reproduction reports about the noise covariance is a *shape*
    statement ("distance dependent", "aligned with the signal").  This stage
    converts that shape into bits, and runs the seven experiments of
    `notes/EXTENSION_research_directions.md`:

    D1  I(r; s) per layer, with a permutation null and a binned cross-check.
        The headline `I` is the bounded mixture estimator (discrete S, Gaussian
        noise): it cannot exceed log2 K, and `I_saturated` marks the layers where
        the stimulus set has run out of bits.  The determinant formula survives
        only in the `I_gauss` diagnostic columns.
    D2  Delta I_shuffled (encoding side) and the decoder-side lower bound
    D2e titration: add noise until the population leaves the accuracy ceiling,
        which is the only regime where the cost of the correlation is visible
    D3  the pairwise (signal, noise) phase diagram, read from the reproduction
    D4  c_eff, kappa, and the saturation ratio Lambda with an N_half fit
    D5  I(N) on nested subsets, three subset designs (random / between / spread)
    D6  the same readouts along training time (needs epoch_*.pt snapshots)
    D7  covariance surgery: geometry-preserving sign flip (b), uniform-c sweep
        (a), and a linear decoder re-check (c)

    It reads one checkpoint and writes only `information_*` / `figI*` artefacts
    into `cfg.output.dir` (by default `results_ext/`), so a reproduction run in
    `results_final/` is never touched.
    """
    from .information import (alpha_sweep, ceiling_bits, collect_trials, decoder_alpha,
                              decoder_information, delta_i, delta_i_bounded,
                              dprime_to_bits, effective_correlation, fisher_ratio,
                              fit_saturation, i_vs_population, linear_fisher,
                              mean_offdiag_corr, noise_mean, null_mi, phase_diagram,
                              phase_pairs, self_test, signal_energy, titration,
                              uniform_sweep)

    device = device or pick_device()
    set_seed(int(cfg.seed))
    ic = cfg.information
    out = _info_paths(cfg, tag)

    # The extension writes into its own folder, so the checkpoint usually lives
    # in the reproduction's folder instead -- look there before giving up.
    src = str(ic.get("source") or cfg.output.dir)
    metrics_dir = ensure_dir(os.path.join(cfg.output.dir, "metrics"))
    cache = os.path.join(metrics_dir, f"activations_{tag}.npz")
    reuse = bool(ic.get("from_npz", False)) and os.path.isfile(cache)

    if reuse:
        # Re-running the readouts (a new sigma list, a new seed, a bug fix) should
        # not pay for the forward passes again: every block below only needs the
        # activations, and those are exactly what the previous run archived.
        z = np.load(cache)
        acts = {name: z[f"act_{name}"] for name in LAYER_NAMES if f"act_{name}" in z}
        sel = {name: z[f"neurons_{name}"] for name in acts}
        meta = {name: {"ch": z[f"chan_{name}"], "off": z[f"off_{name}"]}
                for name in acts}
        epoch = int(z["epoch"]) if "epoch" in z else -1
        _a = acts[LAYER_NAMES[0]]
        print(f"[information] {tag}: reusing cached activations "
              f"{os.path.basename(cache)} (epoch {epoch}, {_a.shape[0]} stimuli x "
              f"{_a.shape[1]} trials x {_a.shape[2]} neurons) -- no forward passes",
              flush=True)
    else:
        path = ckpt
        cand = os.path.join(src, "ckpt", tag, "last.pt")
        if path is None:
            path = cand if os.path.isfile(cand) else None
        if path is None:
            try:
                path = resolve_ckpt(cfg, tag, None)
            except FileNotFoundError as exc:      # a readable message beats a traceback
                msg = chr(10).join([
                    "[information] no checkpoint found.  Looked in:",
                    f"    {cand}   (information.source = {src!r})",
                    "    " + os.path.join(cfg.output.dir, "ckpt", tag, "last.pt")
                    + "   (this out dir)",
                    "Point it somewhere else with --ckpt <file.pt>, or set --info-source "
                    "<folder holding ckpt/>, or train first:",
                    "    python run_pipeline.py train --device cuda --seeds 0 "
                    "--batch-size 32 --dropout-mode classic --out results_final",
                    "To re-analyse a previous run instead, pass --info-from-npz.",
                ])
                raise SystemExit(msg) from exc
        model, epoch = load_model(cfg, path, device,
                                 force_keep_prob=ic.get("mc_keep_prob"))
        # `config_used_*.json` is written before dispatch, i.e. before load_model
        # has had a chance to correct the dropout convention from the checkpoint,
        # so say out loud which one is actually in use.
        print(f"[information] dropout convention in use: "
              f"{cfg.model.dropout_mode} (keep_prob={cfg.model.keep_prob})", flush=True)
        images, labels = test_images(cfg, int(ic.n_images))
        print(f"[information] {tag}: epoch {epoch} ({os.path.basename(path)}), "
              f"{len(images)} stimuli x {int(ic.n_trials)} trials x "
              f"{int(ic.n_neurons)} neurons on {device}", flush=True)

        acts, sel, meta = collect_trials(cfg, model, images, device,
                                        n_neurons=int(ic.n_neurons),
                                        n_trials=int(ic.n_trials),
                                        chunk=int(ic.chunk), seed=int(cfg.seed))

        archive = {f"act_{name}": a for name, a in acts.items()}
        archive.update({f"neurons_{name}": sel[name].astype(np.int32) for name in acts})
        for name in acts:                          # keep the geometry: D5d needs it
            archive[f"chan_{name}"] = meta[name]["ch"]
            archive[f"off_{name}"] = meta[name]["off"]
        archive["labels"] = labels.numpy().astype(np.int32)
        archive["n_trials"] = np.asarray(int(ic.n_trials))
        archive["epoch"] = np.asarray(int(epoch))
        np.savez_compressed(cache, **archive)

    k_pc = int(ic.pc_dims) if int(ic.pc_dims) > 0 else None

    # ---------------- D1/D2b: per-layer summary ------------------------- #
    # `I` is the bounded estimator (discrete S, Gaussian noise): it cannot leave
    # [0, log2 K].  The determinant formula is kept in the `_gauss` columns only
    # as a diagnostic -- it answers "how much would a continuous Gaussian S
    # carry", which is a different question and grows without bound.
    n_mc = int(ic.get("n_mc", 200) or 200)
    shrink = float(ic.get("shrink", 1e-3) or 1e-3)
    rng = np.random.default_rng(int(cfg.seed) + 12345)
    rows = []
    for name in LAYER_NAMES:
        R = acts[name]
        K, T, N = R.shape
        S, mu = noise_mean(R)
        d = delta_i_bounded(R, n_mc=n_mc, seed=int(cfg.seed), shrink=shrink)
        dg = delta_i(R, k=k_pc)                       # continuous-S reference
        nul = null_mi(R, n_rep=int(ic.n_null), seed=int(cfg.seed), bounded=True,
                      n_mc=max(60, n_mc // 2))
        nul_g = null_mi(R, n_rep=int(ic.n_null), seed=int(cfg.seed), k=k_pc)
        pairs = [tuple(int(v) for v in rng.choice(K, 2, replace=False))
                 for _ in range(max(1, min(int(ic.n_pairs), K)))]
        ceff = [effective_correlation(S, mu[i] - mu[j])[0] for i, j in pairs]
        kappa = [effective_correlation(S, mu[i] - mu[j])[1] for i, j in pairs]
        fr = [fisher_ratio(S, mu[i] - mu[j]) for i, j in pairs]
        lin = [dprime_to_bits(linear_fisher(S, mu[i] - mu[j])) for i, j in pairs]
        dec = decoder_information(R, n_neurons=N, seed=int(cfg.seed) + 77)
        rows.append(dict(
            layer=name, epoch=epoch, n_neurons=N, n_stimuli=K, n_trials=T,
            I=d["I"], I_shuffled=d["I_shuffled"],
            dI_model=d["dI_model"], dI_model_rel=d["dI_model_rel"],
            I_saturated=d["I_saturated"], mean_log_post=d["mean_log_post"],
            I_model=d["I_model"], I_model_shuffled=d["I_model_shuffled"],
            I_null=nul["null_mean"], I_null_sd=nul["null_sd"],
            I_corrected=d["I"] - nul["null_mean"],
            # diagnostics from the continuous-S relaxation (NOT estimates)
            I_gauss=dg["I"], I_gauss_shuffled=dg["I_shuffled"], dI_gauss=dg["dI"],
            I_gauss_null=nul_g["null_mean"],
            c_bar=mean_offdiag_corr(S),
            c_eff=float(np.nanmean(ceff)), kappa=float(np.nanmean(kappa)),
            fisher_ratio=float(np.nanmean(fr)), I_lin_pair_bits=float(np.nanmean(lin)),
            signal_energy_k=signal_energy(R, k_pc) if k_pc else 1.0,
            fano_ratio=float(np.nanmean(np.diag(S)) / max(np.nanmean(mu) ** 2, 1e-12)),
            ceiling=ceiling_bits(K),
            I_gauss_above_ceiling=bool(dg["I"] > ceiling_bits(K)),
            I_dec=dec["I_dec"], I_dec_null=dec["I_dec_null"],
            I_dec_shuffled=dec["I_dec_shuffled"], I_dec_diag=dec["I_dec_diag"],
            acc_dec=dec["acc"], acc_dec_shuffled=dec["acc_shuffled"],
            acc_dec_diag=dec["acc_diag"], dacc_dec=dec["dacc"],
        ))
    _write_rows(out["summary"], rows)
    save_json(dict(tag=tag, epoch=epoch, rows=rows),
              os.path.join(metrics_dir, f"information_summary_{tag}.json"))
    print(f"[information] wrote {out['summary']}", flush=True)

    # ---------------- D5: I(N), three subset designs --------------------- #
    # dedupe after clipping: with n_neurons = 24 the config's 25/50/96 all collapse
    # to 24, and three identical points would be computed (and averaged) three times
    _cap = int(ic.n_neurons)
    sizes = sorted({min(int(s), _cap) for s in ic.sizes})
    in_rows: List[Dict] = []
    for stype in ic.subset_types:
        for name in LAYER_NAMES:
            for r in i_vs_population(acts[name], sizes, n_subsets=int(ic.n_subsets),
                                     k=None, n_pairs=int(ic.n_pairs),
                                     seed=int(cfg.seed), subset=str(stype),
                                     meta=meta[name], n_mc=min(n_mc, 150),
                                     shrink=shrink):
                r["layer"] = name
                in_rows.append(r)
    _write_rows(out["IN"], in_rows)
    print(f"[information] wrote {out['IN']}", flush=True)

    # ---------------- D4: saturation ratio and N_half -------------------- #
    # `n_half` now measures how fast I(N) approaches log2 K, which at this SNR is
    # what actually bends the curve.  `frac_ceiling` and `fit_ceiling_limited`
    # say so out loud, because a saturation fit performed on clipped points is
    # not the same statement as one performed below capacity.
    ceff_by_layer = {r["layer"]: r["c_eff"] for r in rows}
    sat_rows = []
    for name in LAYER_NAMES:
        sub = [r for r in in_rows
               if r["layer"] == name and r["subset_type"] == str(ic.subset_types[0])]
        ns = sorted({int(r["n"]) for r in sub})
        i_mean = [float(np.nanmean([r["I"] for r in sub if int(r["n"]) == n])) for n in ns]
        fit = fit_saturation(ns, i_mean)
        nmax = ns[-1] if ns else 0
        i_max = i_mean[-1] if i_mean else float("nan")
        # the ceiling must come from the *data* (K can be smaller than n_images
        # when the test set runs out), not from the requested configuration
        caps = [float(r["ceiling"]) for r in sub if "ceiling" in r]
        cap = float(np.nanmean(caps)) if caps else ceiling_bits(int(ic.n_images))
        limited = bool(any(v >= cap - 0.05 for v in i_mean if np.isfinite(v)))
        first_sat = next((n for n, v in zip(ns, i_mean) if v >= cap - 0.05), float("nan"))
        meas = i_max / (nmax * fit["a"]) if fit["a"] and np.isfinite(fit["a"]) else np.nan
        c = ceff_by_layer.get(name, float("nan"))
        pred = 1.0 / (1.0 + (nmax - 1) * c) if np.isfinite(c) and nmax > 1 else np.nan
        sat_rows.append(dict(layer=name, n_max=nmax, I_max=i_max,
                             I_per_neuron=fit["a"], n_half=fit["n_half"],
                             loglog_slope=fit["slope"], ratio_measured=meas,
                             ratio_uniform_model=pred,
                             Lambda=(meas / pred) if pred and np.isfinite(pred) else np.nan,
                             c_eff=c, ceiling=cap,
                             frac_ceiling=(i_max / cap) if cap else np.nan,
                             first_n_saturated=first_sat,
                             fit_ceiling_limited=limited))
    _write_rows(out["saturation"], sat_rows)
    print(f"[information] wrote {out['saturation']}", flush=True)

    # ---------------- D7b: geometry-preserving sign flip ---------------- #
    al_rows = []
    for name in LAYER_NAMES:
        for r in alpha_sweep(acts[name], ic.alpha, n_pairs=int(ic.n_pairs),
                             seed=int(cfg.seed), n_mc=min(n_mc, 150), shrink=shrink):
            r["layer"] = name
            al_rows.append(r)
    _write_rows(out["alpha"], al_rows)
    print(f"[information] wrote {out['alpha']}", flush=True)

    # ---------------- D7a: uniform-c sweep ------------------------------ #
    if bool(ic.get("do_uniform", True)):
        un_rows = []
        for name in LAYER_NAMES:
            for r in uniform_sweep(acts[name], ic.uniform_c,
                                   n_pairs=int(ic.n_pairs), seed=int(cfg.seed),
                                   n_mc=min(n_mc, 150), shrink=shrink):
                r["layer"] = name
                un_rows.append(r)
        _write_rows(out["uniform"], un_rows)
        print(f"[information] wrote {out['uniform']}", flush=True)

    # ---------------- D7c: decoder re-check ----------------------------- #
    if bool(ic.get("do_decoder", True)):
        de_rows = []
        for name in LAYER_NAMES:
            for r in decoder_alpha(acts[name], ic.decoder_alphas,
                                   train_frac=float(ic.decoder_train_frac),
                                   seed=int(cfg.seed)):
                r["layer"] = name
                de_rows.append(r)
        _write_rows(out["decoder"], de_rows)
        print(f"[information] wrote {out['decoder']}", flush=True)

    # ---------------- D2e: titration, i.e. re-price off the ceiling -------- #
    tit_sig = [float(s) for s in (ic.get("titrate") or [])]
    if tit_sig:
        reps = max(1, int(ic.get("titrate_reps", 1) or 1))
        ti_rows: List[Dict] = []
        for name in LAYER_NAMES:
            for r in titration(acts[name], tit_sig,
                               train_frac=float(ic.decoder_train_frac),
                               seed=int(cfg.seed) + 31, n_rep=reps, k=k_pc,
                               n_mc=min(n_mc, 150), shrink=shrink):
                ti_rows.append(dict(layer=name, **r))
        _write_rows(out["titration"], ti_rows)
        print(f"[information] wrote {out['titration']}", flush=True)
        print("[information] D2e titration: sigma is additive noise in units of each "
              "neuron's sd; dI (decoder) and dI_model (model) < 0 both mean the "
              "correlation costs information", flush=True)
        for name in LAYER_NAMES:
            rs = [r for r in ti_rows if r["layer"] == name]
            if not rs:
                continue
            pk = max(rs, key=lambda r: abs(r["dI_model"]))
            z = next((r for r in rs if abs(r["sigma"]) < 1e-12), None)
            base = (f"  sigma=0: dacc {z['dacc']:+.3f}, dI {z['dI']:+.3f} bit"
                    if z else "")
            print(f"  {name}: peak at sigma={pk['sigma']:g}: dacc {pk['dacc']:+.3f} "
                  f"({100 * pk['dacc']:+.1f} pt), dI {pk['dI']:+.3f} bit "
                  f"= {100 * pk['dI_frac_ceiling']:+.1f}% of log2(K), "
                  f"dI_model {pk['dI_model']:+.3f} bit{base}", flush=True)

    # ---------------- D3: pair phase diagram (no new compute) ----------- #
    if bool(ic.get("do_phase", True)):
        npz = os.path.join(src, "metrics", f"variability_{tag}.npz")
        local_npz = os.path.join(metrics_dir, f"variability_{tag}.npz")
        if os.path.isfile(local_npz):
            npz = local_npz
        if os.path.isfile(npz):
            with np.load(npz, allow_pickle=False) as arch:
                if int(arch.get("variability_schema", 0)) < 2:
                    print(f"[information] refusing legacy D3 pairs in {npz}: "
                          "run corrected variability to a new output directory", flush=True)
                    npz = ""
        ph = phase_diagram(npz)
        _write_rows(out["phase"], ph)
        pp = phase_pairs(npz, max_pairs=int(ic.get("phase_pairs", 4000)),
                         seed=int(cfg.seed))
        if pp:
            np.savez_compressed(os.path.join(metrics_dir,
                                             f"information_phase_{tag}.npz"), **pp)
        if ph:
            print(f"[information] wrote {out['phase']} (from {os.path.basename(npz)})",
                  flush=True)
        else:
            print(f"[information] D3 skipped: no signal/noise pairs in {npz}",
                  flush=True)

    # ---------------- D6: the same readouts along training time --------- #
    ep_list = [int(e) for e in (ic.get("epochs") or [])]
    ep_tit = [float(x) for x in (ic.get("epoch_titrate") or [])]
    if ep_list:
        ep_rows = []
        ep_tit_rows: List[Dict] = []
        # 100 classes, not 30: with 30 the network decodes 4.91 bit (= log2 30) from
        # epoch 20 on, so the whole curve is a flat line at the ceiling.  The full
        # stimulus set is what makes the early epochs interpretable.
        n_img = min(int(ic.n_images), 100)
        n_tr = min(int(ic.n_trials), 60)
        images_ep, _ = test_images(cfg, n_img)
        for e in ep_list:
            snap = os.path.join(src, "ckpt", tag, f"epoch_{e:03d}.pt")
            if not os.path.isfile(snap):
                print(f"[information] D6: no snapshot {os.path.basename(snap)}", flush=True)
                continue
            m_e, _ = load_model(cfg, snap, device)
            a_e, _s, _m = collect_trials(cfg, m_e, images_ep, device,
                                         n_neurons=int(ic.n_neurons),
                                         n_trials=n_tr, chunk=int(ic.chunk),
                                         seed=int(cfg.seed))
            for name in LAYER_NAMES:
                R = a_e[name]
                K_e, T_e, N_e = R.shape
                S, mu = noise_mean(R)
                d = delta_i_bounded(R, seed=int(cfg.seed), shrink=shrink)
                pairs = [tuple(int(v) for v in rng.choice(K_e, 2, replace=False))
                         for _ in range(max(1, min(int(ic.n_pairs), K_e)))]
                ceff = float(np.nanmean([effective_correlation(S, mu[i] - mu[j])[0]
                                         for i, j in pairs]))
                # Both readings are bounded now: the model MI (I) and the decoder
                # lower bound (I_dec) live in the same 0..log2 K range, so their
                # difference is the decoder's inefficiency and nothing else.
                dec = decoder_information(R, n_neurons=N_e,
                                          seed=int(cfg.seed) + 77)
                ep_rows.append(dict(epoch=e, layer=name, n_neurons=N_e,
                                    n_trials=T_e, I=d["I"], I_shuffled=d["I_shuffled"],
                                    dI_model=d["dI_model"],
                                    dI_model_rel=d["dI_model_rel"],
                                    I_saturated=d["I_saturated"],
                                    I_dec=dec["I_dec"],
                                    I_dec_shuffled=dec["I_dec_shuffled"],
                                    dI_dec=dec["I_dec"] - dec["I_dec_shuffled"],
                                    acc_dec=dec["acc"], acc_dec_shuffled=dec["acc_shuffled"],
                                    dacc_dec=dec["dacc"],
                                    ceiling=ceiling_bits(K_e),
                                    c_bar=mean_offdiag_corr(S), c_eff=ceff))
                # D6 x D2e: the cost of the correlation *at this epoch*, in bits.
                # Without it D6 can only say "accuracy gap", which is confounded
                # with the classifier still converging; with it, the claim becomes
                # "the correlation costed X bit at epoch 5 and Y bit at epoch 100".
                if ep_tit:
                    for tr in titration(R, ep_tit,
                                        train_frac=float(ic.decoder_train_frac),
                                        seed=int(cfg.seed) + 31, n_rep=1,
                                        k=None, n_mc=min(n_mc, 150), shrink=shrink):
                        ep_tit_rows.append(dict(epoch=e, layer=name, **tr))
            del m_e
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        _write_rows(out["epochs"], ep_rows)
        if ep_tit_rows:
            _write_rows(out["epoch_titration"], ep_tit_rows)
            print(f"[information] wrote {out['epoch_titration']}", flush=True)
            print("[information] D6xD2e: cost of the correlation along training "
                  "(dI_model = model-side bits, dI = decoder-side bits)", flush=True)
            for e in sorted({r["epoch"] for r in ep_tit_rows}):
                rs = [r for r in ep_tit_rows if r["epoch"] == e]
                best = min(rs, key=lambda r: r["dI_model"])
                print(f"  ep {e:3d}: worst layer {best['layer']} at sigma="
                      f"{best['sigma']:g}: dI_model {best['dI_model']:+.4f} bit "
                      f"(decoder {best['dI']:+.3f})", flush=True)
        if ep_rows:
            print(f"[information] wrote {out['epochs']}", flush=True)
            for e in sorted({r["epoch"] for r in ep_rows}):
                s = [r for r in ep_rows if r["epoch"] == e]
                print("  ep %3d: " % e + "   ".join(
                    f"{r['layer']} {r['I_dec']:.2f}/{r['I_dec_shuffled']:.2f}"
                    for r in s), flush=True)

    test = self_test(verbose=False)
    save_json(test, os.path.join(metrics_dir, f"information_selftest_{tag}.json"))

    # figures are cheap and read the CSVs, so render them right away; the
    # `figures` stage picks the same files up again if you want to re-render
    try:
        from .plot_info import make_all_information
        make_all_information(cfg, [tag])
    except Exception as exc:                     # never lose the numbers to a plot bug
        print(f"[information] figures skipped ({type(exc).__name__}: {exc})", flush=True)

    bad = [r for r in rows if r["I_gauss_above_ceiling"]]
    if bad:
        print("\n[information] note: the continuous-S reference (I_gauss) is above the "
              f"stimulus ceiling log2(K)={rows[0]['ceiling']:.2f} bit in "
              f"{len(bad)}/{len(rows)} layers -- expected, it is a loose upper bound "
              "and is reported as a diagnostic only.", flush=True)
        print("            The headline `I` uses the bounded mixture estimator and "
              "cannot exceed log2 K.", flush=True)

    for r in rows:
        sat = " [at ceiling: dI unidentifiable]" if r["I_saturated"] else ""
        print(f"  {r['layer']}: I={r['I']:.3f} bit  shuffled={r['I_shuffled']:.3f}  "
              f"dI_model={r['dI_model']:+.3f}  "
              f"I_dec={r['I_dec']:.3f}  I_gauss={r['I_gauss']:.1f}  "
              f"c_bar={r['c_bar']:.3f}  c_eff={r['c_eff']:+.2f}  "
              f"kappa={r['kappa']:.2f}{sat}", flush=True)
    return dict(rows=rows, saturation=sat_rows, IN=in_rows)
