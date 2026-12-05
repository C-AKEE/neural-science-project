"""Command line entry point for the reproduction of

    Pan, Coen-Cagli & Schwartz (2024)
    "Probing the Structure and Functional Properties of the Dropout-Induced
     Correlated Variability in Convolutional Neural Networks"
    Neural Computation 36(4):621-644.

Stages
------
    train      train the six-layer CNN (writes checkpoints + training log)
    variability  full variability analysis of the final model (Figs. 2-4, S1/S4/S6)
    curve      the same analysis at every training snapshot (training dynamics)
    decoding   SVM decoder + four dropout usages (Figs. 5-6)
    figures    render every figure from the stored artefacts
    information  course extension: mutual information, ΔI_shuffled, c_eff,
               I(N) saturation and the sign-flip experiment.  Reads the
               reproduction's checkpoint and writes `results_ext/`, so the
               paper panel set in `plotting.py` is never touched.
    all        train -> analysis -> figures, for one or several seeds
    smoke      tiny end-to-end run (CPU, a couple of minutes) to validate the code

Examples
--------
    python run_pipeline.py smoke
    python run_pipeline.py all --device cuda --seeds 0
    python run_pipeline.py all --device cuda --seeds 0 1 2 3 4 5
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from typing import List

from dropvar.config import load_config, save_config
from dropvar.utils import (PROJECT_ROOT, describe_device, ensure_dir, pick_device,
                           save_json, set_seed)


def _as_float(value) -> float:
    """Coerce to float, mapping None / missing to NaN."""
    try:
        return float(value)
    except (TypeError, ValueError):
        return float("nan")


def _fmt_num(value, spec_str: str) -> str:
    """Format a possibly-NaN float; NaN prints as a dash."""
    v = _as_float(value)
    return "-" if v != v else format(v, spec_str)


def _analysis_path(out_dir: str, tag: str) -> str:
    return os.path.join(out_dir, "metrics", f"analyze_{tag}.json")


def _save_analysis(out_dir: str, tag: str, rec: dict) -> None:
    """Cache one variant's variability summary next to its training summary."""
    ensure_dir(os.path.join(out_dir, "metrics"))
    with open(_analysis_path(out_dir, tag), "w", encoding="utf-8") as fh:
        import json

        json.dump(rec, fh, indent=2)


def _load_analysis(out_dir: str, tag: str):
    """Read the cached summary, or None when the variant was never analysed."""
    import json

    path = _analysis_path(out_dir, tag)
    if not os.path.isfile(path):
        return None
    try:
        with open(path, "r", encoding="utf-8") as fh:
            return json.load(fh)
    except Exception:
        return None


def run_sweep(args, device) -> int:
    """Train several 100-epoch variants that differ only in unreported details.

    The recipe file looks like::

        base: default.yaml
        output: results/sweep
        variants:
          b64: {data: {batch_size: 64}}
    """
    import copy
    import json

    import yaml

    from dropvar import train as train_mod

    recipe_path = args.config
    if not os.path.isabs(recipe_path) and not os.path.isfile(recipe_path):
        alt = os.path.join(PROJECT_ROOT, recipe_path)
        if os.path.isfile(alt):
            recipe_path = alt
    if not os.path.isfile(recipe_path):
        raise SystemExit(f"--config {args.config!r} not found (needed by `sweep`)")
    with open(recipe_path, "r", encoding="utf-8") as fh:
        spec = yaml.safe_load(fh) or {}
    variants = spec.get("variants") or {}
    if not variants:
        raise SystemExit(f"{recipe_path}: no `variants:` defined")

    base_path = spec.get("base", "default.yaml")
    if not os.path.isabs(base_path):
        base_path = os.path.join(os.path.dirname(recipe_path), base_path)
    out_dir = args.out or spec.get("output") or "results/sweep"   # --out wins, then the recipe
    if not os.path.isabs(out_dir):
        out_dir = os.path.join(PROJECT_ROOT, out_dir)
    ensure_dir(out_dir)

    base_args = copy.copy(args)
    base_args.config = base_path           # inner loads must not re-read the recipe
    base_args.out = None

    print(f"sweep: {len(variants)} variants x {args.epochs or 'config'} epochs "
          f"-> {out_dir}")
    for name in variants:
        print(f"  - {name}: {json.dumps(variants[name] or {}, sort_keys=True)}")

    results = []
    # `--analyze-only` must NOT retrain: skip the loop entirely and let the
    # analysis block below rebuild `results` from the checkpoints on disk.
    for seed in ([] if getattr(args, "analyze_only", False) else args.seeds):
        for name, patch in variants.items():
            c = _cfg_from_args(base_args, smoke=False,
                               base_overrides=copy.deepcopy(patch or {}))
            c["seed"] = seed
            c["output"]["dir"] = out_dir
            tag = name if len(args.seeds) == 1 else f"{name}_seed{seed}"
            print("\n" + "#" * 70)
            print(f"# sweep variant {tag}")
            print("#" * 70)
            t0 = time.time()
            set_seed(seed)
            train_mod.train_one(c, tag=tag, device=device,
                                resume_from=(os.path.join(out_dir, "ckpt", tag, "last.pt")
                                             if args.resume else None))
            results.append(dict(variant=tag, seed=seed, minutes=(time.time() - t0) / 60))

    # ------------------------------------------------------------- analysis
    # `--analyze-only` rebuilds the Fano / eig1 / noise columns from the
    # checkpoints that are already on disk (no retraining).  Results are cached
    # in metrics/analyze_<tag>.json so the table can be regenerated for free.
    analyze = bool(spec.get("analyze")) and not getattr(args, "skip_analyze", False)
    if getattr(args, "analyze_only", False):
        if not spec.get("analyze"):
            raise SystemExit("--analyze-only needs an `analyze:` block in the recipe")
        results = [dict(variant=(name if len(args.seeds) == 1 else f"{name}_seed{seed}"),
                        seed=seed, minutes=float("nan"))
                   for seed in args.seeds for name in variants]
        print(f"[analyze-only] {len(results)} checkpoints under "
              f"{os.path.join(out_dir, 'ckpt')}")

    if analyze:
        import torch

        from dropvar.analysis import LAYER_NAMES, analyse_population
        from dropvar.data import CIFAR10Pickle, development_indices, normalize
        from dropvar.stages import load_model

        n_imgs = int(spec["analyze"].get("n_images", 20))
        n_trials = int(spec["analyze"].get("n_trials", 300))
        chunk = int(spec["analyze"].get("chunk", 100))
        # D6: with `information: true` each variant also gets a light readout of
        # I / ΔI / c_eff, so a dropout-rate sweep reports bits, not only Fano.
        want_info = bool(spec["analyze"].get("information", False))
        print(f"\n[analyze] {len(results)} variants x {n_imgs} images "
              f"x {n_trials} trials", flush=True)
        for r in results:
            tag = r["variant"]
            path = os.path.join(out_dir, "ckpt", tag, "last.pt")
            rec = dict(tag=tag, seed=r["seed"], n_images=n_imgs, n_trials=n_trials,
                       layers={}, error=None)
            if not os.path.isfile(path):
                rec["error"] = f"missing checkpoint {path}"
                print(f"  {tag}: {rec['error']}", flush=True)
                _save_analysis(out_dir, tag, rec)
                continue
            try:
                c = _cfg_from_args(base_args, smoke=False,
                                   base_overrides=copy.deepcopy(
                                       variants.get(tag.split("_seed")[0], {}) or {}))
                c["seed"] = r["seed"]
                c["output"]["dir"] = out_dir
                model, _ep = load_model(c, path, device)
                val_ids = development_indices()[1][:n_imgs]
                val = CIFAR10Pickle(c.data.root, train=True, indices=val_ids)
                imgs = normalize(val.data_float)
                rec["split"] = "development_validation"
                out = analyse_population(
                    model, imgs, device, n_trials, chunk,
                    float(c.analysis.silent_frac), int(c.analysis.fa_components),
                    1, 1, 0, 1000,                  # n_align=1 -> skip alignment
                    seed=int(r["seed"]), desc=None)
                for L in LAYER_NAMES:
                    # NB: the analysis dict calls it `resid`; read defensively so a
                    # renamed/absent field degrades to NaN instead of killing the run
                    # (the first version raised KeyError:'residue' and silently
                    # dropped every variant).
                    rec["layers"][L] = {k: _as_float(out[L].get(src))
                                        for k, src in (("fano", "fano"),
                                                       ("noise_corr", "noise_corr"),
                                                       ("eig1", "eig1"),
                                                       ("resid", "resid"))}
                msg = ("  " + tag + ": Fano L2-L6 " +
                       " ".join(f"{rec['layers'][L]['fano']:.2f}" for L in LAYER_NAMES) +
                       " | eig1 L6 " + f"{rec['layers']['L6']['eig1'] * 100:.1f}%" +
                       f" | noise L6 {rec['layers']['L6']['noise_corr']:.4f}")
                if want_info:
                    from dropvar.information import quick_summary
                    rec["info"] = quick_summary(
                        c, model, imgs, device,
                        n_neurons=int(spec["analyze"].get("info_neurons", 24)),
                        n_trials=int(spec["analyze"].get("info_trials", 60)),
                        chunk=int(spec["analyze"].get("info_chunk", 60)),
                        seed=int(r["seed"]))
                    i6 = rec["info"].get("L6", {})
                    msg += (f" | I {i6.get('I', float('nan')):.2f} bit"
                            f" dI_model {i6.get('dI_model', float('nan')):+.3f}"
                            f" c_eff {i6.get('c_eff', float('nan')):+.2f}"
                            f"{' [saturated]' if i6.get('I_saturated') else ''}")
                print(msg, flush=True)
                del model
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            except Exception as exc:              # never let analysis kill the sweep
                rec["error"] = f"{type(exc).__name__}: {exc}"
                print(f"  {tag}: analysis failed ({rec['error']})", flush=True)
            _save_analysis(out_dir, tag, rec)

    # ---------------------------------------------------------------- table
    rows = []
    for r in results:
        tag = r["variant"]
        summ_path = os.path.join(out_dir, "metrics", f"train_summary_{tag}.json")
        summ = json.load(open(summ_path, "r", encoding="utf-8")) \
            if os.path.isfile(summ_path) else {}
        rows.append(dict(variant=tag, seed=r["seed"],
                         final=float(summ.get("final_val_acc", summ.get("final_test_acc", float("nan")))),
                         best=float(summ.get("best_val_acc", summ.get("best_test_acc", float("nan")))),
                         minutes=r["minutes"],
                         analysis=_load_analysis(out_dir, tag),
                         patch=json.dumps(variants.get(tag.split("_seed")[0], {}),
                                          sort_keys=True)))
    rows.sort(key=lambda x: -x["best"] if x["best"] == x["best"] else float("inf"))
    if not rows:
        print("sweep finished but produced no rows")
        return 0

    def _fmt(v, spec_str):
        return "-" if v != v else format(v, spec_str)

    has_m = any(r["analysis"] and r["analysis"].get("layers") for r in rows)
    has_i = any((r["analysis"] or {}).get("info") for r in rows)
    head = ["# Recipe sweep (paper protocol fixed: 100 epochs, Adam 1e-4, L2 1e-4)", ""]
    if has_m:
        info_cols = " I L6 | dI L6 | c_eff L6 |" if has_i else ""
        lines = head + [
            "| variant | override | final acc | best acc | Fano L2..L6 | eig1 L6 | noise L6 |"
            + info_cols + " minutes |",
            "|---|---|---|---|---|---|---|" + ("---|" * 3 if has_i else "") + "---|"]
        for r in rows:
            m = (r["analysis"] or {}).get("layers") or {}
            fano = " ".join(_fmt_num(m[L].get("fano"), ".2f") for L in m)
            e1 = f"{m['L6']['eig1'] * 100:.1f}%" if m.get("L6", {}).get("eig1") == m.get("L6", {}).get("eig1") else "-"
            n6 = _fmt_num(m.get("L6", {}).get("noise_corr"), ".4f")
            extra = ""
            if has_i:
                i6 = ((r["analysis"] or {}).get("info") or {}).get("L6", {})
                extra = (f" {_fmt_num(i6.get('I'), '.2f')} |"
                         f" {_fmt_num(i6.get('dI_model'), '+.3f')} |"
                         f" {_fmt_num(i6.get('c_eff'), '+.2f')} |")
            lines.append(f"| {r['variant']} | `{r['patch']}` | {_fmt(r['final'], '.4f')} | "
                         f"{_fmt(r['best'], '.4f')} | {fano} | {e1} | {n6} |"
                         f"{extra} {_fmt(r['minutes'], '.1f')} |")
        lines += ["", "Paper: Fano L2..L6 = 0.16/0.42/0.48/0.60/0.67, eig1 L6 = 24.6%, "
                      "noise L6 = 0.0195, best acc ≈ 0.90."]
    else:
        lines = head + [
            "| variant | override | final acc | best acc | minutes |",
            "|---|---|---|---|---|"]
        for r in rows:
            lines.append(f"| {r['variant']} | `{r['patch']}` | {_fmt(r['final'], '.4f')} | "
                         f"{_fmt(r['best'], '.4f')} | {_fmt(r['minutes'], '.1f')} |")
        lines += ["", "Paper reports ≈ 0.90 for this CNN (Fig. 6, 'classic' use of dropout)."]
        if not analyze:
            lines += ["", "> No `analyze:` block (or `--skip-analyze`): Fano / eig1 / noise "
                          "columns were not computed."]
    bad = [r for r in rows if (r["analysis"] or {}).get("error")]
    if bad:
        lines += ["", "Analysis problems:"] + [
            f"- `{r['variant']}`: {r['analysis']['error']}" for r in bad]
    table = "\n".join(lines)
    with open(os.path.join(out_dir, "recipe_table.md"), "w", encoding="utf-8") as fh:
        fh.write(table + "\n")
    print("\n" + table)
    print(f"\n[table] wrote {os.path.join(out_dir, 'recipe_table.md')}")
    return 0


def _parse(argv: List[str]):
    p = argparse.ArgumentParser(
        description="Dropout-CNN variability reproduction",
        epilog="build 2026-11-01i: sampling-time keep_prob override (--mc-keep-prob), "
               "per-epoch training ETA, per-epoch titration (--info-epoch-titrate), "
               "decorr on all layers (--decorr-layer all), bounded, cross-fitted MI "
               "(discrete S), "
               "dI_model columns, --info-nmc/--info-shrink, D2e titration, cached "
               "re-analysis (--info-from-npz).  If a flag in the docs is reported "
               "as 'unrecognized arguments', this copy is older than the docs: "
               "check `python run_pipeline.py --help | grep info-nmc`.")
    p.add_argument("stage", choices=["train", "variability", "curve", "decoding",
                                     "figures", "information", "all", "smoke", "sweep"])
    p.add_argument("--config", default=None,
                   help="yaml/json config file (for `sweep`: the recipe file)")
    p.add_argument("--seeds", type=int, nargs="+", default=[0], help="random seeds")
    p.add_argument("--device", default=None, help="cpu | cuda | cuda:1 ...")
    p.add_argument("--data-root", default=None, help="folder holding cifar-10-batches-py")
    p.add_argument("--out", default=None, help="output folder")
    p.add_argument("--epochs", type=int, default=None, help="override train.epochs")
    p.add_argument("--n-images", type=int, default=None, help="override analysis.n_images")
    p.add_argument("--n-trials", type=int, default=None, help="override analysis.n_trials")
    p.add_argument("--num-workers", type=int, default=None)
    p.add_argument("--analyze-only", action="store_true",
                   help="`sweep`: skip training, re-analyse the checkpoints already in "
                        "ckpt/ and rebuild the table (adds the Fano/eig1/noise columns)")
    p.add_argument("--skip-analyze", action="store_true",
                   help="`sweep`: train only, do not run the post-hoc variability analysis")
    p.add_argument("--tag", default=None,
                   help="checkpoint tag (default seed{k}); a tag of the form "
                        "<base>_ep<N> resolves to ckpt/<base>/epoch_0NN.pt")
    p.add_argument("--ckpt", default=None,
                   help="explicit checkpoint file for variability/decoding "
                        "(e.g. results/ckpt/seed0/epoch_020.pt)")
    # ---- training ---------------------------------------------------- #
    p.add_argument("--batch-size", type=int, default=None, help="data.batch_size")
    p.add_argument("--lr", type=float, default=None, help="train.lr")
    p.add_argument("--weight-decay", type=float, default=None, help="train.weight_decay")
    p.add_argument("--scheduler", default=None, choices=["none", "cosine", "step"],
                   help="train.scheduler")
    p.add_argument("--snapshot-epochs", type=int, nargs="+", default=None,
                   help="train.snapshot_epochs, e.g. --snapshot-epochs 1 5 10 100")
    p.add_argument("--keep-prob", type=float, default=None, help="model.keep_prob")
    p.add_argument("--norm-order", default=None, choices=["relu_bn", "bn_relu"],
                   help="conv->ReLU->BN (paper, relu_bn) or conv->BN->ReLU (bn_relu)")
    p.add_argument("--dropout-mode", default=None, choices=["inverted", "classic"],
                   help="model.dropout_mode")
    # ---- analysis ---------------------------------------------------- #
    p.add_argument("--silent-frac", type=float, default=None, help="analysis.silent_frac")
    p.add_argument("--fa-components", type=int, default=None, help="analysis.fa_components")
    p.add_argument("--align-images", type=int, default=None, help="analysis.n_images_align")
    p.add_argument("--align-pairs", type=int, default=None, help="analysis.align_pairs")
    p.add_argument("--align-modes", type=int, default=None,
                   help="analysis.align_modes (<=0 = full eigenspectrum)")
    p.add_argument("--curve-images", type=int, default=None, help="analysis.n_images_curve")
    p.add_argument("--curve-trials", type=int, default=None, help="analysis.n_trials_curve")
    # ---- decoding ---------------------------------------------------- #
    p.add_argument("--svm-trials", type=int, default=None,
                   help="decoding.svm_trials (paper: 300)")
    p.add_argument("--svm-train-images", type=int, default=None, help="decoding.svm_train_images")
    p.add_argument("--svm-test-images", type=int, default=None, help="decoding.svm_test_images")
    p.add_argument("--svm-subsets", type=int, default=None, help="decoding.svm_subsets")
    p.add_argument("--svm-neurons", type=int, nargs="+", default=None,
                   help="decoding.svm_neurons, e.g. --svm-neurons 10 50 250")
    p.add_argument("--svm-c", type=float, default=None, help="decoding.svm_c")
    p.add_argument("--svm-max-rows", type=int, default=None,
                   help="decoding.svm_max_rows: rows actually fed to the SVM; raise it "
                        "together with --svm-trials or the extra trials are down-sampled away")
    p.add_argument("--fig6-images", type=int, default=None, help="decoding.fig6_images")
    p.add_argument("--fig6-trials", type=int, nargs="+", default=None,
                   help="decoding.fig6_trials, e.g. --fig6-trials 1 10 100 1000")
    p.add_argument("--classic-mode", default=None, choices=["eval", "bn_recal"],
                   help="decoding.classic_mode")
    p.add_argument("--cross-eval", action="store_true",
                   help="decoding.cross_eval: also test each decoder under the other "
                        "noise condition (train shuffled -> test correlated, and back)")
    p.add_argument("--classic-scale", action="store_true",
                   help="decoding.classic_scale: multiply activations by keep_prob at test "
                        "time (the paper's literal x*0.5)")
    # ---- information (stage 5, course extension) --------------------- #
    p.add_argument("--info-source", default=None,
                   help="information.source: folder that holds the trained checkpoint "
                        "(default results_final)")
    p.add_argument("--info-images", type=int, default=None, help="information.n_images")
    p.add_argument("--info-trials", type=int, default=None, help="information.n_trials")
    p.add_argument("--info-neurons", type=int, default=None, help="information.n_neurons")
    p.add_argument("--info-subsets", type=int, default=None, help="information.n_subsets")
    p.add_argument("--info-pairs", type=int, default=None, help="information.n_pairs")
    p.add_argument("--info-pc", type=int, default=None,
                   help="information.pc_dims (0 = no PCA truncation)")
    p.add_argument("--info-nmc", type=int, default=None,
                   help="information.n_mc: Monte-Carlo draws per class for the bounded "
                        "MI estimator (default 200; ~0.03 bit of noise at 200, ~0.01 at "
                        "150 on the I(N) block)")
    p.add_argument("--info-shrink", type=float, default=None,
                   help="information.shrink: ridge added to the noise covariance, relative "
                        "to mean(diag S) (default 1e-3).  Raise it if the covariance is "
                        "near singular and the Cholesky warns.")
    p.add_argument("--info-epochs", type=int, nargs="+", default=None,
                   help="information.epochs: also read epoch_NNN.pt snapshots and "
                        "report I / dI per epoch (D6)")
    p.add_argument("--mc-keep-prob", type=float, default=None,
                   help="override the checkpoint's keep_prob *at sampling time only* "
                        "(weights unchanged).  This is the cheap D6b: it asks how the "
                        "mask density sets the noise geometry without retraining. "
                        "For 'what does training with this p produce', use `sweep`.")
    p.add_argument("--info-epoch-titrate", type=float, nargs="+", default=None,
                   help="information.epoch_titrate: run the D2e titration on every "
                        "--info-epochs snapshot (e.g. 0 1 2).  This is what turns "
                        "the D6 curves into 'what does the correlation cost at "
                        "this point of training', in bits instead of accuracy")
    p.add_argument("--info-no-uniform", action="store_true",
                   help="skip the uniform-c sweep (D7a)")
    p.add_argument("--info-no-decoder", action="store_true",
                   help="skip the decoder re-check (D7c)")
    p.add_argument("--info-titrate", type=float, nargs="+", default=None,
                   help="information.titrate: additive-noise levels for the D2e titration, "
                        "in units of each neuron's sd (e.g. --info-titrate 0 0.5 1 1.5 2 3); "
                        "pushes the population off the accuracy ceiling so the cost of the "
                        "noise correlation becomes measurable")
    p.add_argument("--info-titrate-reps", type=int, default=None,
                   help="information.titrate_reps: independent noise draws per sigma "
                        "(default 1; 3 gives error bars)")
    p.add_argument("--info-from-npz", action="store_true",
                   help="information.from_npz: re-use <out>/metrics/activations_<tag>.npz "
                        "instead of running the forward passes again (cheap re-analysis: "
                        "new sigmas, new seed, a fixed readout)")
    # ---- training-time decorrelation (D7d) --------------------------- #
    p.add_argument("--decorr-lambda", type=float, default=None,
                   help="train.decorr.lambda: weight of the noise-correlation penalty "
                        "(0 = off, which keeps the paper protocol untouched)")
    p.add_argument("--decorr-mode", default=None, choices=["offdiag", "target"],
                   help="train.decorr.mode: batch c_bar, or c_eff along the coding direction")
    p.add_argument("--decorr-target", type=float, default=None,
                   help="train.decorr.target: correlation to drive towards (negative = "
                        "anti-correlation, bounded by c > -1/(N-1))")
    p.add_argument("--decorr-layer", default=None,
                   help="train.decorr.layer, e.g. L6")
    p.add_argument("--set", action="append", default=[], metavar="KEY=VALUE",
                   help="override any config field, e.g. --set train.scheduler=cosine "
                        "--set analysis.n_trials=500 (repeatable, wins over --epochs etc.)")
    p.add_argument("--resume", action="store_true",
                   help="continue training from <out>/ckpt/<tag>/last.pt "
                        "(use together with --epochs to extend the schedule)")
    return p.parse_args(argv)


def _coerce(text: str):
    """Turn a CLI string into the most plausible python value."""
    low = text.strip().lower()
    if low in ("true", "yes", "on"):
        return True
    if low in ("false", "no", "off"):
        return False
    if low in ("none", "null", ""):
        return None
    for cast in (int, float):
        try:
            return cast(text)
        except ValueError:
            pass
    if text.startswith("[") or text.startswith("{"):
        import ast
        try:
            return ast.literal_eval(text)
        except (ValueError, SyntaxError):
            pass
    return text


#: (argparse dest, dotted config key, cast) - every dedicated CLI flag lands in
#: the same override dict as `--set`, so precedence stays: defaults < yaml <
#: --set-style flags < `--set`.
_CLI_MAP = [
    ("batch_size",         "data.batch_size",              int),
    ("lr",                 "train.lr",                     float),
    ("weight_decay",       "train.weight_decay",           float),
    ("scheduler",          "train.scheduler",              str),
    ("snapshot_epochs",    "train.snapshot_epochs",        int),
    ("keep_prob",          "model.keep_prob",              float),
    ("silent_frac",        "analysis.silent_frac",         float),
    ("fa_components",      "analysis.fa_components",       int),
    ("align_images",       "analysis.n_images_align",      int),
    ("align_pairs",        "analysis.align_pairs",         int),
    ("align_modes",        "analysis.align_modes",         int),
    ("curve_images",       "analysis.n_images_curve",      int),
    ("curve_trials",       "analysis.n_trials_curve",      int),
    ("svm_trials",         "decoding.svm_trials",          int),
    ("svm_train_images",   "decoding.svm_train_images",    int),
    ("svm_test_images",    "decoding.svm_test_images",     int),
    ("svm_subsets",        "decoding.svm_subsets",         int),
    ("svm_neurons",        "decoding.svm_neurons",         int),
    ("svm_c",              "decoding.svm_c",               float),
    ("svm_max_rows",       "decoding.svm_max_rows",        int),
    ("info_source",        "information.source",           str),
    ("info_images",        "information.n_images",         int),
    ("info_trials",        "information.n_trials",         int),
    ("info_neurons",       "information.n_neurons",        int),
    ("info_subsets",       "information.n_subsets",        int),
    ("info_pairs",         "information.n_pairs",          int),
    ("info_pc",            "information.pc_dims",          int),
    ("info_nmc",           "information.n_mc",             int),
    ("info_shrink",        "information.shrink",           float),
    ("info_epochs",        "information.epochs",           int),
    ("info_epoch_titrate", "information.epoch_titrate",    float),
    ("mc_keep_prob",       "information.mc_keep_prob",     float),
    ("info_titrate",       "information.titrate",          float),
    ("info_titrate_reps",  "information.titrate_reps",     int),
    ("decorr_lambda",      "train.decorr.lambda",          float),
    ("decorr_mode",        "train.decorr.mode",            str),
    ("decorr_target",      "train.decorr.target",          float),
    ("decorr_layer",       "train.decorr.layer",           str),
    ("fig6_images",        "decoding.fig6_images",         int),
    ("fig6_trials",        "decoding.fig6_trials",         int),
]


def _set_dotted(overrides: dict, key: str, value) -> None:
    node = overrides
    parts = key.split(".")
    for part in parts[:-1]:
        node = node.setdefault(part, {})
    node[parts[-1]] = value


def _apply_set(overrides: dict, spec: str) -> None:
    if "=" not in spec:
        raise SystemExit(f"--set expects key=value, got {spec!r}")
    key, value = spec.split("=", 1)
    parts = key.strip().split(".")
    node = overrides
    for part in parts[:-1]:
        node = node.setdefault(part, {})
    node[parts[-1]] = _coerce(value)


def _cfg_from_args(args, smoke: bool = False, base_overrides: dict | None = None):
    """Build the config: defaults -> yaml -> base_overrides -> CLI shortcuts -> --set."""
    cfg_path = args.config
    if cfg_path and not os.path.isabs(cfg_path) and not os.path.isfile(cfg_path):
        alt = os.path.join(PROJECT_ROOT, cfg_path)
        if os.path.isfile(alt):
            cfg_path = alt
    import copy as _copy

    overrides = _copy.deepcopy(base_overrides) if base_overrides else {}
    if args.data_root:
        overrides.setdefault("data", {})["root"] = args.data_root
    if args.out:
        overrides["output"] = {"dir": args.out}
    elif args.stage == "information":
        # keep the extension physically separate from the reproduction
        overrides["output"] = {"dir": "results_ext"}
    if args.epochs:
        overrides.setdefault("train", {})["epochs"] = int(args.epochs)
    if args.n_images:
        overrides.setdefault("analysis", {})["n_images"] = int(args.n_images)
    if args.n_trials:
        overrides.setdefault("analysis", {})["n_trials"] = int(args.n_trials)
    if args.num_workers is not None:
        overrides.setdefault("data", {})["num_workers"] = int(args.num_workers)

    # dedicated flags -> dotted config keys (same channel as --set)
    for arg_name, key, cast in _CLI_MAP:
        value = getattr(args, arg_name, None)
        if value is None:
            continue
        if isinstance(value, list):
            value = [cast(v) for v in value]
        else:
            value = cast(value)
        _set_dotted(overrides, key, value)

    if getattr(args, "norm_order", None):
        _set_dotted(overrides, "model.norm_before_relu",
                    args.norm_order == "bn_relu")
    if getattr(args, "dropout_mode", None):
        _set_dotted(overrides, "model.dropout_mode", args.dropout_mode)
    if getattr(args, "classic_mode", None):
        _set_dotted(overrides, "decoding.classic_mode", args.classic_mode)
    if getattr(args, "classic_scale", False):
        _set_dotted(overrides, "decoding.classic_scale", True)
    if getattr(args, "cross_eval", False):
        _set_dotted(overrides, "decoding.cross_eval", True)
    if getattr(args, "info_no_uniform", False):
        _set_dotted(overrides, "information.do_uniform", False)
    if getattr(args, "info_no_decoder", False):
        _set_dotted(overrides, "information.do_decoder", False)
    if getattr(args, "info_from_npz", False):
        _set_dotted(overrides, "information.from_npz", True)
    for spec in (getattr(args, "set", None) or []):
        _apply_set(overrides, spec)
    cfg = load_config(cfg_path, overrides, smoke=smoke)
    if not os.path.isabs(cfg.output.dir):
        cfg["output"]["dir"] = os.path.join(PROJECT_ROOT, cfg.output.dir)
    return cfg


def main(argv=None) -> int:
    args = _parse(sys.argv[1:] if argv is None else argv)
    smoke = args.stage == "smoke"

    if smoke:
        print("=" * 72)
        print("SMOKE RUN - tiny settings, only checks that the code runs end to end")
        print("=" * 72)

    if args.stage == "sweep":
        device = pick_device(args.device)
        print(f"device: {describe_device(device)}")
        return run_sweep(args, device)

    cfg = _cfg_from_args(args, smoke=smoke)
    device = pick_device(args.device)
    print(f"device: {describe_device(device)}")
    print(f"output: {cfg.output.dir}")

    from dropvar import decoding, plot_info, plotting, stages, train as train_mod

    ensure_dir(cfg.output.dir)
    # one snapshot per stage, plus `config_used.json` written only by the first
    # stage that runs - otherwise `figures` would overwrite the training record
    save_config(cfg, os.path.join(cfg.output.dir, f"config_used_{args.stage}.json"))
    if not os.path.isfile(os.path.join(cfg.output.dir, "config_used.json")):
        save_config(cfg, os.path.join(cfg.output.dir, "config_used.json"))

    t0 = time.time()
    if args.stage == "train":
        for seed in args.seeds:
            c = _cfg_from_args(args, smoke=smoke)
            c["seed"] = seed
            set_seed(seed)
            tag = args.tag or f"seed{seed}"
            resume = (os.path.join(c.output.dir, "ckpt", tag, "last.pt")
                      if args.resume else None)
            train_mod.train_one(c, tag=tag, device=device, resume_from=resume)

    elif args.stage == "information":
        for seed in args.seeds:
            c = _cfg_from_args(args, smoke=smoke)
            c["seed"] = seed
            tag = args.tag or f"seed{seed}"
            stages.run_information(c, tag=tag, device=device, ckpt=args.ckpt)

    elif args.stage in ("variability", "curve", "decoding"):
        for seed in args.seeds:
            c = _cfg_from_args(args, smoke=smoke)
            c["seed"] = seed
            tag = args.tag or f"seed{seed}"
            if args.stage == "variability":
                stages.run_variability(c, tag=tag, device=device, ckpt=args.ckpt)
            elif args.stage == "curve":
                stages.run_curve(c, tag=tag, device=device)
            else:
                decoding.run_svm_experiment(c, tag=tag, device=device, ckpt=args.ckpt)
                decoding.run_usage_experiment(c, tag=tag, device=device, ckpt=args.ckpt)

    elif args.stage == "figures":
        tags = [f"seed{s}" for s in args.seeds]
        # `--out results_ext` has the extension's CSVs but not the paper's npz;
        # skip the paper panel set there instead of writing an empty summary
        have_paper = any(os.path.isfile(os.path.join(cfg.output.dir, "metrics",
                                                     f"variability_{t}.npz")) for t in tags)
        if have_paper:
            plotting.make_all(cfg, tags)
        else:
            print("[figures] no reproduction metrics in this folder - "
                  "rendering the information-extension panels only", flush=True)
        plot_info.make_all_information(cfg, tags)   # no-op when the stage never ran

    elif args.stage == "all":
        for seed in args.seeds:
            c = _cfg_from_args(args, smoke=smoke)
            c["seed"] = seed
            tag = f"seed{seed}"
            print("\n" + "#" * 70)
            print(f"# seed {seed}  ({describe_device(device)})")
            print("#" * 70)
            resume = (os.path.join(c.output.dir, "ckpt", tag, "last.pt")
                      if args.resume else None)
            train_mod.train_one(c, tag=tag, device=device, resume_from=resume)
            stages.run_variability(c, tag=tag, device=device)
            stages.run_curve(c, tag=tag, device=device)
            decoding.run_svm_experiment(c, tag=tag, device=device)
            decoding.run_usage_experiment(c, tag=tag, device=device)
        plotting.make_all(cfg, [f"seed{s}" for s in args.seeds])

    elif args.stage == "smoke":
        c = _cfg_from_args(args, smoke=True)
        c["seed"] = 0
        tag = "smoke"
        train_mod.train_one(c, tag=tag, device=device)
        stages.run_variability(c, tag=tag, device=device)
        stages.run_curve(c, tag=tag, device=device)
        decoding.run_svm_experiment(c, tag=tag, device=device)
        decoding.run_usage_experiment(c, tag=tag, device=device)
        plotting.make_all(c, [tag])
        # the extension is additive, so cover it here too -- but never in `all`,
        # which has to stay a pure reproduction writing only the paper's files
        stages.run_information(c, tag=tag, device=device)

    dt = time.time() - t0
    print(f"\nfinished in {dt/60:.1f} min")
    save_json(dict(stage=args.stage, seeds=args.seeds, seconds=dt,
                   device=describe_device(device)),
              os.path.join(cfg.output.dir, "run_info.json"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
