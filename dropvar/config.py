"""Configuration handling for the dropout-variability reproduction.

All hyper-parameters of the paper (Pan, Coen-Cagli & Schwartz, 2024,
*Neural Computation* 36(4):621-644) are collected here so that every stage of
the pipeline reads exactly the same values.
"""
from __future__ import annotations

import copy
import json
import os
from typing import Any, Dict


# ----------------------------------------------------------------------------
# Default configuration = the settings reported in the paper (Methods 4.1-4.5)
# ----------------------------------------------------------------------------
DEFAULTS: Dict[str, Any] = {
    "seed": 0,
    "data": {
        "root": "data/cifar-10-python",   # relative to the project root
        "num_workers": 4,
        "batch_size": 128,
        "max_train": 0,      # 0 = use all 50k (only used by the smoke test)
        "max_test": 0,       # 0 = use all 10k
        "augment": True,
        "fill": 0.5,         # rotation/shift border value in [0,1] (0.5 = grey,
                             # i.e. 0 after the paper's [-1,1] rescaling)
    },
    "model": {
        "channels": [64, 64, 128, 128, 256, 256],
        "keep_prob": 0.5,               # "dropout rate 0.5" (TF keep_prob)
        "dropout_mode": "inverted",     # inverted (tf.nn.dropout) | classic
        "dropout_position": "after_block",  # after_block (paper) | before_relu
        "norm_before_relu": False,      # False = conv->ReLU->BN, as written in the paper
        "bn_momentum": 0.1,             # torch default; TF's decay=0.99 == momentum 0.01
        "bn_eps": 1e-5,
        "pool_after": [1, 3, 5],        # 0-based block ids with 2x2 max pooling
        "dropout_after": [0, 1, 2, 3, 4],  # no dropout after the last conv
        "input_size": 32,
        "num_classes": 10,
    },
    "train": {
        "epochs": 100,
        "lr": 1e-4,
        "weight_decay": 1e-4,
        "weight_decay_scope": "all",   # all | conv  (paper does not say; TF recipes
                                       # usually regularise only the conv kernels)
        "scheduler": "none",     # none | cosine | step  (paper does not report one)
        "lr_final": 1e-6,        # cosine floor
        "lr_step": 33,           # step schedule
        "lr_gamma": 0.3,
        "snapshot_epochs": [1, 2, 3, 5, 10, 15, 20, 30, 40, 50, 60, 70, 80, 90, 100],
        # extension D7d: add lambda * (mean noise correlation - target)^2 to the
        # loss.  lambda = 0 keeps the paper protocol untouched.
        #   mode "offdiag" -> the batch's mean pairwise correlation (c_bar)
        #   mode "target"  -> c_eff along the batch's discriminative direction
        # A negative target asks for anti-correlation; the reachable range is
        # bounded by c > -1/(N-1), so target = -0.05 is only meaningful locally.
        "decorr": {"lambda": 0.0, "mode": "offdiag", "target": 0.0, "layer": "L6"},
    },
    "analysis": {
        "n_images": 100,          # first 100 images of the test set
        "n_trials": 1000,         # trials per image
        "chunk": 250,             # forward-pass chunk size (memory control)
        "silent_frac": 0.9,       # drop neurons silent in >90% of the trials
        "fa_components": 10,      # factor-analysis loading factors
        "n_images_align": 30,     # images kept for the pairwise alignment pass
        "align_modes": 0,         # 0 = use the full eigenspectrum (paper definition)
        "align_pairs": 150,       # image pairs sampled for the alignment histogram
        "hist_max_pairs": 150000, # cap on stored pair values (histograms)
        "n_images_curve": 20,     # images used inside the training-curve analysis
        "n_trials_curve": 200,    # trials used inside the training-curve analysis
        "n_images_curve_align": 10,
        "n_trials_curve_align": 100,
        "eig_epochs": [30, 100],  # epochs shown in the eigenspectrum panel
    },
    "decoding": {
        "svm_trials": 20,           # paper: 300 (kept smaller for runtime)
        "svm_train_images": 10000,
        "svm_test_images": 10000,
        "svm_neurons": [10, 50, 100, 150, 200, 250],
        "svm_subsets": 3,
        "svm_max_rows": 200000,
        "svm_dp_trials": 100,       # trials used for the 2AFC d' (memory guard)
        "svm_backend": "linear_svc",  # linear_svc | sgd
        "svm_c": 1.0,
        "classic_mode": "eval",       # eval (dropout off) | bn_recal (BN re-estimated)
        "classic_scale": False,       # True = multiply activations by keep_prob at test time
                                      # (the paper's literal "x * 0.5"; not needed with
                                      # the inverted convention, hence off by default)
        "fig6_images": 2000,          # paper: 10000
        "fig6_trials": [1, 2, 5, 10, 20, 50, 100, 200, 500, 1000],
        # extension D2d: also test each decoder under the *other* noise condition
        # (train on shuffled -> test on correlated, and back).  Doubles the SVM
        # cost, so it is off by default.
        "cross_eval": False,
    },
    # ---- stage 5: course extension (not part of the paper reproduction) ----
    # The reproduction lives in `results_final/`; this block writes into
    # `results_ext/` (see `source`), so the two never mix.
    "information": {
        "source": "results_final",  # dir holding the trained checkpoint to read
        "n_images": 100,            # stimuli K (match `analysis.n_images`)
        "n_trials": 200,            # MC trials per stimulus
        "chunk": 100,               # forward-pass chunk
        "n_neurons": 96,            # per-layer subsample; keeps K*T/N large
        "sizes": [2, 5, 10, 25, 50, 96],   # nested subsets for I(N)
        "subset_types": ["random", "between", "spread"],   # D5d control
        "uniform_c": [-0.02, -0.01, -0.005, 0.0, 0.005, 0.01, 0.02, 0.05],
        "decoder_alphas": [-1.0, -0.5, 0.0, 0.5, 1.0],
        "decoder_train_frac": 0.7,
        "epochs": [],               # e.g. [1, 5, 20, 50, 100] -> D6 epoch scan
        "epoch_titrate": [],        # e.g. [0, 1, 2] -> D2e titration *per epoch*
        "mc_keep_prob": None,       # sampling-time p override (D6b without retraining)
        "do_uniform": True,         # D7a
        "do_decoder": True,         # D7c
        "do_phase": True,           # D3 (reads the reproduction's npz)
        "titrate": [],              # e.g. [0, 0.5, 1, 1.5, 2, 3] -> D2e noise titration
        "titrate_reps": 1,          # independent noise draws per sigma (3 -> error bars)
        "from_npz": False,          # reuse <out>/metrics/activations_<tag>.npz (no forward passes)
        "n_subsets": 20,            # random orderings -> error bars
        "n_pairs": 20,              # stimulus pairs for c_eff / the alpha sweep
        "pc_dims": 10,              # 0 = no truncation (paper uses 10 factors)
        "n_null": 5,                # label permutations for the MI bias floor
        "n_mc": 200,                # MC draws per class for the bounded MI
        "shrink": 1e-3,             # ridge on S, relative to mean(diag S)
        "alpha": [-1.0, -0.75, -0.5, -0.25, 0.0, 0.25, 0.5, 0.75, 1.0],
    },
    "output": {
        "dir": "results",
    },
}


# ----------------------------------------------------------------------------
# Tiny preset: runs end-to-end on a CPU in a couple of minutes (sanity check
# of the whole code path, *not* a scientific result).
# ----------------------------------------------------------------------------
SMOKE: Dict[str, Any] = {
    "output": {"dir": "results_smoke"},
    "data": {"max_train": 1500, "max_test": 600, "num_workers": 0, "batch_size": 64},
    "train": {"epochs": 2, "snapshot_epochs": [1, 2]},
    "analysis": {
        "n_images": 6,
        "n_trials": 60,
        "chunk": 30,
        "n_images_align": 5,
        "align_modes": 0,
        "align_pairs": 10,
        "hist_max_pairs": 20000,
        "n_images_curve": 3,
        "n_trials_curve": 30,
        "n_images_curve_align": 3,
        "n_trials_curve_align": 20,
        "eig_epochs": [1, 2],
    },
    "decoding": {
        "svm_trials": 6,
        "svm_train_images": 120,
        "svm_test_images": 120,
        "svm_neurons": [10, 50],
        "svm_subsets": 1,
        "svm_max_rows": 5000,
        "svm_dp_trials": 20,
        "fig6_images": 40,
        "fig6_trials": [1, 2, 5, 10],
    },
    "information": {
        "n_images": 6, "n_trials": 40, "chunk": 20, "n_neurons": 24,
        "sizes": [2, 5, 10, 24], "n_subsets": 2, "n_pairs": 3,
        "pc_dims": 6, "n_null": 2, "n_mc": 80, "alpha": [-1.0, 0.0, 1.0],
        "subset_types": ["random", "between"], "uniform_c": [-0.02, 0.0, 0.02],
        "decoder_alphas": [-1.0, 0.0, 1.0], "decoder_train_frac": 0.7,
        "do_uniform": True, "do_decoder": True, "do_phase": False,
        "titrate": [0.0, 1.0], "titrate_reps": 1,
    },
}


class Cfg(dict):
    """dict with attribute access, nested dicts are wrapped on the fly."""

    def __getattr__(self, key: str):
        try:
            value = self[key]
        except KeyError as exc:  # pragma: no cover
            raise AttributeError(key) from exc
        return Cfg(value) if isinstance(value, dict) else value

    def to_dict(self) -> dict:
        def _plain(obj):
            if isinstance(obj, dict):
                return {k: _plain(v) for k, v in obj.items()}
            if isinstance(obj, (list, tuple)):
                return [_plain(v) for v in obj]
            return obj

        return _plain(self)


def _deep_update(base: Dict[str, Any], patch: Dict[str, Any]) -> Dict[str, Any]:
    for key, value in patch.items():
        if isinstance(value, dict) and isinstance(base.get(key), dict):
            _deep_update(base[key], value)
        else:
            base[key] = value
    return base


def load_config(path: str | None = None,
                overrides: Dict[str, Any] | None = None,
                smoke: bool = False) -> Cfg:
    """Build the configuration: defaults -> yaml file -> smoke preset -> overrides."""
    cfg = copy.deepcopy(DEFAULTS)
    if path is not None and os.path.isfile(path):
        with open(path, "r", encoding="utf-8") as fh:
            text = fh.read()
        if path.endswith((".yaml", ".yml")):
            import yaml

            patch = yaml.safe_load(text) or {}
        else:
            patch = json.loads(text)
        _deep_update(cfg, patch)
    if smoke:
        _deep_update(cfg, SMOKE)
    if overrides:
        _deep_update(cfg, overrides)
    return Cfg(cfg)


def save_config(cfg: Cfg, path: str) -> None:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(cfg.to_dict(), fh, indent=2)
