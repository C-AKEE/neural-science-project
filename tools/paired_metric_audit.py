"""Replay identical MC trials through archived and corrected estimators on training images."""
import argparse
import json
import types
import zipfile
from pathlib import Path

import numpy as np
import torch

from dropvar import analysis
from dropvar.config import load_config
from dropvar.data import CIFAR10Pickle, development_indices, normalize
from dropvar.stages import load_model
from dropvar.utils import set_seed


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--archive", default="../dropout_repro-2.zip")
    ap.add_argument("--out", default="results_corrected_20261126/paired_metrics.json")
    args = ap.parse_args()
    legacy = types.ModuleType("dropvar._archived_analysis")
    legacy.__package__ = "dropvar"
    with zipfile.ZipFile(args.archive) as z:
        src = z.read("dropout_repro/dropvar/analysis.py").decode()
    exec(compile(src, "archived_analysis.py", "exec"), legacy.__dict__)
    legacy._directional_from_eig = analysis._directional_from_eig  # same contraction, BLAS
    ids = development_indices()[1][:12]
    data = CIFAR10Pickle("data/cifar-10-python", train=True, indices=ids)
    device = torch.device("cpu")
    model, _ = load_model(load_config(), "results_final/ckpt/seed0/last.pt", device)
    metrics = dict(train_ids=ids.tolist(), trials=200, seed=23, align_modes=100)
    for name, module in [("original", legacy), ("corrected", analysis)]:
        set_seed(23)
        res = module.analyse_population(model, normalize(data.data_float), device, 200, 50,
                                        .9, 10, len(ids), 66, 100, 20000, seed=23)
        metrics[name] = {l: {k: float(res[l][k]) for k in (
            "align_image_mean", "align_signal_mean", "resid", "signal_noise_r",
            "eig1", "fano", "noise_corr", "fa_fail")} for l in analysis.LAYER_NAMES}
    Path(args.out).write_text(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
