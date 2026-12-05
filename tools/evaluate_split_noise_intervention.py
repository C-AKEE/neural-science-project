"""Evaluate L6 noise interventions with independent calibration and test trials."""
from __future__ import annotations

import argparse
import csv
import json
import os

import numpy as np
import torch

from dropvar.config import load_config
from dropvar.data import test_images
from dropvar.stages import load_model


MODELS = (
    ("seed0_p60", "results_ext/sweep_dropout_mid/ckpt/p60/last.pt", 0.6),
    ("seed0_p70", "results_ext/sweep_dropout_mid/ckpt/p70/last.pt", 0.7),
    ("seed1_p60", "results_ext/sweep_dropout_mid_seed1/ckpt/p60/last.pt", 0.6),
    ("seed1_p70", "results_ext/sweep_dropout_mid_seed1/ckpt/p70/last.pt", 0.7),
)
ALPHAS = (0.0, 0.5, 0.75, 1.0, 1.25)
CONDITIONS = tuple(f"scaled_{a:g}" for a in ALPHAS) + ("trial_shuffled",)


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--images", type=int, default=2000)
    parser.add_argument("--calibration-trials", type=int, default=40)
    parser.add_argument("--evaluation-trials", type=int, default=40)
    parser.add_argument("--splits", type=int, default=2)
    parser.add_argument("--batch-images", type=int, default=8)
    parser.add_argument("--seed", type=int, default=72831)
    parser.add_argument("--out", default="results_ext/noise_split_intervention")
    return parser.parse_args()


def bootstrap_ci(values: np.ndarray, seed: int, n_boot: int = 5000):
    """Image-paired percentile interval after averaging independent splits."""
    rng = np.random.default_rng(seed)
    image_values = values.mean(axis=1)
    n = len(image_values)
    draws = np.empty(n_boot, dtype=np.float64)
    for i in range(n_boot):
        draws[i] = image_values[rng.integers(0, n, n)].mean()
    return np.quantile(draws, [0.025, 0.975]).tolist()


def main():
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    base = load_config()
    images, labels = test_images(base, args.images)
    n_images = len(images)
    n_conditions = len(CONDITIONS)
    results = {}
    checks = {}

    for model_i, (name, ckpt_rel, keep_prob) in enumerate(MODELS):
        ckpt = os.path.abspath(ckpt_rel)
        if not os.path.isfile(ckpt):
            raise FileNotFoundError(ckpt)
        cfg = load_config(overrides={
            "seed": args.seed,
            "model": {"keep_prob": keep_prob, "dropout_mode": "classic"},
        })
        model, epoch = load_model(cfg, ckpt, device)
        model.eval()
        model.set_mc(True)
        scores = np.zeros((n_images, args.splits, n_conditions), dtype=np.float32)
        marginal_max_error = 0.0

        for split in range(args.splits):
            split_seed = args.seed + model_i * 1009 + split * 9176
            torch.manual_seed(split_seed)
            torch.cuda.manual_seed_all(split_seed)
            rng = np.random.default_rng(split_seed)

            for start in range(0, n_images, args.batch_images):
                stop = min(start + args.batch_images, n_images)
                b = stop - start
                x = images[start:stop].to(device)

                def sample_activations(n_trials: int):
                    repeated = x[:, None].expand(-1, n_trials, -1, -1, -1)
                    repeated = repeated.reshape(-1, *x.shape[1:])
                    a = model.forward_stages(repeated)[5].float()
                    return a.reshape(b, n_trials, *a.shape[1:])

                with torch.inference_mode():
                    calibration = sample_activations(args.calibration_trials)
                    evaluation = sample_activations(args.evaluation_trials)
                    calibration_mean = calibration.mean(dim=1, keepdim=True)
                    centered = evaluation - calibration_mean
                    target = labels[start:stop].to(device)

                    for ci, alpha in enumerate(ALPHAS):
                        changed = calibration_mean + alpha * centered
                        logits = model.head(changed.flatten(0, 1))
                        pred = logits.argmax(dim=1).reshape(b, -1)
                        scores[start:stop, split, ci] = (
                            pred.eq(target[:, None]).float().mean(dim=1).cpu().numpy()
                        )

                    # Permute held-out trials independently for each unit.
                    bsz, ntr, ch, h, w = evaluation.shape
                    flat = evaluation.reshape(bsz, ntr, -1)
                    perm = np.argsort(rng.random(flat.shape), axis=1)
                    flat_np = flat.cpu().numpy()
                    shuffled_np = np.take_along_axis(flat_np, perm, axis=1)
                    marginal_max_error = max(
                        marginal_max_error,
                        float(np.max(np.abs(flat_np.mean(axis=1) - shuffled_np.mean(axis=1)))),
                    )
                    shuffled = torch.from_numpy(shuffled_np).to(device=device, dtype=evaluation.dtype)
                    shuffled = shuffled.reshape(bsz, ntr, ch, h, w)
                    logits = model.head(shuffled.flatten(0, 1))
                    pred = logits.argmax(dim=1).reshape(b, -1)
                    scores[start:stop, split, len(ALPHAS)] = (
                        pred.eq(target[:, None]).float().mean(dim=1).cpu().numpy()
                    )

                if stop == n_images or stop % 512 == 0:
                    print(f"{name} split {split + 1}/{args.splits}: {stop}/{n_images}", flush=True)

        model.set_mc(False)
        results[name] = {"epoch": epoch, "keep_prob": keep_prob, "scores": scores}
        checks[name] = {"max_marginal_mean_error_after_shuffle": marginal_max_error}
        del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    out_dir = os.path.abspath(args.out)
    os.makedirs(out_dir, exist_ok=True)
    rows = []
    for mi, (name, _, _) in enumerate(MODELS):
        scores = results[name]["scores"]
        baseline = scores[:, :, ALPHAS.index(1.0)]
        for ci, condition in enumerate(CONDITIONS):
            values = scores[:, :, ci]
            diff = values - baseline
            ci_low, ci_high = bootstrap_ci(diff, args.seed + mi * 31 + ci)
            rows.append({
                "model": name,
                "epoch": results[name]["epoch"],
                "keep_prob": results[name]["keep_prob"],
                "condition": condition,
                "accuracy": float(values.mean()),
                "delta_vs_original_noise": float(diff.mean()),
                "delta_ci95_low": float(ci_low),
                "delta_ci95_high": float(ci_high),
                "calibration_trials": args.calibration_trials,
                "evaluation_trials": args.evaluation_trials,
                "independent_splits": args.splits,
            })

    csv_path = os.path.join(out_dir, "split_noise_intervention.csv")
    with open(csv_path, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    meta = {
        "device": str(device),
        "images": n_images,
        "calibration_trials": args.calibration_trials,
        "evaluation_trials": args.evaluation_trials,
        "splits": args.splits,
        "alphas": list(ALPHAS),
        "conditions": list(CONDITIONS),
        "checks": checks,
        "csv": csv_path,
    }
    with open(os.path.join(out_dir, "run_info.json"), "w", encoding="utf-8") as fh:
        json.dump(meta, fh, indent=2)
    print(f"wrote {csv_path}", flush=True)
    for row in rows:
        print(row, flush=True)


if __name__ == "__main__":
    main()
