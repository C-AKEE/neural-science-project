"""Capture a class-balanced, larger image set for directional-noise analysis."""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch

from dropvar.config import load_config
from dropvar.data import CIFAR10Pickle, normalize
from dropvar.information import collect_trials
from dropvar.stages import load_model
from dropvar.utils import pick_device, set_seed


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path,
                        default=Path("results_final/ckpt/seed0/last.pt"))
    parser.add_argument("--output", type=Path,
                        default=Path("results_ext/directional_noise_inputs/"
                                     "activations_large_stratified.npz"))
    parser.add_argument("--images-per-class", type=int, default=100)
    parser.add_argument("--trials", type=int, default=200)
    parser.add_argument("--neurons", type=int, default=96)
    parser.add_argument("--chunk", type=int, default=100)
    parser.add_argument("--seed", type=int, default=20261104)
    parser.add_argument("--image-seed", type=int, default=20261104,
                        help="fixed seed for selecting the shared image set")
    args = parser.parse_args()
    if min(args.images_per_class, args.trials, args.neurons, args.chunk) < 1:
        parser.error("images-per-class, trials, neurons, and chunk must be positive")
    if not args.checkpoint.is_file():
        parser.error(f"Checkpoint not found: {args.checkpoint}")

    device = pick_device("cuda" if torch.cuda.is_available() else "cpu")
    set_seed(args.seed)
    cfg = load_config(overrides={"model": {"dropout_mode": "classic"},
                                 "data": {"root": "data/cifar-10-python"}})
    checkpoint = str(args.checkpoint.resolve())
    model, epoch = load_model(cfg, checkpoint, device)
    model.set_mc(True)

    dataset = CIFAR10Pickle(cfg.data.root, train=False, transform=None)
    labels = dataset.labels
    rng = np.random.default_rng(args.image_seed)
    chosen = []
    for label in sorted(np.unique(labels)):
        available = np.flatnonzero(labels == label)
        if len(available) < args.images_per_class:
            raise ValueError(f"Class {label} only has {len(available)} test images")
        chosen.extend(rng.choice(available, size=args.images_per_class,
                                 replace=False).tolist())
    chosen = np.asarray(chosen, dtype=np.int64)
    rng.shuffle(chosen)
    images = torch.from_numpy(dataset.data[chosen]).float().div_(255.0)
    images = normalize(images)
    selected_labels = labels[chosen].astype(np.int32)

    print(f"[capture] device={device}, checkpoint={checkpoint}, epoch={epoch}, "
          f"images={len(chosen)}, trials={args.trials}, neurons/layer={args.neurons}",
          flush=True)
    acts, selected, metadata = collect_trials(
        cfg, model, images, device, n_neurons=args.neurons,
        n_trials=args.trials, chunk=args.chunk, seed=args.seed)

    archive = {f"act_{name}": value for name, value in acts.items()}
    archive.update({f"neurons_{name}": selected[name].astype(np.int32)
                    for name in selected})
    for name, values in metadata.items():
        archive[f"chan_{name}"] = values["ch"].astype(np.int32)
        archive[f"off_{name}"] = values["off"].astype(np.int32)
    archive["labels"] = selected_labels
    archive["image_indices"] = chosen.astype(np.int32)
    archive["n_trials"] = np.asarray(args.trials)
    archive["epoch"] = np.asarray(epoch)
    archive["seed"] = np.asarray(args.seed)
    archive["images_per_class"] = np.asarray(args.images_per_class)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.output, **archive)
    classes, counts = np.unique(selected_labels, return_counts=True)
    print(f"[capture] wrote {args.output.resolve()}", flush=True)
    print(f"[capture] class counts: {dict(zip(classes.tolist(), counts.tolist()))}",
          flush=True)
    print(f"[capture] stored activation bytes: "
          f"{sum(a.nbytes for a in acts.values()):,}", flush=True)


if __name__ == "__main__":
    main()
