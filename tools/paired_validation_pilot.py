"""Short protocol check on real samples; validation only, not the 100-epoch study."""
import json
from pathlib import Path

import numpy as np

from dropvar.config import load_config
from dropvar.data import development_indices
from dropvar.train import train_one
from dropvar.utils import pick_device


def main():
    out = Path("results_corrected_20261126/paired_short")
    out.mkdir(parents=True, exist_ok=True)
    tr, va = development_indices()
    np.savez(out / "split.npz", train=tr[:4096], validation=va[:1024])
    dev = pick_device()
    scores = []
    for seed in range(5):
        pair = []
        for keep in (.6, .7):
            tag = f"seed{seed}_p{int(keep*100)}"
            cfg = load_config(overrides=dict(seed=seed, data=dict(batch_size=32, num_workers=0,
                max_train=4096, max_test=1024, gpu_augment=True), train=dict(epochs=3, snapshot_epochs=[]),
                model=dict(dropout_mode="classic", keep_prob=keep), output=dict(dir=str(out))))
            p = out / "metrics" / f"train_summary_{tag}.json"
            if not p.exists():
                train_one(cfg, tag, dev)
            pair.append(json.loads(p.read_text())["final_val_acc"])
        scores.append(pair)
    scores = np.asarray(scores)
    delta = np.diff(scores, axis=1).ravel()
    result = dict(epochs=3, train_images=4096, val_images=1024, split="validation only", augmentation="batched affine and horizontal flip",
                  scores=scores.tolist(), paired_delta=delta.tolist(), mean=scores.mean(0).tolist(),
                  sd=scores.std(0, ddof=1).tolist(), paired_mean=delta.mean(),
                  paired_sd=delta.std(ddof=1))
    (out / "summary.json").write_text(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
