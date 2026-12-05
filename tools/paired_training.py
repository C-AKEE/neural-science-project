"""Validation-selected five-seed study. Run with PYTHONPATH=. from project root."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from dropvar.config import load_config
from dropvar.data import CIFAR10Pickle, build_loader, development_indices
from dropvar.model import build_model
from dropvar.train import _evaluate, train_one
from dropvar.utils import pick_device


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write(path, value):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value, indent=2))
    tmp.replace(path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["train", "final"])
    ap.add_argument("--out", default="results_corrected_20261126/paired")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(exist_ok=True, parents=True)
    tr, va = development_indices()
    protocol = dict(seeds=list(range(5)), keeps=[0.6, 0.7], epochs=100,
                    selection="highest validation accuracy; earliest tie",
                    batch_size=32, split_sha256=hashlib.sha256(tr.tobytes()+va.tobytes()).hexdigest(),
                    data="official train 45000/5000; test only after all ten weights locked")
    protocol_path = out / "protocol.json"
    if protocol_path.exists() and json.loads(protocol_path.read_text()) != protocol:
        raise RuntimeError("protocol conflict")
    write(protocol_path, protocol)
    np.savez(out / "split.npz", train=tr, validation=va)
    device = pick_device()
    locked = {}
    for seed in protocol["seeds"]:
        for p in protocol["keeps"]:
            tag = f"seed{seed}_p{round(100*p)}"
            cfg = load_config(overrides=dict(seed=seed, data=dict(batch_size=32, num_workers=0,
                gpu_augment=False), model=dict(keep_prob=p, dropout_mode="classic"),
                train=dict(epochs=100, snapshot_epochs=[]), output=dict(dir=str(out))))
            ck = out / "ckpt" / tag
            done = out / "metrics" / f"train_summary_{tag}.json"
            if args.stage == "train" and not done.exists():
                from dropvar.data import transforms
                if transforms is None:
                    raise RuntimeError("torchvision required for training augmentation")
                train_one(cfg, tag, device, resume_from=str(ck / "last.pt"))
            if not done.exists() or json.loads(done.read_text())["epochs"] != 100:
                raise RuntimeError(f"incomplete {tag}; do not open test data")
            blob = torch.load(ck / "best_val.pt", map_location="cpu", weights_only=True)
            locked[tag] = dict(epoch=blob["epoch"], val_acc=blob["val_acc"],
                               sha256=digest(ck / "best_val.pt"))
    lock = out / "locked.json"
    if args.stage == "train":
        write(lock, locked)
        return
    if not lock.exists() or json.loads(lock.read_text()) != locked:
        raise RuntimeError("test blocked: weights not locked")
    final = out / "final.json"
    if final.exists():
        raise RuntimeError("already evaluated; read final.json")
    # A second process (or a restart after partial test evaluation) must
    # not silently open the test set again.
    with (out / "test_opened.json").open("x") as fh:
        json.dump({"locked_sha256": digest(lock)}, fh)
    ds = CIFAR10Pickle(cfg.data.root, train=False)
    loader = build_loader(cfg, train=False, batch_size=256, dataset=ds)
    for tag, rec in locked.items():
        blob = torch.load(out / "ckpt" / tag / "best_val.pt", map_location="cpu", weights_only=True)
        model = build_model(load_config(overrides=blob["config"])).to(device)
        model.load_state_dict(blob["model"])
        rec["test_acc"] = _evaluate(model, loader, device)
    scores = np.array([[locked[f"seed{s}_p{p}"]["test_acc"] for p in (60, 70)] for s in range(5)])
    delta = scores[:, 1] - scores[:, 0]
    write(final, dict(models=locked, paired_delta_p70_minus_p60=delta.tolist(),
                      mean=scores.mean(0).tolist(), sd=scores.std(0, ddof=1).tolist(),
                      paired_mean=float(delta.mean()), paired_sd=float(delta.std(ddof=1))))


if __name__ == "__main__":
    main()
