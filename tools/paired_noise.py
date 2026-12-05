"""Paired validation readout for all ten models, with disjoint MC means/covariances."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from dropvar.config import load_config
from dropvar.data import CIFAR10Pickle, development_indices, normalize
from dropvar.model import build_model
from dropvar.utils import pick_device


@torch.inference_mode()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("root", type=Path)
    ap.add_argument("--short", action="store_true", help="use fixed last epoch, verify logged accuracy")
    args = ap.parse_args()
    root = args.root
    ids = development_indices()[1]
    if args.short:
        ids = ids[:1024]
    ds = CIFAR10Pickle("data/cifar-10-python", train=True, indices=ids)
    device = pick_device()
    metrics = {}
    for seed in range(5):
        for p in (60, 70):
            tag = f"seed{seed}_p{p}"
            ck = root / "ckpt" / tag / ("last.pt" if args.short else "best_val.pt")
            blob = torch.load(ck, map_location="cpu", weights_only=True)
            cfg = load_config(overrides=blob["config"])
            m = build_model(cfg).eval()
            m.load_state_dict(blob["model"])
            if args.short:
                # Independent CPU readout against original host labels, not
                # the training loop's device-side comparisons.
                pred = np.concatenate([m(normalize(x)).argmax(1).numpy()
                                       for x in ds.data_float.split(64)])
                acc = float(np.mean(pred == ds.labels))
                if abs(acc - blob["history"][-1]["val_acc"]) > 1 / len(ids):
                    raise RuntimeError(f"CPU replay disagrees: {tag} {acc}")
            else:
                acc = blob["val_acc"]
            m = m.to(device)
            m.set_mc(True)
            var, means, ff, nr = [], [], [], []
            for i in range(64):
                torch.manual_seed(1703 + i)
                x = normalize(ds.data_float[i]).to(device).expand(40, -1, -1, -1)
                def sample():
                    a = m.forward_stages(x)[-1]
                    return a[:, :, a.shape[-2]//2, a.shape[-1]//2].cpu().numpy().astype(float)
                means.append(sample().mean(0))
                r = sample()
                mu, sd = r.mean(0), r.std(0)
                live = ((r > 0).mean(0) >= .1) & (sd > 1e-7) & (mu > 1e-6)
                ff.extend(np.log(sd[live]**2 / mu[live]))
                z = (r[:, live] - mu[live]) / sd[live]
                n = z.shape[1]
                nr.append((z.sum(1)**2-(z**2).sum(1)).mean() / (n * (n - 1)))
                var.append(np.cov(r.T))
            S = np.mean(var, 0)
            means = np.asarray(means)
            f = means[::2] - means[1::2]
            diag = f**2 @ S.diagonal()
            ceff = (np.einsum("ij,ij->i", f @ S, f) / diag - 1).mean()
            metrics[tag] = dict(epoch=blob["epoch"], val_acc=acc, fano=np.exp(np.mean(ff)),
                                noise_corr=float(np.mean(nr)), c_eff=float(ceff),
                                weight_sha256=hashlib.sha256(ck.read_bytes()).hexdigest())
    pairs = {}
    for field in ("val_acc", "fano", "noise_corr", "c_eff"):
        a = np.array([[metrics[f"seed{s}_p{p}"][field] for p in (60, 70)] for s in range(5)])
        delta = np.diff(a, axis=1).ravel()
        pairs[field] = dict(mean=a.mean(0).tolist(), sd=a.std(0, ddof=1).tolist(),
                            delta=delta.tolist(), delta_mean=delta.mean(), delta_sd=delta.std(ddof=1))
    (root / "validation_noise.json").write_text(json.dumps(dict(models=metrics, paired=pairs,
        images=ids[:64].tolist(), trials_per_pool=40, representation="L6 centre / 256 channels",
        c_eff="pooled within-image covariance; 32 disjoint image contrasts from independent MC means"),
        indent=2))


if __name__ == "__main__":
    main()
