"""Locked-checkpoint, validation-only marginal-preserving interventions at L6."""
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from dropvar.config import load_config
from dropvar.data import CIFAR10Pickle, development_indices, normalize
from dropvar.model import build_model

ROOT = Path("results_corrected_20261126")
OUT = ROOT / "decision_margin_20261129"
CONDITIONS = ["native", "pre_b50", "pre_b0", "post_b0"]
FIELDS = ["acc", "margin", "variance", "pair_error", "rescued", "lost",
          "pair_rescued", "pair_lost", "worst_margin", "unitless_margin",
          "mean_only_error", "residual_only_error", "cov_xy", "cov_xx",
          "max_sorted_error", "cal_rival"]
N, T = 512, 40


def shuffled(x):
    return x.gather(0, torch.rand_like(x).argsort(0))


def probes(x):
    sd = x.std(0, unbiased=False)
    live = (sd > 1e-5).nonzero().flatten()
    ids = torch.randint(len(live), (2, 768), device=x.device)
    keep = ids[0] != ids[1]
    return live[ids[:, keep]], x.mean(0), sd


def products(x, probe):
    ids, mu, sd = probe
    z = (x[:, ids] - mu[ids]) / sd[ids]
    return (z[:, 0] * z[:, 1]).mean(0)


def measure(logits, original, y, j, cov, error):
    m = logits[:, y] - logits[:, j]
    base = original[:, y] - original[:, j]
    correct = logits.argmax(1) == y
    old = original.argmax(1) == y
    rival_logits = logits.clone()
    rival_logits[:, y] = -torch.inf
    # Exchange means and centred residuals. This describes scalar margins
    # only, not independent causal paths or full multiclass predictions.
    mean_only = base - base.mean() + m.mean()
    residual_only = m - m.mean() + base.mean()
    avg = lambda z: z.float().mean()
    return torch.stack([avg(correct), m.mean(), m.var(unbiased=False), avg(m <= 0),
                        avg(~old & correct), avg(old & ~correct), avg((base <= 0) & (m > 0)),
                        avg((base > 0) & (m <= 0)), (logits[:, y] - rival_logits.max(1).values).mean(),
                        m.mean() / m.std(unbiased=False).clamp_min(1e-6),
                        avg(mean_only <= 0), avg(residual_only <= 0), *cov, error, m.new_tensor(j)])


@torch.inference_mode()
def main():
    out = OUT
    out.mkdir(parents=True, exist_ok=True)
    digest = lambda path: hashlib.sha256(path.read_bytes()).hexdigest()
    lock = json.loads((ROOT / "paired/locked.json").read_text())
    tr, va = development_indices()
    with np.load(ROOT / "paired/split.npz") as split:
        assert np.array_equal(tr, split["train"]) and np.array_equal(va, split["validation"])
    excluded = set(json.loads((ROOT / "cov_corrected/design.json").read_text())["images"])
    excluded.update(json.loads((ROOT / "paired/validation_noise.json").read_text())["images"])
    ids = np.random.default_rng(20261129).choice(np.setdiff1d(va, list(excluded)), N, replace=False)
    plan = dict(images=ids.tolist(), excluded=sorted(excluded), calibration=T, evaluation=T,
                fields=FIELDS, conditions=CONDITIONS, seeds=list(range(5)), weights=lock,
                source=digest(Path(__file__)), primary="pre_b0 minus native multiclass accuracy, "
                "mean over five training seeds and two keeps on shared images",
                interaction="effect at keep .7 minus effect at .6", device="cuda:0",
                bootstrap="resample shared images and paired seeds independently, 5000, seed 1129")
    path = out / "design.json"
    if path.exists() and json.loads(path.read_text()) != plan:
        raise RuntimeError("design conflict")
    path.write_text(json.dumps(plan, indent=2))
    ds = CIFAR10Pickle("data/cifar-10-python", train=True, indices=ids)
    dev = torch.device("cuda:0")
    for tag, rec in sorted(lock.items()):
        target = out / (tag + ".npy")
        if target.exists():
            continue
        ck = ROOT / "paired/ckpt" / tag / "best_val.pt"
        assert digest(ck) == rec["sha256"]
        blob = torch.load(ck, map_location="cpu", weights_only=True)
        model = build_model(load_config(overrides=blob["config"])).to(dev).eval()
        model.load_state_dict(blob["model"])
        model.set_mc(True)
        rows = []
        for i, (img, y) in enumerate(ds):
            torch.manual_seed(20261129 + 37*i)
            x = normalize(img).to(dev).expand(T, -1, -1, -1)
            cal = model(x).mean(0)
            cal[y] = -torch.inf
            j = int(cal.argmax())
            a = model.forward_stages(x)[-1]
            flat = a.flatten(1)
            perm = shuffled(flat)
            gates = torch.rand(flat.shape[1], device=dev)
            def pool(z):
                return model._after_activation(z.reshape_as(a), 5).flatten(1)
            pooled = pool(flat)
            native = model.classifier(pooled)
            probe = probes(flat)
            ref = products(flat, probe)
            pp = probes(pooled)
            pref = products(pooled, pp)
            pre_sorted = flat.sort(0).values
            image_rows = []
            for name in CONDITIONS:
                if name == "post_b0":
                    z = shuffled(pooled)
                    logits = model.classifier(z)
                    q, r = products(z, pp), pref
                    err = (z.sort(0).values - pooled.sort(0).values).abs().max()
                else:
                    z = (flat if name == "native" else perm if name == "pre_b0" else
                         torch.where(gates < .5**.5, flat, perm))
                    logits = native if name == "native" else model.classifier(pool(z))
                    q, r = products(z, probe), ref
                    err = (z.sort(0).values - pre_sorted).abs().max()
                image_rows.append(measure(logits, native, y, j, ((q*r).mean(), r.square().mean()), err))
            rows.append(torch.stack(image_rows).cpu().numpy())
        v = np.stack(rows)
        assert np.isfinite(v).all() and np.max(v[:, :, FIELDS.index("max_sorted_error")]) == 0
        assert np.max(abs(v[:, 0, 1] - v[:, 3, 1])) < 1e-4
        tmp = target.with_suffix(".tmp.npy")
        np.save(tmp, v)
        tmp.replace(target)
        print(tag, "completed", flush=True)


if __name__ == "__main__":
    main()
