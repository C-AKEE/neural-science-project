"""Full-population PSD recolouring, without allocating units-by-units matrices."""
import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import torch

from dropvar.config import load_config
from dropvar.data import CIFAR10Pickle, development_indices, normalize
from dropvar.model import build_model
from dropvar.utils import pick_device

LEVELS = (0., 0.25, 0.5, 0.75, 1.)
SHRINK = 0.1


def recolour(cal, shared, independent, alpha):
    # cal: T x units. C=(1-rho)*alpha*S + (1-(1-rho)*alpha)*diag(S).
    # Strictly PD on calibrated nonconstant units for every allowed alpha.
    if not 0 <= alpha <= 1:
        raise ValueError("alpha outside locked feasible interval")
    mu = cal.mean(0)
    residual = cal - mu
    sd = residual.square().mean(0).sqrt()
    weight = (1 - SHRINK) * alpha
    return (mu + math.sqrt(weight / len(cal)) * (shared @ residual)
            + math.sqrt(1 - weight) * independent * sd)


def marginal_recolour(native, permuted, gates, alpha):
    # A pair retains its shared trial iff both units keep the original order.
    # Otherwise its expected covariance over permutations is zero. All the
    # one-unit empirical distributions are preserved exactly in each draw.
    return torch.where(gates < math.sqrt((1 - SHRINK) * alpha), native, permuted)


def describe(x, cal, pairs):
    mu = cal.mean(0)
    sd = cal.std(0, unbiased=False)
    live = sd > 1e-6
    z = (x[:, live] - mu[live]) / sd[live]
    a = (cal[:, live] - mu[live]) / sd[live]
    l, r = pairs
    s = (a[:, l] * a[:, r]).mean(0)
    # Use calibrated mean to avoid finite-evaluation centering bias.
    obs = (z[:, l] * z[:, r]).mean(0)
    ctr = x[:, live] - x[:, live].mean(0)
    scale = ctr.square().mean(0).sqrt().clamp_min(1e-8)
    return [float(z.mean(0).abs().mean()), float(z.square().mean()),
            float((obs * s).mean()), float(s.square().mean()),
            float((ctr / scale).pow(3).mean()), float((x < 0).float().mean())]


@torch.inference_mode()
def run(args):
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    if (out / "summary.json").exists():
        raise FileExistsError(out / "summary.json")
    dev = pick_device(args.device)
    # Legacy weights saw the development split during training. This pilot is
    # exploratory, never an independent validation of generalisation.
    ids = np.random.default_rng(913).permutation(development_indices()[1])[:args.images]
    ds = CIFAR10Pickle("data/cifar-10-python", train=True, indices=ids)
    models = {}
    ckpts = {}
    for seed in (range(5) if args.paired else (0, 1)):
        for p in (60, 70):
            tag = f"seed{seed}_p{p}"
            if args.paired:
                ck = Path(args.paired) / "ckpt" / tag / "best_val.pt"
            else:
                root = "sweep_dropout_mid" + ("_seed1" if seed else "")
                ck = Path("results_ext") / root / "ckpt" / f"p{p}" / "last.pt"
            blob = torch.load(ck, map_location="cpu", weights_only=True)
            model = build_model(load_config(overrides=blob["config"])).to(dev).eval()
            model.load_state_dict(blob["model"])
            model.set_mc(True)
            models[tag] = model
            ckpts[tag] = hashlib.sha256(ck.read_bytes()).hexdigest()
    fields = ["accuracy", "mean_abs_shift_sd", "second_moment_ratio", "cross", "ref2",
              "skew", "negative_fraction"]
    names = ["native"] + [f"alpha_{v:g}" for v in LEVELS]
    meta = dict(images=ids.tolist(), calibration=args.trials, evaluation=args.trials,
                weights=ckpts, device=str(dev), shrink=SHRINK, fields=fields, conditions=names,
                paired=args.paired, family=args.family, split="official training data only",
                gate="all model-specific image-paired 95% intervals for alpha0-alpha1 strictly positive; "
                     "slope and marginal diagnostics on Gaussian samples must pass")
    (out / "design.json").write_text(json.dumps(meta, indent=2))
    summary = {}
    for layer in (6, 2, 3, 4, 5):
        rows = {}
        for tag, model in models.items():
            records = []
            for i in range(len(ds)):
                x, y = ds[i]
                x = normalize(x).to(dev).expand(args.trials, -1, -1, -1)
                def sample():
                    return model.forward_stages(x)[layer-1]
                base = 10313 + i*557 + layer*31
                torch.manual_seed(base)
                cal = sample()
                shape = cal.shape
                cal = cal.flatten(1)
                native = sample().flatten(1)
                shared = torch.randn(len(cal), len(cal), device=dev)
                ind = torch.randn_like(native)
                reference = cal
                if args.family == "marginal":
                    # Independent held-out dropout trials, never used to fit the
                    # Gaussian arm. Compare realised moments to this trial pool.
                    perm = torch.randn_like(native).argsort(dim=0)
                    permuted = native.gather(0, perm)
                    gates = torch.rand(native.shape[1], device=dev)
                    reference = native
                n = int((reference.std(0, unbiased=False) > 1e-6).sum())
                g = np.random.default_rng(base)
                l = g.integers(0, n, 512)
                r = (l + g.integers(1, n, 512)) % n
                pairs = tuple(torch.as_tensor(q, device=dev) for q in (l, r))
                row = []
                for level in (None, *LEVELS):
                    if level is None:
                        z = native
                    elif args.family == "marginal":
                        z = marginal_recolour(native, permuted, gates, level)
                    else:
                        z = recolour(cal, shared, ind, level)
                    torch.manual_seed(base + 99)  # identical downstream masks between conditions
                    logits = model.read_from(z.reshape(shape), layer-1)
                    acc = float((logits.argmax(1) == y).float().mean())
                    row.append([acc, *describe(z, reference, pairs)])
                records.append(row)
            v = np.asarray(records)
            np.save(out / f"{tag}_L{layer}.npy", v)
            delta = v[:, 1, 0] - v[:, -1, 0]
            rng = np.random.default_rng(410)
            boot = delta[rng.integers(len(v), size=(3000, len(v)))].mean(1)
            avg = v.mean(0)
            slope = avg[:, 3] / avg[:, 4]
            expected = (1 - SHRINK) * np.array(LEVELS)
            ok = bool(np.max(abs(slope[1:] - expected)) < .15 and
                      np.max(abs(avg[1:, 2] - 1)) < .1)
            rows[tag] = dict(accuracy=avg[:, 0].tolist(), delta=float(delta.mean()),
                             ci=np.quantile(boot, [.025, .975]).tolist(),
                             covariance_slope=slope.tolist(), moment_check=ok,
                             mean_metrics=avg.tolist())
            print(layer, tag, rows[tag]["delta"], rows[tag]["ci"], "moments", ok, flush=True)
        summary[f"L{layer}"] = rows
        if layer == 6 and (args.family == "marginal" or not all(r["ci"][0] > 0 and r["moment_check"] for r in rows.values())):
            break
    (out / "summary.json").write_text(json.dumps(summary, indent=2))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--images", type=int, default=128)
    ap.add_argument("--trials", type=int, default=40)
    ap.add_argument("--device")
    ap.add_argument("--family", choices=("gaussian", "marginal"), default="gaussian")
    ap.add_argument("--paired", help="corrected model folder; default is the historical pilot")
    ap.add_argument("--out", required=True)
    run(ap.parse_args())
