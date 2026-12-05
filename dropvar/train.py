"""Stage 1 - train the six-layer CNN (Adam, lr 1e-4, L2 1e-4, 100 epochs).

Checkpoints are written for the epochs listed in `train.snapshot_epochs` so
that the *training dynamics* of the variability structure can be analysed
afterwards without retraining.
"""
from __future__ import annotations

import csv
import os
import time
from typing import Dict, List

import numpy as np
import torch
import torch.nn.functional as F
from tqdm import tqdm

from .model import ANALYSIS_LAYERS as LAYER_NAMES
from .data import augment_batch, development_datasets, build_loader, normalize
from .model import build_model
from .utils import ensure_dir, pick_device, save_json, set_seed


def _evaluate(model, loader, device) -> float:
    model.eval()
    model.set_mc(False)
    async_copy = torch.device(device).type == "cuda"
    correct = total = 0
    with torch.no_grad():
        for x, y in loader:
            x = normalize(x).to(device, non_blocking=async_copy)
            y = y.to(device, non_blocking=async_copy)
            pred = model(x).argmax(dim=1)
            correct += int((pred == y).sum())
            total += int(y.numel())
    return correct / max(total, 1)


def _decorr_stats(a1, a2, y, mode: str = "offdiag") -> torch.Tensor:
    """Scalar summary of the batch's noise correlation, in O(B*C).

    Two forward passes with independent dropout masks give ``d = r1 - r2`` with
    ``Var(d) = 2 Sigma_noise``, so ``0.5 E[d_i d_j] = Sigma_ij``.  Both penalty
    modes need only sums over channels, which keeps this linear in C and avoids
    forming a C x C covariance out of a 32-sample batch (that matrix would be
    rank 31 and mostly noise).

    offdiag  the mean pairwise correlation, i.e. ``c_bar`` of this batch
    target   ``c_eff`` along the batch's own discriminative direction:

                 f = mu_i - mu_j (pool powers over class pairs),   c_eff = f'(Sigma - diag Sigma) f / f' diag(Sigma) f

    Everything is differentiable, so the penalty trains the forward pass rather
    than post-processing it.
    """
    r1 = a1.flatten(2).mean(-1)                      # B x C
    r2 = a2.flatten(2).mean(-1)
    d = r1 - r2

    if mode == "target":
        classes = [k for k in torch.unique(y) if int((y == k).sum()) > 1]
        if len(classes) < 2:
            return d.new_tensor(float("nan"))
        means = torch.stack([((r1 + r2) * 0.5)[y == k].mean(0) for k in classes])
        pairs = torch.triu_indices(len(classes), len(classes), 1, device=d.device)
        # Pool the off-diagonal and diagonal noise powers over real pair
        # contrasts, without summing class-centred vectors (identically zero).
        f = means[pairs[0]] - means[pairs[1]]
        u = d[:, None, :] * f[None, :, :]
        diag = u.square().sum()
        if not torch.isfinite(diag) or diag <= 0:
            return d.new_tensor(float("nan"))
        return u.sum(-1).square().sum() / diag - 1

    if mode != "offdiag":
        raise ValueError(f"unknown decorrelation mode: {mode}")
    centered = d - d.mean(0)
    power = centered.square().mean(0)
    live = power > 0
    n = int(live.sum())
    if n < 2:
        return d.new_tensor(float("nan"))
    z = centered[:, live] / power[live].sqrt()
    return ((z.sum(1).square() - z.square().sum(1)) / (n * (n - 1))).mean()


def _bn_tracking(model, on: bool) -> None:
    """Turn the BN running-stat update on/off without touching any tensor.

    The second (extra) forward exists only to get a second dropout mask, so it
    must not also advance the running statistics -- that would silently change
    the model that a `decorr` run is compared against.  Flipping the flag keeps
    the *normalisation* identical (training-mode BN always uses batch stats) and
    merely skips the EMA update.  Copying the buffers back afterwards instead is
    what corrupted the autograd graph: the in-place copy bumped a version counter
    that the first forward's graph still referenced.
    """
    for m in model.modules():
        if isinstance(m, torch.nn.BatchNorm2d):
            m.track_running_stats = bool(on)


def train_one(cfg, tag: str = "seed0", device: torch.device | None = None,
              resume_from: str | None = None) -> Dict:
    """Train a single model, return a dict with the training summary."""
    device = device or pick_device()
    seed = int(cfg.seed)
    set_seed(seed)

    out_root = os.path.join(cfg.output.dir, "ckpt", tag)
    ensure_dir(out_root)
    metrics_dir = ensure_dir(os.path.join(cfg.output.dir, "metrics"))

    # Build each dataset once. The epoch-specific loader below only changes
    # the sampler, so rebuilding the dataset every epoch is unnecessary and is
    # particularly expensive on Windows.
    train_ds, val_ds = development_datasets(cfg)
    val_loader = build_loader(cfg, train=False, shuffle=False, dataset=val_ds)
    train_loader = build_loader(cfg, train=True, shuffle=True, dataset=train_ds)

    model = build_model(cfg).to(device)
    wd = float(cfg.train.weight_decay)
    scope = str(cfg.train.get("weight_decay_scope", "all"))
    if scope == "conv":
        # TF recipes usually regularise only the conv kernels; BN scale/shift and
        # the classifier are left alone.  Keep every parameter in one Adam, just
        # with two weight-decay rates.
        decay, plain = [], []
        for name, p in model.named_parameters():
            if not p.requires_grad:
                continue
            is_kernel = name.startswith("convs.") and name.endswith(".weight")
            (decay if is_kernel else plain).append(p)
        groups = [{"params": decay, "weight_decay": wd},
                  {"params": plain, "weight_decay": 0.0}]
    else:
        groups = [{"params": [p for p in model.parameters() if p.requires_grad],
                   "weight_decay": wd}]
    optim = torch.optim.Adam(groups, lr=float(cfg.train.lr))

    total_epochs = int(cfg.train.epochs)
    sched_name = str(cfg.train.get("scheduler", "none"))

    start_epoch = 1
    rows: List[Dict] = []
    if resume_from and os.path.isfile(resume_from):
        blob = torch.load(resume_from, map_location="cpu", weights_only=False)
        if blob.get("protocol") != "development_v1":
            raise ValueError("Cannot resume historical test-selected or unsplit checkpoints")
        model.load_state_dict(blob["model"])
        if "optim" in blob and blob.get("scheduler") == sched_name:
            try:
                optim.load_state_dict(blob["optim"])
            except Exception:  # parameter groups changed -> start optimiser fresh
                pass
        if "rng" in blob:
            try:
                torch.set_rng_state(blob["rng"])
            except Exception:  # different device / torch version
                pass
        start_epoch = int(blob.get("epoch", 0)) + 1
        log_path = os.path.join(metrics_dir, f"train_log_{tag}.csv")
        if "history" in blob:
            rows = blob["history"]
        elif os.path.isfile(log_path):
            for r in csv.DictReader(open(log_path, "r", encoding="utf-8")):
                rows.append(dict(epoch=int(r["epoch"]),
                                 train_loss=float(r["train_loss"]),
                                 train_acc=float(r["train_acc"]),
                                 val_acc=float(r["val_acc"]),
                                 lr=float(r.get("lr", cfg.train.lr))))
        print(f"[train] resumed {resume_from} at epoch {start_epoch}", flush=True)

    # the schedule only covers the epochs that are actually still to be run
    remaining = max(1, total_epochs - start_epoch + 1)
    scheduler = None
    if sched_name == "cosine":
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optim, T_max=remaining, eta_min=float(cfg.train.get("lr_final", 1e-6)))
    elif sched_name == "step":
        step = int(cfg.train.get("lr_step", max(1, remaining // 3)))
        scheduler = torch.optim.lr_scheduler.StepLR(
            optim, step_size=step, gamma=float(cfg.train.get("lr_gamma", 0.3)))

    snapshots = sorted({int(e) for e in cfg.train.snapshot_epochs} | {total_epochs})
    t_start = time.time()
    print(f"[train] {tag}: {model.n_parameters()/1e6:.2f}M params, "
          f"{len(train_loader.dataset)} train / {len(val_loader.dataset)} validation images, "
          f"device={device}, epochs={total_epochs}, scheduler={sched_name}", flush=True)

    # ---- D7d: optional decorrelation regulariser -------------------------- #
    # Off by default (lambda = 0 skips the whole block, so a reproduction run is
    # bit-identical).  With lambda > 0 every step costs a second forward pass, and
    # that forward's batch-norm update is rolled back -- otherwise the extra pass
    # would silently change the BN statistics and confound the comparison.
    dcfg = cfg.train.get("decorr", {}) or {}
    lam = float(dcfg.get("lambda", 0.0) or 0.0)
    d_mode = str(dcfg.get("mode", "offdiag"))
    d_target = float(dcfg.get("target", 0.0) or 0.0)
    d_layer = str(dcfg.get("layer", "L6"))
    # "all" penalises every layer: constraining only the last one leaves the
    # upstream covariance free, which is one of the candidate explanations for
    # why the first D7d attempt failed.  An unknown name used to fall back to L6
    # *silently*, so a typo trained something else than the log line claimed.
    if d_layer == "all":
        d_layers = list(LAYER_NAMES)
    elif d_layer in LAYER_NAMES:
        d_layers = [d_layer]
    else:
        raise SystemExit(
            f"train.decorr.layer = {d_layer!r} is not a layer.  Use one of "
            f"{', '.join(LAYER_NAMES)} or 'all'.")
    indices = [int(name[1:]) - 1 for name in d_layers]
    _decorr_warned = False
    if lam > 0:
        print(f"[train] decorr lambda={lam:g} mode={d_mode} (target {d_target:g}) "
              f"on {'+'.join(d_layers)}", flush=True)

    best_acc = max([r["val_acc"] for r in rows], default=0.0)
    for epoch in range(start_epoch, total_epochs + 1):
        model.train()
        model.set_mc(False)
        running, seen, correct = 0.0, 0, 0
        d_stat = float("nan")
        loader = build_loader(cfg, train=True, shuffle=True, epoch=epoch,
                              dataset=train_ds)
        pbar = tqdm(loader, desc=f"epoch {epoch:3d}", leave=False, ncols=88, disable=None)
        for x, y in pbar:
            x = x.to(device, non_blocking=(torch.device(device).type == "cuda"))
            if bool(cfg.data.get("gpu_augment", False)):
                x = augment_batch(x, fill=float(cfg.data.get("fill", 0.5)))
            x = normalize(x)
            y = y.to(device, non_blocking=(torch.device(device).type == "cuda"))
            if lam > 0:
                logits, a1 = model(x, capture=True)
                _bn_tracking(model, False)
                try:
                    _, a2 = model(x, capture=True)
                finally:
                    _bn_tracking(model, True)
                vals = [_decorr_stats(a1[i], a2[i], y, d_mode) for i in indices]
                vals = [v for v in vals if torch.isfinite(v)]
                if not vals:                     # e.g. every layer before its own dropout
                    stat = torch.zeros((), device=x.device)
                else:
                    stat = torch.stack(vals).mean()
                d_stat = float(stat.detach())
                # A penalty that is silently zero trains nothing.  That is exactly
                # how both D7d runs became no-ops: the statistic was 1e-13 because
                # an absolute epsilon swallowed the denominator.  Shout once.
                if epoch == 1 and abs(d_stat) < 1e-4 and not _decorr_warned:
                    print("[train] !! decorr statistic is ~0 (%.2e). The penalty is inert; "
                          "check _decorr_stats scale handling before trusting this run."
                          % d_stat, flush=True)
                    _decorr_warned = True
                ce = F.cross_entropy(logits, y)
                loss = ce + lam * (stat - d_target) ** 2
            else:
                logits = model(x)
                ce = F.cross_entropy(logits, y)
                loss = ce
            optim.zero_grad(set_to_none=True)
            loss.backward()
            optim.step()
            running += float(ce.detach()) * y.numel()   # log the CE only
            seen += int(y.numel())
            correct += int((logits.argmax(1) == y).sum())
            pbar.set_postfix(loss=f"{running/max(seen,1):.3f}")
        train_loss, train_acc = running / max(seen, 1), correct / max(seen, 1)
        val_acc = _evaluate(model, val_loader, device)
        if val_acc > best_acc or (epoch == 1 and start_epoch == 1):
            torch.save(dict(model=model.state_dict(), epoch=epoch,
                            config=cfg.to_dict(), tag=tag, val_acc=val_acc),
                       os.path.join(out_root, "best_val.pt"))
        best_acc = max(best_acc, val_acc)
        cur_lr = float(optim.param_groups[0]["lr"])
        # The decorr statistic has to reach the CSV, not just the progress line:
        # without it there is no way to tell from the artefacts whether the
        # penalty ever did anything (that is exactly how D7d was misread once).
        rows.append(dict(epoch=epoch, train_loss=train_loss,
                         train_acc=train_acc, val_acc=val_acc, lr=cur_lr,
                         **({"decorr": d_stat} if lam > 0 else {})))
        dmsg = f" | decorr {d_stat:+.3f}" if lam > 0 else ""
        # Per-epoch wall clock: without it every cost estimate in the docs is a
        # guess, and a 3-variant sweep cannot be scheduled (measured twice now).
        el = time.time() - t_start
        eta = el / epoch * (total_epochs - epoch)
        print(f"  epoch {epoch:3d} | loss {train_loss:.4f} | train {train_acc:.4f} "
              f"| val {val_acc:.4f} | lr {cur_lr:.2e}{dmsg}"
              f" | {el / epoch:5.1f}s/ep  eta {eta / 60:5.1f}min", flush=True)
        if scheduler is not None:
            scheduler.step()

        if epoch in snapshots:
            torch.save(dict(model=model.state_dict(), epoch=epoch,
                            config=cfg.to_dict(), tag=tag),
                       os.path.join(out_root, f"epoch_{epoch:03d}.pt"))
        torch.save(dict(model=model.state_dict(), epoch=epoch,
                        config=cfg.to_dict(), tag=tag,
                        optim=optim.state_dict(), scheduler=sched_name,
                        rng=torch.get_rng_state(), protocol="development_v1", history=rows),
                   os.path.join(out_root, "last.pt"))

    csv_path = os.path.join(metrics_dir, f"train_log_{tag}.csv")
    fields = ["epoch", "train_loss", "train_acc", "val_acc", "lr"]
    if lam > 0:
        fields.append("decorr")        # D7d: was printed but never written before
    with open(csv_path, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fields,
                                extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)

    summary = dict(tag=tag, seed=seed, epochs=int(cfg.train.epochs),
                   final_val_acc=rows[-1]["val_acc"], best_val_acc=best_acc,
                   n_parameters=model.n_parameters(),
                   decorr=(dict(lambda_=lam, mode=d_mode, target=d_target,
                                layer=d_layer) if lam > 0 else None),
                   snapshots=snapshots, device=str(device))
    save_json(summary, os.path.join(metrics_dir, f"train_summary_{tag}.json"))
    return summary
