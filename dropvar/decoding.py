"""Stage 3 - does the dropout-induced correlation hurt decoding? (Figs. 5-6)

Two experiments from Results 2.4:

Fig. 5  an SVM is stacked on the layer-6 centre neurons; its input is either the
        correlated activation or the same activation with the trial index
        permuted independently for every neuron ("shuffled").

Fig. 6  four ways of using the dropout layers at test time:
        (1) unshuffled trial accuracy, (2) shuffled trial accuracy,
        (3) Monte-Carlo dropout (mean of the trial-wise predictions),
        (4) classic dropout (no dropout at test time; under the inverted
            convention used for training no rescaling is needed -- the paper
            writes `x * 0.5` because its own training used the non-inverted one).
"""
from __future__ import annotations

import copy
import csv
import os
from typing import Dict, List, Tuple

import numpy as np
import torch
from tqdm import tqdm

from .analysis import layer_specs
from .data import (CIFAR10Pickle, build_loader, normalize, test_images)
from .information import confusion_matrix, decoder_mi
from .model import SixLayerCNN
from .stages import load_model, resolve_ckpt
from .utils import ensure_dir, pick_device, save_json, set_seed

try:
    from sklearn.linear_model import SGDClassifier
    from sklearn.svm import LinearSVC
except Exception:  # pragma: no cover
    LinearSVC = None


# --------------------------------------------------------------------------- #
# feature extraction
# --------------------------------------------------------------------------- #
@torch.no_grad()
def l6_center_features(model: SixLayerCNN, images: torch.Tensor, n_trials: int,
                       device: torch.device, batch: int = 1024,
                       desc: str = "features") -> np.ndarray:
    """(n_images, n_trials, 256) post-ReLU layer-6 centre-neuron activations."""
    model.eval()
    specs = layer_specs(model, device)
    model.set_mc(True)                       # after layer_specs, which resets MC
    spec = specs[5]
    ch = torch.as_tensor(spec["ch"][::4], device=device)
    yy = torch.as_tensor(spec["y"][::4], device=device)
    xx = torch.as_tensor(spec["x"][::4], device=device)
    n, n_ch = len(images), len(ch)
    out = np.empty((n, n_trials, n_ch), dtype=np.float32)
    per = max(1, batch // n_trials)
    for start in range(0, n, per):
        stop = min(start + per, n)
        x = images[start:stop].to(device)
        x = x.unsqueeze(1).expand(-1, n_trials, -1, -1, -1).reshape(-1, *x.shape[1:])
        acts = model.forward_stages(x)[5]
        feats = acts[:, ch, yy, xx].float().cpu().numpy()      # (b*T, 256)
        out[start:stop] = feats.reshape(stop - start, n_trials, n_ch)
        if stop % (per * 20) == 0 or stop == n:
            tqdm.write(f"  {desc}: {stop}/{n} images")
    model.set_mc(False)
    return out


def _shuffle_features(feats: np.ndarray, seed: int) -> np.ndarray:
    """Permute trial indices independently for every (image, neuron).

    `feats` is (n_images, n_trials, n_neurons); the trial axis (1) is permuted
    separately for each image/neuron pair, which preserves every neuron's
    marginal response distribution while destroying the trial-by-trial
    correlation between neurons.
    """
    rng = np.random.default_rng(seed)
    n, t, c = feats.shape
    out = np.empty_like(feats)
    step = 1000
    for s in range(0, n, step):
        e = min(s + step, n)
        idx = np.argsort(rng.random((e - s, t, c)), axis=1)
        out[s:e] = np.take_along_axis(feats[s:e], idx, axis=1)
    return out


# --------------------------------------------------------------------------- #
@torch.no_grad()
def recalibrate_bn(model: SixLayerCNN, cfg, device: torch.device,
                   n_batches: int = 24, batch: int = 100) -> SixLayerCNN:
    """Re-estimate the batch-norm running statistics with dropout switched off.

    The deterministic ("classic") forward pass and the stochastic trials then
    share the same normalisation, which removes the mean-field bias of the
    classic prediction (see README).  Only used for the optional
    `decoding.classic_mode: bn_recal` comparison.
    """
    from torch import nn as _nn

    ds = CIFAR10Pickle(cfg.data.root, train=True, transform=None)
    idx = np.random.default_rng(0).choice(len(ds), size=min(len(ds), n_batches * batch),
                                          replace=False)
    x = normalize(torch.from_numpy(ds.data[idx]).float().div(255.0))
    model.eval()
    model.set_mc(False)
    for mod in model.modules():
        if isinstance(mod, _nn.BatchNorm2d):
            mod.reset_running_stats()
            mod.momentum = None          # cumulative average over the batches
            mod.train()
    for s in range(0, len(x), batch):
        model(x[s:s + batch].to(device))
    model.eval()
    model.set_mc(False)
    return model


# --------------------------------------------------------------------------- #
# metrics
# --------------------------------------------------------------------------- #
def dprime(probs: np.ndarray, y_true: np.ndarray, n_classes: int = 10) -> float:
    """One-versus-all discriminability, averaged over classes (Methods 4.5)."""
    vals = []
    for c in range(n_classes):
        p = probs[:, c]
        m = y_true == c
        if m.sum() < 2 or (~m).sum() < 2:
            continue
        mu_i, mu_o = p[m].mean(), p[~m].mean()
        var_i, var_o = p[m].var(), p[~m].var()
        vals.append((mu_i - mu_o) / np.sqrt(max((var_i + var_o) / 2.0, 1e-12)))
    return float(np.mean(vals)) if vals else np.nan


def dprime_2afc(feats: np.ndarray, labels: np.ndarray,
                n_classes: int = 10) -> Tuple[float, float]:
    """Classic two-alternative forced-choice d', between class pairs.

    ``feats`` is ``[n_images, n_trials, n_units]``.  For a pair (i, j) every
    trial is projected onto the mean-difference direction and

        d' = (m_i - m_j) / sqrt(0.5 (s_i^2 + s_j^2)),

    which is the quantity `I = 1/2 log2(1 + d'^2/4)` is exact for.  The
    one-vs-all `dprime()` above is *not* that quantity, so it cannot be turned
    into bits; this one can.

    Returns ``(mean over adjacent pairs, mean over all pairs)``.  Adjacent pairs
    are the hardest and the most comparable across layers; the all-pair mean is
    the usual summary.  Both are reported because the paper's Fig. 5 averages
    over the whole confusion matrix, not just neighbours.
    """
    y = np.asarray(labels).astype(int)
    feats = np.asarray(feats, dtype=float)
    per_class: Dict[int, np.ndarray] = {}
    for k in range(int(n_classes)):
        m = y == k
        if m.sum():
            per_class[k] = feats[m].reshape(-1, feats.shape[-1])

    def pair_dp(i: int, j: int) -> float:
        Ti, Tj = per_class.get(i), per_class.get(j)
        if Ti is None or Tj is None or len(Ti) < 2 or len(Tj) < 2:
            return np.nan
        w = Ti.mean(0) - Tj.mean(0)
        nw = float(np.linalg.norm(w))
        if nw < 1e-12:
            return np.nan
        pi, pj = Ti @ (w / nw), Tj @ (w / nw)
        den = max(0.5 * (pi.var() + pj.var()), 1e-12)
        return float((pi.mean() - pj.mean()) / np.sqrt(den))

    adj = [pair_dp(k, k + 1) for k in sorted(per_class) if k + 1 in per_class]
    allp = [pair_dp(i, j) for i in sorted(per_class) for j in sorted(per_class) if i < j]
    return (float(np.nanmean(adj)) if adj else float("nan"),
            float(np.nanmean(allp)) if allp else float("nan"))


def _softmax(z: np.ndarray) -> np.ndarray:
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def _fit_svm(x: np.ndarray, y: np.ndarray, cfg):
    backend = str(cfg.decoding.svm_backend)
    c = float(cfg.decoding.svm_c)
    if backend == "sgd" or LinearSVC is None:
        clf = SGDClassifier(loss="hinge", alpha=1.0 / (c * len(x)),
                            max_iter=15, tol=None, random_state=0)
    else:
        clf = LinearSVC(C=c, dual=False, max_iter=3000, tol=1e-3)
    clf.fit(x, y)
    return clf


def _avail_gb() -> float:
    """Free RAM in GB, or nan when the platform will not say.

    Used only to turn a would-be OOM kill into a sentence the user can act on:
    the kernel prints nothing but ``Killed``, while the fix (fewer trials or
    images) is one flag away.
    """
    try:
        with open("/proc/meminfo", "r", encoding="utf-8") as fh:
            for line in fh:
                if line.startswith("MemAvailable:"):
                    return float(line.split()[1]) / 1e6      # kB -> GB
    except OSError:
        pass
    try:
        import psutil                                    # optional, not required
        return float(psutil.virtual_memory().available) / 1e9
    except Exception:
        return float("nan")


# --------------------------------------------------------------------------- #
# Fig. 5 - SVM decoder
# --------------------------------------------------------------------------- #
def run_svm_experiment(cfg, tag: str = "seed0", device: torch.device | None = None,
                       ckpt: str | None = None) -> Dict:
    device = device or pick_device()
    set_seed(int(cfg.seed))
    dcfg = cfg.decoding
    path = resolve_ckpt(cfg, tag, ckpt)
    model, epoch = load_model(cfg, path, device)

    rng = np.random.default_rng(int(cfg.seed))
    train_ds = CIFAR10Pickle(cfg.data.root, train=True, transform=None)
    n_tr = min(int(dcfg.svm_train_images), len(train_ds))
    tr_idx = rng.choice(len(train_ds), size=n_tr, replace=False)
    tr_x = torch.from_numpy(train_ds.data[tr_idx]).float().div_(255.0)
    tr_y = torch.from_numpy(train_ds.labels[tr_idx])
    te_x, te_y = test_images(cfg, int(dcfg.svm_test_images))
    n_te = len(te_x)

    print(f"[svm] {tag}: epoch {epoch} ({os.path.basename(path)}), "
          f"{n_tr} train / {n_te} test images x {int(dcfg.svm_trials)} trials",
          flush=True)
    # Say how much RAM the four feature arrays will take *before* allocating them:
    # this stage is the one that gets OOM-killed, and the message is more useful
    # than a bare "Killed".
    gb = 4 * n_tr * int(dcfg.svm_trials) * 256 * 4 / 1e9
    print(f"[svm] feature arrays = 4 x {n_tr} x {int(dcfg.svm_trials)} x 256 "
          f"float32 ~= {gb:.1f} GB (plus the SVM's own copy).  If the box is "
          f"smaller, lower --svm-trials (100 is enough for d' and accuracy) or "
          f"--svm-train-images.", flush=True)
    # The kernel reports an OOM kill as a single "Killed", which is useless; fail
    # early with the arithmetic and the exact flag that fixes it instead.
    avail = _avail_gb()
    if np.isfinite(avail) and gb > 0.7 * avail and not os.environ.get("DECODING_IGNORE_MEM"):
        t_fit = max(10, int(int(dcfg.svm_trials) * 0.6 * avail / max(gb, 1e-9) // 10 * 10))
        raise SystemExit(
            f"[svm] refusing to start: the feature arrays need ~{gb:.1f} GB but only "
            f"{avail:.1f} GB is available.\n"
            f"      Lower the size, e.g.\n"
            f"        --svm-trials {t_fit} --svm-train-images 8000 --svm-test-images 8000\n"
            f"      (try exactly that first: 100 trials x 8000 images is ~3.3 GB and is\n"
            f"      enough for accuracy, d' and the confusion-matrix MI).\n"
            f"      Set DECODING_IGNORE_MEM=1 to run anyway.")

    f_tr = l6_center_features(model, normalize(tr_x), int(dcfg.svm_trials), device,
                              desc="train features")
    f_te = l6_center_features(model, te_x, int(dcfg.svm_trials), device,
                              desc="test features")
    s_tr = _shuffle_features(f_tr, int(cfg.seed) + 11)
    s_te = _shuffle_features(f_te, int(cfg.seed) + 12)

    def flatten(f):
        n, t, c = f.shape
        return f.reshape(n * t, c)

    x_tr, x_te = flatten(f_tr), flatten(f_te)
    xs_tr, xs_te = flatten(s_tr), flatten(s_te)
    y_tr = np.repeat(tr_y.numpy(), int(dcfg.svm_trials))
    y_te = np.repeat(te_y.numpy(), int(dcfg.svm_trials))

    # Standardise **in place**: x_tr/x_te are views of f_tr/f_te, so the obvious
    # ``(x - mu) / sd`` allocates four more full copies.  At 10k images x 300
    # trials x 256 channels that is 3 GB per copy, i.e. +12 GB on top of the
    # feature arrays themselves, which is what gets this stage OOM-killed.
    mu, sd = x_tr.mean(0), x_tr.std(0) + 1e-6
    for arr in (x_tr, x_te, xs_tr, xs_te):
        arr -= mu
        arr /= sd

    max_rows = int(dcfg.svm_max_rows)
    rows = []
    n_neurons_list = [int(v) for v in dcfg.svm_neurons]
    n_ch = x_tr.shape[1]
    n_classes = int(max(int(tr_y.max()), int(te_y.max()))) + 1
    cross = bool(dcfg.get("cross_eval", False))
    if cross:
        print("[svm] cross_eval on: every subset is also tested under the *other* "
              "noise condition (train-on-shuffled -> test-on-correlated, and back)",
              flush=True)
    for n_neurons in n_neurons_list:
        for subset in range(int(dcfg.svm_subsets)):
            cols = rng.choice(n_ch, size=min(n_neurons, n_ch), replace=False)
            for cond, a, b, other in (("correlated", x_tr, x_te, xs_te),
                                      ("shuffled", xs_tr, xs_te, x_te)):
                xtr, xte = a[:, cols], b[:, cols]
                if len(xtr) > max_rows:
                    sel = rng.choice(len(xtr), size=max_rows, replace=False)
                    xtr_fit, ytr_fit = xtr[sel], y_tr[sel]
                else:
                    xtr_fit, ytr_fit = xtr, y_tr
                clf = _fit_svm(xtr_fit, ytr_fit, cfg)
                pred = clf.predict(xte)
                prob = _softmax(clf.decision_function(xte))
                cm = confusion_matrix(y_te, pred, n_classes)
                # d' converges long before 300 trials, while the slice below is a
                # dense copy that dprime_2afc then upcasts to float64 -- at 10k
                # images x 300 trials x 250 units that alone is ~9 GB.
                n_dp = min(int(dcfg.svm_trials),
                           int(dcfg.get("svm_dp_trials", 100)))
                feats_te = b.reshape(n_te, int(dcfg.svm_trials), -1)[:, :n_dp, :][:, :, cols]
                dp_adj, dp_all = dprime_2afc(feats_te, te_y.numpy(), n_classes)
                i_dec = decoder_mi(cm)
                i_null = decoder_mi(confusion_matrix(rng.permutation(y_te), pred,
                                                     n_classes))
                row = dict(n_neurons=int(len(cols)), subset=subset, condition=cond,
                           accuracy=float((pred == y_te).mean()),
                           dprime=dprime(prob, y_te),
                           dprime_2afc_adj=dp_adj,
                           dprime_2afc_all=dp_all,
                           I_dec=i_dec,
                           I_dec_null=i_null,
                           # the plug-in confusion estimate is biased upwards when
                           # there are few samples per cell; the permutation null
                           # is that bias, so subtract it before quoting bits
                           I_dec_corrected=i_dec - i_null)
                if cross:
                    pc = clf.predict(other[:, cols])
                    row.update(accuracy_cross=float((pc == y_te).mean()),
                               dprime_cross=dprime(
                                   _softmax(clf.decision_function(other[:, cols])), y_te),
                               I_dec_cross=decoder_mi(confusion_matrix(y_te, pc, n_classes)))
                rows.append(row)
                extra = (f" I={row['I_dec']:.2f}bit"
                         + (f" cross={row['accuracy_cross']:.4f}" if cross else ""))
                print(f"  n={len(cols):3d} subset={subset} {cond:10s} "
                      f"acc={rows[-1]['accuracy']:.4f} d'={rows[-1]['dprime']:.3f}"
                      f"{extra}", flush=True)

    metrics_dir = ensure_dir(os.path.join(cfg.output.dir, "metrics"))
    path = os.path.join(metrics_dir, f"fig5_svm_{tag}.csv")
    with open(path, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    save_json(dict(tag=tag, epoch=epoch, rows=rows),
              os.path.join(metrics_dir, f"fig5_svm_{tag}.json"))
    print(f"[svm] wrote {path}", flush=True)
    return dict(rows=rows)


# --------------------------------------------------------------------------- #
# Fig. 6 - four ways of using dropout
# --------------------------------------------------------------------------- #
@torch.no_grad()
def run_usage_experiment(cfg, tag: str = "seed0", device: torch.device | None = None,
                         ckpt: str | None = None) -> Dict:
    device = device or pick_device()
    set_seed(int(cfg.seed))
    dcfg = cfg.decoding
    path = resolve_ckpt(cfg, tag, ckpt)
    model, epoch = load_model(cfg, path, device)
    images, labels = test_images(cfg, int(dcfg.fig6_images))
    trials = sorted({int(t) for t in dcfg.fig6_trials})
    t_max = max(trials)
    n_img = len(images)
    print(f"[usage] {tag}: epoch {epoch} ({os.path.basename(path)}), "
          f"{n_img} images, trials={trials}", flush=True)

    usages = ["unshuffled", "shuffled", "mc", "classic"]
    correct = np.zeros((n_img, len(trials), len(usages)), dtype=np.int32)

    # classic dropout: a single deterministic forward pass per image
    classic_model = model
    if str(dcfg.get("classic_mode", "eval")) == "bn_recal":
        classic_model = recalibrate_bn(copy.deepcopy(model).to(device), cfg, device)
    classic_model.set_mc(False)
    classic_model.set_test_scale(bool(dcfg.get("classic_scale", False)))
    chunks = []
    with torch.no_grad():
        for s in range(0, n_img, 256):
            chunks.append(classic_model(images[s:s + 256].to(device)).argmax(1).cpu().numpy())
    logits_classic = np.concatenate(chunks)

    model.set_mc(True)
    gen = torch.Generator(device=device)
    for i in tqdm(range(n_img), desc="usage", ncols=88, disable=None):
        img = images[i]
        x = img.to(device).unsqueeze(0).expand(t_max, -1, -1, -1)
        a6 = model.forward_stages(x)[5]            # (T, 256, 8, 8) post-ReLU
        c, h, w = a6.shape[1:]
        for ti, t in enumerate(trials):
            # one independent permutation of the *same* t trials for every unit,
            # so that t=1 gives an identical (unshuffled) prediction
            gen.manual_seed(int(cfg.seed) * 100003 + i * 7 + ti)
            perm = torch.argsort(torch.rand(c * h * w, t, generator=gen,
                                            device=device), dim=1)
            flat = a6[:t].reshape(t, -1).t()       # (U, t)
            a6_sh = torch.gather(flat, 1, perm).t().reshape(t, c, h, w)
            log_u = model.head(a6[:t])
            log_s = model.head(a6_sh)
            pred_u = log_u.argmax(1).cpu().numpy()
            pred_s = log_s.argmax(1).cpu().numpy()
            mc = _softmax(log_u.float().cpu().numpy()).mean(axis=0).argmax()
            y = int(labels[i])
            correct[i, ti, 0] = int((pred_u == y).sum())
            correct[i, ti, 1] = int((pred_s == y).sum())
            correct[i, ti, 2] = int(mc == y)
            correct[i, ti, 3] = int(logits_classic[i] == y)

    metrics_dir = ensure_dir(os.path.join(cfg.output.dir, "metrics"))
    np.savez_compressed(os.path.join(metrics_dir, f"fig6_usage_{tag}.npz"),
                        correct=correct, trials=np.asarray(trials, np.int32),
                        usages=np.asarray(usages), n_trials=np.asarray([t_max]),
                        labels=labels.numpy())
    rows = []
    for ti, t in enumerate(trials):
        for ui, u in enumerate(usages):
            rows.append(dict(tag=tag, epoch=epoch, n_trials=t, usage=u,
                             accuracy=float(correct[:, ti, ui].sum() / (n_img * t
                                                                       if ui in (0, 1) else n_img))))
    path = os.path.join(metrics_dir, f"fig6_usage_{tag}.csv")
    with open(path, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    for r in rows:
        if r["n_trials"] in (1, trials[-1]):
            print(f"  T={r['n_trials']:4d} {r['usage']:10s} acc={r['accuracy']:.4f}", flush=True)
    print(f"[usage] wrote {path}", flush=True)
    return dict(rows=rows)
