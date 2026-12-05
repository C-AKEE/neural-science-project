"""Trial-by-trial variability analysis (Results 2.1-2.4, Figs. 2-4 and S1/S4/S6).

Everything in this module follows the definitions of the paper:

* population  : centre neuron + the three neurons to its right in every feature
                map of layers L2..L6 (layer 1 is deterministic, no dropout
                precedes it).
* noise corr. : Pearson correlation across trials, per image, then averaged
                over the first 100 test images.  Neurons silent in more than
                90% of the trials are excluded for that image.
* dimensionality : factor analysis (10 factors) of the correlation matrix; the
                shared covariance is W W^T, its normalised eigenspectrum gives
                the percentage of variance of each mode.
* alignment   : correlation between the eigenvalues of C1 and the projection of
                C2 onto the eigenvectors of C1, symmetrised over the two
                directions (Wang & Ponce, 2021).
"""
from __future__ import annotations

import os
import warnings
from typing import Dict, List, Sequence, Tuple

import numpy as np
import torch
from scipy import stats as st
from sklearn.decomposition import FactorAnalysis
from sklearn.exceptions import ConvergenceWarning
from tqdm import tqdm

from .data import test_images
from .model import ANALYSIS_LAYERS, SixLayerCNN, build_model
from .utils import ensure_dir, pick_device, set_seed

LAYER_IDS = [1, 2, 3, 4, 5]          # 0-based: L2..L6 (L1 has no variability)
LAYER_NAMES = ANALYSIS_LAYERS
N_OFFSET = 3                         # centre + 3 neurons to the right


# --------------------------------------------------------------------------- #
# population definition
# --------------------------------------------------------------------------- #
def layer_specs(model: SixLayerCNN, device: torch.device) -> List[Dict]:
    """Spatial layout of every layer and the flat indices of the population."""
    prev_mc = model.mc_active
    model.eval()
    model.set_mc(False)
    with torch.no_grad():
        _, acts = model(torch.zeros(1, 3, model.input_size, model.input_size,
                                    device=device), capture=True)
    model.set_mc(prev_mc)          # never leave the model in a different MC state
    specs = []
    for a in acts:
        _, c, h, w = a.shape
        cy, cx = h // 2, w // 2
        xs = [cx + k for k in range(N_OFFSET + 1)]
        ch = np.repeat(np.arange(c), len(xs))
        xs_full = np.tile(np.array(xs), c)
        yy = np.full_like(ch, cy)
        specs.append(dict(C=c, H=h, W=w, cy=cy, cx=cx, xs=xs,
                          ch=ch, y=yy, x=xs_full, n=c * len(xs)))
    return specs


def _pair_arrays(n_ch: int) -> Dict[str, np.ndarray]:
    """Neuron-pair definitions inside one layer's population."""
    idx = lambda c, j: 4 * c + j  # noqa: E731  (channel c, offset j)
    cs = np.arange(n_ch)

    def make(pairs_i, pairs_j):
        return np.asarray(pairs_i, dtype=np.int64), np.asarray(pairs_j, dtype=np.int64)

    between = make([idx(c, 0) for c in cs for c2 in cs if c2 > c],
                   [idx(c2, 0) for c in cs for c2 in cs if c2 > c])
    conds = {"between": between}
    for d in (1, 2, 3):
        pi, pj = [], []
        for c in cs:
            for j in range(N_OFFSET + 1 - d):
                pi.append(idx(c, j))
                pj.append(idx(c, j + d))
        conds[f"d{d}"] = make(pi, pj)
    return conds


# --------------------------------------------------------------------------- #
# basic estimators
# --------------------------------------------------------------------------- #
def corr_matrix(a: np.ndarray, active: np.ndarray | None = None,
                min_std: float = 1e-7) -> Tuple[np.ndarray, np.ndarray]:
    """Pearson correlation over trials (rows).  Silent neurons -> NaN."""
    t, n = a.shape
    mu = a.mean(axis=0)
    sd = a.std(axis=0)
    live = sd > min_std
    if active is not None:
        live &= active
    out = np.full((n, n), np.nan, dtype=np.float32)
    if live.sum() < 2:
        return out, live
    z = (a[:, live] - mu[live]) / sd[live]
    c = (z.T @ z) / t
    np.clip(c, -1.0, 1.0, out=c)
    np.fill_diagonal(c, 1.0)
    out[np.ix_(live, live)] = c
    return out, live


def eig_desc(c: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    w, v = np.linalg.eigh(c.astype(np.float64))
    return w[::-1], v[:, ::-1]


def shared_cov_from_fa(z: np.ndarray, n_components: int, seed: int = 0):
    """Factor analysis of the (z-scored) responses -> shared covariance W W^T."""
    with warnings.catch_warnings():
        warnings.simplefilter("error", ConvergenceWarning)
        fa = FactorAnalysis(n_components=n_components, max_iter=300, tol=1e-2,
                            svd_method="randomized", random_state=seed)
        fa.fit(z)
    w = fa.components_.T                       # (n_neurons, n_components)
    return w @ w.T, w


def _pad_modes(u1: np.ndarray, idx1: np.ndarray, idx2: np.ndarray,
               n2: int, n_modes: int) -> np.ndarray:
    """Re-express eigenvectors of C1 in the (larger) neuron space of C2."""
    pos = {int(nid): i for i, nid in enumerate(idx1)}
    rows = np.array([pos.get(int(nid), -1) for nid in idx2], dtype=np.int64)
    padded = np.zeros((n2, n_modes), dtype=np.float64)
    valid = rows >= 0
    if valid.any():
        padded[valid] = u1[rows[valid], :n_modes]
    return padded


def directional_alignment(c1: np.ndarray, idx1: np.ndarray,
                          c2: np.ndarray, idx2: np.ndarray,
                          n_modes: int = 100) -> float:
    lam1, u1 = eig_desc(c1)
    k = int(min(n_modes, len(lam1)))
    u = _pad_modes(u1, idx1, idx2, len(idx2), k)
    proj = np.einsum("ik,ik->k", u, c2.astype(np.float64) @ u)
    if np.std(proj) < 1e-12 or np.std(lam1[:k]) < 1e-12:
        return np.nan
    return float(np.corrcoef(lam1[:k], proj)[0, 1])


def alignment_cached(eig1: Tuple[np.ndarray, np.ndarray], idx1: np.ndarray,
                     c1: np.ndarray,
                     eig2: Tuple[np.ndarray, np.ndarray], idx2: np.ndarray,
                     c2: np.ndarray, n_modes: int = 100) -> float:
    """Symmetric alignment using pre-computed eigendecompositions.

    Identical to `alignment` but avoids recomputing the eigendecomposition of
    the same covariance matrix for every pair it takes part in.
    """
    a12 = _directional_from_eig(eig1[0], eig1[1], idx1, c2, idx2, n_modes)
    a21 = _directional_from_eig(eig2[0], eig2[1], idx2, c1, idx1, n_modes)
    if not np.isfinite(a12) or not np.isfinite(a21):
        return np.nan
    return float((a12 + a21) / 2.0)


def _directional_from_eig(lam1: np.ndarray, u1: np.ndarray, idx1: np.ndarray,
                          c2: np.ndarray, idx2: np.ndarray, n_modes: int) -> float:
    # n_modes <= 0 means "use the full eigenspectrum", which is the literal
    # definition of the metric (the truncation is only a speed knob).
    k = len(lam1) if n_modes is None or n_modes <= 0 else int(min(n_modes, len(lam1)))
    u = _pad_modes(u1, idx1, idx2, len(idx2), k)
    proj = np.einsum("ik,ik->k", u, c2.astype(np.float64) @ u)
    if np.std(proj) < 1e-12 or np.std(lam1[:k]) < 1e-12:
        return np.nan
    return float(np.corrcoef(lam1[:k], proj)[0, 1])


def alignment(c1, idx1, c2, idx2, n_modes: int = 100) -> float:
    """Symmetric covariance-alignment measure in [-1, 1] (Methods 4.4)."""
    return alignment_cached(eig_desc(c1), idx1, c1, eig_desc(c2), idx2, c2, n_modes)


# --------------------------------------------------------------------------- #
# trial sampling
# --------------------------------------------------------------------------- #
@torch.no_grad()
def trial_activations(model: SixLayerCNN, img: torch.Tensor, specs, n_trials: int,
                      chunk: int, device: torch.device) -> List[np.ndarray]:
    """(n_trials x n_population) post-ReLU activations of one image."""
    outs: List[List[np.ndarray]] = [[] for _ in specs]
    for start in range(0, n_trials, chunk):
        b = min(chunk, n_trials - start)
        x = img.to(device, non_blocking=(torch.device(device).type == "cuda")).unsqueeze(0).expand(b, -1, -1, -1)
        _, acts = model(x, capture=True)
        for li, a in enumerate(acts):
            spec = specs[li]
            sel = a[:, torch.as_tensor(spec["ch"], device=device),
                    torch.as_tensor(spec["y"], device=device),
                    torch.as_tensor(spec["x"], device=device)]
            outs[li].append(sel.float().cpu().numpy())
    return [np.concatenate(o, axis=0) for o in outs]


def _geo_mean(chunks) -> float:
    """Geometric mean over the pooled positive values (Fig S1 convention)."""
    vals = [v for v in chunks if len(v)]
    if not vals:
        return float("nan")
    pool = np.concatenate(vals)
    return float(np.exp(np.log(pool).mean()))


# --------------------------------------------------------------------------- #
# main pass
# --------------------------------------------------------------------------- #
def analyse_population(model: SixLayerCNN, images: torch.Tensor, device: torch.device,
                       n_trials: int, chunk: int, silent_frac: float,
                       fa_components: int, n_align: int, align_pairs: int,
                       align_modes: int, hist_max_pairs: int, seed: int = 0,
                       desc: str = "trials") -> Dict:
    """Run Monte-Carlo trials for every image and collect all variability stats."""
    specs = layer_specs(model, device)
    rng = np.random.default_rng(seed)
    model.eval()
    model.set_mc(True)                       # <- dropout stays active at test time

    n_img = len(images)
    acc = []
    for li in LAYER_IDS:
        n = specs[li]["n"]
        iu, ju = np.triu_indices(n, 1)
        conds = _pair_arrays(specs[li]["C"])
        acc.append(dict(
            n=n, iu=iu, ju=ju, conds=conds,
            pair_sum=np.zeros(len(iu), dtype=np.float64),
            pair_cnt=np.zeros(len(iu), dtype=np.int32),
            resid_sum=np.zeros(len(iu), dtype=np.float64),
            resid_cnt=np.zeros(len(iu), dtype=np.int32),
            cond_sum={k: np.zeros(len(v[0])) for k, v in conds.items()},
            cond_cnt={k: np.zeros(len(v[0]), dtype=np.int32) for k, v in conds.items()},
            per_image_mean=[], per_image_resid=[], eig1=[], eigspec=[],
            fano=[], centroids=[], covs=[], cov_idx=[], fa_fail=0,
        ))

    for i in tqdm(range(n_img), desc=desc, ncols=88, disable=None):
        acts = trial_activations(model, images[i], specs, n_trials, chunk, device)
        for slot, li in enumerate(LAYER_IDS):
            a = acts[li]
            st_ = acc[slot]
            n = st_["n"]
            if a.shape[1] != n:            # pragma: no cover - shape guard
                raise RuntimeError("population size mismatch")
            # "silent" = inactive in more than 90% of the trials (Methods 4.2)
            dead = (a <= 0.0).mean(axis=0) > silent_frac
            c, live = corr_matrix(a, active=~dead)
            vals = c[st_["iu"], st_["ju"]]
            ok = np.isfinite(vals)
            st_["pair_sum"][ok] += vals[ok]
            st_["pair_cnt"][ok] += 1
            if ok.any():
                st_["per_image_mean"].append(float(vals[ok].mean()))
            else:
                st_["per_image_mean"].append(np.nan)
            for name, (pi, pj) in st_["conds"].items():
                v = c[pi, pj]
                good = np.isfinite(v)
                st_["cond_sum"][name][good] += v[good]
                st_["cond_cnt"][name][good] += 1

            # --- Fano factor (Methods 4.2 / Fig S1) ---------------------------
            # Paper: "For each neuron and each image, a Fano factor is calculated
            # from 1000 trials.  Data points in the plot are the geometric means
            # of 100 images and all neurons."  Silent neurons (>90% inactive) are
            # excluded from *all* analyses, so they must be excluded here too:
            # including them depresses the geometric mean (measured: L6 0.63->0.74,
            # L4 0.86->0.93 on a 6-epoch check model).  We therefore store the
            # per-image values and take one geometric mean over images x neurons.
            mu = a.mean(axis=0)
            var = a.var(axis=0)
            keep = live & (mu > 1e-6)
            ff = var[keep] / mu[keep]
            st_["fano"].append(ff[np.isfinite(ff) & (ff > 0)])

            # --- centroid (for the signal covariance) ------------------------
            cent = np.full(n, np.nan, dtype=np.float32)
            cent[live] = a[:, live].mean(axis=0)
            st_["centroids"].append(cent)

            # --- factor analysis / dimensionality ----------------------------
            idx_live = np.where(live)[0]
            if len(idx_live) > fa_components + 2:
                z = a[:, idx_live]
                z = (z - z.mean(0)) / np.maximum(z.std(0), 1e-7)
                try:
                    shared, _ = shared_cov_from_fa(z, fa_components, seed=seed)
                    lam, vec = eig_desc(shared)
                    lam = np.clip(lam, 0, None)
                    props = lam / max(lam.sum(), 1e-12)
                    st_["eig1"].append(float(props[0]))
                    spec_k = np.zeros(fa_components)
                    spec_k[:min(len(props), fa_components)] = props[:fa_components]
                    st_["eigspec"].append(spec_k)
                    # Fig. 2E: subtract the rank-one shared mode in the
                    # correlation matrix's own (standardised) coordinates.
                    c_res = c.copy()
                    c_res[np.ix_(idx_live, idx_live)] -= lam[0] * np.outer(vec[:, 0], vec[:, 0])
                    rvals = c_res[st_["iu"], st_["ju"]]
                    rok = np.isfinite(rvals)
                    st_["resid_sum"][rok] += rvals[rok]
                    st_["resid_cnt"][rok] += 1
                    st_["per_image_resid"].append(float(rvals[rok].mean()) if rok.any() else np.nan)
                except Exception:
                    st_["fa_fail"] += 1
            # --- covariance kept for the alignment analysis -------------------
            if i < n_align:
                centered = a[:, idx_live] - a[:, idx_live].mean(0)
                st_["covs"].append(centered.T @ centered / (len(a) - 1))
                st_["cov_idx"].append(idx_live.copy())

    # ------------------------------------------------------------------ #
    # aggregate
    # ------------------------------------------------------------------ #
    out = dict(n_images=n_img, n_trials=n_trials)
    for slot, li in enumerate(LAYER_IDS):
        st_ = acc[slot]
        name = LAYER_NAMES[slot]
        cnt = st_["pair_cnt"]
        with np.errstate(invalid="ignore", divide="ignore"):
            mean_pairs = np.where(cnt > 0, st_["pair_sum"] / np.maximum(cnt, 1), np.nan)
        finite = np.isfinite(mean_pairs)
        vals = mean_pairs[finite]
        if len(vals) > hist_max_pairs:
            sel = rng.choice(len(vals), size=hist_max_pairs, replace=False)
            vals_hist = vals[sel]
        else:
            vals_hist = vals
        t_stat, p_val = st.ttest_1samp(vals, 0.0) if len(vals) > 2 else (np.nan, np.nan)
        per_img = np.asarray(st_["per_image_mean"], dtype=np.float64)
        sem_img = float(np.nanstd(per_img, ddof=1) / np.sqrt(np.isfinite(per_img).sum())) \
            if np.isfinite(per_img).sum() > 1 else np.nan

        conds_out = {}
        for cname, cnts in st_["cond_cnt"].items():
            with np.errstate(invalid="ignore", divide="ignore"):
                cm = np.where(cnts > 0, st_["cond_sum"][cname] / np.maximum(cnts, 1), np.nan)
            cv = cm[np.isfinite(cm)]
            ct, cp = st.ttest_1samp(cv, 0.0) if len(cv) > 2 else (np.nan, np.nan)
            sel = rng.choice(len(cv), size=min(len(cv), hist_max_pairs), replace=False) \
                if len(cv) > 0 else np.array([], dtype=int)
            conds_out[cname] = dict(mean=float(np.nanmean(cv)) if len(cv) else np.nan,
                                    sem=float(np.nanstd(cv, ddof=1) / np.sqrt(len(cv)))
                                    if len(cv) > 1 else np.nan,
                                    t=float(ct), p=float(cp),
                                    hist=cv[sel].astype(np.float32),
                                    mean_full=cm.astype(np.float32))

        with np.errstate(invalid="ignore", divide="ignore"):
            resid = np.where(st_["resid_cnt"] > 0,
                             st_["resid_sum"] / np.maximum(st_["resid_cnt"], 1), np.nan)
        rv = resid[np.isfinite(resid)]
        rt, rp = st.ttest_1samp(rv, 0.0) if len(rv) > 2 else (np.nan, np.nan)

        centroids = np.asarray(st_["centroids"], dtype=np.float32)

        out[name] = dict(
            n_neurons=st_["n"], n_pairs=int(len(vals)),
            noise_corr=float(np.nanmean(vals)) if len(vals) else np.nan,
            noise_corr_sem=float(np.nanstd(vals, ddof=1) / np.sqrt(len(vals))) if len(vals) > 1 else np.nan,
            noise_corr_sem_images=sem_img,
            t=float(t_stat), p=float(p_val),
            frac_positive=float((vals > 0).mean()) if len(vals) else np.nan,
            hist=vals_hist.astype(np.float32),
            conds=conds_out,
            eig1=float(np.mean(st_["eig1"])) if st_["eig1"] else np.nan,
            eigspec=np.mean(np.asarray(st_["eigspec"]), axis=0) if st_["eigspec"] else np.full(fa_components, np.nan),
            resid=float(np.nanmean(rv)) if len(rv) else np.nan,
            resid_t=float(rt), resid_p=float(rp),
            resid_hist=(rv[rng.choice(len(rv), size=min(len(rv), hist_max_pairs), replace=False)]
                        if len(rv) else np.array([], dtype=np.float32)).astype(np.float32),
            fano=_geo_mean(st_["fano"]),
            centroids=centroids,
            fa_fail=st_["fa_fail"],
            covs=st_["covs"], cov_idx=st_["cov_idx"],
        )

        # ---------------- alignment between images ------------------------
        covs, idxs = st_["covs"], st_["cov_idx"]
        m = len(covs)
        eigs = [eig_desc(c) for c in covs]      # computed once per image
        pairs = [(i, j) for i in range(m) for j in range(i + 1, m)]
        if len(pairs) > align_pairs:
            sel = rng.choice(len(pairs), size=align_pairs, replace=False)
            pairs = [pairs[k] for k in sel]
        al_img = []
        for i, j in pairs:
            a = alignment_cached(eigs[i], idxs[i], covs[i], eigs[j], idxs[j], covs[j],
                                 align_modes)
            if np.isfinite(a):
                al_img.append(a)
        out[name]["align_image"] = np.asarray(al_img, dtype=np.float32)
        out[name]["align_image_mean"] = float(np.mean(al_img)) if al_img else np.nan

        # ---------------- alignment noise vs signal -----------------------
        sig = _signal_cov(centroids)
        al_sig = []
        if sig is not None:
            for i in range(m):
                c = sig[np.ix_(idxs[i], idxs[i])]
                a = alignment_cached(eigs[i], idxs[i], covs[i],
                                     eig_desc(c), idxs[i], c, align_modes)
                if np.isfinite(a):
                    al_sig.append(a)
        out[name]["align_signal"] = np.asarray(al_sig, dtype=np.float32)
        out[name]["align_signal_mean"] = float(np.mean(al_sig)) if al_sig else np.nan
        out[name]["signal_cov"] = sig if sig is not None else np.zeros((0, 0), np.float32)

        # ---------------- signal vs noise correlation (Fig. S6) ------------
        if sig is not None:
            sd = np.sqrt(np.maximum(np.diag(sig), 0))
            denom = np.outer(sd, sd)
            sig_mat = np.divide(sig, denom, out=np.full_like(sig, np.nan), where=denom > 0)
            np.clip(sig_mat, -1, 1, out=sig_mat)
            np.fill_diagonal(sig_mat, np.nan)
            svals = sig_mat[st_["iu"], st_["ju"]]
            keep = np.isfinite(mean_pairs) & np.isfinite(svals)
            if keep.sum() > 10:
                nv, sv = mean_pairs[keep], svals[keep]
                sel = rng.choice(len(nv), size=min(len(nv), 20000), replace=False)
                out[name]["signal_noise_pairs"] = np.stack([nv[sel], sv[sel]]).astype(np.float32)
                out[name]["signal_noise_r"] = float(np.corrcoef(nv, sv)[0, 1])
            else:
                out[name]["signal_noise_pairs"] = np.zeros((2, 0), np.float32)
                out[name]["signal_noise_r"] = np.nan

    # ------------------------------------------------------------------ #
    # filter (kernel) correlation: source of the noise correlation (Fig. S4)
    # ------------------------------------------------------------------ #
    out["filter"] = filter_correlation(model)
    for slot, name in enumerate(LAYER_NAMES):
        f = out["filter"][name]["pairs"]
        nc = out[name]["conds"]["between"]["mean_full"]   # same (c1<c2) ordering
        if len(f) == len(nc):
            good = np.isfinite(nc)
            out[name]["filter_noise_pairs"] = np.stack([f[good], nc[good]]).astype(np.float32)
        else:                                              # pragma: no cover
            out[name]["filter_noise_pairs"] = np.zeros((2, 0), np.float32)
    model.set_mc(False)
    return out


def _signal_cov(centroids: np.ndarray):
    """Covariance of the per-image centroids (Methods 4.2).

    Neurons that were silent for a given image are imputed with the population
    mean of that neuron so that all 100 images contribute to every entry.
    """
    c = centroids.astype(np.float64).copy()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        col_mean = np.nanmean(c, axis=0)
    col_mean = np.where(np.isfinite(col_mean), col_mean, 0.0)
    nan_idx = ~np.isfinite(c)
    c[nan_idx] = np.take(col_mean, np.where(nan_idx)[1])
    c = c - c.mean(axis=0, keepdims=True)
    return (c.T @ c / (len(c) - 1)).astype(np.float32)


def filter_correlation(model: SixLayerCNN) -> Dict[str, Dict[str, np.ndarray]]:
    """Pearson correlation between the kernels of two output channels."""
    out = {}
    for slot, li in enumerate(LAYER_IDS):
        w = model.convs[li].weight.detach().cpu().double()
        n = w.shape[0]
        flat = w.reshape(n, -1)
        flat = flat - flat.mean(dim=1, keepdim=True)
        norm = flat.norm(dim=1, keepdim=True).clamp_min(1e-12)
        z = (flat / norm).numpy()
        corr = z @ z.T
        iu, ju = np.triu_indices(n, 1)
        out[LAYER_NAMES[slot]] = dict(pairs=corr[iu, ju].astype(np.float32))
    return out
