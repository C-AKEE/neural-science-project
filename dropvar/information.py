"""Stage 5 - information-theoretic readouts (course extension, not in the paper).

The reproduction pipeline answers "is the noise covariance structured the way the
paper says?".  This module answers the question the lecture asks next: *how many
bits does that structure cost, and does the sign of the correlation matter?*

Design rules, so that nothing here can disturb a reproduction run:

* every artefact is written under ``<out>/metrics/information_*`` and
  ``<out>/figures/figI*``; the reproduction lives in ``results_final/`` and the
  extension in ``results_ext/`` (see ``configs/default.yaml``);
* the expensive part (forward passes) is done once, by ``collect_trials``, and
  cached as a ``K x T x N`` tensor; every estimator below is pure numpy and runs
  in seconds, so figures can be regenerated without a GPU;
* all estimators are cross-checked on synthetic data with a known answer
  (``self_test``), because a plug-in mutual-information estimator is biased and
  the bias grows with N -- exactly the direction that fakes a "saturation" curve.

The three estimators, and when each one is valid:

===============  ==========================================  ==================
function         what it estimates                           valid when
===============  ==========================================  ==================
gaussian_mi      I = 1/2 log2 det(S_n + S_mu) / det(S_n)      N modest vs K*T
mi_binned        histogram MI with b bins per neuron         N <= 3 only
decoder_mi       I(S; S_hat) from a confusion matrix         any N (lower bound)
===============  ==========================================  ==================
"""
from __future__ import annotations

import csv
import os
from typing import Dict, List, Sequence, Tuple

import numpy as np

from .analysis import LAYER_IDS, LAYER_NAMES, layer_specs
from .utils import ensure_dir, save_json

LN2 = np.log(2.0)


# --------------------------------------------------------------------------- #
# basic estimators
# --------------------------------------------------------------------------- #
def _ld(S: np.ndarray) -> float:
    """log-determinant, NaN when the matrix is not positive definite."""
    S = np.atleast_2d(S)
    sign, val = np.linalg.slogdet(S)
    return float(val) if sign > 0 else float("nan")


def noise_mean(R: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Within-stimulus noise covariance and the per-stimulus mean responses.

    ``R`` is ``K x T x N`` (stimuli x trials x neurons).  ``S`` must be the
    *within* covariance -- pooling the K blocks would fold the between-stimulus
    differences into the noise and inflate every diagonal entry.
    """
    K, T, N = R.shape
    mu = R.mean(axis=1)                                  # K x N
    Xc = (R - mu[:, None, :]).reshape(K * T, N)
    S = np.atleast_2d(np.cov(Xc.T, bias=True))
    return S, mu


def gaussian_mi(R: np.ndarray, k: int | None = None) -> float:
    """I between R and a *continuous Gaussian* S, in bits -- a loose upper bound.

    I = 1/2 log2 det(S_n + S_mu) / det(S_n), with S_mu the covariance of the
    per-stimulus means.  ``k`` projects onto the top-k principal subspace of
    ``S_n + S_mu`` first, which keeps the plug-in bias small when N approaches
    K*T; projection can drop the coding direction when N >> K*T, so check
    ``signal_energy(S, Smu, k)`` before trusting a truncated number.

    READ THIS BEFORE USING THE NUMBER.  The stimuli are K discrete images, so
    the true MI cannot exceed log2 K.  This formula replaces H(S) by the entropy
    of a 96-dimensional Gaussian (hundreds of bits) and therefore grows without
    bound as the noise shrinks; on this network it returns 13-21 bit against a
    6.64 bit ceiling.  It remains a valid upper bound but it is far too loose to
    be an estimate: use :func:`mi_mixture` / :func:`delta_i_bounded` for the
    headline number and keep this one only as a diagnostic of how loose the
    continuous-S relaxation is.  Current call sites: the cross-check columns
    (``I_gauss``) and the titration figure panel that shows where the bound
    finally comes back to the ceiling.
    """
    S, mu = noise_mean(R)
    Smu = np.atleast_2d(np.cov(mu.T, bias=True))
    if k is not None and 0 < int(k) < S.shape[0]:
        w, V = np.linalg.eigh(S + Smu)
        P = V[:, -int(k):]
        S, Smu = P.T @ S @ P, P.T @ Smu @ P
    return 0.5 * (_ld(S + Smu) - _ld(S)) / LN2


def signal_energy(R: np.ndarray, k: int) -> float:
    """Fraction of the signal variance that survives a k-dim truncation."""
    S, mu = noise_mean(R)
    Smu = np.atleast_2d(np.cov(mu.T, bias=True))
    w, V = np.linalg.eigh(S + Smu)
    P = V[:, -int(k):]
    tot = float(np.trace(Smu))
    if tot <= 0:
        return float("nan")
    return float(np.trace(P.T @ Smu @ P) / tot)


def mi_binned(R: np.ndarray, nb: int = 3, n_max: int = 3) -> float:
    """Histogram MI.  Only for N <= ~3: with b bins the number of words is b**N,
    so anything larger is estimated from an empty table and the answer saturates
    at log2(K) (we measured 2.75 bit for a true 0.50 bit at N = 8).
    """
    K, T, N = R.shape
    N = min(N, int(n_max))
    edges = [np.quantile(R[..., n], np.linspace(0, 1, nb + 1)[1:-1]) for n in range(N)]
    W = np.stack([np.digitize(R[..., n], edges[n]) for n in range(N)], axis=-1)
    W = W.reshape(K, T, N)

    def ent(x: np.ndarray) -> float:
        flat = x.reshape(-1, N)
        _, cnt = np.unique(flat, axis=0, return_counts=True)
        p = cnt / cnt.sum()
        return float(-(p * np.log2(p)).sum())

    return ent(W) - float(np.mean([ent(W[s]) for s in range(K)]))


def delta_i(R: np.ndarray, k: int | None = None) -> Dict[str, float]:
    """I, I_shuffled and the difference -- *continuous-S* version.

    Kept for the diagnostic columns only: both numbers here are the loose
    Gaussian-S bound of :func:`gaussian_mi`.  Use :func:`delta_i_bounded` when
    the number is going into a conclusion.

    Under the Gaussian model, trial-shuffling (which destroys the across-neuron
    covariance and keeps every marginal) is exactly "zero the off-diagonals of
    S_n".  So the shuffled information costs one extra determinant instead of a
    resampling loop.
    """
    S, mu = noise_mean(R)
    Smu = np.atleast_2d(np.cov(mu.T, bias=True))
    if k is not None and 0 < int(k) < S.shape[0]:
        w, V = np.linalg.eigh(S + Smu)
        P = V[:, -int(k):]
        S, Smu = P.T @ S @ P, P.T @ Smu @ P
    D = np.diag(np.diag(S))
    i_full = 0.5 * (_ld(S + Smu) - _ld(S)) / LN2
    i_shuf = 0.5 * (_ld(D + Smu) - _ld(D)) / LN2
    return dict(I=i_full, I_shuffled=i_shuf, dI=i_full - i_shuf,
                dI_rel=((i_full - i_shuf) / i_full) if i_full > 0 else float("nan"))


def _chol_psd(S: np.ndarray, max_tries: int = 8) -> Tuple[np.ndarray | None, float]:
    """Cholesky with an escalating ridge, so a near-singular S cannot crash a run."""
    S = np.array(S, dtype=float, copy=True)
    scale = float(np.trace(S)) / max(S.shape[0], 1)
    jitter = 0.0
    for _ in range(max_tries):
        try:
            return np.linalg.cholesky(S), jitter
        except np.linalg.LinAlgError:
            jitter = max(jitter * 10.0, 1e-10 * max(scale, 1e-12))
            S = S + jitter * np.eye(S.shape[0])
    return None, jitter


def _safe_inv(S: np.ndarray, label: str = "S") -> np.ndarray | None:
    """Invert a covariance that may be *numerically* singular.

    Why this exists: at a dense dropout mask (read-out keep_prob = 0.8 on a
    network trained at 0.5) two neurons can become almost perfectly correlated,
    the 2x2 block for a small subset goes rank-deficient, Cholesky still succeeds
    and ``inv`` then raises "Singular matrix" -- which used to abort a whole
    10-minute stage over one bad subset.  Escalate the ridge until the solve is
    well defined, and give up (return None) rather than return noise.
    """
    N = S.shape[0]
    scale = float(np.trace(S) / max(N, 1))
    base = max(scale, 1e-12)
    for mult in (1.0, 10.0, 100.0, 1e4):
        try:
            Si = np.linalg.inv(S + (mult - 1.0) * base * np.eye(N))
        except np.linalg.LinAlgError:
            continue
        if np.all(np.isfinite(Si)):
            return 0.5 * (Si + Si.T)
    return None


def mi_mixture(mu: np.ndarray, S: np.ndarray, n_mc: int = 200,
               shrink: float = 1e-3, seed: int = 0) -> Dict[str, float]:
    """Exact I(S;R) for a *discrete* uniform S under an equal-covariance Gaussian R|S.

    This is the estimator that replaces ``gaussian_mi`` on the headline path.

    Why the determinant formula is not an answer here
    ------------------------------------------------
    ``I = ½ log2 det(Sn+Smu)/det(Sn)`` is the MI between R and a *Gaussian*
    stimulus.  Our S takes K = 100 discrete values, so H(S) = log2 K = 6.64 bit
    and no valid estimate may exceed it.  Feeding the discrete S into a formula
    that assumes a continuous one replaces H(S) by ½ log2 (2πe)^N det(Smu) --
    several hundred bit at N = 96 -- and the result grows without bound as the
    noise shrinks.  We measured 20.5 bit for a 6.64 bit problem.  The Gaussian
    formula is still a (very loose) upper bound, so it is not *arithmetically*
    wrong; it is simply the answer to a different question, and using it as an
    estimate is what broke D1/D5.

    What we do instead
    ------------------
    Keep the Gaussian *noise* (that assumption is fine: Fano ≈ 0.68, and
    equal-covariance Gaussian noise is the standard model behind ``c_eff``), but
    keep S discrete.  Then the posterior is a softmax over negative half
    Mahalanobis distances,

        P(S = k | r) ∝ exp(-½ (r-μ_k)ᵀ S⁻¹ (r-μ_k)),

    and the MI follows from one Monte-Carlo average,

        I = log2 K + E_{k~U, r~N(μ_k,S)} [ log2 P(S = k | r) ].

    The expectation of a log-probability is ≤ 0, so ``I ≤ log2 K`` holds *by
    construction* rather than by post-hoc clipping.  The estimate is exact for
    the fitted generative model (the only error left is MC noise, ~0.03 bit at
    n_mc = 200 averaged over 100 classes); what remains is the modelling
    assumption itself, and the fact that Σ and μ are estimated on the same
    trials that are then sampled (in-sample, i.e. slightly optimistic).

    ``shrink`` adds ``shrink * trace(S)/N`` to the diagonal.  It is applied to
    the sampling covariance as well, so the model stays self-consistent.
    """
    mu = np.atleast_2d(np.asarray(mu, dtype=float))
    K, N = mu.shape
    S = np.atleast_2d(np.asarray(S, dtype=float))
    scale = float(np.trace(S)) / max(N, 1)
    if shrink and scale > 0:
        S = S + float(shrink) * scale * np.eye(N)
    S = 0.5 * (S + S.T)

    L, jitter = _chol_psd(S)
    ceil = float(np.log2(max(K, 2)))
    if L is None:                                  # give up loudly, never silently
        return dict(I=float("nan"), I_raw=float("nan"), mean_log_post=float("nan"),
                    ceiling=ceil, n_mc=int(n_mc), shrink=float(shrink),
                    jitter=float(jitter), ok=False)

    Si = _safe_inv(S)
    if Si is None:
        return dict(I=float("nan"), ceiling=float(np.log2(max(mu.shape[0], 2))),
                    mean_log_post=float("nan"), ok=False, shrink=float(shrink),
                    n_mc=int(n_mc), sigma=float(sigma))
    Si = 0.5 * (Si + Si.T)                         # keep the quadratic form exact
    quad = np.einsum("kn,nm,km->k", mu, Si, mu)    # μ_kᵀ S⁻¹ μ_k
    rng = np.random.default_rng(seed)

    total = 0.0
    n_mc = int(n_mc)
    # Sample and score one *block* of classes at a time: the (m*n_mc) x K score
    # matrix is the only large object, and one BLAS call per block is ~10x faster
    # than looping over classes, which matters because I(N) and the titration
    # call this hundreds of times.
    block = max(1, min(K, int(2e7 / max(n_mc * K, 1))))
    for start in range(0, K, block):
        ks = np.arange(start, min(start + block, K))
        m = int(ks.size)
        eps = rng.standard_normal((m * n_mc, N))
        # r ~ N(μ_k, S) for every class in the block, stacked class-major
        r = (mu[ks][:, None, :] + (eps @ L.T).reshape(m, n_mc, N)).reshape(m * n_mc, N)
        rSi = r @ Si
        # d² = rᵀS⁻¹r - 2 rᵀS⁻¹μ_k + μ_kᵀS⁻¹μ_k; clamped at 0 because the three
        # terms can cancel below zero for r ≈ μ_k at float precision.
        q = (rSi * r).sum(1)[:, None] - 2.0 * (rSi @ mu.T) + quad[None, :]
        np.maximum(q, 0.0, out=q)
        logp = -0.5 * q
        logp -= logp.max(1, keepdims=True)         # log-sum-exp, numerically safe
        logp -= np.log(np.exp(logp).sum(1, keepdims=True))
        diag = logp.reshape(m, n_mc, K)[np.arange(m), :, ks]
        total += float(diag.sum())                 # Σ E[ln P(S=k|r)] over the block

    mean_log_post = total / (K * n_mc)             # nats
    i_raw = ceil + mean_log_post / LN2
    return dict(I=float(min(max(i_raw, 0.0), ceil)), I_raw=float(i_raw),
                mean_log_post=float(mean_log_post), ceiling=ceil,
                n_mc=int(n_mc), shrink=float(shrink), jitter=float(jitter), ok=True)


def mi_gaussian_discrete(R: np.ndarray, n_mc: int = 200, shrink: float = 1e-3,
                         seed: int = 0, sigma: float = 0.0,
                         shuffle: bool = False) -> Dict[str, float]:
    """``mi_mixture`` on the moments of R (``K x T x N``).

    ``sigma`` adds the same isotropic titration noise as :func:`titration` --
    scaled by each neuron's *total* sd so the two curves are comparable.
    ``shuffle`` scores the diagonal-covariance model, i.e. the paper's control.
    """
    K, T, N = R.shape
    S, mu = noise_mean(R)
    if sigma > 0:
        S = S + (float(sigma) ** 2) * np.diag(R.reshape(-1, N).std(0) ** 2)
    if shuffle:
        S = np.diag(np.diag(S))
    return mi_mixture(mu, S, n_mc=n_mc, shrink=shrink, seed=seed)


def mi_crossfit(R: np.ndarray, n_split: int = 2, shrink: float = 1e-3,
                seed: int = 0, sigma: float = 0.0,
                shuffle: bool = False) -> Dict[str, float]:
    """Cross-fitted I(S;R): fit the Gaussian model on half the trials, score the other half.

    Why this exists on top of :func:`mi_mixture`.  That function computes the MI
    of the *fitted* model, sampling from the same (μ, Ŝ) it just estimated.  The
    estimate is exact for the model, but the model is fitted to a finite sample,
    and the sampling noise in μ̂ *inflates* the apparent class separation: with
    N = 96 neurons and T = 200 trials the spurious Mahalanobis separation is
    about 2N/T ≈ 1, which the estimator happily reports as ~0.35 bit.  Measured
    directly: permuting the stimulus labels and re-running gives I = 0.35, not 0.
    An absolute number of bits below that floor is not interpretable.

    Cross-fitting removes it.  Split the trials of every stimulus in half, fit
    (μ, Ŝ) on half A, then score the *held-out* trials of half B:

        I = log2 K + E_{r ~ P_true}[ log2 P̂_A(S = k | r) ]

    and symmetrise by swapping the halves.  Three properties follow:

    * it is a **lower bound** (cross-entropy ≥ entropy), so it can be compared
      with the decoder's ``I_dec`` on the same footing;
    * it stays **≤ log2 K**, because every term in the average is ≤ 0;
    * the label-permutation null collapses to ~0, which is the check that the
      in-sample optimism is really gone.

    ``shuffle`` scores the diagonal-covariance model (the paper's control);
    ``sigma`` adds the titration noise to the fitted covariance, scaled by each
    neuron's total sd, exactly as :func:`titration` does.
    """
    K, T, N = R.shape
    half = int(T) // 2
    ceil = float(np.log2(max(K, 2)))
    rng = np.random.default_rng(seed)
    # Titration noise goes on the *responses*, not on the fitted covariance: the
    # model and the trials it is scored on must see the same noise level, or the
    # posterior is systematically over-dispersed and the curve stops being
    # comparable with the decoder's.  Same convention as :func:`titration`.
    if sigma > 0:
        sd_tot = R.reshape(-1, N).std(0)
        R = R + float(sigma) * sd_tot[None, None, :] * rng.standard_normal(R.shape)
    if half < 5:                                   # too few trials: fall back
        # Can't hold anything out, so this is the in-sample model MI (optimistic).
        # It must still honour `shuffle`, otherwise the control condition silently
        # returns the intact model and dI collapses to 0.
        S0, mu0 = noise_mean(R)
        if shuffle:
            S0 = np.diag(np.diag(S0))
        d = mi_mixture(mu0, S0, n_mc=400, shrink=shrink, seed=seed)
        return dict(I=d["I"], I_raw=d["I"], ceiling=ceil, n_split=0,
                    n_scored=0, mean_log_post=d["mean_log_post"], ok=d["ok"])
    total, scored = 0.0, 0
    for _ in range(max(1, int(n_split))):
        order = np.argsort(rng.random((K, T)), axis=1)
        for fit_idx, score_idx in ((order[:, :half], order[:, half:]),
                                   (order[:, half:], order[:, :half])):
            Rf = np.take_along_axis(R, fit_idx[:, :, None], axis=1)
            Rs = np.take_along_axis(R, score_idx[:, :, None], axis=1)
            S, mu = noise_mean(Rf)
            S = S + float(shrink) * (np.trace(S) / N) * np.eye(N)
            if shuffle:
                S = np.diag(np.diag(S))
            L, _jit = _chol_psd(S)
            if L is None:
                return dict(I=float("nan"), I_raw=float("nan"), ceiling=ceil,
                            n_split=int(n_split), n_scored=0,
                            mean_log_post=float("nan"), ok=False)
            Si = _safe_inv(S)
            if Si is None:                         # still rank-deficient: report, don't crash
                return dict(I=float("nan"), I_raw=float("nan"), ceiling=ceil,
                            n_split=int(n_split), n_scored=0,
                            mean_log_post=float("nan"), ok=False)
            quad = np.einsum("kn,nm,km->k", mu, Si, mu)
            r = Rs.reshape(-1, N)
            rSi = r @ Si
            q = (rSi * r).sum(1)[:, None] - 2.0 * (rSi @ mu.T) + quad[None, :]
            np.maximum(q, 0.0, out=q)
            logp = -0.5 * q
            logp -= logp.max(1, keepdims=True)
            logp -= np.log(np.exp(logp).sum(1, keepdims=True))
            labels = np.repeat(np.arange(K), Rs.shape[1])
            total += float(logp[np.arange(r.shape[0]), labels].sum())
            scored += int(r.shape[0])
    mean_lp = total / max(scored, 1)
    i_raw = ceil + mean_lp / LN2
    return dict(I=float(min(max(i_raw, 0.0), ceil)), I_raw=float(i_raw),
                ceiling=ceil, n_split=int(n_split), n_scored=int(scored),
                mean_log_post=float(mean_lp), ok=True)


def delta_i_bounded(R: np.ndarray, n_mc: int = 150, seed: int = 0,
                    sigma: float = 0.0, shrink: float = 1e-3,
                    k: int | None = None, n_split: int = 2) -> Dict[str, float]:
    """``I``, ``I_shuffled`` and their difference, bounded -- two estimators on purpose.

    Two different questions need two different numbers, and mixing them up is how
    the +0.03 bit artifact below appeared:

    ``I`` / ``I_shuffled``
        Cross-fitted (:func:`mi_crossfit`): a **lower bound on the information
        the real population carries**, with the in-sample optimism removed (the
        label-permutation null drops from 0.35 bit to 0.00).  Absolute values,
        and the comparison against ``I_dec``, use these.

    ``dI_model`` = ``I_model`` - ``I_model_shuffled``
        The MI of each covariance model evaluated *under its own assumptions*.
        This is the number that answers "does the correlation cost information",
        because both models are scored on their own distribution.  The
        cross-fitted difference (``dI_fit``) is **not** usable for that: it scores
        both models on the same real trials, so the model with 4656 covariance
        parameters is penalised against the one with 96, and that penalty
        (+0.03 bit here) swamps the effect and even flips its sign.  ``dI_fit``
        is therefore returned only as a diagnostic and is not written to the CSVs.

    Everything stays ``<= log2 K``.  ``I_saturated`` marks the rows where the
    stimulus set has run out of bits: there ``dI_model`` is ~0 *by construction*,
    so no conclusion may be drawn from it (that is what D2e is for).

    ``k`` projects onto the same top-k subspace as ``gaussian_mi(k=...)`` so the
    diagnostic columns stay comparable.
    """
    K, T, N = R.shape
    if k is not None and 0 < int(k) < N:
        S0, mu0 = noise_mean(R)
        _w, V = np.linalg.eigh(S0 + np.atleast_2d(np.cov(mu0.T, bias=True)))
        P = V[:, -int(k):]
        R = R @ P
    a = mi_crossfit(R, n_split=n_split, shrink=shrink, seed=seed, sigma=sigma)
    b = mi_crossfit(R, n_split=n_split, shrink=shrink, seed=seed, sigma=sigma,
                    shuffle=True)
    ceil = a["ceiling"]
    d_fit = a["I"] - b["I"]
    rng = np.random.default_rng(seed)
    X = R
    if sigma > 0:                                  # same noise the crossfit saw
        sd_tot = R.reshape(-1, N).std(0)
        X = R + float(sigma) * sd_tot[None, None, :] * rng.standard_normal(R.shape)
    S, mu = noise_mean(X)
    am = mi_mixture(mu, S, n_mc=n_mc, shrink=shrink, seed=seed)
    bm = mi_mixture(mu, np.diag(np.diag(S)), n_mc=n_mc, shrink=shrink, seed=seed)
    d_model = am["I"] - bm["I"]
    # Saturated means "the stimulus set ran out of bits", and there are two
    # independent signs of it: the cross-fitted bound reaching the ceiling, or the
    # fitted model already sitting on it.  Either one is enough -- with a small
    # T the cross-fitted bound can be loose enough to fall short while the model
    # side is already clipped, and then dI_model is 0 for the same reason.
    sat = bool(a["I"] >= ceil - 0.05 or am["I"] >= ceil - 0.02)
    return dict(I=a["I"], I_shuffled=b["I"],
                dI_model=d_model,
                dI_model_rel=(d_model / am["I"]) if am["I"] > 0 else float("nan"),
                I_model=am["I"], I_model_shuffled=bm["I"],
                dI_fit=d_fit, ceiling=ceil,
                I_saturated=sat,
                mean_log_post=a["mean_log_post"])


def null_mi(R: np.ndarray, n_rep: int = 5, seed: int = 0, k: int | None = None,
            bounded: bool = False, n_mc: int = 120) -> Dict[str, float]:
    """Permutation null: shuffle which trials belong to which stimulus.

    Keeps the pooled response distribution (hence the noise covariance) and
    destroys the stimulus structure, so the estimate is the estimator's bias
    floor.  With the cross-fitted bounded estimator the floor is ~0 -- that is
    exactly what the cross-fitting is for, and it is worth checking every run.
    With the determinant formula the floor is large and grows with N.
    """
    rng = np.random.default_rng(seed)
    K, T, N = R.shape
    flat = R.reshape(K * T, N)
    vals = []
    for _ in range(int(n_rep)):
        Rp = flat[rng.permutation(K * T)].reshape(K, T, N)
        v = (delta_i_bounded(Rp, n_mc=n_mc, seed=int(seed))["I"] if bounded
             else gaussian_mi(Rp, k=k))
        vals.append(v)
    vals = [v for v in vals if np.isfinite(v)]
    return dict(null_mean=float(np.mean(vals)) if vals else float("nan"),
                null_sd=float(np.std(vals)) if vals else float("nan"))


# --------------------------------------------------------------------------- #
# geometry of the noise relative to the coding direction
# --------------------------------------------------------------------------- #
def effective_correlation(S: np.ndarray, f: np.ndarray) -> Tuple[float, float]:
    """c_eff and the participation ratio kappa for coding direction ``f``.

    c_eff = f'^T (S - diag S) f' / f'^T diag(S) f' is the fraction of the noise
    variance along f' that comes from *shared* (covariance) terms.  For a fixed
    readout w = f' the information loss is exactly 1/(1 + c_eff); it is a ratio
    of variances, so unlike a correlation coefficient it can be far outside
    [-1, 1] (and negative when the shared part cancels along f').

    kappa = (sum f')^2 / (N |f'|^2) is the "flatness" of the direction; for
    uniform correlation c the two quantities are related by c_eff = c (N kappa - 1).
    """
    S = np.atleast_2d(S)
    f = np.asarray(f, dtype=float).ravel()
    d = np.diag(S)
    v0 = float(f @ (d * f))
    voff = float(f @ S @ f) - v0
    n = S.shape[0]
    kappa = float(f.sum() ** 2 / (n * (f @ f))) if (f @ f) > 0 else float("nan")
    return (voff / v0 if v0 > 0 else float("nan")), kappa


def linear_fisher(S: np.ndarray, f: np.ndarray) -> float:
    """f'^T S^-1 f' -- the Fisher information of the *optimal* linear readout."""
    S = np.atleast_2d(S)
    f = np.asarray(f, dtype=float).ravel()
    try:
        return float(f @ np.linalg.solve(S, f))
    except np.linalg.LinAlgError:
        return float("nan")


def fisher_ratio(S: np.ndarray, f: np.ndarray) -> float:
    """Optimal-linear information relative to independent noise (=1.0 baseline)."""
    S = np.atleast_2d(S)
    d = np.diag(S)
    indep = float(f @ (f / np.where(d > 0, d, np.inf)))
    val = linear_fisher(S, f)
    return val / indep if indep > 0 and np.isfinite(val) else float("nan")


def dprime_proj(S: np.ndarray, f: np.ndarray) -> float:
    """d'^2 of the correlation-blind readout w = f' (denominator of c_eff)."""
    S = np.atleast_2d(S)
    f = np.asarray(f, dtype=float).ravel()
    den = float(f @ S @ f)
    return float((f @ f) ** 2 / den) if den > 0 else float("nan")


def dprime_to_bits(d2: float) -> float:
    """Two equal-variance Gaussian alternatives: I = 1/2 log2(1 + d'^2 / 4)."""
    return float(0.5 * np.log2(1.0 + d2 / 4.0)) if np.isfinite(d2) else float("nan")


def mean_offdiag_corr(S: np.ndarray) -> float:
    """The familiar "mean pairwise correlation" c_bar (unweighted over pairs)."""
    S = np.atleast_2d(S)
    d = np.sqrt(np.clip(np.diag(S), 1e-30, None))
    R = S / np.outer(d, d)
    n = R.shape[0]
    if n < 2:
        return float("nan")
    m = ~np.eye(n, dtype=bool)
    return float(R[m].mean())


# --------------------------------------------------------------------------- #
# population-size sweep (the "pairs are fine, populations are not" experiment)
# --------------------------------------------------------------------------- #
def _subset_order(meta: Dict[str, np.ndarray], n_total: int, subset: str,
                  rng: np.random.Generator) -> np.ndarray:
    """A full ordering of the neurons, so that prefixes are nested subsets.

    ``subset`` selects *which* neurons are eligible, which is the D5d control:

    random    any neuron
    between   neurons sharing one spatial offset (i.e. the same position, all
              channels) -- this is the pool the paper's "between-channel"
              correlation lives in, so it should saturate first
    spread    one neuron per channel, cycling offsets -- maximises distance, so
              it should behave almost like independent noise
    """
    if meta is None or subset == "random":
        return rng.permutation(n_total)

    off = np.asarray(meta["off"])
    ch = np.asarray(meta["ch"])
    if subset == "between":
        offs = np.unique(off)
        pick = int(rng.choice(offs))
        pool = np.flatnonzero(off == pick)
        if pool.size < 2:                       # degenerate layer, fall back
            return rng.permutation(n_total)
        order = list(rng.permutation(pool))
        rest = np.setdiff1d(np.arange(n_total), order, assume_unique=False)
        return np.concatenate([order, rng.permutation(rest)])

    if subset == "spread":
        chans = rng.permutation(np.unique(ch))
        take: List[int] = []
        for c in chans:                          # one neuron per channel
            pool = np.flatnonzero(ch == c)
            take.append(int(rng.choice(pool)))
        head = np.array(take, dtype=int)
        rest = np.setdiff1d(np.arange(n_total), head, assume_unique=False)
        return np.concatenate([rng.permutation(head), rng.permutation(rest)])

    return rng.permutation(n_total)


def i_vs_population(R: np.ndarray, sizes: Sequence[int], n_subsets: int = 20,
                    k: int | None = None, n_pairs: int = 30, seed: int = 0,
                    subset: str = "random",
                    meta: Dict[str, np.ndarray] | None = None,
                    n_mc: int = 150, shrink: float = 1e-3) -> List[Dict]:
    """I(N) on *nested* subsets, plus the pair-level reference I2(N).

    Nested is the whole point: taking a fresh random draw of N neurons for every
    N would mix "more neurons" with "different neurons", and the resulting curve
    would not be a growth curve at all.  We fix an ordering and take prefixes,
    then repeat over `n_subsets` orderings to get the error bars.

    ``subset`` changes how that ordering is built (see `_subset_order`), which
    turns "correlation saturates information" into a within-network contrast
    instead of a comparison against a model.

    Both ``I`` and ``I2`` use the bounded estimator (:func:`mi_mixture`), so the
    curve now saturates at ``log2 K`` instead of climbing to 13 bit, and
    ``I_saturated`` marks the N beyond which ``dI`` carries no information.  The
    truncation ``k`` is off by default: projecting to 10 factors would cap the
    curve at the information of a 10-dim subspace and confound it with N.
    """
    rng = np.random.default_rng(seed)
    K, T, N = R.shape
    rows: List[Dict] = []
    # I2 is a *reference* curve, so it does not need every ordering or every pair:
    # five orderings x <=8 pairs already average the sampling noise down to ~0.02
    # bit, while evaluating it on all 3600 (subset, pair) cells would cost more
    # than the whole rest of the stage.
    stride = max(1, int(n_subsets) // 5)
    n_pairs_i2 = max(3, min(int(n_pairs), 8))
    for si in range(int(n_subsets)):
        order = _subset_order(meta, N, subset, rng)
        for n in sizes:
            n = int(min(n, N))
            Rsub = R[:, :, order[:n]]
            d = delta_i_bounded(Rsub, n_mc=int(n_mc), seed=int(seed) + si,
                                shrink=shrink, k=k)
            # pair reference: pairs drawn *from this subset*, so a flat curve
            # means "pair coding does not care how big the population is"
            if n >= 2 and (si % stride == 0):
                idx = rng.integers(0, n, size=(n_pairs_i2, 2))
                idx = idx[idx[:, 0] != idx[:, 1]]
                vals = []
                for i, j in idx:
                    # same estimator as the headline (cross-fitted), otherwise the
                    # pair reference would carry the in-sample optimism that the
                    # population curve no longer has and the two would not be
                    # comparable
                    vals.append(mi_crossfit(Rsub[:, :, [int(i), int(j)]], n_split=1,
                                            shrink=shrink, seed=int(seed) + si)["I"])
                    # (cross-fitted: the same estimator as the population curve,
                    #  otherwise the pair reference carries an optimism the rest
                    #  of the figure no longer has)
                i2 = float(np.nanmean(vals)) if vals else float("nan")
            else:
                i2 = float("nan")
            rows.append(dict(subset_type=subset, subset=si, n=n, I=d["I"],
                             I_shuffled=d["I_shuffled"], dI_model=d["dI_model"], I2=i2,
                             ceiling=d["ceiling"], I_saturated=d["I_saturated"]))
    return rows


def fit_saturation(ns: Sequence[float], values: Sequence[float]) -> Dict[str, float]:
    """Fit I(N) = a N / (1 + N / N_half) by linear least squares.

    Rewriting as ``I = a N - (I N)/N_half`` makes it linear in (a, 1/N_half), so
    no optimiser is needed and the fit cannot wander.  ``n_half`` is the
    population size at which the curve has grown to half its asymptotic slope;
    ``n_half >> N_max`` means "no saturation visible in this range", which is a
    perfectly good (and, for us, likely) answer.
    """
    ns = np.asarray(ns, dtype=float)
    y = np.asarray(values, dtype=float)
    ok = np.isfinite(y) & np.isfinite(ns) & (ns > 0) & (y > 0)
    out = dict(a=float("nan"), n_half=float("nan"), slope=float("nan"))
    if ok.sum() < 3:
        return out
    X = np.stack([ns[ok], -y[ok] * ns[ok]], axis=1)
    coef, *_ = np.linalg.lstsq(X, y[ok], rcond=None)
    a, inv_nh = float(coef[0]), float(coef[1])
    out["a"] = a
    out["n_half"] = (1.0 / inv_nh) if inv_nh > 1e-12 else float("inf")
    if ok.sum() >= 2:                     # local log-log slope across the range
        out["slope"] = float(np.polyfit(np.log(ns[ok]), np.log(y[ok]), 1)[0])
    return out


# --------------------------------------------------------------------------- #
# D3 - the pairwise phase diagram (zero new compute: it reads the reproduction)
# --------------------------------------------------------------------------- #
def phase_diagram(npz_path: str, layers: Sequence[str] = LAYER_NAMES) -> List[Dict]:
    """Per-pair (signal correlation, noise correlation) summary.

    This is Averbeck's Box 1 picture, computed from the pairs the reproduction
    already saved (`signal_noise_{L}` in `variability_*.npz`): the x axis is how
    similarly two neurons respond to the stimulus set, the y axis is how
    correlated their trial-to-trial noise is.  A positive slope means the noise
    correlation is a "shrunken copy" of the signal correlation -- the regime in
    which correlations limit coding.
    """
    if not os.path.isfile(npz_path):
        return []
    z = np.load(npz_path, allow_pickle=False)
    if "variability_schema" not in z or int(z["variability_schema"]) < 2:
        z.close()
        raise ValueError("Legacy S6 stored covariance, not correlation. Re-run variability "
                         "to a new directory and use it as information.source.")
    rows: List[Dict] = []
    for name in layers:
        key = f"signal_noise_{name}"
        if key not in z:
            continue
        a = np.asarray(z[key], dtype=float)
        if a.ndim != 2 or a.shape[0] < 2:
            continue
        nv, sv = a[0], a[1]
        m = np.isfinite(nv) & np.isfinite(sv)
        if m.sum() < 10:
            continue
        nv, sv = nv[m], sv[m]
        r = float(np.corrcoef(sv, nv)[0, 1])
        slope, intercept = np.polyfit(sv, nv, 1)
        rows.append(dict(
            layer=name, n_pairs=int(m.sum()), r=r, r2=r * r,
            slope=float(slope), intercept=float(intercept),
            q_pp=float(np.mean((sv > 0) & (nv > 0))),
            q_pn=float(np.mean((sv > 0) & (nv <= 0))),
            q_np=float(np.mean((sv <= 0) & (nv > 0))),
            q_nn=float(np.mean((sv <= 0) & (nv <= 0))),
            sig_mean=float(np.mean(sv)), noise_mean=float(np.mean(nv)),
        ))
    return rows


def phase_pairs(npz_path: str, layers: Sequence[str] = LAYER_NAMES,
                max_pairs: int = 4000, seed: int = 0) -> Dict[str, np.ndarray]:
    """Subsample of the pairs themselves, for the scatter panel of Fig. I0.

    The summary above is enough for a table, but a phase diagram is a picture:
    plotting 20 000 pairs for five layers would be 100 000 points, so keep a
    reproducible subsample.  It comes from the same array the summary was
    computed from, so the two cannot disagree.
    """
    out: Dict[str, np.ndarray] = {}
    if not os.path.isfile(npz_path):
        return out
    z = np.load(npz_path, allow_pickle=False)
    if "variability_schema" not in z or int(z["variability_schema"]) < 2:
        z.close()
        raise ValueError("Legacy S6 stored covariance, not correlation. Re-run variability "
                         "to a new directory and use it as information.source.")
    rng = np.random.default_rng(seed)
    for name in layers:
        key = f"signal_noise_{name}"
        if key not in z:
            continue
        a = np.asarray(z[key], dtype=float)
        if a.ndim != 2 or a.shape[0] < 2:
            continue
        nv, sv = a[0], a[1]
        m = np.isfinite(nv) & np.isfinite(sv)
        nv, sv = nv[m], sv[m]
        if nv.size > int(max_pairs):
            idx = rng.choice(nv.size, size=int(max_pairs), replace=False)
            nv, sv = nv[idx], sv[idx]
        out[f"x_{name}"] = sv.astype(np.float32)
        out[f"y_{name}"] = nv.astype(np.float32)
    return out


# --------------------------------------------------------------------------- #
# covariance surgery: uniform-c and geometry-preserving sign flip (D7)
# --------------------------------------------------------------------------- #
def _sqrtm(S: np.ndarray) -> np.ndarray:
    """Symmetric square root with a floor, so a rank-deficient S stays invertible.

    A covariance clipped to the PSD cone sits exactly on the boundary (some
    eigenvalues are 0), and inverting that is what turns a legitimate
    "this correlation does not exist" case into a NaN.  The floor is relative to
    the largest eigenvalue, so it changes nothing for a healthy matrix.
    """
    w, V = np.linalg.eigh(np.atleast_2d(S))
    floor = max(1e-12, 1e-10 * float(np.max(np.abs(w))) if w.size else 1e-12)
    return V @ np.diag(np.sqrt(np.clip(w, floor, None))) @ V.T


def recolor(R: np.ndarray, S_target: np.ndarray) -> np.ndarray:
    """Re-draw the noise of ``R`` so that its covariance becomes ``S_target``.

    B = S^-1/2 S_target^1/2 with rows as trials gives B^T S B = S_target, so the
    transform keeps every stimulus mean (hence the tuning) and, when S_target
    shares the diagonal of S, keeps every marginal variance too.  Only the
    off-diagonals move -- which is the whole point of a "change the correlation,
    nothing else" manipulation.
    """
    S, mu = noise_mean(R)
    B = np.linalg.inv(_sqrtm(S)) @ _sqrtm(S_target)
    return mu[:, None, :] + (R - mu[:, None, :]) @ B


def uniform_cov(diag_s: np.ndarray, c: float) -> np.ndarray:
    """Uniform correlation c with the given marginal variances."""
    d = np.sqrt(np.clip(np.asarray(diag_s, dtype=float), 1e-30, None))
    n = d.size
    R = (1.0 - c) * np.eye(n) + c * np.ones((n, n))
    return R * np.outer(d, d)


def _sample_pairs(K: int, n_pairs: int, rng: np.random.Generator) -> List[Tuple[int, int]]:
    """Distinct stimulus pairs, drawn without replacement in a stable order."""
    want = int(min(max(n_pairs, 1), K * (K - 1) // 2))
    seen, out = set(), []
    guard = 0
    while len(out) < want and guard < 1000:
        i, j = (int(v) for v in rng.choice(K, size=2, replace=False))
        key = (min(i, j), max(i, j))
        if key not in seen:
            seen.add(key)
            out.append((i, j))
        guard += 1
    return out


def alpha_sweep(R: np.ndarray, alphas: Sequence[float], n_pairs: int = 10,
                seed: int = 0, n_mc: int = 150, shrink: float = 1e-3) -> List[Dict]:
    """Geometry-preserving sign flip: S(alpha) = diag(S) + alpha * (S - diag S).

    alpha = +1 is the real network, 0 is "same variances, independent noise",
    -1 is "same structure, opposite sign".  For the fixed readout w = f' the
    projection d'^2 obeys d'^2(alpha) = d'^2(0) / (1 + alpha * c_eff) exactly,
    so the sign of the slope *is* the sign of the correlation's effect.

    The matrix is only a covariance for alpha above some bound (uniform negative
    correlation needs c > -1/(N-1)); we report `psd_ok` and still return the
    number, because a clipped matrix is what an experimenter would actually use.

    ``I`` is the bounded model MI of the re-coloured covariance (no resampling:
    the moments are known exactly, so :func:`mi_mixture` can be applied to them
    directly).  It is left NaN where the matrix had to be clipped, because a
    rank-deficient covariance makes the Mahalanobis distances arbitrary along
    the null directions.  Read ``d2_rel`` as the primary result; ``I_rel`` is the
    information-side check and it too is ceiling-limited near alpha = 0.
    """
    S, mu = noise_mean(R)
    d = np.diag(S)
    K = R.shape[0]
    rng = np.random.default_rng(seed)
    pairs = _sample_pairs(K, n_pairs, rng)
    rows: List[Dict] = []
    for a in alphas:
        St = np.diag(d) + float(a) * (S - np.diag(d))
        w = np.linalg.eigvalsh(St)
        psd = bool(w.min() >= -1e-8)
        if not psd:                                   # clip to the PSD cone
            Q, V = np.linalg.eigh(St)
            St = V @ np.diag(np.clip(Q, 0.0, None)) @ V.T
        d2 = [dprime_proj(St, mu[i] - mu[j]) for i, j in pairs]
        ceff = [effective_correlation(St, mu[i] - mu[j])[0] for i, j in pairs]
        cen = ceiling_bits(K)
        i_val = (mi_mixture(mu, St, n_mc=n_mc, shrink=shrink, seed=seed)["I"]
                 if psd else float("nan"))
        rows.append(dict(alpha=float(a), psd_ok=psd, min_eig=float(w.min()),
                         d2=float(np.nanmean(d2)), c_eff=float(np.nanmean(ceff)),
                         I_model=i_val, ceiling=cen,
                         I_saturated=bool(np.isfinite(i_val) and i_val >= cen - 0.05)))
    base = next((r["d2"] for r in rows if abs(r["alpha"]) < 1e-12), float("nan"))
    base_i = next((r["I_model"] for r in rows if abs(r["alpha"]) < 1e-12), float("nan"))
    for r in rows:
        r["d2_rel"] = r["d2"] / base if base and np.isfinite(base) else float("nan")
        r["I_rel_model"] = (r["I_model"] / base_i
                            if base_i and np.isfinite(base_i)
                            and np.isfinite(r["I_model"]) else float("nan"))
    return rows


def ceiling_bits(n_classes: int) -> float:
    """log2(K): the largest possible I(S;R) when S is discrete with K values.

    Nothing in the Gaussian machinery knows about this bound, so it is the first
    thing to check: an estimate above it is not "a lot of information", it is the
    estimator reporting its own model error.
    """
    return float(np.log2(max(int(n_classes), 2)))


def decoder_information(R: np.ndarray, n_neurons: int | None = None,
                        train_frac: float = 0.5, seed: int = 0) -> Dict[str, float]:
    """A *bounded* estimate of I(S;R) from a linear decoder (LDA).

    Why this exists: the Gaussian formula 1/2 log det(Sn+Smu)/det(Sn) is an upper
    bound that becomes arbitrarily loose once the classes are well separated --
    in our network it returns 14-21 bit for a stimulus set whose hard ceiling is
    log2(100) = 6.6 bit.  A decoder cannot exceed the ceiling by construction, so
    it gives the other end of the bracket:

        I_dec <= I(S;R) <= I_gauss

    Three conditions are reported, because they answer different questions:

    intact    train and test on the measured (correlated) responses
    shuffled  train and test on responses whose trials were permuted inside each
              stimulus, independently per neuron -- the paper's control
    diag      train on shuffled, test on intact (the "decoder that never learned
              the correlations" of D2d)

    ``I_dec`` is computed from the confusion matrix and has its own upward bias
    when there are few test trials per cell; ``null`` is that bias (labels
    permuted), so subtract it before comparing conditions.
    """
    from sklearn.discriminant_analysis import LinearDiscriminantAnalysis as LDA

    K, T, N = R.shape
    n = int(min(n_neurons or N, N))
    rng = np.random.default_rng(seed)
    cols = np.sort(rng.choice(N, size=n, replace=False))
    A = R[:, :, cols]
    y = np.repeat(np.arange(K), T)

    mask = np.zeros((K, T), dtype=bool)
    for k in range(K):
        mask[k, rng.permutation(T)[:max(2, int(T * float(train_frac)))]] = True
    tr, te = mask.reshape(-1), ~mask.reshape(-1)

    def shuffled(a):
        out = np.empty_like(a)
        for k in range(K):
            for j in range(a.shape[2]):
                out[k, :, j] = a[k, rng.permutation(T), j]
        return out

    Xs = shuffled(A)
    Xi = A.reshape(K * T, n)
    Xsj = Xs.reshape(K * T, n)

    def run(Xtr, Xte):
        clf = LDA(solver="lsqr", shrinkage="auto").fit(Xtr[tr], y[tr])
        pred = clf.predict(Xte[te])
        acc = float((pred == y[te]).mean())
        return acc, decoder_mi(confusion_matrix(y[te], pred, K)), pred

    acc_i, i_i, pred_i = run(Xi, Xi)
    acc_s, i_s, _ = run(Xsj, Xsj)
    acc_d, i_d, _ = run(Xsj, Xi)
    # Bias scale of the plug-in confusion MI: keep the classifier's own marginal
    # (which is what makes the bias large) and only break the pairing with the
    # truth.  Reported, NOT subtracted: the bias is not additive at the ceiling
    # (a diagonal confusion matrix has zero bias), so subtracting a chance-level
    # floor would understate a decoder that is already perfect.  Accuracy is the
    # unbiased headline; I_dec is the lower bound.
    rng2 = np.random.default_rng(seed + 1)
    i_null = decoder_mi(confusion_matrix(rng2.permutation(y[te]), pred_i, K))
    return dict(n_neurons=n, n_classes=K, acc=acc_i, acc_shuffled=acc_s,
                acc_diag=acc_d, dacc=acc_i - acc_s,
                I_dec=i_i, I_dec_shuffled=i_s, I_dec_diag=i_d,
                I_dec_null=i_null, ceiling=ceiling_bits(K))


def titration(R: np.ndarray, sigmas: Sequence[float], n_neurons: int | None = None,
              train_frac: float = 0.5, seed: int = 0, n_rep: int = 1,
              k: int | None = None, n_mc: int = 150,
              shrink: float = 1e-3) -> List[Dict]:
    """D2e -- re-price the correlation after pushing the population off the ceiling.

    At the end of training the population sits at the ceiling: a 100-class linear
    decoder is 99.3-100% correct, so *both* the correlated and the shuffled
    condition score ~6.6 bit and the cost of the correlation is invisible.  That
    is a property of the working point, not a statement that correlations are
    free.  This function adds isotropic Gaussian noise -- ``sigma`` in units of
    each neuron's own standard deviation, applied to the train *and* the test
    trials -- and runs the same LDA again, so the operating point slides down the
    psychometric curve:

        sigma = 0      at ceiling, dI ~ 0   (unmeasurable, not "no cost")
        sigma ~ 1-2    steep part, |dI| maximal
        sigma >~ 3     both conditions collapse, |dI| -> 0

    i.e. the inverted U the theory predicts for an information-limiting
    correlation.

    Two independent readouts are produced on the *same* noisy responses, which is
    the point of the design:

    ``dI``       decoder side, I(S;Ŝ) from a 100-class LDA confusion matrix
    ``dI_disc``  model side, the bounded mixture MI of :func:`mi_mixture`
    ``I_gauss``  the continuous-S determinant, kept only to show where that
                 bound comes back to the ceiling (it is 20 bit at sigma = 0)

    ``dI_disc`` is the one that can be given a clean interpretation: the model
    MI is exact for the fitted Gaussian, so a negative value is a statement about
    the covariance rather than about the classifier's efficiency.  The two
    curves differ in magnitude (the decoder is an inefficient reader, so it
    loses more) but they must agree in sign -- if they do not, one of them is
    wrong.

    Rows are averaged over ``n_rep`` independent noise draws; the spread across
    draws is returned as ``acc_sd`` / ``dI_sd`` / ``dI_disc_sd``.
    """
    from sklearn.discriminant_analysis import LinearDiscriminantAnalysis as LDA

    K, T, N = R.shape
    n = int(min(n_neurons or N, N))
    rng = np.random.default_rng(seed)
    cols = np.sort(rng.choice(N, size=n, replace=False))
    A = np.asarray(R[:, :, cols], dtype=float)
    sd = A.reshape(-1, n).std(0) + 1e-9
    y = np.repeat(np.arange(K), T)

    mask = np.zeros((K, T), dtype=bool)          # one split, reused for every sigma
    for kk in range(K):
        mask[kk, rng.permutation(T)[:max(2, int(T * float(train_frac)))]] = True
    tr, te = mask.reshape(-1), ~mask.reshape(-1)

    def shuffle(a, gen):
        out = np.empty_like(a)
        for kk in range(K):
            for j in range(a.shape[2]):
                out[kk, :, j] = a[kk, gen.permutation(T), j]
        return out

    rows: List[Dict] = []
    for s in sigmas:
        a_i, a_s, a_d, i_i, i_s, i_d, g_i, g_s, b_i, b_abs = ([] for _ in range(10))
        for rep in range(max(1, int(n_rep))):
            gen = np.random.default_rng(seed + 1000 + 17 * rep)
            X = A + float(s) * sd[None, None, :] * gen.standard_normal(A.shape)
            Xs = shuffle(X, gen)
            Xi, Xsj = X.reshape(K * T, n), Xs.reshape(K * T, n)

            def run(Xtr, Xte):
                clf = LDA(solver="lsqr", shrinkage="auto").fit(Xtr[tr], y[tr])
                pred = clf.predict(Xte[te])
                return (float((pred == y[te]).mean()),
                        decoder_mi(confusion_matrix(y[te], pred, K)))

            acc, i_int = run(Xi, Xi)
            acc_s, i_sh = run(Xsj, Xsj)
            acc_d, i_dg = run(Xsj, Xi)
            g = delta_i(X, k=k)
            b = delta_i_bounded(X, n_mc=n_mc, seed=seed + rep, shrink=shrink)
            a_i.append(acc); a_s.append(acc_s); a_d.append(acc_d)
            i_i.append(i_int); i_s.append(i_sh); i_d.append(i_dg)
            g_i.append(g["I"]); g_s.append(g["I_shuffled"])
            b_i.append(b["dI_model"]); b_abs.append(b["I_model"])

        ceil = ceiling_bits(K)
        acc, acc_s = float(np.mean(a_i)), float(np.mean(a_s))
        i_int, i_sh = float(np.mean(i_i)), float(np.mean(i_s))
        b_d = float(np.mean(b_i))
        rows.append(dict(
            sigma=float(s), n_neurons=n, n_classes=K, n_trials=T,
            n_rep=max(1, int(n_rep)),
            acc=acc, acc_shuffled=acc_s, acc_diag=float(np.mean(a_d)),
            acc_sd=float(np.std(a_i, ddof=1)) if len(a_i) > 1 else 0.0,
            dacc=acc - acc_s,
            dacc_rel=(acc - acc_s) / acc_s if acc_s > 0 else float("nan"),
            I_dec=i_int, I_dec_shuffled=i_sh, I_dec_diag=float(np.mean(i_d)),
            dI=i_int - i_sh,
            dI_sd=float(np.std(np.subtract(i_i, i_s), ddof=1)) if len(i_i) > 1 else 0.0,
            dI_frac_ceiling=(i_int - i_sh) / ceil,
            dI_model=b_d,
            dI_model_sd=(float(np.std(b_i, ddof=1)) if len(b_i) > 1 else 0.0),
            I_model=float(np.mean(b_abs)), model_saturated=bool(np.mean(b_abs) >= ceil - 0.05),
            I_gauss=float(np.mean(g_i)), I_gauss_shuffled=float(np.mean(g_s)),
            gauss_above_ceiling=bool(np.mean(g_i) > ceil),
            ceiling=ceil,
        ))
    return rows


# --------------------------------------------------------------------------- #
# D7a - the textbook version: sweep a *uniform* correlation c
# --------------------------------------------------------------------------- #
def _clip_psd(S: np.ndarray) -> Tuple[np.ndarray, bool, float]:
    """Nearest PSD matrix (negative eigenvalues clipped) plus the original min.

    The clip lands on a tiny positive floor rather than exactly zero: a strictly
    singular matrix makes ``log det`` undefined, which would hide a legitimate
    "this correlation is impossible" answer behind a NaN.
    """
    w, V = np.linalg.eigh(np.atleast_2d(S))
    if w.min() >= -1e-8:
        return np.atleast_2d(S), True, float(w.min())
    floor = max(1e-12, 1e-8 * float(np.max(np.abs(w))))
    return V @ np.diag(np.clip(w, floor, None)) @ V.T, False, float(w.min())


def uniform_sweep(R: np.ndarray, cs: Sequence[float], n_pairs: int = 10,
                  seed: int = 0, n_mc: int = 150, shrink: float = 1e-3) -> List[Dict]:
    """Information and d'^2 when the noise is given a *uniform* correlation c.

    This is the manipulation the textbook describes (Averbeck Fig. 2): every
    pair gets the same correlation, positive or negative, everything else held
    fixed.  It has a hard mathematical limit that is worth reporting on its own:
    a uniform correlation matrix is a covariance only for ``c > -1/(N-1)``, so
    with N = 96 the most negative *uniform* correlation that exists is -0.0105.
    Requests below that are clipped, and ``psd_ok`` says so -- "negative
    correlation is much more expensive than positive" is a result, not a bug.

    ``I`` is the bounded model MI at the target covariance.  It used to be
    ``gaussian_mi(recolor(R, St))``: re-colouring resamples 20 000 vectors for a
    number that is already determined by the moments, and the Gaussian formula
    then reported 13-20 bit.  Evaluating :func:`mi_mixture` on ``(mu, St)``
    gives the same model MI directly, without the resampling noise and without
    leaving the ceiling.
    """
    S, mu = noise_mean(R)
    d = np.diag(S)
    n = d.size
    bound = -1.0 / (n - 1) if n > 1 else float("-inf")
    rng = np.random.default_rng(seed)
    pairs = _sample_pairs(R.shape[0], n_pairs, rng)
    cen = ceiling_bits(R.shape[0])
    rows: List[Dict] = []
    for c in cs:
        St, psd, min_eig = _clip_psd(uniform_cov(d, c))
        d2 = [dprime_proj(St, mu[i] - mu[j]) for i, j in pairs]
        ceff = [effective_correlation(St, mu[i] - mu[j])[0] for i, j in pairs]
        # Below c_min the requested correlation simply does not exist, and the
        # clipped stand-in has a near-zero eigenvalue that makes log det blow up.
        # Report the *feasibility* and leave I empty instead of quoting 10 bit.
        i_val = (mi_mixture(mu, St, n_mc=n_mc, shrink=shrink, seed=seed)["I"]
                 if psd else float("nan"))
        rows.append(dict(c=float(c), c_min_uniform=float(bound), psd_ok=psd,
                         min_eig=min_eig, c_realized=mean_offdiag_corr(St),
                         d2=float(np.nanmean(d2)), c_eff=float(np.nanmean(ceff)),
                         I_model=i_val, ceiling=cen,
                         I_saturated=bool(np.isfinite(i_val) and i_val >= cen - 0.05)))
    base_d2 = next((r["d2"] for r in rows if abs(r["c"]) < 1e-12), float("nan"))
    base_i = next((r["I_model"] for r in rows if abs(r["c"]) < 1e-12), float("nan"))
    for r in rows:
        r["d2_rel"] = r["d2"] / base_d2 if base_d2 and np.isfinite(base_d2) else float("nan")
        r["I_rel_model"] = (r["I_model"] / base_i
                            if base_i and np.isfinite(base_i)
                            and np.isfinite(r["I_model"]) else float("nan"))
    return rows


# --------------------------------------------------------------------------- #
# D7c - does a real decoder agree with the geometry?
# --------------------------------------------------------------------------- #
def decoder_alpha(R: np.ndarray, alphas: Sequence[float], train_frac: float = 0.7,
                  seed: int = 0, C: float = 1.0) -> List[Dict]:
    """Accuracy and I(S;S_hat) of a linear SVM on re-coloured activations.

    The geometry says d'^2(alpha) = d'^2(0)/(1 + alpha c_eff); a decoder can only
    confirm that for a *linear* readout.  Two numbers are reported per alpha
    because re-colouring can push activations below zero, which a ReLU network
    would never emit: ``acc_raw`` treats them as features, ``acc_relu`` clips
    first.  If the two disagree in *sign of the slope*, the manipulation is
    outside the regime where the Gaussian geometry applies, and the honest thing
    is to say so rather than quote one of them.
    """
    from sklearn.svm import LinearSVC

    K, T, N = R.shape
    rng = np.random.default_rng(seed)
    S, mu = noise_mean(R)
    d = np.diag(S)
    n_tr = max(2, int(round(T * float(train_frac))))
    mask = np.zeros((K, T), dtype=bool)               # identical split for all alpha
    for k in range(K):
        mask[k, rng.permutation(T)[:n_tr]] = True
    tr, te = mask.reshape(-1), ~mask.reshape(-1)
    y = np.repeat(np.arange(K), T)
    rows: List[Dict] = []
    for a in alphas:
        St, psd, min_eig = _clip_psd(np.diag(d) + float(a) * (S - np.diag(d)))
        row = dict(alpha=float(a), psd_ok=psd, min_eig=min_eig)
        if not psd:
            # the target covariance does not exist at this alpha; a decoder
            # trained on the clipped stand-in would report a meaningless number
            row.update(acc_raw=float("nan"), acc_relu=float("nan"),
                       I_raw=float("nan"), I_relu=float("nan"))
            rows.append(row)
            continue
        X = recolor(R, St).reshape(K * T, N)
        for tag, Z in (("raw", X), ("relu", np.clip(X, 0.0, None))):
            mu_, sd_ = Z[tr].mean(0), Z[tr].std(0) + 1e-6
            Ztr, Zte = (Z[tr] - mu_) / sd_, (Z[te] - mu_) / sd_
            clf = LinearSVC(C=float(C), dual=False, max_iter=5000)
            clf.fit(Ztr, y[tr])
            pred = clf.predict(Zte)
            row[f"acc_{tag}"] = float((pred == y[te]).mean())
            row[f"I_{tag}"] = decoder_mi(confusion_matrix(y[te], pred, K))
        rows.append(row)
    return rows


def confusion_matrix(y_true: np.ndarray, y_pred: np.ndarray, n_classes: int) -> np.ndarray:
    """K x K confusion matrix (rows = truth, columns = prediction)."""
    C = np.zeros((int(n_classes), int(n_classes)), dtype=float)
    np.add.at(C, (np.asarray(y_true, dtype=int), np.asarray(y_pred, dtype=int)), 1.0)
    return C


# --------------------------------------------------------------------------- #
# decoder-side information (lower bound from a confusion matrix)
# --------------------------------------------------------------------------- #
def decoder_mi(C: np.ndarray) -> float:
    """I(S; S_hat) from a K x K confusion matrix, in bits.

    S -> r -> S_hat is a Markov chain, so by the data-processing inequality this
    is a *lower bound* on I(S; r).  Unlike accuracy it uses the whole confusion
    pattern, which is where most of the information sits when K is large: in a
    10-class check, accuracy 0.276 alone pinned I to [0.18, 2.47] bit while the
    confusion matrix recovered 0.745 of the true 0.782.
    """
    C = np.asarray(C, dtype=float)
    tot = C.sum()
    if tot <= 0:
        return float("nan")
    P = C / tot
    ps = P.sum(axis=1, keepdims=True)
    pt = P.sum(axis=0, keepdims=True)
    with np.errstate(divide="ignore", invalid="ignore"):
        term = P * np.log2(P / (ps * pt))
    return float(np.nansum(term))


# --------------------------------------------------------------------------- #
# data collection (the only expensive part)
# --------------------------------------------------------------------------- #
def collect_trials(cfg, model, images, device, n_neurons: int = 128,
                   n_trials: int = 200, chunk: int = 100,
                   layer_names: Sequence[str] = LAYER_NAMES, seed: int = 0):
    """Run MC dropout and store a ``K x T x N`` activation tensor per layer.

    Neurons are indexed the same way as the rest of the pipeline (channel x the
    centre row, `N_OFFSET` positions to the right), and a fixed random subset is
    kept so that successive runs are comparable.  One forward pass fills every
    layer at once -- looping over layers would cost 5x the compute.

    Returns ``(tensors, selection, meta)``.  ``meta[layer]`` records the channel
    and the horizontal offset of every kept neuron, which is what the subset
    design of D5d needs ("same position across channels" vs "one per channel").
    """
    import torch

    model.eval()
    model.set_mc(True)
    specs = layer_specs(model, device)
    rng = np.random.default_rng(seed)
    sel: Dict[str, np.ndarray] = {}
    for name, li in zip(layer_names, LAYER_IDS):
        n = int(specs[li]["n"])
        sel[name] = np.sort(rng.choice(n, size=min(int(n_neurons), n), replace=False))

    K = int(images.shape[0])
    bufs = {name: np.empty((K, int(n_trials), sel[name].size), dtype=np.float32)
            for name in layer_names}
    for k in range(K):
        img = images[k:k + 1].to(device)
        for start in range(0, int(n_trials), int(chunk)):
            b = min(int(chunk), int(n_trials) - start)
            x = img.expand(b, -1, -1, -1)
            with torch.no_grad():
                _, acts = model(x, capture=True)
            for name, li in zip(layer_names, LAYER_IDS):
                spec = specs[li]
                a = acts[li][:, torch.as_tensor(spec["ch"], device=device),
                             torch.as_tensor(spec["y"], device=device),
                             torch.as_tensor(spec["x"], device=device)]
                bufs[name][k, start:start + b] = a[:, sel[name]].float().cpu().numpy()
        if (k + 1) % 20 == 0 or k + 1 == K:
            print(f"[information] collected {k + 1}/{K} images", flush=True)

    meta: Dict[str, Dict[str, np.ndarray]] = {}
    for name, li in zip(layer_names, LAYER_IDS):
        spec = specs[li]
        idx = sel[name]
        meta[name] = dict(
            ch=np.asarray(spec["ch"])[idx].astype(np.int32),
            off=(np.asarray(spec["x"])[idx] - int(spec["cx"])).astype(np.int32),
            y=np.asarray(spec["y"])[idx].astype(np.int32),
        )
    return bufs, sel, meta


# --------------------------------------------------------------------------- #
# light version, for the training sweeps of D6
# --------------------------------------------------------------------------- #
def quick_summary(cfg, model, images, device, n_neurons: int = 24,
                  n_trials: int = 60, chunk: int = 60,
                  seed: int = 0, n_mc: int = 120) -> Dict[str, Dict[str, float]]:
    """I, ΔI and c_eff per layer with a small budget (~1 min on GPU).

    Used by `sweep`, whose whole point is to compare *many* training recipes: the
    full protocol would cost more than the training itself, while the sign and
    rough size of ΔI survive a much smaller sample.  Report these numbers as
    "which direction does this recipe move the information", not as absolute
    bits -- the latter needs the full run.

    The bounded estimator is used even here: with a small sample the determinant
    formula drifts further above log2 K, and a preview that reports 20 bit for a
    6.6-bit problem is worse than no preview at all.
    """
    acts, _sel, _meta = collect_trials(cfg, model, images, device,
                                       n_neurons=int(n_neurons),
                                       n_trials=int(n_trials), chunk=int(chunk),
                                       seed=int(seed))
    rng = np.random.default_rng(seed)
    out: Dict[str, Dict[str, float]] = {}
    for name, R in acts.items():
        S, mu = noise_mean(R)
        # `delta_i_bounded` computes its own moments; passing S/mu here was left
        # over from the version that re-used them and now raises TypeError, which
        # killed the whole `sweep` information block (Fano/eig1 survived because
        # they come from analyse_population instead).
        d = delta_i_bounded(R, n_mc=n_mc, seed=int(seed))
        pairs = _sample_pairs(R.shape[0], 6, rng)
        ceff = [effective_correlation(S, mu[i] - mu[j])[0] for i, j in pairs]
        out[name] = dict(I=d["I"], I_shuffled=d["I_shuffled"],
                         dI_model=d["dI_model"], dI_model_rel=d["dI_model_rel"],
                         c_eff=float(np.nanmean(ceff)),
                         c_bar=mean_offdiag_corr(S), ceiling=d["ceiling"],
                         I_saturated=d["I_saturated"])
    return out


# --------------------------------------------------------------------------- #
# self-test: synthetic data with a known answer
# --------------------------------------------------------------------------- #
def self_test(verbose: bool = True) -> Dict[str, float]:
    """Validate the estimators against a known truth (no network involved).

    * a 2-class Gaussian whose MI is analytic: I = 1/2 log2(1 + d'^2/4);
    * the binned estimator, to show why it must never be used above N = 3;
    * the d'->bits conversion, which should be exact up to sampling noise.
    """
    rng = np.random.default_rng(0)
    out: Dict[str, float] = {}

    # (a) gaussian_mi vs the analytic 2-class answer
    for d2 in (1.0, 2.0, 4.0):
        N, T = 40, 4000
        f = rng.normal(size=N)
        f /= np.linalg.norm(f)
        mu = np.stack([np.zeros(N), np.sqrt(d2) * f])
        R = mu[:, None, :] + rng.normal(size=(2, T, N))
        est = gaussian_mi(R)
        out[f"mi_d2_{int(d2)}"] = float(est)
        out[f"theory_d2_{int(d2)}"] = dprime_to_bits(d2)

    # (b) binned vs gaussian at increasing N (same true MI = 0.5 bit).
    #     n_max is raised on purpose: the point is to *show* the collapse.
    v = 2 ** (2 * 0.5) - 1
    for N in (2, 8):
        T = 500
        f = np.ones(N) / np.sqrt(N)
        a = np.linspace(-1, 1, 10)
        mu = np.outer(a / a.std() * np.sqrt(v), f)
        R = mu[:, None, :] + rng.normal(size=(10, T, N))
        out[f"binned_N{N}"] = mi_binned(R, n_max=N)
        out[f"gauss_N{N}"] = gaussian_mi(R)

    # (c) the alpha-sweep identity: d'^2(alpha) / d'^2(0) = 1 / (1 + alpha c_eff)
    N = 60
    f = np.ones(N) / np.sqrt(N)
    A = np.random.default_rng(1).normal(size=(N, 4))
    # a mode *along* f (so c_eff is not degenerate) plus some random structure
    S = np.eye(N) + 0.5 * np.outer(f, f) + 0.1 * (A @ A.T) / N
    c, _ = effective_correlation(S, f)
    D = np.diag(np.diag(S))
    d0 = dprime_proj(D, f)                       # baseline is alpha = 0 (independent)
    St = D + 0.5 * (S - D)
    out["alpha_law_empirical"] = dprime_proj(St, f) / d0
    out["alpha_law_theory"] = 1.0 / (1.0 + 0.5 * c)
    out["c_eff"] = c

    # (d) the surgery must not move anything except the off-diagonals, and
    #     "uniform c = 0" must reproduce the shuffled information exactly.
    K2, T2 = 8, 300
    R2 = rng.normal(size=(K2, T2, 20)) + rng.normal(size=(K2, 1, 20)) * 2.0
    S2, mu2 = noise_mean(R2)
    idx = rng.choice(T2, T2, replace=False)[:T2]
    Re = recolor(R2, np.diag(np.diag(S2)))
    S3, mu3 = noise_mean(Re)
    out["recolor_diag_err"] = float(np.max(np.abs(np.diag(S3) - np.diag(S2))
                                          / np.maximum(np.diag(S2), 1e-12)))
    out["recolor_mean_err"] = float(np.max(np.abs(mu3 - mu2)))
    # both sides must use the same estimator: the diag-covariance model MI
    S2d, mu2d = noise_mean(R2)
    out["uniform0_vs_shuffled"] = float(
        uniform_sweep(R2, [0.0], n_pairs=4, seed=0, n_mc=200)[0]["I_model"]
        - mi_mixture(mu2d, np.diag(np.diag(S2d)), n_mc=200, seed=0)["I"])
    # (e) a perfect confusion matrix carries log2(K) bits, a constant one carries 0
    out["decoder_mi_perfect"] = decoder_mi(np.eye(10) * 10.0)
    out["decoder_mi_chance"] = decoder_mi(np.ones((10, 10)))
    out["decoder_mi_expect"] = float(np.log2(10))

    # (f) the bounded estimator against the exact 2-class answer.
    #     For two equiprobable Gaussians separated by delta (in noise sd) the
    #     posterior is sigmoid(delta*(delta/2 + z)), so the MI is a 1-D integral
    #     that can be computed to machine precision -- no Gaussian-S shortcut.
    def binary_reference(delta: float, n: int = 200001) -> float:
        z = np.linspace(-9.0, 9.0, n)
        w = np.exp(-0.5 * z ** 2)
        w /= w.sum()
        p = 1.0 / (1.0 + np.exp(-delta * (0.5 * delta + z)))
        p = np.clip(p, 1e-12, 1.0 - 1e-12)
        h = -(p * np.log2(p) + (1.0 - p) * np.log2(1.0 - p))
        return float(1.0 - (w * h).sum())

    for delta in (1.0, 2.0, 3.0):
        N, T = 12, 3000
        u = np.zeros(N); u[0] = 1.0
        mu = np.stack([-0.5 * delta * u, 0.5 * delta * u])
        Rb = mu[:, None, :] + np.random.default_rng(int(10 * delta)).normal(size=(2, T, N))
        est = mi_gaussian_discrete(Rb, n_mc=400, seed=0)["I"]
        out[f"bounded_binary_d{int(delta)}"] = float(est)
        out[f"exact_binary_d{int(delta)}"] = binary_reference(delta)
        out[f"gaussS_binary_d{int(delta)}"] = float(gaussian_mi(Rb))

    # (g) cross-fitting must converge to the truth *from below*, while the
    #     in-sample model MI stays optimistic.  Truth here is exact: the data are
    #     drawn from the very model that `mi_mixture` evaluates.
    rng_c = np.random.default_rng(11)
    Kc, Nc = 6, 3
    Ac = rng_c.normal(size=(Nc, Nc))
    Sc = Ac @ Ac.T / Nc + 0.5 * np.eye(Nc)
    muc = rng_c.normal(size=(Kc, Nc)) * 1.2
    Lc = np.linalg.cholesky(Sc)
    out["crossfit_truth"] = float(mi_mixture(muc, Sc, n_mc=8000, shrink=0.0, seed=1)["I"])
    for Tc in (100, 2000):
        Rc = muc[:, None, :] + rng_c.standard_normal((Kc, Tc, Nc)) @ Lc.T
        cf = mi_crossfit(Rc, n_split=2, shrink=1e-3, seed=3)["I"]
        Sc_hat, mu_c = noise_mean(Rc)
        ms = mi_mixture(mu_c, Sc_hat, n_mc=800, shrink=1e-3, seed=3)["I"]
        out[f"crossfit_T{Tc}"] = float(cf)
        out[f"insample_T{Tc}"] = float(ms)
    out["crossfit_below_truth"] = float(
        out["crossfit_T100"] <= out["crossfit_truth"] + 1e-3
        and out["crossfit_T2000"] <= out["crossfit_truth"] + 1e-3)
    out["crossfit_converges"] = float(
        abs(out["crossfit_T2000"] - out["crossfit_truth"]) <
        abs(out["crossfit_T100"] - out["crossfit_truth"]))

    # (h) dI_model must reproduce a *known* difference between two covariance
    #     models, while the cross-fitted difference (dI_fit) is biased by the
    #     model-complexity penalty.  This is P3 as a regression test.
    rng_d = np.random.default_rng(5)
    Kd, Nd = 8, 4
    mud = rng_d.normal(size=(Kd, Nd))
    ud = rng_d.normal(size=Nd); ud /= np.linalg.norm(ud)
    Sd = 0.7 * np.eye(Nd) + 1.6 * np.outer(ud, ud)
    true_d = (mi_mixture(mud, Sd, n_mc=20000, shrink=0.0, seed=1)["I"]
              - mi_mixture(mud, np.diag(np.diag(Sd)), n_mc=20000, shrink=0.0, seed=1)["I"])
    Rd = mud[:, None, :] + rng_d.standard_normal((Kd, 200, Nd)) @ np.linalg.cholesky(Sd).T
    dd = delta_i_bounded(Rd, n_mc=800, seed=2)
    out["dI_true"] = float(true_d)
    out["dI_model_est"] = float(dd["dI_model"])
    out["dI_fit_est"] = float(dd["dI_fit"])
    out["dI_model_err"] = float(abs(dd["dI_model"] - true_d))
    out["dI_fit_err"] = float(abs(dd["dI_fit"] - true_d))
    out["dI_model_wins"] = float(out["dI_model_err"] < out["dI_fit_err"])

    # (i) invariants that must hold for every call
    Rg = np.random.default_rng(3).normal(size=(20, 150, 6)) + \
        np.random.default_rng(4).normal(size=(20, 1, 6)) * 2.0
    lo = mi_gaussian_discrete(Rg, n_mc=400, seed=0)["I"]
    hi = mi_gaussian_discrete(Rg, n_mc=400, seed=0, sigma=6.0)["I"]
    out["bounded_noiseless"] = float(lo)
    out["bounded_noisy"] = float(hi)
    out["bounded_ceiling_ok"] = float(max(lo, hi) <= np.log2(20) + 1e-9)
    out["bounded_monotone_ok"] = float(hi <= lo + 1e-9)
    out["bounded_vs_gauss_gap"] = float(gaussian_mi(Rg) - lo)

    if verbose:
        print("[information] self-test")
        print(f"  gaussian_mi vs analytic (d'^2 = 1/2/4): "
              f"{out['mi_d2_1']:.3f}/{out['theory_d2_1']:.3f}"
              f"  {out['mi_d2_2']:.3f}/{out['theory_d2_2']:.3f}"
              f"  {out['mi_d2_4']:.3f}/{out['theory_d2_4']:.3f}")
        print(f"  binned vs gaussian (true 0.50): N=2 {out['binned_N2']:.2f}/{out['gauss_N2']:.2f}"
              f"   N=8 {out['binned_N8']:.2f}/{out['gauss_N8']:.2f}")
        print(f"  alpha law: empirical {out['alpha_law_empirical']:.4f} vs "
              f"theory {out['alpha_law_theory']:.4f} (c_eff {out['c_eff']:.3f})")
        print(f"  recolor keeps diag/mean: err {out['recolor_diag_err']:.1e} / "
              f"{out['recolor_mean_err']:.1e};  uniform c=0 vs shuffled: "
              f"{out['uniform0_vs_shuffled']:+.4f} bit")
        print(f"  decoder_mi: perfect {out['decoder_mi_perfect']:.2f} bit, "
              f"chance {out['decoder_mi_chance']:+.2f} bit (expect {out['decoder_mi_expect']:.2f}/0)")
        print("  bounded estimator vs exact 2-class (delta = 1/2/3): "
              + "  ".join(f"{out[f'bounded_binary_d{int(d)}']:.3f}/"
                          f"{out[f'exact_binary_d{int(d)}']:.3f}" for d in (1.0, 2.0, 3.0))
              + "   (Gaussian-S would say "
              + "/".join(f"{out[f'gaussS_binary_d{int(d)}']:.2f}" for d in (1.0, 2.0, 3.0)) + ")")
        print(f"  cross-fit vs exact truth {out['crossfit_truth']:.3f}: "
              f"T=100 {out['crossfit_T100']:.3f}, T=2000 {out['crossfit_T2000']:.3f} "
              f"(in-sample ref {out['insample_T2000']:.3f}); below truth: "
              f"{bool(out['crossfit_below_truth'])}, converges: "
              f"{bool(out['crossfit_converges'])}")
        print(f"  dI_model vs known truth {out['dI_true']:+.4f}: model "
              f"{out['dI_model_est']:+.4f} (err {out['dI_model_err']:.4f}) vs "
              f"cross-fitted {out['dI_fit_est']:+.4f} (err {out['dI_fit_err']:.4f}); "
              f"model wins: {bool(out['dI_model_wins'])}")
        print(f"  bounded invariants: I(sigma=0) {out['bounded_noiseless']:.3f} <= log2 K "
              f"{np.log2(20):.3f} -> {bool(out['bounded_ceiling_ok'])}; "
              f"I(sigma=6) {out['bounded_noisy']:.3f} drops -> {bool(out['bounded_monotone_ok'])}")
    return out
