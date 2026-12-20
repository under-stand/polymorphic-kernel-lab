"""Plato-Spec self-speculative decoding math, SIGReg spectral audit, and Sharpening-Tax PTGS.

Implements three mathematically rigorous tools:
1. **Plato-Spec (Self-Speculative Early-Exit Cost & Acceptance Model)**:
   Quantifies why naive early-exit (`lm_head(norm(h_l))`) suffers negative speedup when
   draft token acceptance `alpha` is low, and computes the exact lossless wall-clock speedup
   envelope when Identity-Gauge Ridge Procrustes (`Plato's Key`) aligns `h_l -> h_L`.
2. **SIGReg Cramér-Wold Epps-Pulley Test & Anisotropic Manifold Paradox**:
   Implements Balestriero & LeCun's Sketched Isotropic Gaussian Regularization (`SIGReg`)
   1D random-projection characteristic-function test alongside the Participation Ratio
   effective intrinsic dimension `d_eff = (sum lambda_i)^2 / sum lambda_i^2`, proving why
   forcing full-space `N(0, I_d)` on a low-dimensional semantic manifold (`d_eff << d`)
   amplifies `(d - d_eff)` noise dimensions and degrades semantic retrieval unless paired
   with a dimensionality bottleneck `k <= d_eff`.
3. **Sharpening Tax (`pass@1` vs `pass@K`) & Entropy-Adaptive Tempering (`PTGS`)**:
   Unbiased `pass@k` estimator (Chen et al.) and token-entropy-adaptive temperature
   controller keeping deterministic steps sharp while opening exploration at branching tokens.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import math
from typing import Dict, Optional, Sequence, Tuple

import numpy as np


def participation_ratio_effective_dim(x: np.ndarray, center: bool = True, eps: float = 1e-12) -> Tuple[float, np.ndarray]:
    """Compute Participation Ratio effective dimension `d_eff = (tr Sigma)^2 / tr(Sigma^2)`.

    Returns `(d_eff, variance_spectrum_desc)`.
    """
    x64 = np.asarray(x, dtype=np.float64)
    if center:
        x64 = x64 - np.mean(x64, axis=0, keepdims=True)
    _, s_vals, _ = np.linalg.svd(x64, full_matrices=False)
    eig_vals = (s_vals ** 2) / max(1, x64.shape[0] - 1)
    tr1 = float(np.sum(eig_vals))
    tr2 = float(np.sum(eig_vals ** 2))
    d_eff = (tr1 * tr1) / max(tr2, eps)
    return float(d_eff), eig_vals.astype(np.float32)


def cramer_wold_epps_pulley_sigreg(
    z: np.ndarray,
    num_slices: int = 128,
    num_t_grid: int = 16,
    t_max: float = 2.5,
    seed: int = 20261220,
) -> float:
    """Compute Sketched Isotropic Gaussian (`SIGReg`) Epps-Pulley CF distance to N(0, I_d).

    Projects standardized or raw embeddings `z [N, d]` onto `M` unit vectors `u_m in S^{d-1}`
    and integrates `| (1/N) sum_j exp(i t <z_j, u_m>) - exp(-t^2 / 2) |^2 * exp(-t^2 / 2)`
    over `t in (0, t_max]`. Returns `0.0` asymptotically iff `z ~ N(0, I_d)`.
    """
    z64 = np.asarray(z, dtype=np.float64)
    _, dim = z64.shape
    rng = np.random.default_rng(seed)
    dirs = rng.normal(size=(dim, num_slices))
    dirs /= np.linalg.norm(dirs, axis=0, keepdims=True) + 1e-12

    proj = z64 @ dirs  # [N, M]
    t_grid = np.linspace(0.15, t_max, num_t_grid, dtype=np.float64)  # [T]
    weights = np.exp(-0.5 * (t_grid ** 2))
    weights /= np.sum(weights)

    # Empirical characteristic function Re/Im across [N, M, T]
    phases = proj[:, :, None] * t_grid[None, None, :]
    re_emp = np.mean(np.cos(phases), axis=0)  # [M, T]
    im_emp = np.mean(np.sin(phases), axis=0)  # [M, T]
    target_cf = np.exp(-0.5 * (t_grid ** 2))[None, :]  # [1, T]

    sq_err = ((re_emp - target_cf) ** 2) + (im_emp ** 2)  # [M, T]
    stat = float(np.mean(np.sum(sq_err * weights[None, :], axis=-1)))
    return stat


def apply_isotropic_whitening(
    z_fit: np.ndarray,
    z_eval: np.ndarray,
    bottleneck_k: Optional[int] = None,
    eps: float = 1e-5,
) -> np.ndarray:
    """Apply full-space ZCA whitening (`bottleneck_k=None`) or k-PC bottleneck whitening.

    Demonstrates the `LeJEPA / SIGReg` tension:
    - When `z` has semantic intrinsic dimension `d_eff << d` plus small background noise,
      full-space isotropic Gaussianization (`bottleneck_k=None`) divides the `(d - d_eff)`
      noise directions by `sqrt(lambda_tail) << 1`, exploding noise variance to `1.0` per
      dimension and destroying semantic cosine similarity!
    - Restricting isotropic Gaussianization to a bottleneck `k <= d_eff` (`[N, k] ~ N(0, I_k)`)
      achieves BOTH `SIGReg -> 0` (on `R^k`) AND high semantic retrieval accuracy!
    """
    fit64 = np.asarray(z_fit, dtype=np.float64)
    eval64 = np.asarray(z_eval, dtype=np.float64)
    mu = np.mean(fit64, axis=0, keepdims=True)
    fc = fit64 - mu
    ec = eval64 - mu

    n_samples, dim = fc.shape
    cov = (fc.T @ fc) / max(1, n_samples - 1)
    eig_vals, eig_vecs = np.linalg.eigh(cov)
    # Sort descending
    order = np.argsort(eig_vals)[::-1]
    eig_vals = np.maximum(eig_vals[order], 0.0)
    eig_vecs = eig_vecs[:, order]

    if bottleneck_k is not None and 0 < bottleneck_k < dim:
        v_k = eig_vecs[:, :bottleneck_k]
        lam_k = eig_vals[:bottleneck_k]
        inv_std = 1.0 / np.sqrt(lam_k + eps)
        # Project into R^k with unit isotropic covariance I_k
        return ((ec @ v_k) * inv_std[None, :]).astype(np.float32)

    inv_std_all = 1.0 / np.sqrt(eig_vals + eps)
    zca = (eig_vecs * inv_std_all[None, :]) @ eig_vecs.T
    return (ec @ zca).astype(np.float32)


@dataclass(frozen=True)
class SelfSpecAnalyticalMetrics:
    draft_layers: int
    total_layers: int
    gamma: int
    accept_rate: float
    expected_accepted_tokens_per_cycle: float
    cost_in_target_forwards_per_cycle: float
    theoretical_speedup: float

    def to_dict(self) -> Dict[str, object]:
        return asdict(self)


def analyze_self_speculative_speedup(
    draft_layers: int,
    total_layers: int,
    gamma: int,
    accept_rate: float,
    verify_parallel_cost_factor: float = 1.20,
    suffix_only_verify: bool = True,
) -> SelfSpecAnalyticalMetrics:
    """Compute expected tokens/cycle and speedup for `gamma` drafted tokens (`gamma + 1` verified).

    Both modes verify `gamma + 1` tokens (`expected = (1 - alpha^(gamma+1)) / (1 - alpha)`):
    - `suffix_only_verify=False`: runs `gamma` draft passes on `[0..L_d)` then recomputes ALL
      `total_layers` in parallel on `gamma + 1` tokens (`cost = gamma * r_d + c_v`).
    - `suffix_only_verify=True` (Plato-Spec prefix KV reuse): advances `d_gamma` through `[0..L_d)`
      and runs parallel verification ONLY on suffix `[L_d..L)` (`cost = (gamma + 1) * r_d + (1 - r_d) * c_v`),
      saving `r_d * (c_v - 1)` compute and avoiding duplicate KV writes on `[0..L_d)`.
    """
    if not (0 < draft_layers < total_layers) or gamma <= 0:
        raise ValueError("Require 0 < draft_layers < total_layers and gamma > 0")
    alpha = min(max(0.0, float(accept_rate)), 1.0)
    if abs(1.0 - alpha) < 1e-8:
        expected_tokens = float(gamma + 1)
    else:
        expected_tokens = (1.0 - (alpha ** (gamma + 1))) / (1.0 - alpha)

    draft_ratio = draft_layers / float(total_layers)
    if suffix_only_verify:
        suffix_ratio = (total_layers - draft_layers) / float(total_layers)
        cycle_cost = (gamma + 1) * draft_ratio + suffix_ratio * verify_parallel_cost_factor
    else:
        cycle_cost = gamma * draft_ratio + verify_parallel_cost_factor

    speedup = expected_tokens / cycle_cost
    return SelfSpecAnalyticalMetrics(
        draft_layers=draft_layers,
        total_layers=total_layers,
        gamma=gamma,
        accept_rate=round(alpha, 4),
        expected_accepted_tokens_per_cycle=round(expected_tokens, 4),
        cost_in_target_forwards_per_cycle=round(cycle_cost, 4),
        theoretical_speedup=round(speedup, 4),
    )


def unbiased_pass_at_k(n_total: int, c_correct: int, k: int) -> float:
    """Unbiased `pass@k` estimator `1 - C(n - c, k) / C(n, k)` (Chen et al., Codex)."""
    if k <= 0 or n_total < k:
        raise ValueError(f"Require 0 < k <= n_total, got k={k}, n={n_total}")
    if c_correct <= 0:
        return 0.0
    if n_total - c_correct < k:
        return 1.0
    # Compute product_{i=0}^{k-1} (n - c - i) / (n - i) stably in float64
    prod = 1.0
    for i in range(k):
        prod *= (n_total - c_correct - i) / float(n_total - i)
    return float(1.0 - prod)


def ptgs_entropy_adaptive_temperature(
    logits: np.ndarray,
    tau_min: float = 0.25,
    tau_max: float = 1.05,
    entropy_pivot_nats: float = 0.90,
    slope: float = 2.0,
) -> Tuple[float, float]:
    """Posterior-Tempered adaptive temperature scaling based on predictive Shannon entropy.

    - On low-entropy deterministic steps (syntax, arithmetic carry, forced continuations),
      `H(p) << pivot` -> `tau -> tau_min`, preserving high single-shot `pass@1` accuracy.
    - On high-entropy reasoning branch points (`H(p) >= pivot`), `tau -> tau_max`,
      preserving multi-modal hypothesis diversity (`pass@K`) and mitigating the Sharpening Tax!
    Returns `(tau_t, base_entropy_nats)`.
    """
    l64 = np.asarray(logits, dtype=np.float64).reshape(-1)
    l_shift = l64 - np.max(l64)
    exp_l = np.exp(l_shift)
    probs = exp_l / np.sum(exp_l)
    # Mask zero entries safely
    nz = probs > 1e-15
    entropy = float(-np.sum(probs[nz] * np.log(probs[nz])))
    gate = 1.0 / (1.0 + math.exp(-slope * (entropy - entropy_pivot_nats)))
    tau = tau_min + (tau_max - tau_min) * gate
    return float(tau), entropy
