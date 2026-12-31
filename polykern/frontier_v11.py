r"""Pure NumPy FP64 mathematical references & invariants for `polymorphic-kernel-lab v1.1`:

- **C1**: Bipolar Householder Reflection DeltaNet ($\beta \in (0, 2)$) on $S_5$ vs unipolar decay & Lyapunov stability.
- **C2**: Decoupled Block-Diagonal Global-Surrogate Oblique `RLS-Memory` vs naive independent block denominator divergence.
- **C3**: Scale-Coupled `Fisher × Δδ² / ΔBytes` Lagrangian rate-distortion quantization allocation.
- **C4**: Signed downward `Doob` martingale residual probe (`max(0, V_{t-1} - V_t)`) vs unsigned jump.
- **C5**: Intrinsic rotation-invariant `AIRM` Riemannian geodesic distance vs extrinsic `Linear CKA`.
- **C6**: Discrete `FORS` first-order midpoint log-ratio jump correction for parallel block speculative drafting.
- **C7**: `TTT / Titans` nested fast-weight online L2 gradient + momentum reference.
- **C8**: `Twisted SMC` Feynman-Kac particle filtering with exact incremental weights & unbiased $\log \hat{Z}$.
- **S6**: Greedy `EPLB` redundant-expert replication & LPT rank placement balancing.

Zero `torch` / `triton` dependency at import time so pure-CPU CI (`ubuntu-latest` with `numpy`) passes cleanly.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np


# ==============================================================================
# C1: S_5 Householder Reflection Irrep Spectrum & Bipolar DeltaNet Reference
# ==============================================================================
@dataclass(frozen=True)
class HouseholderIrrepSpectrumReport:
    beta: float
    key_norm: float
    directional_eigenvalue: float
    abs_eigenvalue: float
    norm_after_t: float
    regime: str  # "contractive_tc0" | "orthogonal_reflection" | "unstable_blowup"


def analyze_s5_householder_irrep_spectrum_np(
    beta: float,
    key_norm: float = 1.0,
    horizon_t: int = 64,
) -> HouseholderIrrepSpectrumReport:
    """Analyze the 1-step rank-1 Householder eigenvalue `1 - beta * ||k||^2` and `T`-step norm."""
    eig = 1.0 - float(beta) * float(key_norm) ** 2
    abs_eig = abs(eig)
    if abs_eig > 1.005:
        regime = "unstable_blowup"
    elif eig <= -0.5:
        regime = "orthogonal_reflection"
    else:
        regime = "contractive_tc0"
    norm_t = float("inf") if abs_eig > 1.0 and horizon_t * math.log(abs_eig) > 700.0 else float(abs_eig ** horizon_t)
    return HouseholderIrrepSpectrumReport(
        beta=float(beta),
        key_norm=float(key_norm),
        directional_eigenvalue=eig,
        abs_eigenvalue=abs_eig,
        norm_after_t=norm_t,
        regime=regime,
    )


def reference_bipolar_householder_deltanet_np(
    q: np.ndarray,
    k: np.ndarray,
    v: np.ndarray,
    beta: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """Exact FP64 recurrence for Bipolar DeltaNet: `S_t = S_{t-1} + beta_t (v_t - S_{t-1} k_t) k_t^T`.

    Shapes: `q, k`: `[T, D_k]`, `v`: `[T, D_v]`, `beta`: `[T]`.
    Returns `(outputs [T, D_v], final_state [D_v, D_k])`.
    """
    q64 = np.asarray(q, dtype=np.float64)
    k64 = np.asarray(k, dtype=np.float64)
    v64 = np.asarray(v, dtype=np.float64)
    b64 = np.asarray(beta, dtype=np.float64)
    t_len, d_k = k64.shape
    d_v = v64.shape[1]
    state = np.zeros((d_v, d_k), dtype=np.float64)
    outs = np.empty((t_len, d_v), dtype=np.float64)
    for t in range(t_len):
        kt = k64[t]
        pred = state @ kt
        err = (v64[t] - pred) * b64[t]
        state = state + np.outer(err, kt)
        outs[t] = state @ q64[t]
    return outs, state


# ==============================================================================
# C2: Decoupled Block-Diagonal Global-Surrogate Oblique RLS-Memory
# ==============================================================================
def reference_block_global_surrogate_rls_np(
    k: np.ndarray,
    v: np.ndarray,
    block_size: int = 16,
    lam: float = 0.05,
    forget: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Block-diagonal RLS with GLOBAL surrogate denominator `f_t + sum_b k_b^T P_b k_b`.

    Guaranteed SPD inverse-covariance contraction across anisotropic keys.
    Returns `(state [D_v, D_k], gains [T, D_k])`.
    """
    k64 = np.asarray(k, dtype=np.float64)
    v64 = np.asarray(v, dtype=np.float64)
    t_len, d_k = k64.shape
    d_v = v64.shape[1]
    if d_k % block_size != 0:
        raise ValueError(f"D_k={d_k} must be divisible by block_size={block_size}")
    n_blk = d_k // block_size
    p_blocks = np.broadcast_to(np.eye(block_size, dtype=np.float64) / lam, (n_blk, block_size, block_size)).copy()
    state = np.zeros((d_v, d_k), dtype=np.float64)
    gains = np.empty((t_len, d_k), dtype=np.float64)
    for t in range(t_len):
        ft = 1.0 if forget is None else float(forget[t])
        kb = k64[t].reshape(n_blk, block_size)
        pk = np.einsum("bij,bj->bi", p_blocks, kb)
        quad_sum = float(np.sum(kb * pk))
        denom = ft + quad_sum
        gb = pk / denom
        p_blocks = (p_blocks - np.einsum("bi,bj->bij", gb, pk)) / ft
        g_vec = gb.reshape(d_k)
        gains[t] = g_vec
        state = state * ft
        err = v64[t] - state @ k64[t]
        state = state + np.outer(err, g_vec)
    return state, gains


def reference_naive_independent_block_rls_np(
    k: np.ndarray,
    v: np.ndarray,
    block_size: int = 16,
    lam: float = 0.05,
) -> Tuple[np.ndarray, float]:
    """Naive independent per-block RLS denominator `1 + k_b^T P_b k_b` (demonstrates cross-block instability)."""
    k64 = np.asarray(k, dtype=np.float64)
    v64 = np.asarray(v, dtype=np.float64)
    t_len, d_k = k64.shape
    d_v = v64.shape[1]
    n_blk = d_k // block_size
    p_blocks = np.broadcast_to(np.eye(block_size, dtype=np.float64) / lam, (n_blk, block_size, block_size)).copy()
    state = np.zeros((d_v, d_k), dtype=np.float64)
    max_norm = 0.0
    for t in range(t_len):
        kb = k64[t].reshape(n_blk, block_size)
        pk = np.einsum("bij,bj->bi", p_blocks, kb)
        denom = 1.0 + np.sum(kb * pk, axis=-1, keepdims=True)
        gb = pk / denom
        p_blocks = p_blocks - np.einsum("bi,bj->bij", gb, pk)
        g_vec = gb.reshape(d_k)
        err = v64[t] - state @ k64[t]
        state = state + np.outer(err, g_vec)
        max_norm = max(max_norm, float(np.linalg.norm(state)))
    return state, max_norm


# ==============================================================================
# C3: Scale-Coupled Curvature × Δδ² / ΔBytes Budgeted MXFP Allocator
# ==============================================================================
def compute_scale_coupled_fisher_delta2_scores_np(
    fisher_trace: np.ndarray,
    delta2_fp4: np.ndarray,
    delta2_fp8: np.ndarray,
    extra_bytes: np.ndarray,
) -> np.ndarray:
    """Exact first-order Lagrangian rate-distortion density: `F_m * max(d2_fp4 - d2_fp8, 0) / dBytes_m`."""
    f = np.asarray(fisher_trace, dtype=np.float64)
    d4 = np.asarray(delta2_fp4, dtype=np.float64)
    d8 = np.asarray(delta2_fp8, dtype=np.float64)
    db = np.clip(np.asarray(extra_bytes, dtype=np.float64), 1.0, None)
    return f * np.maximum(d4 - d8, 0.0) / db


def solve_budgeted_mxfp_upgrade_np(
    scores_per_byte: np.ndarray,
    extra_bytes: np.ndarray,
    budget_bytes: int,
) -> List[int]:
    """Greedy knapsack selection by rate-distortion density under an exact byte budget."""
    order = np.argsort(-np.asarray(scores_per_byte, dtype=np.float64))
    chosen: List[int] = []
    used = 0
    for idx in order:
        cost = int(extra_bytes[int(idx)])
        if used + cost <= budget_bytes:
            chosen.append(int(idx))
            used += cost
    return chosen


# ==============================================================================
# C4: Signed Downward Doob Martingale Residual Probe
# ==============================================================================
def compute_signed_doob_martingale_drop_np(value_trace: Sequence[float]) -> np.ndarray:
    """`M_t^- = max(0, V_{t-1} - V_t)`: separates reasoning slips from benign early breakthroughs."""
    v = np.asarray(value_trace, dtype=np.float64)
    if v.size < 2:
        return np.zeros((0,), dtype=np.float64)
    return np.maximum(0.0, v[:-1] - v[1:])


# ==============================================================================
# C5: Intrinsic Rotation-Invariant Local AIRM Riemannian Geodesic Distance
# ==============================================================================
def compute_pullback_airm_distance_np(
    x: np.ndarray,
    y: np.ndarray,
    k_nn: int = 6,
    eps: float = 0.05,
) -> float:
    """Mean normalized AIRM distance between k-NN local tangent Gram matrices of `x` and `y`.

    100% invariant to arbitrary orthogonal rotations/reflections applied independently to `x` or `y`.
    """
    xc = np.asarray(x, dtype=np.float64)
    yc = np.asarray(y, dtype=np.float64)
    xc = xc - xc.mean(axis=0, keepdims=True)
    yc = yc - yc.mean(axis=0, keepdims=True)
    n = xc.shape[0]
    k_use = min(k_nn, n - 1)
    d2 = np.sum((xc[:, None, :] - xc[None, :, :]) ** 2, axis=-1)
    np.fill_diagonal(d2, np.inf)
    vals: List[float] = []
    eye_k = np.eye(k_use, dtype=np.float64)
    for i in range(n):
        nbr = np.argsort(d2[i])[:k_use]
        xa = xc[nbr] - xc[i : i + 1]
        xb = yc[nbr] - yc[i : i + 1]
        ga = (xa @ xa.T) / max(float(np.trace(xa @ xa.T)) / k_use, 1e-12) + eps * eye_k
        gb = (xb @ xb.T) / max(float(np.trace(xb @ xb.T)) / k_use, 1e-12) + eps * eye_k
        wa, va = np.linalg.eigh(ga)
        wa = np.clip(wa, 1e-10, None)
        inv_sa = (va * (wa ** -0.5)) @ va.T
        m_mat = inv_sa @ gb @ inv_sa
        m_mat = 0.5 * (m_mat + m_mat.T)
        wm = np.clip(np.linalg.eigvalsh(m_mat), 1e-10, None)
        vals.append(float(np.sqrt(np.sum(np.log(wm) ** 2)) / math.sqrt(k_use)))
    return float(np.mean(vals))


# ==============================================================================
# C6: Discrete FORS First-Order Midpoint Log-Ratio Jump Correction
# ==============================================================================
def apply_discrete_fors_logit_correction_np(
    logits_predictor: np.ndarray,
    logits_corrector: np.ndarray,
    step_scale: float = 0.5,
) -> np.ndarray:
    """`logit_fors = logit^(1) + step_scale * (logit^(1) - logit^(0))`."""
    l0 = np.asarray(logits_predictor, dtype=np.float64)
    l1 = np.asarray(logits_corrector, dtype=np.float64)
    return l1 + float(step_scale) * (l1 - l0)


# ==============================================================================
# C7: TTT / Titans Nested Fast-Weight Reference
# ==============================================================================
def reference_ttt_titans_nested_fast_weight_np(
    q: np.ndarray,
    k: np.ndarray,
    v: np.ndarray,
    eta: np.ndarray,
    mu: np.ndarray,
    alpha: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Exact FP64 recurrence matching Triton Kernel #23 (`ttt_titans_nested_fast_weight_fused_kernel`)."""
    q64 = np.asarray(q, dtype=np.float64)
    k64 = np.asarray(k, dtype=np.float64)
    v64 = np.asarray(v, dtype=np.float64)
    e64 = np.asarray(eta, dtype=np.float64)
    m64 = np.asarray(mu, dtype=np.float64)
    a64 = np.asarray(alpha, dtype=np.float64)
    t_len, d = q64.shape
    w_mat = np.zeros((d, d), dtype=np.float64)
    m_mat = np.zeros((d, d), dtype=np.float64)
    outs = np.empty((t_len, d), dtype=np.float64)
    for t in range(t_len):
        pred = k64[t] @ w_mat
        err = pred - v64[t]
        m_mat = m64[t] * m_mat - e64[t] * np.outer(k64[t], err)
        w_mat = a64[t] * w_mat + m_mat
        outs[t] = q64[t] @ w_mat
    return outs, w_mat, m_mat


# ==============================================================================
# C8: Twisted SMC Feynman-Kac Particle Filter (Bounded Digit Sum Constraint)
# ==============================================================================
@dataclass(frozen=True)
class TwistedSMCResult:
    particles: List[Tuple[int, ...]]
    weights: np.ndarray
    log_z_estimate: float
    mean_ess_frac: float
    constraint_sat_rate: float


def run_twisted_smc_feynman_kac_np(
    p_table: Dict[Tuple[int, ...], np.ndarray],
    target_sum: int,
    seq_len: int = 4,
    num_particles: int = 64,
    resample_ess_ratio: float = 0.7,
    seed: int = 0,
) -> TwistedSMCResult:
    """Twisted SMC with exact combinatorial remaining-sum lookahead twist `psi_t`."""
    rng = np.random.default_rng(seed)
    memo: Dict[Tuple[int, int], int] = {}

    def _ways(rem_len: int, rem_sum: int) -> int:
        key = (rem_len, rem_sum)
        if key in memo:
            return memo[key]
        if rem_len == 0:
            res = 1 if rem_sum == 0 else 0
        elif rem_sum < 0 or rem_sum > 9 * rem_len:
            res = 0
        else:
            res = sum(_ways(rem_len - 1, rem_sum - d) for d in range(10))
        memo[key] = res
        return res

    def _psi(rem_len: int, rem_sum: int) -> float:
        return _ways(rem_len, rem_sum) / (10.0 ** rem_len)

    particles: List[Tuple[int, ...]] = [() for _ in range(num_particles)]
    log_w = np.zeros(num_particles, dtype=np.float64)
    init_psi = _psi(seq_len, target_sum)
    psi_prev = np.full(num_particles, init_psi, dtype=np.float64)
    log_z = math.log(max(init_psi, 1e-30))
    ess_fracs: List[float] = []

    for t in range(seq_len):
        new_particles: List[Tuple[int, ...]] = []
        rem_len = seq_len - 1 - t
        for i in range(num_particles):
            pref = particles[i]
            cur_sum = sum(pref)
            p_llm = np.asarray(p_table[pref], dtype=np.float64)
            tw = np.array([_psi(rem_len, target_sum - cur_sum - d) for d in range(10)], dtype=np.float64)
            uq = p_llm * tw
            zt = float(uq.sum())
            if zt <= 0.0:
                log_w[i] = -1e9
                new_particles.append(pref + (0,))
                psi_prev[i] = 0.0
            else:
                d_pick = int(rng.choice(10, p=uq / zt))
                log_w[i] += math.log(max(zt / max(psi_prev[i], 1e-30), 1e-30))
                new_particles.append(pref + (d_pick,))
                psi_prev[i] = tw[d_pick]
        particles = new_particles

        lw_max = float(log_w.max())
        wn = np.exp(log_w - lw_max)
        w_sum = float(wn.sum())
        wn /= max(w_sum, 1e-30)
        ess = 1.0 / float(np.sum(wn ** 2))
        ess_fracs.append(ess / num_particles)

        if t < seq_len - 1 and ess < resample_ess_ratio * num_particles:
            log_z += lw_max + math.log(max(w_sum / num_particles, 1e-30))
            anc = rng.choice(num_particles, size=num_particles, p=wn)
            particles = [particles[int(a)] for a in anc]
            psi_prev = psi_prev[anc].copy()
            log_w.fill(0.0)

    lw_max = float(log_w.max())
    wn = np.exp(log_w - lw_max)
    w_sum = float(wn.sum())
    log_z += lw_max + math.log(max(w_sum / num_particles, 1e-30))
    wn /= max(w_sum, 1e-30)
    sat = sum(1 for p in particles if sum(p) == target_sum) / float(num_particles)
    return TwistedSMCResult(
        particles=particles,
        weights=wn,
        log_z_estimate=log_z,
        mean_ess_frac=float(np.mean(ess_fracs)),
        constraint_sat_rate=sat,
    )


# ==============================================================================
# S6: Greedy EPLB Redundant-Expert Replication & LPT Rank Bin-Packing
# ==============================================================================
@dataclass(frozen=True)
class EPLBPlacementPlan:
    replicas: np.ndarray
    rank_loads: np.ndarray
    rank_assignments: List[List[Tuple[int, float]]]
    max_over_min_ratio: float
    barrier_bubble: float


def plan_eplb_greedy_redundant_experts_np(
    expert_counts: np.ndarray,
    ep_size: int = 8,
    num_redundant: int = 16,
) -> EPLBPlacementPlan:
    """Replicate hottest experts greedily by `count[e] / replicas[e]` and LPT-pack onto `ep_size` ranks."""
    counts = np.asarray(expert_counts, dtype=np.float64)
    n_exp = counts.size
    if (n_exp + num_redundant) % ep_size != 0:
        raise ValueError(f"(E={n_exp} + R={num_redundant}) must be divisible by ep_size={ep_size}")
    replicas = np.ones(n_exp, dtype=np.int32)
    for _ in range(num_redundant):
        hot = int(np.argmax(counts / replicas))
        replicas[hot] += 1
    slots: List[Tuple[int, float]] = []
    for e in range(n_exp):
        per_rep = float(counts[e]) / float(replicas[e])
        for _ in range(int(replicas[e])):
            slots.append((e, per_rep))
    slots.sort(key=lambda item: item[1], reverse=True)
    cap = len(slots) // ep_size
    rank_loads = np.zeros(ep_size, dtype=np.float64)
    rank_counts = np.zeros(ep_size, dtype=np.int32)
    rank_assignments: List[List[Tuple[int, float]]] = [[] for _ in range(ep_size)]
    for e, ld in slots:
        best_r = -1
        best_ld = float("inf")
        for r in range(ep_size):
            if rank_counts[r] < cap and rank_loads[r] < best_ld:
                best_ld = float(rank_loads[r])
                best_r = r
        rank_assignments[best_r].append((e, ld))
        rank_loads[best_r] += ld
        rank_counts[best_r] += 1
    ratio = float(rank_loads.max() / max(rank_loads.min(), 1e-12))
    bubble = float(rank_loads.max() - rank_loads.mean())
    return EPLBPlacementPlan(
        replicas=replicas,
        rank_loads=rank_loads,
        rank_assignments=rank_assignments,
        max_over_min_ratio=ratio,
        barrier_bubble=bubble,
    )
