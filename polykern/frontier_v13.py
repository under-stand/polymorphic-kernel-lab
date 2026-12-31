"""Pure-NumPy FP64 references for `polymorphic-kernel-lab v1.3`: Wave-4 frontier theories (C13-C15).

Zero `torch` imports at module top level so CPU-only CI and analytical checks stay fast and clean.
Covers:
  - C13: Counterfactual-Context PMI Test-Time Self-Distillation (`arXiv:2609.37041`),
         PivotRL bifurcation turn variance & APC prefix-cache savings (`arXiv:2603.21383`),
         and Critic vs Monte-Carlo (GRPO) bias-variance crossover N*
  - C14: Mazur odd 1/2-Hölder arbitrary-Lp -> S(l2) spherical embedding for ANN retrieval,
         and cross-environment invariance (V-REx) vs empirical likelihood (MLE) (`arXiv:2611.09385`)
  - C15: Looped Weight-Space Programming (`arXiv:2612.41432`) compiled graph-reachability BFS
         and coarse-to-fine Next-Concept Modeling (NCM) Residual VQ (`arXiv:2610.14162`)
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np


# ---------------------------------------------------------------------------
# C13 · Counterfactual PMI Self-Distillation, PivotRL & Critic Crossover N*
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class CounterfactualDistillReport:
    """Summary of plausibility-gated counterfactual PMI logit reweighting."""

    alpha: float
    plausibility_beta: float
    active_vocab_count: int
    top1_changed: bool
    top1_prob_raw: float
    top1_prob_guided: float


@dataclass(frozen=True)
class PivotRLVarianceReport:
    """Variance-ranked pivot turn selection and rollout/prefix-cache savings."""

    total_turns: int
    selected_pivot_indices: List[int]
    turn_variances: List[float]
    full_rollout_tokens: int
    pivot_rollout_tokens: int
    token_savings_pct: float
    apc_prefill_tokens_saved: int


def _log_softmax_np(logits: np.ndarray) -> np.ndarray:
    x = np.asarray(logits, dtype=np.float64)
    m = np.max(x, axis=-1, keepdims=True)
    shifted = x - m
    return shifted - np.log(np.sum(np.exp(shifted), axis=-1, keepdims=True))


def apply_counterfactual_pmi_self_distillation_np(
    logits_pos: np.ndarray,
    logits_neg: np.ndarray,
    alpha: float = 1.0,
    plausibility_beta: float = 0.05,
) -> np.ndarray:
    """Compute plausibility-gated counterfactual PMI logit scores.

    Score(y) = (1 + alpha) * log p(y | x+) - alpha * log p(y | x-)
             = log p(y | x+) + alpha * log [p(y | x+) / p(y | x-)]
    When `plausibility_beta > 0`, tokens outside `{y : p(y | x+) >= beta * max_z p(z | x+)}`
    are masked to `-inf` (after keeping the top-1 token) to prevent low-probability noise
    amplification when dividing by tiny `p(y | x-)`.
    """
    lp_pos = _log_softmax_np(logits_pos)
    lp_neg = _log_softmax_np(logits_neg)
    if lp_pos.shape != lp_neg.shape:
        raise ValueError(f"logits_pos shape {lp_pos.shape} != logits_neg shape {lp_neg.shape}")

    guided = (1.0 + float(alpha)) * lp_pos - float(alpha) * lp_neg
    if plausibility_beta > 0.0:
        p_pos = np.exp(lp_pos)
        max_p = np.max(p_pos, axis=-1, keepdims=True)
        keep = p_pos >= (float(plausibility_beta) * max_p)
        guided = np.where(keep, guided, -np.inf)
    return guided


def select_pivotrl_bifurcation_turns_np(
    turn_success_probs: Sequence[float],
    top_k_pivots: int = 2,
    group_rollouts: int = 8,
    turn_tokens: int = 256,
) -> PivotRLVarianceReport:
    """Select highest Bernoulli-variance turns for local PivotRL rollout surgery.

    Full end-to-end RL resamples `group_rollouts` copies of the entire `T`-turn trajectory,
    costing `G * T * L`. PivotRL branches only at the top-`k` variance turns `V_t(1 - V_t)`
    while sharing the verified prefix KV cache across all `G` siblings via APC/RadixCache.
    """
    probs = np.asarray(turn_success_probs, dtype=np.float64)
    if probs.ndim != 1 or probs.size == 0:
        raise ValueError("turn_success_probs must be a non-empty 1D sequence")
    t_total = int(probs.size)
    k = max(1, min(int(top_k_pivots), t_total))
    variances = probs * (1.0 - probs)
    # Sort descending variance, tie-break by earlier turn index
    order = sorted(range(t_total), key=lambda i: (-float(variances[i]), i))
    pivots = sorted(order[:k])

    full_tokens = int(group_rollouts * t_total * turn_tokens)
    # Local rollout executes remaining turns (1..pivot-window) from each pivot;
    # here each pivot forks only 1 local turn decision plus shared cached prefix!
    pivot_tokens = int(group_rollouts * k * turn_tokens)
    # APC/RadixCache avoids recomputing the shared prefix `[0..p)` across the `G` branches
    apc_saved = int(sum((group_rollouts - 1) * p * turn_tokens for p in pivots))
    savings_pct = (1.0 - pivot_tokens / max(full_tokens, 1)) * 100.0
    return PivotRLVarianceReport(
        total_turns=t_total,
        selected_pivot_indices=pivots,
        turn_variances=[round(float(v), 6) for v in variances.tolist()],
        full_rollout_tokens=full_tokens,
        pivot_rollout_tokens=pivot_tokens,
        token_savings_pct=round(float(savings_pct), 2),
        apc_prefill_tokens_saved=apc_saved,
    )


def compute_critic_grpo_bias_variance_crossover_np(
    mc_variance: float,
    critic_bias: float,
    critic_residual_var: float = 0.0,
    group_sizes: Sequence[int] = (2, 4, 8, 16, 32, 64),
) -> Dict[str, object]:
    """Exact bias-variance crossover N* between Monte-Carlo (GRPO) and biased Critic.

    MSE_MC(N) = sigma_MC^2 / N
    MSE_Critic(N) = b_critic^2 + sigma_critic^2 / N
    => Critic wins iff N < N* = max(0, sigma_MC^2 - sigma_critic^2) / b_critic^2.
    """
    sig_mc2 = float(max(mc_variance, 0.0))
    sig_cr2 = float(max(critic_residual_var, 0.0))
    b2 = float(critic_bias) ** 2
    n_star = max(0.0, sig_mc2 - sig_cr2) / max(b2, 1e-18)
    rows = []
    for n in group_sizes:
        nf = float(max(n, 1))
        mse_mc = sig_mc2 / nf
        mse_cr = b2 + sig_cr2 / nf
        rows.append({
            "group_size": int(n),
            "mse_mc_grpo": round(mse_mc, 6),
            "mse_critic": round(mse_cr, 6),
            "winner": "grpo_mc" if mse_mc < mse_cr else "critic",
        })
    return {
        "n_star_exact": round(float(n_star), 3),
        "mc_variance": sig_mc2,
        "critic_bias": float(critic_bias),
        "critic_residual_var": sig_cr2,
        "curve": rows,
    }


# ---------------------------------------------------------------------------
# C14 · Mazur 1/2-Hölder Arbitrary-Lp ANN & Invariance vs Likelihood
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class MazurHolderReport:
    """Verification of the Mazur odd 1/2-Hölder map S(l1) -> S(l2) and ANN recall."""

    num_points: int
    dim: int
    num_pairs_checked: int
    bound_violations: int
    max_unit_norm_err: float
    min_lower_ratio: float
    max_upper_ratio: float
    l1_recall_mazur_at1: float
    l1_recall_l2cos_at1: float


@dataclass(frozen=True)
class InvarianceVsLikelihoodReport:
    """Trade-off between MLE (in-distribution NLL) and V-REx (OOD invariance)."""

    mle_id_nll: float
    mle_id_acc: float
    mle_ood_acc: float
    vrex_id_nll: float
    vrex_id_acc: float
    vrex_ood_acc: float
    ood_gain_pp: float


def embed_mazur_odd_holder_lp_to_l2_np(
    x: np.ndarray,
    p: float = 1.0,
    eps: float = 1e-12,
) -> np.ndarray:
    """Apply the odd Mazur homeomorphism Phi_{p->2}(u)_i = sign(u_i) * |u_i|^{p/2}.

    Maps the unit sphere of `l_p^d` bijectively onto the Euclidean unit sphere `S(l_2^d)`,
    allowing standard Tensor-Core inner-product / cosine ANN indices to serve arbitrary `L_p`
    distances with universal dimension-free Hölder distortion bounds.
    """
    arr = np.asarray(x, dtype=np.float64)
    if p <= 0.0:
        raise ValueError(f"p must be positive, got {p}")
    p_norm = np.power(np.sum(np.power(np.abs(arr), p), axis=-1, keepdims=True), 1.0 / p)
    u = arr / np.maximum(p_norm, eps)
    return np.sign(u) * np.power(np.abs(u), p / 2.0)


def audit_mazur_l1_bi_holder_bounds_np(
    x: np.ndarray,
    outlier_queries: Optional[np.ndarray] = None,
) -> MazurHolderReport:
    """Verify the dimension-free bi-Hölder inequality on `S(l_1^d) -> S(l_2^d)`:

        0.5 * ||u - v||_1  <=  ||Phi(u) - Phi(v)||_2  <=  sqrt(2) * ||u - v||_1^{1/2}
    """
    arr = np.asarray(x, dtype=np.float64)
    n, d = arr.shape
    l1_norms = np.sum(np.abs(arr), axis=-1, keepdims=True)
    u = arr / np.maximum(l1_norms, 1e-12)
    phi = embed_mazur_odd_holder_lp_to_l2_np(u, p=1.0)
    max_norm_err = float(np.max(np.abs(np.linalg.norm(phi, axis=-1) - 1.0)))

    iu, ju = np.triu_indices(n, k=1)
    d_l1 = np.sum(np.abs(u[iu] - u[ju]), axis=-1)
    d_l2 = np.linalg.norm(phi[iu] - phi[ju], axis=-1)

    valid = d_l1 > 1e-12
    lo_ok = d_l2 >= 0.5 * d_l1 - 1e-10
    hi_ok = d_l2 <= np.sqrt(2.0) * np.sqrt(d_l1) + 1e-10
    violations = int(np.sum(~(lo_ok & hi_ok)))
    min_lo_ratio = float(np.min(d_l2[valid] / d_l1[valid])) if np.any(valid) else 0.5
    max_hi_ratio = float(np.max(d_l2[valid] / np.sqrt(d_l1[valid]))) if np.any(valid) else float(np.sqrt(2.0))

    # Nearest-neighbor Recall@1 vs exact L1 on unit l1 sphere
    q_raw = arr if outlier_queries is None else np.asarray(outlier_queries, dtype=np.float64)
    q_u = q_raw / np.maximum(np.sum(np.abs(q_raw), axis=-1, keepdims=True), 1e-12)
    q_phi = embed_mazur_odd_holder_lp_to_l2_np(q_u, p=1.0)
    q_l2 = q_raw / np.maximum(np.linalg.norm(q_raw, axis=-1, keepdims=True), 1e-12)
    x_l2 = arr / np.maximum(np.linalg.norm(arr, axis=-1, keepdims=True), 1e-12)

    hits_mazur = 0
    hits_l2 = 0
    for i in range(q_u.shape[0]):
        dist_l1 = np.sum(np.abs(u - q_u[i : i + 1]), axis=-1)
        if outlier_queries is None:
            dist_l1[i] = np.inf
        gt = int(np.argmin(dist_l1))

        sim_m = phi @ q_phi[i]
        sim_l2 = x_l2 @ q_l2[i]
        if outlier_queries is None:
            sim_m[i] = -np.inf
            sim_l2[i] = -np.inf
        if int(np.argmax(sim_m)) == gt:
            hits_mazur += 1
        if int(np.argmax(sim_l2)) == gt:
            hits_l2 += 1

    denom = float(max(q_u.shape[0], 1))
    return MazurHolderReport(
        num_points=n,
        dim=d,
        num_pairs_checked=int(iu.size),
        bound_violations=violations,
        max_unit_norm_err=max_norm_err,
        min_lower_ratio=min_lo_ratio,
        max_upper_ratio=max_hi_ratio,
        l1_recall_mazur_at1=hits_mazur / denom,
        l1_recall_l2cos_at1=hits_l2 / denom,
    )


def _sigmoid_np(z: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(z, -40.0, 40.0)))


def _fit_vrex_logistic(
    env_features: Sequence[np.ndarray],
    env_labels: Sequence[np.ndarray],
    vrex_penalty: float,
    ridge: float,
    steps: int,
    lr: float,
) -> np.ndarray:
    d = env_features[0].shape[1]
    w = np.zeros(d, dtype=np.float64)
    n_envs = len(env_features)
    for _ in range(steps):
        risks = []
        grads = []
        for x_e, y_e in zip(env_features, env_labels):
            p = _sigmoid_np(x_e @ w)
            nll = -np.mean(y_e * np.log(np.clip(p, 1e-12, 1.0)) + (1.0 - y_e) * np.log(np.clip(1.0 - p, 1e-12, 1.0)))
            g = (x_e.T @ (p - y_e)) / float(x_e.shape[0])
            risks.append(float(nll))
            grads.append(g)
        mean_risk = sum(risks) / float(n_envs)
        mean_grad = sum(grads) / float(n_envs)
        # Exact gradient of V-REx variance penalty: beta * mean_e [2 * (R_e - R_bar) * grad R_e]
        var_grad = np.zeros_like(w)
        if vrex_penalty > 0.0 and n_envs > 1:
            for r_e, g_e in zip(risks, grads):
                var_grad += 2.0 * (r_e - mean_risk) * g_e
            var_grad /= float(n_envs)
        total_grad = mean_grad + float(vrex_penalty) * var_grad + float(ridge) * w
        gnorm = float(np.linalg.norm(total_grad))
        if gnorm > 10.0:
            total_grad *= 10.0 / gnorm
        w -= float(lr) * total_grad
    return w


def fit_invariance_vs_likelihood_probe_np(
    env_features: Sequence[np.ndarray],
    env_labels: Sequence[np.ndarray],
    ood_features: np.ndarray,
    ood_labels: np.ndarray,
    vrex_penalty: float = 15.0,
    ridge: float = 1e-2,
    steps: int = 500,
    lr: float = 0.2,
) -> InvarianceVsLikelihoodReport:
    """Compare MLE (erm) vs V-REx invariant predictor on ID NLL and OOD accuracy."""
    x_id = np.concatenate([np.asarray(e, dtype=np.float64) for e in env_features], axis=0)
    y_id = np.concatenate([np.asarray(y, dtype=np.float64) for y in env_labels], axis=0)
    x_ood = np.asarray(ood_features, dtype=np.float64)
    y_ood = np.asarray(ood_labels, dtype=np.float64)
    ef = [np.asarray(e, dtype=np.float64) for e in env_features]
    el = [np.asarray(y, dtype=np.float64) for y in env_labels]

    def _eval(w: np.ndarray) -> Tuple[float, float, float]:
        p_id = _sigmoid_np(x_id @ w)
        nll = float(-np.mean(y_id * np.log(np.clip(p_id, 1e-12, 1.0)) + (1.0 - y_id) * np.log(np.clip(1.0 - p_id, 1e-12, 1.0))))
        acc_id = float(np.mean((p_id >= 0.5) == (y_id >= 0.5)))
        acc_ood = float(np.mean((_sigmoid_np(x_ood @ w) >= 0.5) == (y_ood >= 0.5)))
        return nll, acc_id, acc_ood

    w_mle = _fit_vrex_logistic(ef, el, vrex_penalty=0.0, ridge=ridge, steps=steps, lr=lr)
    w_inv = _fit_vrex_logistic(ef, el, vrex_penalty=vrex_penalty, ridge=ridge, steps=steps, lr=lr)
    mle_nll, mle_id, mle_ood = _eval(w_mle)
    inv_nll, inv_id, inv_ood = _eval(w_inv)
    return InvarianceVsLikelihoodReport(
        mle_id_nll=round(mle_nll, 5),
        mle_id_acc=round(mle_id, 4),
        mle_ood_acc=round(mle_ood, 4),
        vrex_id_nll=round(inv_nll, 5),
        vrex_id_acc=round(inv_id, 4),
        vrex_ood_acc=round(inv_ood, 4),
        ood_gain_pp=round((inv_ood - mle_ood) * 100.0, 2),
    )


# ---------------------------------------------------------------------------
# C15 · Looped Weight-Space Programming & Coarse-to-Fine NCM Residual VQ
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class LoopedWSPReport:
    """Zero-training compiled Looped Transformer graph-reachability result."""

    num_nodes: int
    num_loops: int
    exact_match: bool
    node_acc: float
    noise_std: float


@dataclass(frozen=True)
class ResidualConceptVQReport:
    """Coarse-to-fine Residual Concept VQ reconstruction & parallel speedup."""

    seq_len: int
    dim: int
    num_levels: int
    codebook_size: int
    parallel_step_reduction_x: float
    level_rel_errors: List[float]
    level_cosines: List[float]


def run_compiled_looped_weight_space_bfs_np(
    adj_matrix: np.ndarray,
    source_node: int = 0,
    num_loops: Optional[int] = None,
    state_noise_std: float = 0.0,
    seed: int = 0,
) -> np.ndarray:
    """Execute a zero-training weight-compiled 1-layer Looped Transformer for BFS reachability.

    In each loop step `t = 1..L`, the compiled layer applies:
      1. Graph-masked linear attention aggregation: `m = A^T @ h`
      2. Residual skip + ReLU threshold gate: `h <- clip(ReLU(h + m - 0.5), 0, 1)`
    Exact for any finite graph diameter `<= num_loops` with ZERO gradient steps!
    """
    adj = (np.asarray(adj_matrix, dtype=np.float64) > 0.5).astype(np.float64)
    n = int(adj.shape[0])
    loops = n if num_loops is None else int(num_loops)
    rng = np.random.default_rng(seed)

    h = np.zeros(n, dtype=np.float64)
    h[int(source_node)] = 1.0
    for _ in range(loops):
        msg = adj.T @ h
        # 2-neuron compiled threshold gate: maps 0 -> 0 and >=1 -> 1 with exact margin 0.5
        pre = 2.0 * (h + msg - 0.5)
        if state_noise_std > 0.0:
            pre = pre + 2.0 * rng.normal(0.0, float(state_noise_std), size=n)
        # ReLU threshold + hard saturation gate (compiled 2-neuron FFN!)
        h = np.minimum(np.maximum(pre, 0.0), 1.0)
    return h


def exact_graph_reachability_np(adj_matrix: np.ndarray, source_node: int = 0) -> np.ndarray:
    """Exact BFS reachability ground truth `[N]` float64 in `{0.0, 1.0}`."""
    adj = np.asarray(adj_matrix) > 0.5
    n = int(adj.shape[0])
    visited = np.zeros(n, dtype=np.bool_)
    queue = [int(source_node)]
    visited[int(source_node)] = True
    while queue:
        u = queue.pop(0)
        for v in range(n):
            if adj[u, v] and not visited[v]:
                visited[v] = True
                queue.append(v)
    return visited.astype(np.float64)


def encode_decode_residual_concept_vq_np(
    hidden_seq: np.ndarray,
    num_levels: int = 4,
    codebook_size: int = 16,
    kmeans_iters: int = 20,
    seed: int = 20261231,
) -> ResidualConceptVQReport:
    """Coarse-to-fine Residual VQ over a hidden-state trajectory `[T, D]` (`NCM` prototype)."""
    h = np.asarray(hidden_seq, dtype=np.float64)
    t_len, dim = h.shape
    k = min(int(codebook_size), t_len)
    rng = np.random.default_rng(seed)

    residual = h.copy()
    recon = np.zeros_like(h)
    base_norm = max(float(np.linalg.norm(h)), 1e-12)
    rel_errs: List[float] = []
    cosines: List[float] = []

    for _ in range(int(num_levels)):
        # Deterministic random-subset k-means initialization
        init_idx = rng.choice(t_len, size=k, replace=False)
        centers = residual[init_idx].copy()
        for _ in range(kmeans_iters):
            dists = np.sum((residual[:, None, :] - centers[None, :, :]) ** 2, axis=-1)
            assign = np.argmin(dists, axis=-1)
            for cid in range(k):
                members = residual[assign == cid]
                if members.shape[0] > 0:
                    centers[cid] = np.mean(members, axis=0)
        dists = np.sum((residual[:, None, :] - centers[None, :, :]) ** 2, axis=-1)
        assign = np.argmin(dists, axis=-1)
        q_step = centers[assign]
        recon = recon + q_step
        residual = h - recon
        rel_errs.append(round(float(np.linalg.norm(residual) / base_norm), 5))
        num = float(np.sum(recon * h))
        den = max(float(np.linalg.norm(recon) * base_norm), 1e-12)
        cosines.append(round(num / den, 5))

    return ResidualConceptVQReport(
        seq_len=t_len,
        dim=dim,
        num_levels=int(num_levels),
        codebook_size=k,
        parallel_step_reduction_x=round(float(t_len) / float(max(num_levels, 1)), 2),
        level_rel_errors=rel_errs,
        level_cosines=cosines,
    )


__all__ = [
    "CounterfactualDistillReport",
    "InvarianceVsLikelihoodReport",
    "LoopedWSPReport",
    "MazurHolderReport",
    "PivotRLVarianceReport",
    "ResidualConceptVQReport",
    "apply_counterfactual_pmi_self_distillation_np",
    "audit_mazur_l1_bi_holder_bounds_np",
    "compute_critic_grpo_bias_variance_crossover_np",
    "embed_mazur_odd_holder_lp_to_l2_np",
    "encode_decode_residual_concept_vq_np",
    "exact_graph_reachability_np",
    "fit_invariance_vs_likelihood_probe_np",
    "run_compiled_looped_weight_space_bfs_np",
    "select_pivotrl_bifurcation_turns_np",
]
