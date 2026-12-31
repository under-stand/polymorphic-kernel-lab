"""Pure-NumPy FP64 references for `polymorphic-kernel-lab v1.2`: C9-C12 frontier theories.

Zero `torch` imports at module top level so CPU-only CI and analytical checks stay fast and clean.
Covers:
  - C9: Cross-layer 2KB Token shared INT4 latent KV pool & matrix absorption (`arXiv:2612.40502`)
  - C10: Koopman RFF-observable lifting, concept erasure & PMI Spectral Ghost truncation
  - C11: Engram multi-hash O(1) conditional memory & U-shaped MoE/Engram allocation (`arXiv:2601.07372`)
  - C12: Topology-aware asymmetric-fabric EPLB & PD disaggregation KV wire break-even
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np


# ---------------------------------------------------------------------------
# C9 · Cross-Layer 2KB Token Shared Latent KV & Matrix Absorption
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class CrossLayerSpectrumReport:
    """Singular spectrum summary of flattened `[T, L * D_kv]` multi-layer KV activations."""

    total_dims: int
    rank_95_pct: int
    rank_99_pct: int
    participation_eff_rank: float
    rel_frobenius_err_at_r256: float
    rel_frobenius_err_at_r512: float


def analyze_cross_layer_kv_joint_spectrum_np(kv_layers: np.ndarray) -> CrossLayerSpectrumReport:
    """Analyze joint cross-layer KV compressibility via SVD on `[T, L * D_kv]`.

    Args:
        kv_layers: Array of shape `[L, T, D_kv]` (float32/float64).
    """
    arr = np.asarray(kv_layers, dtype=np.float64)
    if arr.ndim != 3:
        raise ValueError(f"Expected 3D [L, T, D_kv] array, got shape {arr.shape}")
    num_layers, seq_len, d_kv = arr.shape
    total_dims = num_layers * d_kv
    mat = np.transpose(arr, (1, 0, 2)).reshape(seq_len, total_dims)
    mat_centered = mat - np.mean(mat, axis=0, keepdims=True)
    _, s, _ = np.linalg.svd(mat_centered, full_matrices=False)
    energy = s * s
    total_e = float(np.sum(energy))
    if total_e <= 1e-30:
        return CrossLayerSpectrumReport(
            total_dims=total_dims,
            rank_95_pct=0,
            rank_99_pct=0,
            participation_eff_rank=0.0,
            rel_frobenius_err_at_r256=0.0,
            rel_frobenius_err_at_r512=0.0,
        )
    cum = np.cumsum(energy) / total_e
    rank_95 = int(np.searchsorted(cum, 0.95) + 1)
    rank_99 = int(np.searchsorted(cum, 0.99) + 1)
    rank_95 = min(rank_95, len(s))
    rank_99 = min(rank_99, len(s))
    p_eff = float((total_e * total_e) / max(float(np.sum(energy * energy)), 1e-30))

    def _rel_err(r: int) -> float:
        if r >= len(s):
            return 0.0
        tail = float(np.sum(energy[r:]))
        return float(np.sqrt(max(tail, 0.0) / total_e))

    return CrossLayerSpectrumReport(
        total_dims=total_dims,
        rank_95_pct=rank_95,
        rank_99_pct=rank_99,
        participation_eff_rank=p_eff,
        rel_frobenius_err_at_r256=_rel_err(256),
        rel_frobenius_err_at_r512=_rel_err(512),
    )


def pack_cross_layer_2kb_int4_pool_np(
    z_latent: np.ndarray,
    group_size: int = 32,
) -> Tuple[np.ndarray, np.ndarray]:
    """Pack `[B, T, D_lat]` floats into symmetric signed `int4` nibbles + `float16` group scales.

    For `D_lat = 4096, group_size = 32`:
      - `c_packed`: `[B, T, 2048]` `uint8` (`2,048 B/tok`)
      - `c_scale`:  `[B, T, 128]`  `float16` (`256 B/tok`, total `2.25 KiB/tok`)
    Low nibble stores even index `(q + 8) in [0..15]`, high nibble stores odd index.
    """
    z = np.asarray(z_latent, dtype=np.float64)
    if z.ndim != 3:
        raise ValueError(f"Expected 3D [B, T, D_lat], got {z.shape}")
    bsz, seq_len, d_lat = z.shape
    if d_lat % group_size != 0 or group_size % 2 != 0:
        raise ValueError(f"D_lat={d_lat} must be divisible by even group_size={group_size}")
    num_groups = d_lat // group_size
    g = z.reshape(bsz, seq_len, num_groups, group_size)
    amax = np.max(np.abs(g), axis=-1)
    scale_f16 = np.maximum(amax / 7.0, 1e-8).astype(np.float16)
    scale_f64 = scale_f16.astype(np.float64)
    q = np.clip(np.rint(g / scale_f64[..., None]), -8, 7).astype(np.int32) + 8
    q_flat = q.reshape(bsz, seq_len, d_lat)
    q_even = q_flat[..., 0::2]
    q_odd = q_flat[..., 1::2]
    c_packed = (q_even | (q_odd << 4)).astype(np.uint8)
    return c_packed, scale_f16


def unpack_cross_layer_2kb_int4_slice_np(
    c_packed: np.ndarray,
    c_scale: np.ndarray,
    slice_offset: int,
    slice_dim: int,
    group_size: int = 32,
) -> np.ndarray:
    """Circularly slice & dequantize `slice_dim` elements starting at `slice_offset`."""
    packed = np.asarray(c_packed, dtype=np.uint8)
    scale = np.asarray(c_scale, dtype=np.float64)
    bsz, seq_len, half_d = packed.shape
    d_lat = half_d * 2
    if slice_offset % group_size != 0 or slice_dim % group_size != 0:
        raise ValueError("slice_offset and slice_dim must be multiples of group_size")
    if d_lat % group_size != 0:
        raise ValueError("d_lat must be divisible by group_size")
    num_groups = d_lat // group_size

    out = np.empty((bsz, seq_len, slice_dim), dtype=np.float64)
    half_slice = slice_dim // 2
    byte_idx = ((slice_offset // 2) + np.arange(half_slice)) % half_d
    elem_even = (slice_offset + np.arange(half_slice) * 2) % d_lat
    grp_idx = (elem_even // group_size) % num_groups

    b_sel = packed[:, :, byte_idx]
    sc_sel = scale[:, :, grp_idx]
    lo = ((b_sel & 0x0F).astype(np.int32) - 8).astype(np.float64) * sc_sel
    hi = (((b_sel >> 4) & 0x0F).astype(np.int32) - 8).astype(np.float64) * sc_sel
    out[:, :, 0::2] = lo
    out[:, :, 1::2] = hi
    return out


def reference_cross_layer_2kb_int4_latent_decode_np(
    q_abs_k: np.ndarray,
    c_packed: np.ndarray,
    c_scale: np.ndarray,
    k_slice_offset: int,
    v_slice_offset: int,
    q_rope: Optional[np.ndarray] = None,
    k_rope: Optional[np.ndarray] = None,
    sm_scale: float = 1.0,
    group_size: int = 32,
) -> np.ndarray:
    """Exact FP64 reference for Kernel #24 (shared cross-layer INT4 latent decode)."""
    q = np.asarray(q_abs_k, dtype=np.float64)
    bsz, h_q, slice_dim = q.shape
    k_lat = unpack_cross_layer_2kb_int4_slice_np(c_packed, c_scale, k_slice_offset, slice_dim, group_size=group_size)
    v_lat = unpack_cross_layer_2kb_int4_slice_np(c_packed, c_scale, v_slice_offset, slice_dim, group_size=group_size)

    scores = np.einsum("bhd,btd->bht", q, k_lat)
    if q_rope is not None and k_rope is not None:
        qr = np.asarray(q_rope, dtype=np.float64)
        kr = np.asarray(k_rope, dtype=np.float64)
        h_kv = kr.shape[1]
        if h_q % h_kv != 0:
            raise ValueError(f"h_q={h_q} must be divisible by h_kv={h_kv}")
        rep = h_q // h_kv
        kr_exp = np.repeat(kr, rep, axis=1)
        scores = scores + np.einsum("bhd,bhtd->bht", qr, kr_exp)
    scores = scores * float(sm_scale)
    scores = scores - np.max(scores, axis=-1, keepdims=True)
    probs = np.exp(scores)
    probs = probs / np.sum(probs, axis=-1, keepdims=True)
    return np.einsum("bht,btd->bhd", probs, v_lat)


# ---------------------------------------------------------------------------
# C10 · Koopman–PMI Spectral Duality
# ---------------------------------------------------------------------------


def lift_koopman_rff_observables_np(
    h: np.ndarray,
    w_rff: np.ndarray,
    b_rff: np.ndarray,
    eps: float = 1e-6,
) -> np.ndarray:
    """Lift hidden states `h [N, D]` into `[h, sqrt(2/M) cos(RMSNorm(h) W_rff + b_rff)]`."""
    hf = np.asarray(h, dtype=np.float64)
    w = np.asarray(w_rff, dtype=np.float64)
    b = np.asarray(b_rff, dtype=np.float64)
    rms = np.sqrt(np.mean(hf * hf, axis=-1, keepdims=True) + eps)
    h_norm = hf / rms
    m = w.shape[1]
    rff = np.sqrt(2.0 / float(m)) * np.cos(h_norm @ w + b[None, :])
    return np.concatenate([hf, rff], axis=-1)


def fit_koopman_operator_ridge_np(
    psi_src: np.ndarray,
    psi_dst: np.ndarray,
    h_dst: np.ndarray,
    ridge: float = 1e-2,
) -> Tuple[np.ndarray, np.ndarray]:
    """Fit ridge-regularized Koopman evolution `K_mat` and observable decoder `W_dec`."""
    xs = np.asarray(psi_src, dtype=np.float64)
    xd = np.asarray(psi_dst, dtype=np.float64)
    hd = np.asarray(h_dst, dtype=np.float64)
    p = xs.shape[1]
    reg_eye = float(ridge) * np.eye(p, dtype=np.float64)
    k_mat = np.linalg.solve(xs.T @ xs + reg_eye, xs.T @ xd)
    w_dec = np.linalg.solve(xd.T @ xd + reg_eye, xd.T @ hd)
    return k_mat, w_dec


def apply_koopman_concept_erasure_np(
    psi_pred: np.ndarray,
    w_dec: np.ndarray,
    target_labels: np.ndarray,
    erase_class: int,
    rank_erase: int = 2,
) -> np.ndarray:
    """Erase a concept/domain subspace in Koopman observable space via orthogonal projection."""
    psi = np.asarray(psi_pred, dtype=np.float64)
    wd = np.asarray(w_dec, dtype=np.float64)
    labels = np.asarray(target_labels)
    mask_t = labels == erase_class
    mask_r = ~mask_t
    if not np.any(mask_t) or not np.any(mask_r):
        raise ValueError("target_labels must contain both erase_class and non-target samples")

    diff = np.mean(psi[mask_t], axis=0) - np.mean(psi[mask_r], axis=0)
    diff_norm = np.linalg.norm(diff)
    basis: List[np.ndarray] = []
    if diff_norm > 1e-12:
        basis.append(diff / diff_norm)

    if rank_erase > len(basis):
        centered_t = psi[mask_t] - np.mean(psi[mask_t], axis=0, keepdims=True)
        if basis:
            u0 = basis[0]
            centered_t = centered_t - np.outer(centered_t @ u0, u0)
        _, _, vt = np.linalg.svd(centered_t, full_matrices=False)
        for row in vt:
            if len(basis) >= rank_erase:
                break
            v = row.copy()
            for b in basis:
                v = v - np.dot(v, b) * b
            vn = np.linalg.norm(v)
            if vn > 1e-12:
                basis.append(v / vn)

    u_erase = np.stack(basis, axis=1)  # [P, r]
    psi_clean = psi - (psi @ u_erase) @ u_erase.T
    return psi_clean @ wd


@dataclass(frozen=True)
class PMISpectralGhostReport:
    """Spectral decomposition summary of the normalized density-ratio / PMI operator."""

    top_singular_values: List[float]
    sigma_0_trivial_ghost: float
    mp_bulk_edge: float
    recommended_rank: int
    naive_whitening_cond: float
    truncated_whitening_cond: float
    noise_amp_reduction_x: float


def analyze_pmi_spectral_ghost_and_mp_truncation_np(
    x_views: np.ndarray,
    y_views: np.ndarray,
    reg: float = 1e-3,
) -> PMISpectralGhostReport:
    """Analyze the PMI canonical operator singular spectrum and MP bulk truncation.

    Appends a constant `1` coordinate to represent the trivial constant singular pair
    `(sigma_0 = 1, u_0 === 1, v_0 === 1)` highlighted in *Spectral Ghost* (`arXiv:2601.20154`).
    """
    x = np.asarray(x_views, dtype=np.float64)
    y = np.asarray(y_views, dtype=np.float64)
    if x.shape[0] != y.shape[0]:
        raise ValueError("x_views and y_views must share sample dimension N")
    n, d = x.shape

    x_aug = np.concatenate([np.ones((n, 1), dtype=np.float64), x - np.mean(x, axis=0, keepdims=True)], axis=1)
    y_aug = np.concatenate([np.ones((n, 1), dtype=np.float64), y - np.mean(y, axis=0, keepdims=True)], axis=1)

    cxx = (x_aug.T @ x_aug) / float(n)
    cyy = (y_aug.T @ y_aug) / float(n)
    cxy = (x_aug.T @ y_aug) / float(n)

    def _inv_sqrt(mat: np.ndarray, r: float) -> Tuple[np.ndarray, np.ndarray]:
        evals, evecs = np.linalg.eigh(mat)
        evals_reg = np.maximum(evals, r)
        inv_s = evecs @ (np.diag(1.0 / np.sqrt(evals_reg))) @ evecs.T
        return inv_s, np.maximum(evals, 0.0)

    ix, evals_x = _inv_sqrt(cxx, reg)
    iy, _ = _inv_sqrt(cyy, reg)
    k_pmi = ix @ cxy @ iy
    svals = np.linalg.svd(k_pmi, compute_uv=False)

    # Marchenko-Pastur upper edge on centered standardized x eigenvalues
    x_std = evals_x[1:] if len(evals_x) > 1 else evals_x
    gamma = float(d) / float(max(n, 1))
    bulk_var = float(np.median(x_std)) if len(x_std) > 0 else 1.0
    mp_edge = float(bulk_var * ((1.0 + np.sqrt(gamma)) ** 2))

    # Compare naive full whitening condition number vs MP-truncated non-trivial whitening
    non_trivial_evals = np.sort(x_std)[::-1]
    sig_evals = non_trivial_evals[non_trivial_evals > mp_edge]
    rec_rank = int(max(1, min(len(sig_evals), len(non_trivial_evals))))
    min_full = float(max(np.min(non_trivial_evals), reg))
    min_trunc = float(max(non_trivial_evals[rec_rank - 1], reg))
    max_ev = float(max(non_trivial_evals[0], min_full))
    naive_cond = float(np.sqrt(max_ev / min_full))
    trunc_cond = float(np.sqrt(max_ev / min_trunc))

    return PMISpectralGhostReport(
        top_singular_values=[round(float(v), 6) for v in svals[: min(10, len(svals))]],
        sigma_0_trivial_ghost=float(svals[0]),
        mp_bulk_edge=mp_edge,
        recommended_rank=rec_rank,
        naive_whitening_cond=naive_cond,
        truncated_whitening_cond=trunc_cond,
        noise_amp_reduction_x=float(naive_cond / max(trunc_cond, 1e-12)),
    )


# ---------------------------------------------------------------------------
# C11 · Engram Multi-Hash Conditional Memory & U-Shaped Scaling
# ---------------------------------------------------------------------------


def compute_engram_ngram_hashes_np(tok_window: np.ndarray, table_size: int) -> np.ndarray:
    """Compute 4 deterministic modular hashes (`2` bigram + `2` trigram) matching Triton bit-for-bit.

    Args:
        tok_window: `[N, 3]` integer token IDs `(x_{t-2}, x_{t-1}, x_t)`.
        table_size: Positive integer number of rows in the Engram embedding table.
    Returns:
        `[N, 4]` `int32` row indices in `[0, table_size)`.
    """
    tw = np.asarray(tok_window, dtype=np.int64)
    if tw.ndim != 2 or tw.shape[1] != 3:
        raise ValueError(f"Expected [N, 3] tok_window, got {tw.shape}")
    if table_size <= 0:
        raise ValueError("table_size must be positive")
    t0 = tw[:, 0] & 0x7FFFFFFF
    t1 = tw[:, 1] & 0x7FFFFFFF
    t2 = tw[:, 2] & 0x7FFFFFFF
    mask = np.int64(0x7FFFFFFF)
    mod = np.int64(table_size)
    h0 = ((t1 * 1315423911) ^ (t2 * 2654435761)) & mask
    h1 = ((t1 * 2246822519) + (t2 * 3266489917) + 17) & mask
    h2 = ((t0 * 668265263) ^ (t1 * 374761393) ^ (t2 * 1274126177)) & mask
    h3 = ((t0 * 1103515245) + (t1 * 12345) + (t2 * 2654435769) + 1013904223) & mask
    idx = np.stack([h0 % mod, h1 % mod, h2 % mod, h3 % mod], axis=-1)
    return idx.astype(np.int32)


def reference_engram_multi_hash_gated_inject_np(
    h_in: np.ndarray,
    tok_window: np.ndarray,
    table: np.ndarray,
    w_gate_h: np.ndarray,
    w_gate_e: np.ndarray,
    w_val_e: np.ndarray,
    gate_temp: float = 1.0,
    eps: float = 1e-6,
) -> Tuple[np.ndarray, np.ndarray]:
    """Exact FP64 reference for Kernel #25 (Engram multi-hash lookup + context-aware gate)."""
    h = np.asarray(h_in, dtype=np.float64)
    tbl = np.asarray(table, dtype=np.float64)
    wgh = np.asarray(w_gate_h, dtype=np.float64)
    wge = np.asarray(w_gate_e, dtype=np.float64)
    wve = np.asarray(w_val_e, dtype=np.float64)
    idx = compute_engram_ngram_hashes_np(tok_window, tbl.shape[0])
    e = 0.5 * (tbl[idx[:, 0]] + tbl[idx[:, 1]] + tbl[idx[:, 2]] + tbl[idx[:, 3]])
    h_rms = np.sqrt(np.mean(h * h, axis=-1, keepdims=True) + eps)
    e_rms = np.sqrt(np.mean(e * e, axis=-1, keepdims=True) + eps)
    h_n = (h / h_rms) * wgh[None, :]
    e_n = (e / e_rms) * wge[None, :]
    dot = np.mean(h_n * e_n, axis=-1) * float(gate_temp)
    alpha = 1.0 / (1.0 + np.exp(-np.clip(dot, -50.0, 50.0)))
    h_out = h + alpha[:, None] * (e * wve[None, :])
    return h_out, alpha


def analyze_engram_moe_u_shaped_allocation_np(
    rho_grid: np.ndarray,
    static_fact_weight: float = 0.35,
    comp_rule_weight: float = 0.65,
    eps_mem: float = 0.08,
    eps_comp: float = 0.12,
) -> Dict[str, np.ndarray]:
    """Analytical iso-parameter U-shaped loss curve for Engram ratio `rho in [0, 1]`."""
    rho = np.asarray(rho_grid, dtype=np.float64)
    loss_fact = static_fact_weight * np.power(rho + eps_mem, -0.55)
    loss_comp = comp_rule_weight * np.power((1.0 - rho) + eps_comp, -0.62)
    total = loss_fact + loss_comp
    best_idx = int(np.argmin(total))
    return {
        "rho_grid": rho,
        "loss_fact": loss_fact,
        "loss_comp": loss_comp,
        "total_loss": total,
        "rho_star": np.array([float(rho[best_idx])], dtype=np.float64),
        "min_loss": np.array([float(total[best_idx])], dtype=np.float64),
    }


# ---------------------------------------------------------------------------
# C12 · Topology-Aware Asymmetric-Fabric EPLB & PD Disaggregation Break-Even
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class AsymmetricEPLBPlan:
    """Expert-replica placement accounting for heterogeneous compute & link speeds."""

    replica_counts: List[int]
    expert_to_ranks: List[List[int]]
    rank_slot_counts: List[int]
    rank_tokens: List[float]
    rank_finish_us: List[float]
    makespan_us: float
    straggler_bubble_us: float
    hottest_over_coldest_ratio: float


def plan_topology_aware_eplb_asymmetric_np(
    expert_counts: np.ndarray,
    num_ranks: int,
    num_redundant: int,
    rank_gemm_us_per_tok: np.ndarray,
    rank_remote_comm_us_per_tok: np.ndarray,
    local_traffic_share: Optional[np.ndarray] = None,
) -> AsymmetricEPLBPlan:
    """Greedy replica allocation + LPT makespan-minimizing placement on asymmetric hardware."""
    counts = np.asarray(expert_counts, dtype=np.float64)
    gemm_cost = np.asarray(rank_gemm_us_per_tok, dtype=np.float64)
    comm_cost = np.asarray(rank_remote_comm_us_per_tok, dtype=np.float64)
    num_experts = int(counts.shape[0])
    if num_experts % num_ranks != 0 or num_redundant % num_ranks != 0:
        raise ValueError("num_experts and num_redundant must be divisible by num_ranks")
    if local_traffic_share is None:
        local_share = np.full(num_ranks, 1.0 / float(num_ranks), dtype=np.float64)
    else:
        local_share = np.asarray(local_traffic_share, dtype=np.float64)

    replica_counts = np.ones(num_experts, dtype=np.int32)
    for _ in range(num_redundant):
        hottest = int(np.argmax(counts / replica_counts))
        replica_counts[hottest] += 1

    shards: List[Tuple[float, int]] = []
    for e in range(num_experts):
        w = float(counts[e] / replica_counts[e])
        for _ in range(int(replica_counts[e])):
            shards.append((w, e))
    shards.sort(key=lambda pair: pair[0], reverse=True)

    cap_slots = (num_experts + num_redundant) // num_ranks
    rank_slots = np.zeros(num_ranks, dtype=np.int32)
    rank_tokens = np.zeros(num_ranks, dtype=np.float64)
    rank_finish = np.zeros(num_ranks, dtype=np.float64)
    expert_to_ranks: List[List[int]] = [[] for _ in range(num_experts)]

    per_tok_total = gemm_cost + (1.0 - local_share) * comm_cost
    for tok_w, eid in shards:
        eligible = np.where(rank_slots < cap_slots)[0]
        # Slightly prefer ranks not already holding a replica of the same expert
        candidates = [int(r) for r in eligible if int(r) not in expert_to_ranks[eid]]
        if not candidates:
            candidates = [int(r) for r in eligible]
        best_r = min(candidates, key=lambda r: float(rank_finish[r] + tok_w * per_tok_total[r]))
        rank_slots[best_r] += 1
        rank_tokens[best_r] += tok_w
        rank_finish[best_r] += tok_w * float(per_tok_total[best_r])
        expert_to_ranks[eid].append(best_r)

    makespan = float(np.max(rank_finish))
    mean_f = float(np.mean(rank_finish))
    min_f = float(np.min(rank_finish))
    return AsymmetricEPLBPlan(
        replica_counts=replica_counts.tolist(),
        expert_to_ranks=expert_to_ranks,
        rank_slot_counts=rank_slots.tolist(),
        rank_tokens=[round(float(x), 3) for x in rank_tokens],
        rank_finish_us=[round(float(x), 3) for x in rank_finish],
        makespan_us=makespan,
        straggler_bubble_us=max(0.0, makespan - mean_f),
        hottest_over_coldest_ratio=float(makespan / max(min_f, 1e-12)),
    )


def analyze_pd_disagg_kv_wire_break_even_np(
    seq_len: int,
    raw_kv_bytes_per_tok: float,
    compressed_kv_bytes_per_tok: float,
    wire_bw_mb_s: float,
    prefill_compute_saved_ms: float,
) -> Dict[str, float]:
    """Compute KV wire latency & net TTFT break-even for heterogeneous PD Disaggregation."""
    bw_bytes_per_ms = max(float(wire_bw_mb_s), 1e-6) * 1000.0  # decimal MB/s -> B/ms
    raw_bytes = float(seq_len) * float(raw_kv_bytes_per_tok)
    comp_bytes = float(seq_len) * float(compressed_kv_bytes_per_tok)
    raw_wire_ms = raw_bytes / bw_bytes_per_ms
    comp_wire_ms = comp_bytes / bw_bytes_per_ms
    net_raw_ms = raw_wire_ms - float(prefill_compute_saved_ms)
    net_comp_ms = comp_wire_ms - float(prefill_compute_saved_ms)
    min_ratio = raw_wire_ms / max(float(prefill_compute_saved_ms), 1e-9)
    return {
        "raw_kv_mib": raw_bytes / (1024.0 * 1024.0),
        "compressed_kv_mib": comp_bytes / (1024.0 * 1024.0),
        "wire_reduction_x": raw_bytes / max(comp_bytes, 1e-12),
        "raw_wire_ms": raw_wire_ms,
        "compressed_wire_ms": comp_wire_ms,
        "net_ttft_delta_raw_ms": net_raw_ms,
        "net_ttft_delta_compressed_ms": net_comp_ms,
        "min_compression_ratio_for_win": min_ratio,
    }


__all__ = [
    "AsymmetricEPLBPlan",
    "CrossLayerSpectrumReport",
    "PMISpectralGhostReport",
    "analyze_cross_layer_kv_joint_spectrum_np",
    "analyze_engram_moe_u_shaped_allocation_np",
    "analyze_pd_disagg_kv_wire_break_even_np",
    "analyze_pmi_spectral_ghost_and_mp_truncation_np",
    "apply_koopman_concept_erasure_np",
    "compute_engram_ngram_hashes_np",
    "fit_koopman_operator_ridge_np",
    "lift_koopman_rff_observables_np",
    "pack_cross_layer_2kb_int4_pool_np",
    "plan_topology_aware_eplb_asymmetric_np",
    "reference_cross_layer_2kb_int4_latent_decode_np",
    "reference_engram_multi_hash_gated_inject_np",
    "unpack_cross_layer_2kb_int4_slice_np",
]
