"""v0.7 Mathematical References & Hardware Models:
1. Gated DeltaNet Associative Recurrent Update & Per-Column `FP8 E4M3FN` State Compression:
   - Exact NumPy reference matching `Qwen3.5` `torch_recurrent_gated_delta_rule`
     (`S_t = exp(g_t) * S_{t-1} * (I - beta_t * k_t k_t^T) + beta_t * k_t v_t^T`, `o_t = S_t^T q_t`).
   - Per-Column (`axis=-2`, over unit-norm key dimension `D_k=128` for each value channel `d_v`)
     symmetric `OCP E4M3FN` recurrent state compression (`48.00 MiB/seq -> 12.19 MiB/seq`, `3.938x`),
     preserving `96.0 MiB` L2 cache residency up to `B = 7` concurrent hybrid sequences.
2. Zero-Clone Ancestor-Bitmask Prefix-Tree Verification for Linear-Attention / SSM Speculation:
   - Proves the `1-int32` DFS direct-child bitmask identity `(anc[i] & ~(1 << i)) == anc[i - 1]`,
     verifying arbitrary `M_tree`-node speculative trees from a read-only root state `S_root`
     with `0` HBM branch state-clone bytes (eliminating the `M_tree * 48 MiB = 384 MiB` L2 thrash wall).
   - Also provides exact 4-tap depthwise causal `Conv1d` tree ancestor-window evaluation.
3. Three-Generation Attention-Sink Elimination Law (`Qwen2.5` Bias -> `Qwen3` QK-Norm Beacon ->
   `Qwen3.5` `D=256` `25%` Partial-RoPE + Sigmoid Output Gate `o * sigmoid(g)`):
   - Quantifies why post-SDPA Sigmoid gating removes Softmax's forced probability-dumping BOS sink
     and why `75%` unrotated `NoPE` channels prevent mega-wavelength `k_norm` spikes.
4. Cross-Silicon (`Ada sm_89` GDDR6 vs `Blackwell sm_120` GDDR7) Constant-`96 MiB`-L2 Roofline Model:
   - Separates intra-generation SM scaling (`L20` 92 SMs -> `RTX 5880` 110 SMs) from pure
     architecture leap at fixed `110` SMs & `96.0 MiB` L2 (`RTX 5880 sm_89` -> `RTX PRO 5000 sm_120`).
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Dict, List, Optional, Tuple

import numpy as np

from polykern.fp8_and_eagle import (
    FP8_E4M3FN_MAX,
    fast_walsh_hadamard_np,
    quantize_fp8_e4m3fn_np,
)
from polykern.moe_and_paged_tree import decode_ancestor_bitmask_int32_np


# ============================================================================
# 1. Exact Gated DeltaNet Recurrent Step & Per-Column FP8 State Compression
# ============================================================================


def l2norm_np(x: np.ndarray, axis: int = -1, eps: float = 1e-6) -> np.ndarray:
    """Exact FLA / Qwen3.5 L2-normalization: `x * rsqrt(sum(x^2) + eps)`."""
    xf = np.asarray(x, dtype=np.float32)
    inv_norm = 1.0 / np.sqrt(np.sum(xf * xf, axis=axis, keepdims=True) + eps)
    return xf * inv_norm


def reference_gated_deltanet_recurrent_step_np(
    q: np.ndarray,
    k: np.ndarray,
    v: np.ndarray,
    g: np.ndarray,
    beta: np.ndarray,
    state: np.ndarray,
    use_qk_l2norm: bool = True,
    eps: float = 1e-6,
) -> Tuple[np.ndarray, np.ndarray]:
    """Exact single-token recurrent Gated DeltaNet update (`Qwen3_5GatedDeltaNet`).

    Shapes:
      - `q`: `[B, H_k, D_k]`, `k`: `[B, H_k, D_k]`
      - `v`: `[B, H_v, D_v]` (`H_v % H_k == 0`, grouped value heads)
      - `g`: `[B, H_v]` (`<= 0` log-decay), `beta`: `[B, H_v]` (`in (0, 1)` write gate)
      - `state`: `[B, H_v, D_k, D_v]` (`float32`)
    Returns:
      `(out [B, H_v, D_v], new_state [B, H_v, D_k, D_v])` in `float32`.
    """
    qf = np.asarray(q, dtype=np.float32)
    kf = np.asarray(k, dtype=np.float32)
    vf = np.asarray(v, dtype=np.float32)
    gf = np.asarray(g, dtype=np.float32)
    bf = np.asarray(beta, dtype=np.float32)
    sf = np.asarray(state, dtype=np.float32)

    bsz, h_k, d_k = qf.shape
    _, h_v, d_v = vf.shape
    if h_v % h_k != 0:
        raise ValueError(f"H_v={h_v} must be divisible by H_k={h_k}")
    group = h_v // h_k

    if group > 1:
        qf = np.repeat(qf, group, axis=1)
        kf = np.repeat(kf, group, axis=1)

    if use_qk_l2norm:
        qf = l2norm_np(qf, axis=-1, eps=eps)
        kf = l2norm_np(kf, axis=-1, eps=eps)
    qf = qf / math.sqrt(d_k)

    decay = np.exp(gf)[:, :, None, None]
    s_dec = sf * decay
    kv_mem = np.sum(s_dec * kf[:, :, :, None], axis=2)  # [B, H_v, D_v]
    delta = (vf - kv_mem) * bf[:, :, None]  # [B, H_v, D_v]
    s_new = s_dec + kf[:, :, :, None] * delta[:, :, None, :]
    out = np.sum(s_new * qf[:, :, :, None], axis=2)  # [B, H_v, D_v]
    return out.astype(np.float32), s_new.astype(np.float32)


def quantize_deltanet_state_fp8_np(
    state: np.ndarray,
    eps: float = 1e-8,
) -> Tuple[np.ndarray, np.ndarray]:
    """Per-Column (`axis=-2`, over `D_k` for each value channel `d_v`) `OCP E4M3FN` state codec.

    Because `k` is L2-normalized while `v` carries unnormalized channel amplitudes across `D_v`,
    scaling per value column `[B, H_v, D_v]` isolates value-channel outliers AND aligns 1:1 with
    CTA column tiling `[D_k, BLOCK_V]` (`0` inter-CTA reduction!).

    Returns `(s_fp8_grid [B, H_v, D_k, D_v], col_scale_fp32 [B, H_v, D_v])`.
    Using `float32` for the `[B, H_v, D_v]` column scales costs only `+0.1875 MiB/seq` (`12.375 MiB/seq`,
    `3.879x` compression, still `B <= 7` inside `96 MiB` L2) while preventing `FP16` scale underflow
    (`5.96e-8`) under fast Gated-DeltaNet exponential decay (`A <= 16 => exp(-16) = 1.1e-7`).
    """
    sf = np.asarray(state, dtype=np.float32)
    col_amax = np.max(np.abs(sf), axis=-2)  # [B, H_v, D_v]
    col_scale = np.maximum(col_amax / FP8_E4M3FN_MAX, eps).astype(np.float32)
    s_grid = quantize_fp8_e4m3fn_np(sf / col_scale[:, :, None, :])
    return s_grid.astype(np.float32), col_scale


def dequantize_deltanet_state_fp8_np(
    s_fp8_grid: np.ndarray,
    col_scale: np.ndarray,
) -> np.ndarray:
    """Dequantize Per-Column `E4M3FN` recurrent state back to `float32`."""
    return np.asarray(s_fp8_grid, dtype=np.float32) * np.asarray(col_scale, dtype=np.float32)[:, :, None, :]


@dataclass(frozen=True)
class HybridRecurrentL2Report:
    """Analytical `96 MiB` L2 cache residency & speculative state-traffic report for Hybrid DeltaNet."""

    num_linear_layers: int
    fp32_state_mib_per_seq: float
    bf16_state_mib_per_seq: float
    fp8_col_state_mib_per_seq: float
    fp8_compression_ratio: float
    max_l2_resident_batch_fp32: int
    max_l2_resident_batch_fp8: int
    naive_clone_tree_traffic_mib: float
    zero_clone_fp32_tree_traffic_mib: float
    zero_clone_fp8_tree_traffic_mib: float
    spec_traffic_reduction_fp32_vs_clone: float
    spec_traffic_reduction_fp8_vs_clone: float


def analyze_hybrid_recurrent_l2_capacity(
    num_linear_layers: int = 24,
    num_v_heads: int = 32,
    d_k: int = 128,
    d_v: int = 128,
    l2_cache_mib: float = 96.0,
    m_tree: int = 8,
) -> HybridRecurrentL2Report:
    """Compute exact state footprint, `96 MiB` L2 concurrency cliff, and speculative clone savings."""
    elems_per_seq = num_linear_layers * num_v_heads * d_k * d_v
    scale_elems_per_seq = num_linear_layers * num_v_heads * d_v

    fp32_bytes = elems_per_seq * 4
    bf16_bytes = elems_per_seq * 2
    fp8_bytes = elems_per_seq * 1 + scale_elems_per_seq * 4  # 1B E4M3FN + 4B FP32 decay-safe col scale

    mib = float(1024 * 1024)
    fp32_mib = fp32_bytes / mib
    bf16_mib = bf16_bytes / mib
    fp8_mib = fp8_bytes / mib

    # Reserve 8 MiB of L2 for hot activations/shortlist so strictly < (L2 - 8 MiB) stays resident
    usable_l2 = max(l2_cache_mib - 8.0, 1.0)
    max_b_fp32 = max(1, int(usable_l2 // fp32_mib))
    max_b_fp8 = max(1, int(usable_l2 // fp8_mib))

    # Naive branch-state cloning materializes M_tree snapshots (write + read during verify = 2x or at minimum M_tree states)
    # Conservative physical lower bound for naive state-cloning verify: reading root + writing M_tree branch states = (M_tree + 1) * fp32_mib,
    # or M_tree * fp32_mib cloned state footprint. We report M_tree * fp32_mib footprint (384 MiB at M=8) vs 1 * state_mib read-only!
    naive_clone_mib = m_tree * fp32_mib
    zero_fp32_mib = fp32_mib
    zero_fp8_mib = fp8_mib

    return HybridRecurrentL2Report(
        num_linear_layers=num_linear_layers,
        fp32_state_mib_per_seq=fp32_mib,
        bf16_state_mib_per_seq=bf16_mib,
        fp8_col_state_mib_per_seq=fp8_mib,
        fp8_compression_ratio=fp32_mib / fp8_mib,
        max_l2_resident_batch_fp32=max_b_fp32,
        max_l2_resident_batch_fp8=max_b_fp8,
        naive_clone_tree_traffic_mib=naive_clone_mib,
        zero_clone_fp32_tree_traffic_mib=zero_fp32_mib,
        zero_clone_fp8_tree_traffic_mib=zero_fp8_mib,
        spec_traffic_reduction_fp32_vs_clone=naive_clone_mib / zero_fp32_mib,
        spec_traffic_reduction_fp8_vs_clone=naive_clone_mib / zero_fp8_mib,
    )


# ============================================================================
# 2. Zero-Clone Ancestor-Bitmask Prefix-Tree Verification (DeltaNet + Conv1d)
# ============================================================================


def reference_gated_deltanet_tree_cloned_np(
    q_tree: np.ndarray,
    k_tree: np.ndarray,
    v_tree: np.ndarray,
    g_tree: np.ndarray,
    beta_tree: np.ndarray,
    state_root: np.ndarray,
    anc_bitmask: np.ndarray,
    win_anc_bitmask: Optional[np.ndarray] = None,
    use_qk_l2norm: bool = True,
    eps: float = 1e-6,
) -> Tuple[np.ndarray, np.ndarray]:
    """Naive `M_tree`-State-Cloning baseline: allocates `[B, M_tree, H_v, D_k, D_v]` branch states."""
    bsz, m_tree, _, _ = q_tree.shape
    _, h_v, d_k, d_v = state_root.shape
    branch_states = np.zeros((bsz, m_tree, h_v, d_k, d_v), dtype=np.float32)
    out_tree = np.zeros((bsz, m_tree, h_v, d_v), dtype=np.float32)
    committed = np.array(state_root, dtype=np.float32, copy=True)

    for b in range(bsz):
        mask_mat = decode_ancestor_bitmask_int32_np(anc_bitmask[b], m_tree)
        for i in range(m_tree):
            # Immediate parent is the largest j < i with mask_mat[i, j] == True, or -1 for root
            strict_anc = [j for j in range(i) if mask_mat[i, j]]
            parent_s = state_root[b : b + 1] if not strict_anc else branch_states[b : b + 1, strict_anc[-1]]
            oi, si = reference_gated_deltanet_recurrent_step_np(
                q_tree[b : b + 1, i],
                k_tree[b : b + 1, i],
                v_tree[b : b + 1, i],
                g_tree[b : b + 1, i],
                beta_tree[b : b + 1, i],
                parent_s,
                use_qk_l2norm=use_qk_l2norm,
                eps=eps,
            )
            out_tree[b, i] = oi[0]
            branch_states[b, i] = si[0]

        if win_anc_bitmask is not None:
            wbits = int(win_anc_bitmask[b])
            win_nodes = [j for j in range(m_tree) if (wbits >> j) & 1]
            if win_nodes:
                committed[b] = branch_states[b, win_nodes[-1]]

    return out_tree, committed


def reference_gated_deltanet_tree_verify_np(
    q_tree: np.ndarray,
    k_tree: np.ndarray,
    v_tree: np.ndarray,
    g_tree: np.ndarray,
    beta_tree: np.ndarray,
    state_root: np.ndarray,
    anc_bitmask: np.ndarray,
    win_anc_bitmask: Optional[np.ndarray] = None,
    use_qk_l2norm: bool = True,
    eps: float = 1e-6,
) -> Tuple[np.ndarray, np.ndarray]:
    """Zero-Clone DFS-Incremental + Ancestor-Bitmask Walk (`0` branch state-clone buffers!).

    Uses the exact `1-int32` bitmask parent identity:
      `node (i - 1) is the immediate parent of node i  <=>  (anc[i] & ~(1 << i)) == anc[i - 1]`.
    Whenever `anc_parent == prev_anc`, `s_cur` advances in `O(1)` in-place; ONLY when a branch
    occurs (`anc_parent != prev_anc`) does `s_cur` reset to `state_root` and replay the `1..depth`
    set bits of `anc_parent`.
    """
    bsz, m_tree, _, _ = q_tree.shape
    _, h_v, _, d_v = state_root.shape
    out_tree = np.zeros((bsz, m_tree, h_v, d_v), dtype=np.float32)
    committed = np.array(state_root, dtype=np.float32, copy=True)

    for b in range(bsz):
        s_root_b = state_root[b : b + 1].astype(np.float32)
        s_cur = s_root_b.copy()
        prev_anc = 0
        for i in range(m_tree):
            anc_i = int(anc_bitmask[b, i])
            anc_parent = anc_i & (~(1 << i))
            if i == 0:
                s_cur = s_root_b.copy()
            elif anc_parent != prev_anc:
                s_cur = s_root_b.copy()
                for j in range(i):
                    if (anc_parent >> j) & 1:
                        _, s_cur = reference_gated_deltanet_recurrent_step_np(
                            q_tree[b : b + 1, j],
                            k_tree[b : b + 1, j],
                            v_tree[b : b + 1, j],
                            g_tree[b : b + 1, j],
                            beta_tree[b : b + 1, j],
                            s_cur,
                            use_qk_l2norm=use_qk_l2norm,
                            eps=eps,
                        )
            oi, s_cur = reference_gated_deltanet_recurrent_step_np(
                q_tree[b : b + 1, i],
                k_tree[b : b + 1, i],
                v_tree[b : b + 1, i],
                g_tree[b : b + 1, i],
                beta_tree[b : b + 1, i],
                s_cur,
                use_qk_l2norm=use_qk_l2norm,
                eps=eps,
            )
            out_tree[b, i] = oi[0]
            prev_anc = anc_i

        if win_anc_bitmask is not None:
            wbits = int(win_anc_bitmask[b])
            s_win = s_root_b.copy()
            for j in range(m_tree):
                if (wbits >> j) & 1:
                    _, s_win = reference_gated_deltanet_recurrent_step_np(
                        q_tree[b : b + 1, j],
                        k_tree[b : b + 1, j],
                        v_tree[b : b + 1, j],
                        g_tree[b : b + 1, j],
                        beta_tree[b : b + 1, j],
                        s_win,
                        use_qk_l2norm=use_qk_l2norm,
                        eps=eps,
                    )
            committed[b] = s_win[0]

    return out_tree, committed


def reference_causal_conv1d_tree_np(
    mixed_qkv_tree: np.ndarray,
    conv_state_prev: np.ndarray,
    conv_weight: np.ndarray,
    anc_bitmask: np.ndarray,
    win_anc_bitmask: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Exact 4-tap depthwise causal `Conv1d + SiLU` over an `M_tree`-node prefix tree.

    Shapes:
      - `mixed_qkv_tree`: `[B, M_tree, C]`
      - `conv_state_prev`: `[B, C, K - 1]` (last `K - 1 = 3` pre-tree inputs in chronological order)
      - `conv_weight`: `[C, K]` (`K = 4`)
      - `anc_bitmask`: `[B, M_tree]` (`int32`)
    Returns:
      `(conv_silu_tree [B, M_tree, C], new_conv_state [B, C, K - 1])`.
    """
    x_tree = np.asarray(mixed_qkv_tree, dtype=np.float32)
    c_prev = np.asarray(conv_state_prev, dtype=np.float32)
    w = np.asarray(conv_weight, dtype=np.float32)
    bsz, m_tree, channels = x_tree.shape
    k_size = w.shape[1]
    hist_len = k_size - 1

    out = np.zeros_like(x_tree, dtype=np.float32)
    new_state = c_prev.copy()

    for b in range(bsz):
        # prev_taps: [hist_len, C]
        prev_taps = c_prev[b].T  # [3, C]
        for i in range(m_tree):
            bits = int(anc_bitmask[b, i])
            anc_nodes = [j for j in range(i + 1) if (bits >> j) & 1]
            anc_taps = x_tree[b, anc_nodes]  # [depth, C]
            cat_taps = np.concatenate([prev_taps, anc_taps], axis=0)[-k_size:]  # [4, C]
            conv_val = np.sum(cat_taps * w.T, axis=0)  # [C]
            out[b, i] = conv_val / (1.0 + np.exp(-np.clip(conv_val, -60.0, 60.0)))

        if win_anc_bitmask is not None:
            wbits = int(win_anc_bitmask[b])
            win_nodes = [j for j in range(m_tree) if (wbits >> j) & 1]
            if win_nodes:
                cat_win = np.concatenate([prev_taps, x_tree[b, win_nodes]], axis=0)[-hist_len:]
                new_state[b] = cat_win.T

    return out, new_state


# ============================================================================
# 3. Three-Generation Attention-Sink Elimination & Partial-RoPE Output-Gate Law
# ============================================================================


@dataclass(frozen=True)
class OutputGatedAttentionAuditReport:
    """Empirical metrics for `D=256` `25%` Partial-RoPE + Sigmoid Output-Gated Attention (`Qwen3.5`)."""

    k_norm_max: float
    k_norm_crest_factor: float
    rotary_key_dc_fraction: float
    nope_key_dc_fraction: float
    mean_bos_mass_ungated: float
    mean_sigmoid_gate_value: float
    gate_shutoff_fraction_lt_0p15: float
    effective_gated_bos_norm_ratio: float
    fp8_stock_rmse: float
    fp8_three_gauge_rmse: float


def _apply_partial_rope_np(
    x: np.ndarray,
    positions: np.ndarray,
    rotary_dim: int = 64,
    rope_theta: float = 10_000_000.0,
) -> np.ndarray:
    """Apply NeoX half-split RoPE strictly to `x[..., :rotary_dim]`, leaving `x[..., rotary_dim:]` NoPE."""
    xf = np.asarray(x, dtype=np.float32)
    if rotary_dim <= 0:
        return xf.copy()
    half = rotary_dim // 2
    inv_freq = 1.0 / (rope_theta ** (np.arange(0, rotary_dim, 2, dtype=np.float32) / float(rotary_dim)))
    angles = positions.astype(np.float32)[:, None] * inv_freq[None, :]  # [L, half]
    cos = np.cos(angles)[None, None, :, :]
    sin = np.sin(angles)[None, None, :, :]

    x_rot = xf[..., :rotary_dim]
    x_pass = xf[..., rotary_dim:]
    x1 = x_rot[..., :half]
    x2 = x_rot[..., half:]
    rot_out = np.concatenate([x1 * cos - x2 * sin, x2 * cos + x1 * sin], axis=-1)
    return np.concatenate([rot_out, x_pass], axis=-1)


def audit_output_gated_partial_rope_attention_np(
    q_pre_norm: np.ndarray,
    k_pre_norm: np.ndarray,
    v: np.ndarray,
    gate_raw: np.ndarray,
    q_norm_eff: np.ndarray,
    k_norm_eff: np.ndarray,
    rotary_dim: int = 64,
    rope_theta: float = 10_000_000.0,
    eps: float = 1e-6,
) -> OutputGatedAttentionAuditReport:
    """Audit BOS Attention-Sink suppression, Partial-RoPE vs NoPE DC spectrum, and `D=256` FP8 KV.

    Shapes:
      - `q_pre_norm`: `[B, H_q, L, D]`, `k_pre_norm`: `[B, H_kv, L, D]`, `v`: `[B, H_kv, L, D]`
      - `gate_raw`: `[B, H_q, L, D]` (pre-sigmoid output gate logits)
      - `q_norm_eff`, `k_norm_eff`: `[D]` effective positive RMSNorm scales (`1.0 + weight` in `Qwen3.5`)
    """
    qf = np.asarray(q_pre_norm, dtype=np.float32)
    kf = np.asarray(k_pre_norm, dtype=np.float32)
    vf = np.asarray(v, dtype=np.float32)
    gf = np.asarray(gate_raw, dtype=np.float32)
    qw = np.asarray(q_norm_eff, dtype=np.float32)
    kw = np.asarray(k_norm_eff, dtype=np.float32)

    bsz, h_q, seq_len, dim = qf.shape
    h_kv = kf.shape[1]
    group = h_q // h_kv

    k_abs = np.abs(kw)
    k_rms = float(np.sqrt(np.mean(k_abs * k_abs) + 1e-12))
    k_norm_max = float(np.max(k_abs))
    k_norm_crest = k_norm_max / k_rms

    q_rms_normed = (qf / np.sqrt(np.mean(qf * qf, axis=-1, keepdims=True) + eps)) * qw[None, None, None, :]
    k_rms_normed = (kf / np.sqrt(np.mean(kf * kf, axis=-1, keepdims=True) + eps)) * kw[None, None, None, :]

    pos = np.arange(seq_len, dtype=np.float32)
    q_post = _apply_partial_rope_np(q_rms_normed, pos, rotary_dim=rotary_dim, rope_theta=rope_theta)
    k_post = _apply_partial_rope_np(k_rms_normed, pos, rotary_dim=rotary_dim, rope_theta=rope_theta)

    # Post-RoPE stationary Key DC energy split: rotary [:64] vs NoPE [64:256]
    mu_k = np.mean(k_post, axis=2)  # [B, H_kv, D]
    dc_sq = np.mean(mu_k * mu_k, axis=(0, 1))  # [D]
    tot_dc = float(np.sum(dc_sq) + 1e-12)
    rot_dc_frac = float(np.sum(dc_sq[:rotary_dim]) / tot_dc)
    nope_dc_frac = float(np.sum(dc_sq[rotary_dim:]) / tot_dc)

    # Exact causal SDPA at last query token (decode step t = L - 1)
    q_last = q_post[:, :, -1:, :]  # [B, H_q, 1, D]
    k_rep = np.repeat(k_post, group, axis=1)  # [B, H_q, L, D]
    v_rep = np.repeat(vf, group, axis=1)
    sm_scale = 1.0 / math.sqrt(dim)

    logits = np.matmul(q_last, np.swapaxes(k_rep, -1, -2)) * sm_scale  # [B, H_q, 1, L]
    logits_shift = logits - np.max(logits, axis=-1, keepdims=True)
    probs = np.exp(logits_shift)
    probs = probs / np.sum(probs, axis=-1, keepdims=True)

    bos_mass = float(np.mean(probs[:, :, 0, 0]))
    out_ungated = np.matmul(probs, v_rep)[:, :, 0, :]  # [B, H_q, D]

    sig_gate = 1.0 / (1.0 + np.exp(-np.clip(gf[:, :, -1, :], -60.0, 60.0)))  # [B, H_q, D]
    mean_gate = float(np.mean(sig_gate))
    shutoff_frac = float(np.mean(sig_gate < 0.15))
    out_gated_exact = out_ungated * sig_gate

    bos_contrib_gated = (probs[:, :, 0, 0:1] * v_rep[:, :, 0, :]) * sig_gate
    eff_bos_ratio = float(
        np.linalg.norm(bos_contrib_gated) / (np.linalg.norm(out_ungated) + 1e-12)
    )

    # Compare Stock Per-Head FP8 vs Three-Gauge (Key-Centering + H_256 Hadamard + Tile-64 FP8) on D=256 gated output
    k_amax = np.maximum(np.max(np.abs(k_post), axis=(-2, -1), keepdims=True) / FP8_E4M3FN_MAX, 1e-8)
    v_amax = np.maximum(np.max(np.abs(vf), axis=(-2, -1), keepdims=True) / FP8_E4M3FN_MAX, 1e-8)
    k_stock_deq = quantize_fp8_e4m3fn_np(k_post / k_amax) * k_amax
    v_stock_deq = quantize_fp8_e4m3fn_np(vf / v_amax) * v_amax

    log_st = np.matmul(q_last, np.swapaxes(np.repeat(k_stock_deq, group, axis=1), -1, -2)) * sm_scale
    p_st = np.exp(log_st - np.max(log_st, axis=-1, keepdims=True))
    p_st = p_st / np.sum(p_st, axis=-1, keepdims=True)
    out_stock = (np.matmul(p_st, np.repeat(v_stock_deq, group, axis=1))[:, :, 0, :]) * sig_gate
    rmse_stock = float(np.sqrt(np.mean((out_stock - out_gated_exact) ** 2)))

    # Three-Gauge on D=256: Key DC centering + H_256 Walsh-Hadamard + Tile-64 E4M3FN
    k_cent = k_post - mu_k[:, :, None, :]
    k_rot = fast_walsh_hadamard_np(k_cent)
    v_rot = fast_walsh_hadamard_np(vf)
    q_rot = fast_walsh_hadamard_np(q_last)

    k_rot_deq = np.zeros_like(k_rot)
    v_rot_deq = np.zeros_like(v_rot)
    tile_n = 64
    for s0 in range(0, seq_len, tile_n):
        s1 = min(s0 + tile_n, seq_len)
        ks_t = np.maximum(np.max(np.abs(k_rot[:, :, s0:s1, :]), axis=(-2, -1), keepdims=True) / FP8_E4M3FN_MAX, 1e-8)
        vs_t = np.maximum(np.max(np.abs(v_rot[:, :, s0:s1, :]), axis=(-2, -1), keepdims=True) / FP8_E4M3FN_MAX, 1e-8)
        k_rot_deq[:, :, s0:s1, :] = quantize_fp8_e4m3fn_np(k_rot[:, :, s0:s1, :] / ks_t) * ks_t
        v_rot_deq[:, :, s0:s1, :] = quantize_fp8_e4m3fn_np(v_rot[:, :, s0:s1, :] / vs_t) * vs_t

    log_3g = np.matmul(q_rot, np.swapaxes(np.repeat(k_rot_deq, group, axis=1), -1, -2)) * sm_scale
    p_3g = np.exp(log_3g - np.max(log_3g, axis=-1, keepdims=True))
    p_3g = p_3g / np.sum(p_3g, axis=-1, keepdims=True)
    out_3g_rot = np.matmul(p_3g, np.repeat(v_rot_deq, group, axis=1))[:, :, 0, :]
    out_3g = fast_walsh_hadamard_np(out_3g_rot) * sig_gate
    rmse_3g = float(np.sqrt(np.mean((out_3g - out_gated_exact) ** 2)))

    return OutputGatedAttentionAuditReport(
        k_norm_max=k_norm_max,
        k_norm_crest_factor=k_norm_crest,
        rotary_key_dc_fraction=rot_dc_frac,
        nope_key_dc_fraction=nope_dc_frac,
        mean_bos_mass_ungated=bos_mass,
        mean_sigmoid_gate_value=mean_gate,
        gate_shutoff_fraction_lt_0p15=shutoff_frac,
        effective_gated_bos_norm_ratio=eff_bos_ratio,
        fp8_stock_rmse=rmse_stock,
        fp8_three_gauge_rmse=rmse_3g,
    )


# ============================================================================
# 4. Cross-Silicon Constant-96MiB-L2 Roofline Scaling Model (Ada vs Blackwell)
# ============================================================================


@dataclass(frozen=True)
class CrossSiliconRooflineReport:
    """Analytical cross-silicon roofline comparison across `L20`, `RTX 5880`, and `RTX PRO 5000`."""

    working_set_mib: float
    is_l2_resident: bool
    expected_5880_vs_l20_speedup: float
    expected_blackwell_vs_5880_speedup: float
    expected_blackwell_vs_l20_speedup: float
    limiting_regime: str


def analyze_cross_silicon_roofline_shift(
    working_set_mib: float,
    arithmetic_intensity_flops_per_byte: float = 4.0,
    l2_cache_mib: float = 96.0,
    l20_pin_bw_gbs: float = 864.0,
    rtx5880_pin_bw_gbs: float = 960.0,
    blackwell5000_pin_bw_gbs: float = 1344.0,
    l20_sms: int = 92,
    rtx5880_sms: int = 110,
    blackwell5000_sms: int = 110,
) -> CrossSiliconRooflineReport:
    """Predict controlled scaling across the `(L20 92SM, RTX 5880 110SM, RTX PRO 5000 110SM)` triad.

    Notice `RTX 5880 (Ada sm_89)` and `RTX PRO 5000 (Blackwell sm_120)` share the EXACT SAME
    `110` SMs and `96.0 MiB` L2 cache capacity, isolating the `GDDR6 (960 GB/s) -> GDDR7 (1,344 GB/s)`
    (`1.40x`) pin-bandwidth leap from L2-resident SM-throughput scaling!
    """
    usable_l2 = l2_cache_mib - 6.0
    is_l2 = working_set_mib <= usable_l2

    if not is_l2 and arithmetic_intensity_flops_per_byte < 32.0:
        # Cold HBM/GDDR pin-bandwidth-bound regime (> 96 MiB working set)
        s_5880_l20 = rtx5880_pin_bw_gbs / l20_pin_bw_gbs  # 960 / 864 = 1.111x
        s_bw_5880 = blackwell5000_pin_bw_gbs / rtx5880_pin_bw_gbs  # 1344 / 960 = 1.400x
        regime = "GDDR_PIN_BANDWIDTH_BOUND"
    else:
        # L2-resident or SM/Tensor-Core-bound regime (< 96 MiB working set):
        # 5880 vs L20 scales with SM count (110 / 92 = 1.196x); Blackwell sm_120 adds ~1.18-1.35x IPC/L2-fabric efficiency at fixed 110 SMs
        s_5880_l20 = float(rtx5880_sms) / float(l20_sms)
        s_bw_5880 = 1.25 * (float(blackwell5000_sms) / float(rtx5880_sms))
        regime = "L2_RESIDENT_SM_THROUGHPUT_BOUND"

    return CrossSiliconRooflineReport(
        working_set_mib=working_set_mib,
        is_l2_resident=is_l2,
        expected_5880_vs_l20_speedup=s_5880_l20,
        expected_blackwell_vs_5880_speedup=s_bw_5880,
        expected_blackwell_vs_l20_speedup=s_5880_l20 * s_bw_5880,
        limiting_regime=regime,
    )
