#!/usr/bin/env python3
"""
Pure-NumPy FP64 references for polymorphic-kernel-lab v1.5.0:
  - Absorbed-MLA traffic inflation & 96 MiB L2 residency phase-transition analysis
    (#27 pid_vd=4 1,704 B/tok vs #28 single-pass 354 B/tok vs FlashMLA-BF16 1,152 B/tok vs GQA-4/8)
  - Bit-exact little-endian uint8 -> int32 8-nibble shift-unpack proof
  - Exact SVD low-rank GQA -> Absorbed-MLA query/output matrix absorption reference
"""

from __future__ import annotations

from typing import Dict, Tuple

import numpy as np


def analyze_absorbed_mla_traffic_and_l2_regime_np(
    bsz: int = 2,
    seq_len: int = 131072,
    h_q: int = 16,
    h_kv_gqa: int = 4,
    d_c: int = 512,
    d_r: int = 64,
    head_dim_gqa: int = 128,
    l2_bytes: float = 96.0 * 1024.0 * 1024.0,
) -> Dict[str, object]:
    """Compute physical KV pool size, logical read traffic per token, L2 residency & MQA AI."""
    # Kernel #27 / #28 physical format: D_c//2 (INT4) + (D_c//32)*2 (fp16 scales) + D_r (fp8) + 2 (fp16 scale)
    c_int4_bytes = d_c // 2
    c_scale_bytes = (d_c // 32) * 2
    k_rope_bytes = d_r + 2
    bytes_k28_phys = c_int4_bytes + c_scale_bytes + k_rope_bytes  # 354 B/tok at 512+64

    # Teaching Kernel #27 (pid_vd = d_c//128): every slice reads full C_packed+RoPE for Q@C^T
    # plus reloads its 128-dim C_packed+scale slice for P@V.
    num_v_slices = d_c // 128
    bytes_k27_logical = num_v_slices * bytes_k28_phys + (c_int4_bytes + c_scale_bytes)  # 1,704 B/tok

    # Fused BF16 Absorbed-MLA vs eager (reads C_kv twice: Q@C^T and P@V + logits)
    bytes_mla_bf16_phys = (d_c + d_r) * 2  # 1,152 B/tok
    bytes_mla_bf16_eager_logical = (d_c + d_r) * 2 + d_c * 2  # 2,176 B/tok (plus [B,H_q,T] fp32/bf16 score/prob R+W)

    # Dense GQA BF16 (K and V)
    bytes_gqa_bf16_phys = 2 * h_kv_gqa * head_dim_gqa * 2  # 2,048 B/tok for GQA-4, 4,096 for GQA-8

    def _entry(name: str, phys_b: int, logical_b: int, flops_per_tok: float) -> Dict[str, object]:
        pool_mib = bsz * seq_len * phys_b / (1024.0 ** 2)
        traffic_mib = bsz * seq_len * logical_b / (1024.0 ** 2)
        l_max_l2 = int(l2_bytes // (bsz * phys_b))
        return {
            "name": name,
            "physical_bytes_per_tok": int(phys_b),
            "logical_read_bytes_per_tok": int(logical_b),
            "read_amplification_x": round(logical_b / phys_b, 3),
            "pool_mib": round(pool_mib, 2),
            "logical_read_mib": round(traffic_mib, 2),
            "fits_l2_96mib": bool(bsz * seq_len * phys_b <= l2_bytes),
            "max_seq_len_in_l2": l_max_l2,
            "arithmetic_intensity_flop_per_byte": round(flops_per_tok / max(logical_b, 1), 3),
        }

    # Decoding FLOPs per token across H_q heads: 2 * H_q * (D_c + D_r) for Q@C^T + 2 * H_q * D_c for P@V
    flops_mla = float(2 * h_q * (2 * d_c + d_r))
    flops_gqa = float(2 * h_q * (2 * head_dim_gqa))

    items = [
        _entry("Kernel28_SinglePass_INT4_FP8", bytes_k28_phys, bytes_k28_phys, flops_mla),
        _entry("Kernel27_pidvd4_INT4_FP8", bytes_k28_phys, bytes_k27_logical, flops_mla),
        _entry("FlashMLA_SinglePass_BF16", bytes_mla_bf16_phys, bytes_mla_bf16_phys, flops_mla),
        _entry("Eager_BF16_MLA_NoScores", bytes_mla_bf16_phys, bytes_mla_bf16_eager_logical, flops_mla),
        _entry(f"GQA{h_kv_gqa}_BF16_SDPA", bytes_gqa_bf16_phys, bytes_gqa_bf16_phys, flops_gqa),
    ]
    by_name = {x["name"]: x for x in items}
    return {
        "bsz": bsz,
        "seq_len": seq_len,
        "h_q": h_q,
        "d_c": d_c,
        "d_r": d_r,
        "k27_vs_k28_logical_traffic_x": round(bytes_k27_logical / bytes_k28_phys, 3),
        "k28_vs_flashmla_bf16_pool_comp_x": round(bytes_mla_bf16_phys / bytes_k28_phys, 3),
        "k28_vs_gqa_pool_comp_x": round(bytes_gqa_bf16_phys / bytes_k28_phys, 3),
        "k28_l2_cutoff_tokens": by_name["Kernel28_SinglePass_INT4_FP8"]["max_seq_len_in_l2"],
        "flashmla_bf16_l2_cutoff_tokens": by_name["FlashMLA_SinglePass_BF16"]["max_seq_len_in_l2"],
        "gqa_l2_cutoff_tokens": by_name[f"GQA{h_kv_gqa}_BF16_SDPA"]["max_seq_len_in_l2"],
        "schemes": items,
    }


def verify_int32_nibble_packing_equivalence_np(
    c_kv: np.ndarray,
) -> Dict[str, object]:
    """Verify bit-exact equivalence between uint8 2-nibble pack and little-endian int32 8-nibble unpack."""
    bsz, t_len, d_c = c_kv.shape
    if d_c % 128 != 0:
        raise ValueError(f"d_c={d_c} must be a multiple of 128")
    c_g = c_kv.reshape(bsz, t_len, d_c // 32, 32).astype(np.float32)
    amax = np.max(np.abs(c_g), axis=-1)
    c_scale = np.maximum(amax / 7.0, 1e-6).astype(np.float16)
    q_i = np.clip(np.round(c_g / c_scale.astype(np.float32)[..., None]), -8.0, 7.0).astype(np.int32) + 8
    q_flat = q_i.reshape(bsz, t_len, d_c)
    c_packed_u8 = (q_flat[..., 0::2] | (q_flat[..., 1::2] << 4)).astype(np.uint8)

    # Path A: uint8 2-nibble unpack (Kernel #27)
    lo = (c_packed_u8.astype(np.int32) & 15) - 8
    hi = ((c_packed_u8.astype(np.int32) >> 4) & 15) - 8
    deq_u8 = (
        np.stack([lo, hi], axis=-1).reshape(bsz, t_len, d_c // 32, 32).astype(np.float32)
        * c_scale.astype(np.float32)[..., None]
    ).reshape(bsz, t_len, d_c)

    # Path B: little-endian int32 8-nibble unpack (Kernel #28)
    c_i32 = np.ascontiguousarray(c_packed_u8).view(np.int32)
    shifts = (np.arange(8, dtype=np.int32) * 4).reshape(1, 1, 1, 8)
    nibbles = ((c_i32[..., None] >> shifts) & 15) - 8
    deq_i32 = (
        nibbles.reshape(bsz, t_len, d_c // 32, 32).astype(np.float32)
        * c_scale.astype(np.float32)[..., None]
    ).reshape(bsz, t_len, d_c)

    max_abs_err = float(np.max(np.abs(deq_u8 - deq_i32)))
    orig = c_kv.astype(np.float32)
    cos = float(np.sum(orig * deq_i32) / (np.linalg.norm(orig) * np.linalg.norm(deq_i32) + 1e-12))
    return {
        "int32_shape": tuple(c_i32.shape),
        "max_abs_diff_u8_vs_i32": max_abs_err,
        "cosine_vs_fp32": cos,
        "bit_exact": bool(max_abs_err == 0.0),
    }


def svd_absorb_gqa_layer_to_mla_np(
    q_states: np.ndarray,   # [B, H_q, D_h]
    k_states: np.ndarray,   # [B, T, H_kv * D_h]
    v_states: np.ndarray,   # [B, T, H_kv * D_h]
    rank_c: int = 512,
    sm_scale: float | None = None,
) -> Tuple[np.ndarray, Dict[str, float]]:
    """Construct exact SVD low-rank joint KV latent C_kv and absorbed query projections.

    Proves the exact matrix-absorption algebraic identity on full-rank (`rank_c = 2*H_kv*D_h`)
    and measures explained-energy spectrum at compressed `rank_c` (e.g. 512).
    """
    bsz, t_len, kv_flat = k_states.shape
    _, h_q, d_h = q_states.shape
    h_kv = kv_flat // d_h
    kv_group = h_q // h_kv
    if sm_scale is None:
        sm_scale = d_h ** -0.5

    # Exact dense GQA output in FP64
    k_h = k_states.reshape(bsz, t_len, h_kv, d_h).transpose(0, 2, 1, 3).astype(np.float64)
    v_h = v_states.reshape(bsz, t_len, h_kv, d_h).transpose(0, 2, 1, 3).astype(np.float64)
    q_f = q_states.astype(np.float64)

    ref_out = np.zeros_like(q_f)
    for g in range(h_kv):
        qg = q_f[:, g * kv_group : (g + 1) * kv_group, :]  # [B, G, D_h]
        sc = np.einsum("bgd,btd->bgt", qg, k_h[:, g]) * sm_scale
        sc = sc - np.max(sc, axis=-1, keepdims=True)
        pr = np.exp(sc)
        pr = pr / np.sum(pr, axis=-1, keepdims=True)
        ref_out[:, g * kv_group : (g + 1) * kv_group, :] = np.einsum("bgt,btd->bgd", pr, v_h[:, g])

    # Joint KV SVD: [B*T, 2*kv_flat] = U * S * Vt -> latent C = U*S[:, :r], W_UK/W_UV = Vt[:r]
    kv_joint = np.concatenate([k_states, v_states], axis=-1).reshape(bsz * t_len, 2 * kv_flat).astype(np.float64)
    u, s, vt = np.linalg.svd(kv_joint, full_matrices=False)
    r = min(rank_c, len(s))
    c_kv = (u[:, :r] * s[:r]).reshape(bsz, t_len, r)
    w_uk = vt[:r, :kv_flat]   # [r, H_kv * D_h]
    w_uv = vt[:r, kv_flat:]   # [r, H_kv * D_h]

    # Absorb W_UK into Q_abs[b, h, r] = sum_d Q[b, h, d] * W_UK[r, kv_head*d_h + d]
    q_abs = np.zeros((bsz, h_q, r), dtype=np.float64)
    for g in range(h_kv):
        wg = w_uk[:, g * d_h : (g + 1) * d_h]  # [r, D_h]
        qg = q_f[:, g * kv_group : (g + 1) * kv_group, :]
        q_abs[:, g * kv_group : (g + 1) * kv_group, :] = np.einsum("bgd,rd->bgr", qg, wg)

    sc_abs = np.einsum("bhr,btr->bht", q_abs, c_kv) * sm_scale
    sc_abs = sc_abs - np.max(sc_abs, axis=-1, keepdims=True)
    pr_abs = np.exp(sc_abs)
    pr_abs = pr_abs / np.sum(pr_abs, axis=-1, keepdims=True)
    o_lat = np.einsum("bht,btr->bhr", pr_abs, c_kv)

    # Project latent output back through absorbed W_UV
    mla_out = np.zeros_like(q_f)
    for g in range(h_kv):
        wv = w_uv[:, g * d_h : (g + 1) * d_h]  # [r, D_h]
        og = o_lat[:, g * kv_group : (g + 1) * kv_group, :]
        mla_out[:, g * kv_group : (g + 1) * kv_group, :] = np.einsum("bgr,rd->bgd", og, wv)

    energy_total = float(np.sum(s ** 2))
    energy_kept = float(np.sum(s[:r] ** 2) / max(energy_total, 1e-30))
    cos = float(np.sum(ref_out * mla_out) / (np.linalg.norm(ref_out) * np.linalg.norm(mla_out) + 1e-30))
    max_err = float(np.max(np.abs(ref_out - mla_out)))
    return mla_out, {
        "rank_used": int(r),
        "full_kv_dim": int(2 * kv_flat),
        "explained_energy": energy_kept,
        "cosine_vs_dense_gqa": cos,
        "max_abs_err_vs_dense_gqa": max_err,
    }
