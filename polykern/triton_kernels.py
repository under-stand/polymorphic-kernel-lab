"""Handwritten OpenAI Triton 3.6 GPU kernels for GQA long-context decode & Ark fusion.

Implements 5 real GPU forward paths on NVIDIA GPUs (tested on Ada Lovelace L20 `sm_89`):
1. `pytorch_eager_materialized_decode`: PyTorch materialized `[B, H_q, L]` Softmax baseline.
2. `triton_naive_per_head_splitk_decode`: SIMT per-query-head Split-K Online Softmax
   (reads KV `G = H_q // H_kv` times without GQA group sharing — optimization Stage 0).
3. `triton_gqa_tensorcore_flash_decode`: GQA-grouped (`[16, BLOCK_D]` Tensor-Core `tl.dot`)
   Split-K FlashDecoding reading each KV head strictly ONCE from GDDR6/HBM.
4. `triton_fine_grained_sparse_trap_decode`: GQA Tensor-Core Split-K with fine-grained
   scattered token mask (`p = 12.5%` active tokens) + best-effort empty-tile skip,
   proving on real silicon why unstructured/scattered token sparsity fails to save
   bandwidth (`99.98%` tile activation at `BLOCK_N=64` + mask/branch overhead).
5. `triton_ark_selective_fused_decode`: Stream-compacted exact landmark Tensor-Core
   Split-K Stage-1 + fused Shared-Log-Normalizer Linear-Summary (`S_lin, z_lin`) Stage-2
   kernel, supporting both write-time contiguous compacted KV and paged-gather KV.
"""

from __future__ import annotations

import math
from typing import Dict, Optional, Tuple

import torch
import triton
import triton.language as tl


# ---------------------------------------------------------------------------
# 1. PyTorch Materialized Softmax Baseline (exposes the Softmax & HBM Wall)
# ---------------------------------------------------------------------------
def pytorch_eager_materialized_decode(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
) -> torch.Tensor:
    """Materializes full [B, H_q, L] logits and attention weights in GPU memory."""
    bsz, h_q, dim = q.shape
    _, h_kv, seq_len, _ = k.shape
    group = h_q // h_kv
    scale = 1.0 / math.sqrt(dim)

    q_grouped = q.view(bsz, h_kv, group, dim)
    # [B, H_kv, G, D] x [B, H_kv, D, L] -> [B, H_kv, G, L]
    scores = torch.matmul(q_grouped, k.transpose(-1, -2)) * scale
    probs = torch.softmax(scores.float(), dim=-1).to(q.dtype)
    out = torch.matmul(probs, v)  # [B, H_kv, G, D]
    return out.reshape(bsz, h_q, dim)


# ---------------------------------------------------------------------------
# 2. Naive Per-Query-Head SIMT Split-K Kernel (Baseline v0 for Hot-Reload Evolution)
# ---------------------------------------------------------------------------
@triton.jit
def _naive_per_head_stage1_kernel(
    q_ptr,
    k_ptr,
    v_ptr,
    m_part_ptr,
    l_part_ptr,
    o_part_ptr,
    seq_len,
    sm_scale,
    stride_qb,
    stride_qh,
    stride_kb,
    stride_kh,
    stride_kl,
    stride_vb,
    stride_vh,
    stride_vl,
    stride_mp_bh,
    stride_op_bh,
    stride_op_s,
    H_Q: tl.constexpr,
    GQA_GROUP: tl.constexpr,
    BLOCK_D: tl.constexpr,
    BLOCK_N: tl.constexpr,
    SPLIT_K: tl.constexpr,
):
    bh_id = tl.program_id(0)
    split_id = tl.program_id(1)

    b_id = bh_id // H_Q
    hq_id = bh_id % H_Q
    hkv_id = hq_id // GQA_GROUP

    offs_d = tl.arange(0, BLOCK_D)
    q_vec = tl.load(q_ptr + b_id * stride_qb + hq_id * stride_qh + offs_d).to(tl.float32)
    q_vec = q_vec * sm_scale

    chunk_len = tl.cdiv(seq_len, SPLIT_K)
    start_s = split_id * chunk_len
    end_s = tl.minimum(start_s + chunk_len, seq_len)

    k_base = k_ptr + b_id * stride_kb + hkv_id * stride_kh
    v_base = v_ptr + b_id * stride_vb + hkv_id * stride_vh

    m_i = -float("inf")
    l_i = 0.0
    acc = tl.zeros([BLOCK_D], dtype=tl.float32)

    for start_n in range(start_s, end_s, BLOCK_N):
        offs_n = start_n + tl.arange(0, BLOCK_N)
        valid_n = offs_n < end_s
        k_tile = tl.load(
            k_base + offs_n[:, None] * stride_kl + offs_d[None, :],
            mask=valid_n[:, None],
            other=0.0,
        ).to(tl.float32)
        qk = tl.sum(k_tile * q_vec[None, :], axis=1)
        qk = tl.where(valid_n, qk, -float("inf"))

        m_ij = tl.max(qk, axis=0)
        m_new = tl.maximum(m_i, m_ij)
        alpha = tl.exp(m_i - m_new)
        p = tl.exp(qk - m_new)
        l_i = l_i * alpha + tl.sum(p, axis=0)

        v_tile = tl.load(
            v_base + offs_n[:, None] * stride_vl + offs_d[None, :],
            mask=valid_n[:, None],
            other=0.0,
        ).to(tl.float32)
        acc = acc * alpha + tl.sum(p[:, None] * v_tile, axis=0)
        m_i = m_new

    tl.store(m_part_ptr + bh_id * stride_mp_bh + split_id, m_i)
    tl.store(l_part_ptr + bh_id * stride_mp_bh + split_id, l_i)
    tl.store(o_part_ptr + bh_id * stride_op_bh + split_id * stride_op_s + offs_d, acc)


# ---------------------------------------------------------------------------
# 3. GQA-Grouped Tensor-Core Split-K Stage-1 Kernel (Dense & Compacted Exact)
# ---------------------------------------------------------------------------
@triton.jit
def _gqa_tensorcore_stage1_kernel(
    q_ptr,
    k_ptr,
    v_ptr,
    m_part_ptr,
    l_part_ptr,
    o_part_ptr,
    seq_len,
    sm_scale,
    stride_qb,
    stride_qh,
    stride_kb,
    stride_kh,
    stride_kl,
    stride_vb,
    stride_vh,
    stride_vl,
    stride_mp_bh,
    stride_op_bh,
    stride_op_s,
    H_Q: tl.constexpr,
    H_KV: tl.constexpr,
    GQA_GROUP: tl.constexpr,
    PAD_G: tl.constexpr,
    BLOCK_D: tl.constexpr,
    BLOCK_N: tl.constexpr,
    SPLIT_K: tl.constexpr,
):
    bkv_id = tl.program_id(0)
    split_id = tl.program_id(1)

    b_id = bkv_id // H_KV
    hkv_id = bkv_id % H_KV

    offs_g = tl.arange(0, PAD_G)
    valid_g = offs_g < GQA_GROUP
    offs_d = tl.arange(0, BLOCK_D)
    hq_ids = hkv_id * GQA_GROUP + offs_g

    # Load all G query heads sharing this KV head at once -> [PAD_G=16, BLOCK_D]
    q_ptrs = q_ptr + b_id * stride_qb + hq_ids[:, None] * stride_qh + offs_d[None, :]
    q_grp = tl.load(q_ptrs, mask=valid_g[:, None], other=0.0)

    chunk_len = tl.cdiv(seq_len, SPLIT_K)
    start_s = split_id * chunk_len
    end_s = tl.minimum(start_s + chunk_len, seq_len)

    k_base = k_ptr + b_id * stride_kb + hkv_id * stride_kh
    v_base = v_ptr + b_id * stride_vb + hkv_id * stride_vh

    m_i = tl.full([PAD_G], -float("inf"), dtype=tl.float32)
    l_i = tl.zeros([PAD_G], dtype=tl.float32)
    acc = tl.zeros([PAD_G, BLOCK_D], dtype=tl.float32)

    for start_n in range(start_s, end_s, BLOCK_N):
        offs_n = start_n + tl.arange(0, BLOCK_N)
        valid_n = offs_n < end_s

        k_tile = tl.load(
            k_base + offs_n[:, None] * stride_kl + offs_d[None, :],
            mask=valid_n[:, None],
            other=0.0,
        )
        # Tensor Core MMA: [16, BLOCK_D] x [BLOCK_D, BLOCK_N] -> [16, BLOCK_N]
        qk = tl.dot(q_grp, tl.trans(k_tile)) * sm_scale
        qk = tl.where(valid_n[None, :], qk, -float("inf"))

        m_ij = tl.max(qk, axis=1)
        m_new = tl.maximum(m_i, m_ij)
        alpha = tl.exp(m_i - m_new)
        p = tl.exp(qk - m_new[:, None])
        l_i = l_i * alpha + tl.sum(p, axis=1)

        v_tile = tl.load(
            v_base + offs_n[:, None] * stride_vl + offs_d[None, :],
            mask=valid_n[:, None],
            other=0.0,
        )
        acc = acc * alpha[:, None] + tl.dot(p.to(q_grp.dtype), v_tile)
        m_i = m_new

    bh_ids = b_id * H_Q + hq_ids
    tl.store(m_part_ptr + bh_ids * stride_mp_bh + split_id, m_i, mask=valid_g)
    tl.store(l_part_ptr + bh_ids * stride_mp_bh + split_id, l_i, mask=valid_g)
    o_ptrs = (
        o_part_ptr
        + bh_ids[:, None] * stride_op_bh
        + split_id * stride_op_s
        + offs_d[None, :]
    )
    tl.store(o_ptrs, acc, mask=valid_g[:, None])


# ---------------------------------------------------------------------------
# 3b. Paged/Index-Gathered Exact Landmark Kernel (Read-Time Gather Variant)
# ---------------------------------------------------------------------------
@triton.jit
def _gqa_gathered_landmark_stage1_kernel(
    q_ptr,
    k_ptr,
    v_ptr,
    idx_ptr,
    m_part_ptr,
    l_part_ptr,
    o_part_ptr,
    num_landmarks,
    sm_scale,
    stride_qb,
    stride_qh,
    stride_kb,
    stride_kh,
    stride_kl,
    stride_vb,
    stride_vh,
    stride_vl,
    stride_ib,
    stride_ih,
    stride_mp_bh,
    stride_op_bh,
    stride_op_s,
    H_Q: tl.constexpr,
    H_KV: tl.constexpr,
    GQA_GROUP: tl.constexpr,
    PAD_G: tl.constexpr,
    BLOCK_D: tl.constexpr,
    BLOCK_N: tl.constexpr,
    SPLIT_K: tl.constexpr,
):
    bkv_id = tl.program_id(0)
    split_id = tl.program_id(1)

    b_id = bkv_id // H_KV
    hkv_id = bkv_id % H_KV

    offs_g = tl.arange(0, PAD_G)
    valid_g = offs_g < GQA_GROUP
    offs_d = tl.arange(0, BLOCK_D)
    hq_ids = hkv_id * GQA_GROUP + offs_g

    q_ptrs = q_ptr + b_id * stride_qb + hq_ids[:, None] * stride_qh + offs_d[None, :]
    q_grp = tl.load(q_ptrs, mask=valid_g[:, None], other=0.0)

    chunk_len = tl.cdiv(num_landmarks, SPLIT_K)
    start_s = split_id * chunk_len
    end_s = tl.minimum(start_s + chunk_len, num_landmarks)

    k_base = k_ptr + b_id * stride_kb + hkv_id * stride_kh
    v_base = v_ptr + b_id * stride_vb + hkv_id * stride_vh
    idx_base = idx_ptr + b_id * stride_ib + hkv_id * stride_ih

    m_i = tl.full([PAD_G], -float("inf"), dtype=tl.float32)
    l_i = tl.zeros([PAD_G], dtype=tl.float32)
    acc = tl.zeros([PAD_G, BLOCK_D], dtype=tl.float32)

    for start_n in range(start_s, end_s, BLOCK_N):
        offs_n = start_n + tl.arange(0, BLOCK_N)
        valid_n = offs_n < end_s
        token_idx = tl.load(idx_base + offs_n, mask=valid_n, other=0).to(tl.int64)

        k_tile = tl.load(
            k_base + token_idx[:, None] * stride_kl + offs_d[None, :],
            mask=valid_n[:, None],
            other=0.0,
        )
        qk = tl.dot(q_grp, tl.trans(k_tile)) * sm_scale
        qk = tl.where(valid_n[None, :], qk, -float("inf"))

        m_ij = tl.max(qk, axis=1)
        m_new = tl.maximum(m_i, m_ij)
        alpha = tl.exp(m_i - m_new)
        p = tl.exp(qk - m_new[:, None])
        l_i = l_i * alpha + tl.sum(p, axis=1)

        v_tile = tl.load(
            v_base + token_idx[:, None] * stride_vl + offs_d[None, :],
            mask=valid_n[:, None],
            other=0.0,
        )
        acc = acc * alpha[:, None] + tl.dot(p.to(q_grp.dtype), v_tile)
        m_i = m_new

    bh_ids = b_id * H_Q + hq_ids
    tl.store(m_part_ptr + bh_ids * stride_mp_bh + split_id, m_i, mask=valid_g)
    tl.store(l_part_ptr + bh_ids * stride_mp_bh + split_id, l_i, mask=valid_g)
    o_ptrs = (
        o_part_ptr
        + bh_ids[:, None] * stride_op_bh
        + split_id * stride_op_s
        + offs_d[None, :]
    )
    tl.store(o_ptrs, acc, mask=valid_g[:, None])


# ---------------------------------------------------------------------------
# 4. Fine-Grained Scattered Token-Mask Kernel (Exposes the Sparse Attention Trap)
# ---------------------------------------------------------------------------
@triton.jit
def _gqa_sparse_trap_stage1_kernel(
    q_ptr,
    k_ptr,
    v_ptr,
    mask_ptr,
    m_part_ptr,
    l_part_ptr,
    o_part_ptr,
    seq_len,
    sm_scale,
    stride_qb,
    stride_qh,
    stride_kb,
    stride_kh,
    stride_kl,
    stride_vb,
    stride_vh,
    stride_vl,
    stride_mb,
    stride_mh,
    stride_mp_bh,
    stride_op_bh,
    stride_op_s,
    H_Q: tl.constexpr,
    H_KV: tl.constexpr,
    GQA_GROUP: tl.constexpr,
    PAD_G: tl.constexpr,
    BLOCK_D: tl.constexpr,
    BLOCK_N: tl.constexpr,
    SPLIT_K: tl.constexpr,
):
    bkv_id = tl.program_id(0)
    split_id = tl.program_id(1)

    b_id = bkv_id // H_KV
    hkv_id = bkv_id % H_KV

    offs_g = tl.arange(0, PAD_G)
    valid_g = offs_g < GQA_GROUP
    offs_d = tl.arange(0, BLOCK_D)
    hq_ids = hkv_id * GQA_GROUP + offs_g

    q_ptrs = q_ptr + b_id * stride_qb + hq_ids[:, None] * stride_qh + offs_d[None, :]
    q_grp = tl.load(q_ptrs, mask=valid_g[:, None], other=0.0)

    chunk_len = tl.cdiv(seq_len, SPLIT_K)
    start_s = split_id * chunk_len
    end_s = tl.minimum(start_s + chunk_len, seq_len)

    k_base = k_ptr + b_id * stride_kb + hkv_id * stride_kh
    v_base = v_ptr + b_id * stride_vb + hkv_id * stride_vh
    mask_base = mask_ptr + b_id * stride_mb + hkv_id * stride_mh

    m_i = tl.full([PAD_G], -float("inf"), dtype=tl.float32)
    l_i = tl.zeros([PAD_G], dtype=tl.float32)
    acc = tl.zeros([PAD_G, BLOCK_D], dtype=tl.float32)

    for start_n in range(start_s, end_s, BLOCK_N):
        offs_n = start_n + tl.arange(0, BLOCK_N)
        valid_n = offs_n < end_s
        tok_keep = tl.load(mask_base + offs_n, mask=valid_n, other=0)
        active_n = valid_n & (tok_keep != 0)

        # Best-effort early tile skip: even with this check, 12.5% scattered tokens
        # cause 99.98% of BLOCK_N=64 tiles to have active_count > 0!
        active_count = tl.sum(active_n.to(tl.int32), axis=0)
        if active_count > 0:
            k_tile = tl.load(
                k_base + offs_n[:, None] * stride_kl + offs_d[None, :],
                mask=active_n[:, None],
                other=0.0,
            )
            qk = tl.dot(q_grp, tl.trans(k_tile)) * sm_scale
            qk = tl.where(active_n[None, :], qk, -float("inf"))

            m_ij = tl.max(qk, axis=1)
            m_new = tl.maximum(m_i, m_ij)
            alpha = tl.exp(m_i - m_new)
            p = tl.exp(qk - m_new[:, None])
            l_i = l_i * alpha + tl.sum(p, axis=1)

            v_tile = tl.load(
                v_base + offs_n[:, None] * stride_vl + offs_d[None, :],
                mask=active_n[:, None],
                other=0.0,
            )
            acc = acc * alpha[:, None] + tl.dot(p.to(q_grp.dtype), v_tile)
            m_i = m_new

    bh_ids = b_id * H_Q + hq_ids
    tl.store(m_part_ptr + bh_ids * stride_mp_bh + split_id, m_i, mask=valid_g)
    tl.store(l_part_ptr + bh_ids * stride_mp_bh + split_id, l_i, mask=valid_g)
    o_ptrs = (
        o_part_ptr
        + bh_ids[:, None] * stride_op_bh
        + split_id * stride_op_s
        + offs_d[None, :]
    )
    tl.store(o_ptrs, acc, mask=valid_g[:, None])


# ---------------------------------------------------------------------------
# 4b. Query-Dependent Per-Head Sparse Mask Kernel (GQA Union Bandwidth Trap!)
# ---------------------------------------------------------------------------
@triton.jit
def _gqa_query_divergent_sparse_trap_stage1_kernel(
    q_ptr,
    k_ptr,
    v_ptr,
    qmask_ptr,
    m_part_ptr,
    l_part_ptr,
    o_part_ptr,
    seq_len,
    sm_scale,
    stride_qb,
    stride_qh,
    stride_kb,
    stride_kh,
    stride_kl,
    stride_vb,
    stride_vh,
    stride_vl,
    stride_mb,
    stride_mh,
    stride_mp_bh,
    stride_op_bh,
    stride_op_s,
    H_Q: tl.constexpr,
    H_KV: tl.constexpr,
    GQA_GROUP: tl.constexpr,
    PAD_G: tl.constexpr,
    BLOCK_D: tl.constexpr,
    BLOCK_N: tl.constexpr,
    SPLIT_K: tl.constexpr,
):
    """Models read-time query-dependent sparsity [B, H_q, L] under GQA 8:1.

    Even when each query head keeps only p=12.5% tokens, the union across G=8 GQA heads
    forces `1 - (1 - 0.125)^8 = 65.6%` of all KV rows to be fetched from DRAM!
    """
    bkv_id = tl.program_id(0)
    split_id = tl.program_id(1)

    b_id = bkv_id // H_KV
    hkv_id = bkv_id % H_KV

    offs_g = tl.arange(0, PAD_G)
    valid_g = offs_g < GQA_GROUP
    offs_d = tl.arange(0, BLOCK_D)
    hq_ids = hkv_id * GQA_GROUP + offs_g

    q_ptrs = q_ptr + b_id * stride_qb + hq_ids[:, None] * stride_qh + offs_d[None, :]
    q_grp = tl.load(q_ptrs, mask=valid_g[:, None], other=0.0)

    chunk_len = tl.cdiv(seq_len, SPLIT_K)
    start_s = split_id * chunk_len
    end_s = tl.minimum(start_s + chunk_len, seq_len)

    k_base = k_ptr + b_id * stride_kb + hkv_id * stride_kh
    v_base = v_ptr + b_id * stride_vb + hkv_id * stride_vh
    qmask_base = qmask_ptr + b_id * stride_mb

    m_i = tl.full([PAD_G], -float("inf"), dtype=tl.float32)
    l_i = tl.zeros([PAD_G], dtype=tl.float32)
    acc = tl.zeros([PAD_G, BLOCK_D], dtype=tl.float32)

    for start_n in range(start_s, end_s, BLOCK_N):
        offs_n = start_n + tl.arange(0, BLOCK_N)
        valid_n = offs_n < end_s

        # [PAD_G, BLOCK_N] per-query-head token mask
        qm_tile = tl.load(
            qmask_base + hq_ids[:, None] * stride_mh + offs_n[None, :],
            mask=valid_g[:, None] & valid_n[None, :],
            other=0,
        )
        active_gn = (qm_tile != 0) & valid_g[:, None] & valid_n[None, :]
        # Union of KV rows required by ANY of the G=8 query heads sharing this KV head
        union_row_active = tl.sum(active_gn.to(tl.int32), axis=0) > 0

        if tl.sum(union_row_active.to(tl.int32), axis=0) > 0:
            k_tile = tl.load(
                k_base + offs_n[:, None] * stride_kl + offs_d[None, :],
                mask=union_row_active[:, None],
                other=0.0,
            )
            qk = tl.dot(q_grp, tl.trans(k_tile)) * sm_scale
            qk = tl.where(active_gn, qk, -float("inf"))

            row_has_any = tl.sum(active_gn.to(tl.int32), axis=1) > 0
            m_ij = tl.max(qk, axis=1)
            m_new = tl.where(row_has_any, tl.maximum(m_i, m_ij), m_i)
            alpha = tl.where(row_has_any, tl.exp(m_i - m_new), 1.0)
            m_safe = tl.where(row_has_any, m_new, 0.0)
            p = tl.where(active_gn, tl.exp(qk - m_safe[:, None]), 0.0)
            l_i = l_i * alpha + tl.sum(p, axis=1)

            v_tile = tl.load(
                v_base + offs_n[:, None] * stride_vl + offs_d[None, :],
                mask=union_row_active[:, None],
                other=0.0,
            )
            acc = acc * alpha[:, None] + tl.dot(p.to(q_grp.dtype), v_tile)
            m_i = m_new

    bh_ids = b_id * H_Q + hq_ids
    tl.store(m_part_ptr + bh_ids * stride_mp_bh + split_id, m_i, mask=valid_g)
    tl.store(l_part_ptr + bh_ids * stride_mp_bh + split_id, l_i, mask=valid_g)
    o_ptrs = (
        o_part_ptr
        + bh_ids[:, None] * stride_op_bh
        + split_id * stride_op_s
        + offs_d[None, :]
    )
    tl.store(o_ptrs, acc, mask=valid_g[:, None])


# ---------------------------------------------------------------------------
# Stage-2 Reduction Kernels: Standard LSE & Ark Shared Log-Domain Normalizer
# ---------------------------------------------------------------------------
@triton.jit
def _standard_splitk_reduce_kernel(
    m_part_ptr,
    l_part_ptr,
    o_part_ptr,
    out_ptr,
    stride_mp_bh,
    stride_op_bh,
    stride_op_s,
    stride_out_bh,
    SPLIT_K: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    bh_id = tl.program_id(0)
    offs_s = tl.arange(0, SPLIT_K)
    offs_d = tl.arange(0, BLOCK_D)

    m_s = tl.load(m_part_ptr + bh_id * stride_mp_bh + offs_s)
    l_s = tl.load(l_part_ptr + bh_id * stride_mp_bh + offs_s)

    m_max = tl.max(m_s, axis=0)
    m_safe = tl.where(m_max > -1e30, m_max, 0.0)
    w_s = tl.where(l_s > 0.0, tl.exp(m_s - m_safe), 0.0)
    denom = tl.sum(w_s * l_s, axis=0)

    o_ptrs = o_part_ptr + bh_id * stride_op_bh + offs_s[:, None] * stride_op_s + offs_d[None, :]
    o_s = tl.load(o_ptrs)
    numer = tl.sum(w_s[:, None] * o_s, axis=0)
    out = numer / tl.maximum(denom, 1e-12)
    tl.store(out_ptr + bh_id * stride_out_bh + offs_d, out)


@triton.jit
def _ark_shared_norm_stage2_kernel(
    q_ptr,
    s_lin_ptr,
    z_lin_ptr,
    m_part_ptr,
    l_part_ptr,
    o_part_ptr,
    out_ptr,
    sm_scale,
    eps,
    stride_qb,
    stride_qh,
    stride_sb,
    stride_sh,
    stride_sd,
    stride_zb,
    stride_zh,
    stride_mp_bh,
    stride_op_bh,
    stride_op_s,
    stride_out_bh,
    H_Q: tl.constexpr,
    H_KV: tl.constexpr,
    GQA_GROUP: tl.constexpr,
    PAD_G: tl.constexpr,
    SPLIT_K: tl.constexpr,
    BLOCK_D: tl.constexpr,
    HAS_EXACT: tl.constexpr,
):
    """Fuses phi(q) @ S_lin, phi(q) @ z_lin, and Split-K exact LSE via m_* = max(m_ex, 0)."""
    bkv_id = tl.program_id(0)
    b_id = bkv_id // H_KV
    hkv_id = bkv_id % H_KV

    offs_g = tl.arange(0, PAD_G)
    valid_g = offs_g < GQA_GROUP
    offs_d = tl.arange(0, BLOCK_D)
    hq_ids = hkv_id * GQA_GROUP + offs_g

    # 1) Compute positive feature map phi(q * sm_scale) = ELU(q * sm_scale) + 1
    q_ptrs = q_ptr + b_id * stride_qb + hq_ids[:, None] * stride_qh + offs_d[None, :]
    q_scaled = tl.load(q_ptrs, mask=valid_g[:, None], other=0.0).to(tl.float32) * sm_scale
    phi_q = tl.where(q_scaled >= 0.0, q_scaled + 1.0, tl.exp(tl.maximum(q_scaled, -80.0)))

    # 2) Fused recurrent state projection: u_lin = phi_q @ S_lin ([16, D] x [D, D] on Tensor Cores)
    s_base = s_lin_ptr + b_id * stride_sb + hkv_id * stride_sh
    s_mat = tl.load(s_base + offs_d[:, None] * stride_sd + offs_d[None, :])
    u_lin = tl.dot(phi_q.to(s_mat.dtype), s_mat)

    z_vec = tl.load(z_lin_ptr + b_id * stride_zb + hkv_id * stride_zh + offs_d).to(tl.float32)
    d_lin = tl.sum(phi_q * z_vec[None, :], axis=1)

    bh_ids = b_id * H_Q + hq_ids
    if HAS_EXACT:
        offs_s = tl.arange(0, SPLIT_K)
        m_s = tl.load(
            m_part_ptr + bh_ids[:, None] * stride_mp_bh + offs_s[None, :],
            mask=valid_g[:, None],
            other=-float("inf"),
        )
        l_s = tl.load(
            l_part_ptr + bh_ids[:, None] * stride_mp_bh + offs_s[None, :],
            mask=valid_g[:, None],
            other=0.0,
        )
        m_ex = tl.max(m_s, axis=1)  # [16]
        has_ex_row = m_ex > -1e30
        m_star = tl.where(has_ex_row, tl.maximum(m_ex, 0.0), 0.0)

        w_s = tl.where(l_s > 0.0, tl.exp(m_s - m_star[:, None]), 0.0)
        l_ex_scaled = tl.sum(w_s * l_s, axis=1)  # already multiplied by exp(m_ex - m_star)!

        u_ex_scaled = tl.zeros([PAD_G, BLOCK_D], dtype=tl.float32)
        for s_idx in range(SPLIT_K):
            w_col = tl.load(
                m_part_ptr + bh_ids * stride_mp_bh + s_idx,
                mask=valid_g,
                other=-float("inf"),
            )
            l_col = tl.load(
                l_part_ptr + bh_ids * stride_mp_bh + s_idx,
                mask=valid_g,
                other=0.0,
            )
            scale_col = tl.where(l_col > 0.0, tl.exp(w_col - m_star), 0.0)
            o_col = tl.load(
                o_part_ptr
                + bh_ids[:, None] * stride_op_bh
                + s_idx * stride_op_s
                + offs_d[None, :],
                mask=valid_g[:, None],
                other=0.0,
            )
            u_ex_scaled += scale_col[:, None] * o_col

        alpha_lin = tl.exp(-m_star)
        numer = u_ex_scaled + alpha_lin[:, None] * u_lin
        denom = l_ex_scaled + alpha_lin * d_lin + eps
    else:
        numer = u_lin
        denom = d_lin + eps

    out = numer / denom[:, None]
    out_ptrs = out_ptr + bh_ids[:, None] * stride_out_bh + offs_d[None, :]
    tl.store(out_ptrs, out, mask=valid_g[:, None])


# ---------------------------------------------------------------------------
# Pre-allocated Workspace & Clean Python Launch Wrappers (CUDA Graph Friendly!)
# ---------------------------------------------------------------------------
class DecodeScratchBuffers:
    """Fixed-address device workspace enabling zero-allocation CUDA Graph capture."""

    def __init__(
        self,
        max_bh: int,
        max_split_k: int,
        head_dim: int,
        device: torch.device | str = "cuda",
        out_dtype: torch.dtype = torch.bfloat16,
    ) -> None:
        self.m_part = torch.empty((max_bh, max_split_k), device=device, dtype=torch.float32)
        self.l_part = torch.empty((max_bh, max_split_k), device=device, dtype=torch.float32)
        self.o_part = torch.empty(
            (max_bh, max_split_k, head_dim), device=device, dtype=torch.float32
        )
        self.out = torch.empty((max_bh, head_dim), device=device, dtype=out_dtype)


def _extract_kernel_hw_stats(compiled_kernel: object) -> Dict[str, int]:
    meta = getattr(compiled_kernel, "metadata", None)
    return {
        "n_regs": int(getattr(compiled_kernel, "n_regs", 0) or 0),
        "n_spills": int(getattr(compiled_kernel, "n_spills", 0) or 0),
        "shared_mem_bytes": int(getattr(meta, "shared", 0) or 0),
    }


def triton_naive_per_head_splitk_decode(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    scratch: DecodeScratchBuffers,
    block_n: int = 64,
    split_k: int = 8,
    num_warps: int = 4,
    num_stages: int = 2,
    return_hw_stats: bool = False,
) -> torch.Tensor | Tuple[torch.Tensor, Dict[str, int]]:
    bsz, h_q, dim = q.shape
    _, h_kv, seq_len, _ = k.shape
    group = h_q // h_kv
    bh = bsz * h_q
    sm_scale = 1.0 / math.sqrt(dim)

    ck1 = _naive_per_head_stage1_kernel[(bh, split_k)](
        q,
        k,
        v,
        scratch.m_part,
        scratch.l_part,
        scratch.o_part,
        seq_len,
        sm_scale,
        q.stride(0),
        q.stride(1),
        k.stride(0),
        k.stride(1),
        k.stride(2),
        v.stride(0),
        v.stride(1),
        v.stride(2),
        scratch.m_part.stride(0),
        scratch.o_part.stride(0),
        scratch.o_part.stride(1),
        H_Q=h_q,
        GQA_GROUP=group,
        BLOCK_D=dim,
        BLOCK_N=block_n,
        SPLIT_K=split_k,
        num_warps=num_warps,
        num_stages=num_stages,
    )
    out_view = scratch.out[:bh].view(bsz, h_q, dim)
    _standard_splitk_reduce_kernel[(bh,)](
        scratch.m_part,
        scratch.l_part,
        scratch.o_part,
        out_view,
        scratch.m_part.stride(0),
        scratch.o_part.stride(0),
        scratch.o_part.stride(1),
        dim,
        SPLIT_K=split_k,
        BLOCK_D=dim,
        num_warps=2,
    )
    if return_hw_stats:
        return out_view, _extract_kernel_hw_stats(ck1)
    return out_view


def triton_gqa_tensorcore_flash_decode(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    scratch: DecodeScratchBuffers,
    block_n: int = 64,
    split_k: int = 16,
    num_warps: int = 4,
    num_stages: int = 2,
    return_hw_stats: bool = False,
) -> torch.Tensor | Tuple[torch.Tensor, Dict[str, int]]:
    bsz, h_q, dim = q.shape
    _, h_kv, seq_len, _ = k.shape
    group = h_q // h_kv
    pad_g = max(16, triton.next_power_of_2(group))
    bh = bsz * h_q
    sm_scale = 1.0 / math.sqrt(dim)

    ck1 = _gqa_tensorcore_stage1_kernel[(bsz * h_kv, split_k)](
        q,
        k,
        v,
        scratch.m_part,
        scratch.l_part,
        scratch.o_part,
        seq_len,
        sm_scale,
        q.stride(0),
        q.stride(1),
        k.stride(0),
        k.stride(1),
        k.stride(2),
        v.stride(0),
        v.stride(1),
        v.stride(2),
        scratch.m_part.stride(0),
        scratch.o_part.stride(0),
        scratch.o_part.stride(1),
        H_Q=h_q,
        H_KV=h_kv,
        GQA_GROUP=group,
        PAD_G=pad_g,
        BLOCK_D=dim,
        BLOCK_N=block_n,
        SPLIT_K=split_k,
        num_warps=num_warps,
        num_stages=num_stages,
    )
    out_view = scratch.out[:bh].view(bsz, h_q, dim)
    _standard_splitk_reduce_kernel[(bh,)](
        scratch.m_part,
        scratch.l_part,
        scratch.o_part,
        out_view,
        scratch.m_part.stride(0),
        scratch.o_part.stride(0),
        scratch.o_part.stride(1),
        dim,
        SPLIT_K=split_k,
        BLOCK_D=dim,
        num_warps=2,
    )
    if return_hw_stats:
        return out_view, _extract_kernel_hw_stats(ck1)
    return out_view


def triton_fine_grained_sparse_trap_decode(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    token_mask: torch.Tensor,
    scratch: DecodeScratchBuffers,
    block_n: int = 64,
    split_k: int = 16,
    num_warps: int = 4,
    num_stages: int = 2,
    return_hw_stats: bool = False,
) -> torch.Tensor | Tuple[torch.Tensor, Dict[str, int]]:
    bsz, h_q, dim = q.shape
    _, h_kv, seq_len, _ = k.shape
    group = h_q // h_kv
    pad_g = max(16, triton.next_power_of_2(group))
    bh = bsz * h_q
    sm_scale = 1.0 / math.sqrt(dim)

    ck1 = _gqa_sparse_trap_stage1_kernel[(bsz * h_kv, split_k)](
        q,
        k,
        v,
        token_mask,
        scratch.m_part,
        scratch.l_part,
        scratch.o_part,
        seq_len,
        sm_scale,
        q.stride(0),
        q.stride(1),
        k.stride(0),
        k.stride(1),
        k.stride(2),
        v.stride(0),
        v.stride(1),
        v.stride(2),
        token_mask.stride(0),
        token_mask.stride(1),
        scratch.m_part.stride(0),
        scratch.o_part.stride(0),
        scratch.o_part.stride(1),
        H_Q=h_q,
        H_KV=h_kv,
        GQA_GROUP=group,
        PAD_G=pad_g,
        BLOCK_D=dim,
        BLOCK_N=block_n,
        SPLIT_K=split_k,
        num_warps=num_warps,
        num_stages=num_stages,
    )
    out_view = scratch.out[:bh].view(bsz, h_q, dim)
    _standard_splitk_reduce_kernel[(bh,)](
        scratch.m_part,
        scratch.l_part,
        scratch.o_part,
        out_view,
        scratch.m_part.stride(0),
        scratch.o_part.stride(0),
        scratch.o_part.stride(1),
        dim,
        SPLIT_K=split_k,
        BLOCK_D=dim,
        num_warps=2,
    )
    if return_hw_stats:
        return out_view, _extract_kernel_hw_stats(ck1)
    return out_view


def triton_query_divergent_sparse_trap_decode(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    query_token_mask: torch.Tensor,
    scratch: DecodeScratchBuffers,
    block_n: int = 64,
    split_k: int = 16,
    num_warps: int = 4,
    num_stages: int = 2,
    return_hw_stats: bool = False,
) -> torch.Tensor | Tuple[torch.Tensor, Dict[str, int]]:
    bsz, h_q, dim = q.shape
    _, h_kv, seq_len, _ = k.shape
    group = h_q // h_kv
    pad_g = max(16, triton.next_power_of_2(group))
    bh = bsz * h_q
    sm_scale = 1.0 / math.sqrt(dim)

    ck1 = _gqa_query_divergent_sparse_trap_stage1_kernel[(bsz * h_kv, split_k)](
        q,
        k,
        v,
        query_token_mask,
        scratch.m_part,
        scratch.l_part,
        scratch.o_part,
        seq_len,
        sm_scale,
        q.stride(0),
        q.stride(1),
        k.stride(0),
        k.stride(1),
        k.stride(2),
        v.stride(0),
        v.stride(1),
        v.stride(2),
        query_token_mask.stride(0),
        query_token_mask.stride(1),
        scratch.m_part.stride(0),
        scratch.o_part.stride(0),
        scratch.o_part.stride(1),
        H_Q=h_q,
        H_KV=h_kv,
        GQA_GROUP=group,
        PAD_G=pad_g,
        BLOCK_D=dim,
        BLOCK_N=block_n,
        SPLIT_K=split_k,
        num_warps=num_warps,
        num_stages=num_stages,
    )
    out_view = scratch.out[:bh].view(bsz, h_q, dim)
    _standard_splitk_reduce_kernel[(bh,)](
        scratch.m_part,
        scratch.l_part,
        scratch.o_part,
        out_view,
        scratch.m_part.stride(0),
        scratch.o_part.stride(0),
        scratch.o_part.stride(1),
        dim,
        SPLIT_K=split_k,
        BLOCK_D=dim,
        num_warps=2,
    )
    if return_hw_stats:
        return out_view, _extract_kernel_hw_stats(ck1)
    return out_view


def triton_ark_selective_fused_decode(
    q: torch.Tensor,
    k_exact: torch.Tensor,
    v_exact: torch.Tensor,
    s_lin: torch.Tensor,
    z_lin: torch.Tensor,
    scratch: DecodeScratchBuffers,
    landmark_idx: Optional[torch.Tensor] = None,
    block_n: int = 64,
    split_k: int = 8,
    num_warps: int = 4,
    num_stages: int = 2,
    eps: float = 1e-6,
    return_hw_stats: bool = False,
) -> torch.Tensor | Tuple[torch.Tensor, Dict[str, int]]:
    """Ark hybrid decode: compacted (or index-gathered) landmarks + shared-normalizer linear state."""
    bsz, h_q, dim = q.shape
    h_kv = s_lin.shape[1]
    group = h_q // h_kv
    pad_g = max(16, triton.next_power_of_2(group))
    bh = bsz * h_q
    sm_scale = 1.0 / math.sqrt(dim)

    num_exact = int(landmark_idx.shape[2]) if landmark_idx is not None else int(k_exact.shape[2])
    has_exact = num_exact > 0
    hw_stats = {"n_regs": 0, "n_spills": 0, "shared_mem_bytes": 0}

    if has_exact:
        if landmark_idx is not None:
            ck1 = _gqa_gathered_landmark_stage1_kernel[(bsz * h_kv, split_k)](
                q,
                k_exact,
                v_exact,
                landmark_idx,
                scratch.m_part,
                scratch.l_part,
                scratch.o_part,
                num_exact,
                sm_scale,
                q.stride(0),
                q.stride(1),
                k_exact.stride(0),
                k_exact.stride(1),
                k_exact.stride(2),
                v_exact.stride(0),
                v_exact.stride(1),
                v_exact.stride(2),
                landmark_idx.stride(0),
                landmark_idx.stride(1),
                scratch.m_part.stride(0),
                scratch.o_part.stride(0),
                scratch.o_part.stride(1),
                H_Q=h_q,
                H_KV=h_kv,
                GQA_GROUP=group,
                PAD_G=pad_g,
                BLOCK_D=dim,
                BLOCK_N=block_n,
                SPLIT_K=split_k,
                num_warps=num_warps,
                num_stages=num_stages,
            )
        else:
            ck1 = _gqa_tensorcore_stage1_kernel[(bsz * h_kv, split_k)](
                q,
                k_exact,
                v_exact,
                scratch.m_part,
                scratch.l_part,
                scratch.o_part,
                num_exact,
                sm_scale,
                q.stride(0),
                q.stride(1),
                k_exact.stride(0),
                k_exact.stride(1),
                k_exact.stride(2),
                v_exact.stride(0),
                v_exact.stride(1),
                v_exact.stride(2),
                scratch.m_part.stride(0),
                scratch.o_part.stride(0),
                scratch.o_part.stride(1),
                H_Q=h_q,
                H_KV=h_kv,
                GQA_GROUP=group,
                PAD_G=pad_g,
                BLOCK_D=dim,
                BLOCK_N=block_n,
                SPLIT_K=split_k,
                num_warps=num_warps,
                num_stages=num_stages,
            )
        hw_stats = _extract_kernel_hw_stats(ck1)

    out_view = scratch.out[:bh].view(bsz, h_q, dim)
    ck2 = _ark_shared_norm_stage2_kernel[(bsz * h_kv,)](
        q,
        s_lin,
        z_lin,
        scratch.m_part,
        scratch.l_part,
        scratch.o_part,
        out_view,
        sm_scale,
        eps,
        q.stride(0),
        q.stride(1),
        s_lin.stride(0),
        s_lin.stride(1),
        s_lin.stride(2),
        z_lin.stride(0),
        z_lin.stride(1),
        scratch.m_part.stride(0),
        scratch.o_part.stride(0),
        scratch.o_part.stride(1),
        dim,
        H_Q=h_q,
        H_KV=h_kv,
        GQA_GROUP=group,
        PAD_G=pad_g,
        SPLIT_K=split_k,
        BLOCK_D=dim,
        HAS_EXACT=has_exact,
        num_warps=4,
    )
    if not has_exact:
        hw_stats = _extract_kernel_hw_stats(ck2)
    if return_hw_stats:
        return out_view, hw_stats
    return out_view
