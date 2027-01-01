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

# ---------------------------------------------------------------------------
# 6. Native Ada sm_89 FP8 (tl.float8e4nv) + Fused Walsh-Hadamard Gauge Kernels (v0.4)
# ---------------------------------------------------------------------------
def build_hadamard_matrix_torch(
    dim: int = 128,
    device: torch.device | str = "cuda",
    dtype: torch.dtype = torch.bfloat16,
) -> torch.Tensor:
    """Build normalized Sylvester Walsh-Hadamard matrix H_D on GPU (H_D^T = H_D, H_D^2 = I)."""
    if dim <= 0 or (dim & (dim - 1)) != 0:
        raise ValueError(f"Hadamard dim must be power of 2, got {dim}")
    h = torch.tensor([[1.0]], device=device, dtype=torch.float32)
    while h.shape[0] < dim:
        h = torch.cat([torch.cat([h, h], dim=1), torch.cat([h, -h], dim=1)], dim=0)
    return (h / math.sqrt(dim)).to(dtype).contiguous()


def quantize_kv_hadamard_fp8_torch(
    k: torch.Tensor,
    v: torch.Tensor,
    h_mat: Optional[torch.Tensor] = None,
    use_hadamard: bool = True,
    eps: float = 1e-8,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Write-time KV Hadamard rotation + per-(B, H_kv) symmetric FLOAT8E4M3FN quantization.

    Returns `(k_fp8, v_fp8, k_scale, v_scale)` where `k_fp8, v_fp8` have dtype
    `torch.float8_e4m3fn` (1 byte/element) and `k_scale, v_scale` have shape `[B, H_kv]`.
    """
    if use_hadamard:
        if h_mat is None:
            h_mat = build_hadamard_matrix_torch(k.shape[-1], device=k.device, dtype=k.dtype)
        k_work = torch.matmul(k, h_mat).float()
        v_work = torch.matmul(v, h_mat).float()
    else:
        k_work = k.float()
        v_work = v.float()

    k_amax = k_work.abs().amax(dim=(-2, -1))  # [B, H_kv]
    v_amax = v_work.abs().amax(dim=(-2, -1))  # [B, H_kv]
    k_scale = torch.clamp(k_amax / 448.0, min=eps).contiguous()
    v_scale = torch.clamp(v_amax / 448.0, min=eps).contiguous()

    k_fp8 = torch.clamp(k_work / k_scale[:, :, None, None], -448.0, 448.0).to(
        torch.float8_e4m3fn
    ).contiguous()
    v_fp8 = torch.clamp(v_work / v_scale[:, :, None, None], -448.0, 448.0).to(
        torch.float8_e4m3fn
    ).contiguous()
    return k_fp8, v_fp8, k_scale, v_scale


@triton.jit
def _gqa_fp8_tensorcore_stage1_kernel(
    q_ptr,
    h_ptr,
    k_fp8_ptr,
    v_fp8_ptr,
    k_scale_ptr,
    v_scale_ptr,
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
    USE_HADAMARD: tl.constexpr,
):
    """Fused Hadamard query gauge + dynamic FP8 query quant + native sm_89 FP8 MMA Split-K."""
    bkv_id = tl.program_id(0)
    split_id = tl.program_id(1)

    b_id = bkv_id // H_KV
    hkv_id = bkv_id % H_KV

    offs_g = tl.arange(0, PAD_G)
    valid_g = offs_g < GQA_GROUP
    offs_d = tl.arange(0, BLOCK_D)
    hq_ids = hkv_id * GQA_GROUP + offs_g

    # Prologue: load G query heads once, apply Hadamard gauge on Tensor Cores, quantize to e4m3nv
    q_ptrs = q_ptr + b_id * stride_qb + hq_ids[:, None] * stride_qh + offs_d[None, :]
    q_raw = tl.load(q_ptrs, mask=valid_g[:, None], other=0.0)
    if USE_HADAMARD:
        h_mat = tl.load(h_ptr + offs_d[:, None] * BLOCK_D + offs_d[None, :])
        q_work = tl.dot(q_raw, h_mat)
    else:
        q_work = q_raw.to(tl.float32)

    q_amax = tl.max(tl.abs(q_work), axis=1)
    q_scale = tl.maximum(q_amax / 448.0, 1e-8)
    q_fp8 = (q_work / q_scale[:, None]).to(tl.float8e4nv)

    ks = tl.load(k_scale_ptr + b_id * H_KV + hkv_id).to(tl.float32)
    vs = tl.load(v_scale_ptr + b_id * H_KV + hkv_id).to(tl.float32)
    qk_scale_vec = q_scale * (ks * sm_scale)

    chunk_len = tl.cdiv(seq_len, SPLIT_K)
    start_s = split_id * chunk_len
    end_s = tl.minimum(start_s + chunk_len, seq_len)

    k_base = k_fp8_ptr + b_id * stride_kb + hkv_id * stride_kh
    v_base = v_fp8_ptr + b_id * stride_vb + hkv_id * stride_vh

    m_i = tl.full([PAD_G], -float("inf"), dtype=tl.float32)
    l_i = tl.zeros([PAD_G], dtype=tl.float32)
    acc = tl.zeros([PAD_G, BLOCK_D], dtype=tl.float32)
    zero_fp8 = tl.zeros([1, 1], dtype=tl.float8e4nv)

    for start_n in range(start_s, end_s, BLOCK_N):
        offs_n = start_n + tl.arange(0, BLOCK_N)
        valid_n = offs_n < end_s

        k_tile = tl.load(
            k_base + offs_n[:, None] * stride_kl + offs_d[None, :],
            mask=valid_n[:, None],
            other=zero_fp8,
        )
        # Native Ada sm_89 e4m3 x e4m3 -> fp32 Tensor Core MMA
        qk = tl.dot(q_fp8, tl.trans(k_tile)) * qk_scale_vec[:, None]
        qk = tl.where(valid_n[None, :], qk, -float("inf"))

        m_ij = tl.max(qk, axis=1)
        m_new = tl.maximum(m_i, m_ij)
        alpha = tl.exp(m_i - m_new)
        p = tl.exp(qk - m_new[:, None])
        l_i = l_i * alpha + tl.sum(p, axis=1)

        v_tile = tl.load(
            v_base + offs_n[:, None] * stride_vl + offs_d[None, :],
            mask=valid_n[:, None],
            other=zero_fp8,
        )
        acc = acc * alpha[:, None] + tl.dot(p.to(tl.bfloat16), v_tile.to(tl.float32).to(tl.bfloat16))
        m_i = m_new

    acc = acc * vs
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


@triton.jit
def _standard_splitk_hadamard_reduce_kernel(
    h_ptr,
    m_part_ptr,
    l_part_ptr,
    o_part_ptr,
    out_ptr,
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
    USE_HADAMARD: tl.constexpr,
):
    """GQA-grouped Split-K LSE reduction with fused Tensor-Core Hadamard output un-rotation."""
    bkv_id = tl.program_id(0)
    b_id = bkv_id // H_KV
    hkv_id = bkv_id % H_KV

    offs_g = tl.arange(0, PAD_G)
    valid_g = offs_g < GQA_GROUP
    offs_d = tl.arange(0, BLOCK_D)
    offs_s = tl.arange(0, SPLIT_K)
    hq_ids = hkv_id * GQA_GROUP + offs_g
    bh_ids = b_id * H_Q + hq_ids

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
    m_max = tl.max(m_s, axis=1)
    m_safe = tl.where(m_max > -1e30, m_max, 0.0)
    w_s = tl.where(l_s > 0.0, tl.exp(m_s - m_safe[:, None]), 0.0)
    denom = tl.maximum(tl.sum(w_s * l_s, axis=1), 1e-12)

    numer = tl.zeros([PAD_G, BLOCK_D], dtype=tl.float32)
    for s_idx in range(SPLIT_K):
        m_col = tl.load(
            m_part_ptr + bh_ids * stride_mp_bh + s_idx,
            mask=valid_g,
            other=-float("inf"),
        )
        l_col = tl.load(
            l_part_ptr + bh_ids * stride_mp_bh + s_idx,
            mask=valid_g,
            other=0.0,
        )
        scale_col = tl.where(l_col > 0.0, tl.exp(m_col - m_safe), 0.0)
        o_col = tl.load(
            o_part_ptr
            + bh_ids[:, None] * stride_op_bh
            + s_idx * stride_op_s
            + offs_d[None, :],
            mask=valid_g[:, None],
            other=0.0,
        )
        numer += scale_col[:, None] * o_col

    out_rot = numer / denom[:, None]
    if USE_HADAMARD:
        h_mat = tl.load(h_ptr + offs_d[:, None] * BLOCK_D + offs_d[None, :])
        out = tl.dot(out_rot.to(tl.bfloat16), h_mat)
    else:
        out = out_rot
    tl.store(out_ptr + bh_ids[:, None] * stride_out_bh + offs_d[None, :], out, mask=valid_g[:, None])


@triton.jit
def _ark_fp8_hadamard_stage2_kernel(
    q_ptr,
    h_ptr,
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
    USE_HADAMARD: tl.constexpr,
):
    """Fuses unrotated ELU+1 linear summary with Hadamard-unrotated FP8 Split-K landmarks."""
    bkv_id = tl.program_id(0)
    b_id = bkv_id // H_KV
    hkv_id = bkv_id % H_KV

    offs_g = tl.arange(0, PAD_G)
    valid_g = offs_g < GQA_GROUP
    offs_d = tl.arange(0, BLOCK_D)
    hq_ids = hkv_id * GQA_GROUP + offs_g

    q_ptrs = q_ptr + b_id * stride_qb + hq_ids[:, None] * stride_qh + offs_d[None, :]
    q_scaled = tl.load(q_ptrs, mask=valid_g[:, None], other=0.0).to(tl.float32) * sm_scale
    phi_q = tl.where(q_scaled >= 0.0, q_scaled + 1.0, tl.exp(tl.maximum(q_scaled, -80.0)))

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
        m_ex = tl.max(m_s, axis=1)
        has_ex_row = m_ex > -1e30
        m_star = tl.where(has_ex_row, tl.maximum(m_ex, 0.0), 0.0)

        w_s = tl.where(l_s > 0.0, tl.exp(m_s - m_star[:, None]), 0.0)
        l_ex_scaled = tl.sum(w_s * l_s, axis=1)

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
        denom = l_ex_scaled + alpha_lin * d_lin + eps
        ex_part = u_ex_scaled / denom[:, None]
        if USE_HADAMARD:
            h_mat = tl.load(h_ptr + offs_d[:, None] * BLOCK_D + offs_d[None, :])
            ex_part = tl.dot(ex_part.to(tl.bfloat16), h_mat)
        out = ex_part + (alpha_lin[:, None] * u_lin) / denom[:, None]
    else:
        out = u_lin / (d_lin[:, None] + eps)

    out_ptrs = out_ptr + bh_ids[:, None] * stride_out_bh + offs_d[None, :]
    tl.store(out_ptrs, out, mask=valid_g[:, None])


def triton_gqa_fp8_hadamard_flash_decode(
    q: torch.Tensor,
    k_fp8: torch.Tensor,
    v_fp8: torch.Tensor,
    k_scale: torch.Tensor,
    v_scale: torch.Tensor,
    h_mat: torch.Tensor,
    scratch: DecodeScratchBuffers,
    use_hadamard: bool = True,
    block_n: int = 64,
    split_k: int = 16,
    num_warps: int = 4,
    num_stages: int = 2,
    return_hw_stats: bool = False,
) -> torch.Tensor | Tuple[torch.Tensor, Dict[str, int]]:
    """Dense GQA Flash-Decoding on native sm_89 FP8 KV cache with fused Hadamard gauge."""
    bsz, h_q, dim = q.shape
    _, h_kv, seq_len, _ = k_fp8.shape
    group = h_q // h_kv
    pad_g = max(16, triton.next_power_of_2(group))
    bh = bsz * h_q
    sm_scale = 1.0 / math.sqrt(dim)

    ck1 = _gqa_fp8_tensorcore_stage1_kernel[(bsz * h_kv, split_k)](
        q,
        h_mat,
        k_fp8,
        v_fp8,
        k_scale,
        v_scale,
        scratch.m_part,
        scratch.l_part,
        scratch.o_part,
        seq_len,
        sm_scale,
        q.stride(0),
        q.stride(1),
        k_fp8.stride(0),
        k_fp8.stride(1),
        k_fp8.stride(2),
        v_fp8.stride(0),
        v_fp8.stride(1),
        v_fp8.stride(2),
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
        USE_HADAMARD=use_hadamard,
        num_warps=num_warps,
        num_stages=num_stages,
    )
    out_view = scratch.out[:bh].view(bsz, h_q, dim)
    _standard_splitk_hadamard_reduce_kernel[(bsz * h_kv,)](
        h_mat,
        scratch.m_part,
        scratch.l_part,
        scratch.o_part,
        out_view,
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
        USE_HADAMARD=use_hadamard,
        num_warps=4,
    )
    if return_hw_stats:
        return out_view, _extract_kernel_hw_stats(ck1)
    return out_view


def triton_ark_fp8_selective_fused_decode(
    q: torch.Tensor,
    k_exact_fp8: torch.Tensor,
    v_exact_fp8: torch.Tensor,
    k_scale: torch.Tensor,
    v_scale: torch.Tensor,
    s_lin: torch.Tensor,
    z_lin: torch.Tensor,
    h_mat: torch.Tensor,
    scratch: DecodeScratchBuffers,
    use_hadamard: bool = True,
    block_n: int = 64,
    split_k: int = 8,
    num_warps: int = 4,
    num_stages: int = 2,
    eps: float = 1e-6,
    return_hw_stats: bool = False,
) -> torch.Tensor | Tuple[torch.Tensor, Dict[str, int]]:
    """Ark-FP8 decode: stream-compacted FP8 Hadamard landmarks + shared-normalizer linear state."""
    bsz, h_q, dim = q.shape
    h_kv = s_lin.shape[1]
    group = h_q // h_kv
    pad_g = max(16, triton.next_power_of_2(group))
    bh = bsz * h_q
    sm_scale = 1.0 / math.sqrt(dim)

    num_exact = int(k_exact_fp8.shape[2])
    has_exact = num_exact > 0
    hw_stats = {"n_regs": 0, "n_spills": 0, "shared_mem_bytes": 0}

    if has_exact:
        ck1 = _gqa_fp8_tensorcore_stage1_kernel[(bsz * h_kv, split_k)](
            q,
            h_mat,
            k_exact_fp8,
            v_exact_fp8,
            k_scale,
            v_scale,
            scratch.m_part,
            scratch.l_part,
            scratch.o_part,
            num_exact,
            sm_scale,
            q.stride(0),
            q.stride(1),
            k_exact_fp8.stride(0),
            k_exact_fp8.stride(1),
            k_exact_fp8.stride(2),
            v_exact_fp8.stride(0),
            v_exact_fp8.stride(1),
            v_exact_fp8.stride(2),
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
            USE_HADAMARD=use_hadamard,
            num_warps=num_warps,
            num_stages=num_stages,
        )
        hw_stats = _extract_kernel_hw_stats(ck1)

    out_view = scratch.out[:bh].view(bsz, h_q, dim)
    ck2 = _ark_fp8_hadamard_stage2_kernel[(bsz * h_kv,)](
        q,
        h_mat,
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
        USE_HADAMARD=use_hadamard,
        num_warps=4,
    )
    if not has_exact:
        hw_stats = _extract_kernel_hw_stats(ck2)
    if return_hw_stats:
        return out_view, hw_stats
    return out_view


# ---------------------------------------------------------------------------
# 7. Per-Tile (`BLOCK_N=64`) Axis-Aligned Native sm_89 FP8 Kernel (Zero Hadamard Cancellation!)
# ---------------------------------------------------------------------------
def quantize_kv_per_tile_fp8_torch(
    k: torch.Tensor,
    v: torch.Tensor,
    block_n: int = 64,
    use_hadamard: bool = False,
    center_keys: bool = False,
    h_mat: Optional[torch.Tensor] = None,
    eps: float = 1e-8,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Quantize `[B, H_kv, L, D]` KV per `BLOCK_N` tile into `float8_e4m3fn` + `[B, H_kv, N_tiles]` scales.

    When `center_keys=True` and `use_hadamard=True` (`DC-Centered Tile-Hadamard FP8`), combines:
    1. Softmax Shift Gauge (`k - mean(k)` removing Qwen2.5's `||mu_K|| ~ 820` QKV bias offset!),
    2. Orthogonal Inner-Product Gauge (`H_128` dispersing per-token channel outliers),
    3. Per-Tile (`BLOCK_N=64`) Scale Gauge (isolating BOS Sink L2-norm spikes to Tile 0)!
    """
    k_base = (k.float() - k.float().mean(dim=2, keepdim=True)).to(k.dtype) if center_keys else k
    if use_hadamard:
        if h_mat is None:
            h_mat = build_hadamard_matrix_torch(k.shape[-1], device=k.device, dtype=k.dtype)
        k_src = torch.matmul(k_base, h_mat).float()
        v_src = torch.matmul(v, h_mat).float()
    else:
        k_src = k_base.float()
        v_src = v.float()

    bsz, h_kv, seq_len, dim = k_src.shape
    n_tiles = (seq_len + block_n - 1) // block_n
    pad_len = n_tiles * block_n

    if pad_len != seq_len:
        k_pad = torch.zeros((bsz, h_kv, pad_len, dim), device=k.device, dtype=torch.float32)
        v_pad = torch.zeros((bsz, h_kv, pad_len, dim), device=v.device, dtype=torch.float32)
        k_pad[:, :, :seq_len, :] = k_src
        v_pad[:, :, :seq_len, :] = v_src
    else:
        k_pad = k_src
        v_pad = v_src

    k_tiles = k_pad.view(bsz, h_kv, n_tiles, block_n, dim)
    v_tiles = v_pad.view(bsz, h_kv, n_tiles, block_n, dim)
    k_scale = torch.clamp(k_tiles.abs().amax(dim=(-2, -1)) / 448.0, min=eps).contiguous()
    v_scale = torch.clamp(v_tiles.abs().amax(dim=(-2, -1)) / 448.0, min=eps).contiguous()

    k_fp8 = (
        torch.clamp(k_tiles / k_scale[:, :, :, None, None], -448.0, 448.0)
        .to(torch.float8_e4m3fn)
        .view(bsz, h_kv, pad_len, dim)[:, :, :seq_len, :]
        .contiguous()
    )
    v_fp8 = (
        torch.clamp(v_tiles / v_scale[:, :, :, None, None], -448.0, 448.0)
        .to(torch.float8_e4m3fn)
        .view(bsz, h_kv, pad_len, dim)[:, :, :seq_len, :]
        .contiguous()
    )
    return k_fp8, v_fp8, k_scale, v_scale


@triton.jit
def _gqa_per_tile_fp8_tensorcore_stage1_kernel(
    q_ptr,
    h_ptr,
    k_fp8_ptr,
    v_fp8_ptr,
    k_tscale_ptr,
    v_tscale_ptr,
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
    stride_tsb,
    stride_tsh,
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
    USE_HADAMARD: tl.constexpr,
):
    """Per-tile (`BLOCK_N=64`) native sm_89 FP8 Tensor-Core Split-K Stage-1 (optional Hadamard gauge)."""
    bkv_id = tl.program_id(0)
    split_id = tl.program_id(1)

    b_id = bkv_id // H_KV
    hkv_id = bkv_id % H_KV

    offs_g = tl.arange(0, PAD_G)
    valid_g = offs_g < GQA_GROUP
    offs_d = tl.arange(0, BLOCK_D)
    hq_ids = hkv_id * GQA_GROUP + offs_g

    q_ptrs = q_ptr + b_id * stride_qb + hq_ids[:, None] * stride_qh + offs_d[None, :]
    q_raw = tl.load(q_ptrs, mask=valid_g[:, None], other=0.0)
    if USE_HADAMARD:
        h_mat = tl.load(h_ptr + offs_d[:, None] * BLOCK_D + offs_d[None, :])
        q_f32 = tl.dot(q_raw, h_mat)
    else:
        q_f32 = q_raw.to(tl.float32)
    q_amax = tl.max(tl.abs(q_f32), axis=1)
    q_scale = tl.maximum(q_amax / 448.0, 1e-8)
    q_fp8 = (q_f32 / q_scale[:, None]).to(tl.float8e4nv)
    q_sm_vec = q_scale * sm_scale

    # Align split chunk boundaries to multiples of BLOCK_N so each iteration maps 1-to-1 to tile_id!
    total_tiles = tl.cdiv(seq_len, BLOCK_N)
    tiles_per_split = tl.cdiv(total_tiles, SPLIT_K)
    start_tile = split_id * tiles_per_split
    end_tile = tl.minimum(start_tile + tiles_per_split, total_tiles)

    k_base = k_fp8_ptr + b_id * stride_kb + hkv_id * stride_kh
    v_base = v_fp8_ptr + b_id * stride_vb + hkv_id * stride_vh
    ks_base = k_tscale_ptr + b_id * stride_tsb + hkv_id * stride_tsh
    vs_base = v_tscale_ptr + b_id * stride_tsb + hkv_id * stride_tsh

    m_i = tl.full([PAD_G], -float("inf"), dtype=tl.float32)
    l_i = tl.zeros([PAD_G], dtype=tl.float32)
    acc = tl.zeros([PAD_G, BLOCK_D], dtype=tl.float32)
    zero_fp8 = tl.zeros([1, 1], dtype=tl.float8e4nv)

    for tile_id in range(start_tile, end_tile):
        start_n = tile_id * BLOCK_N
        offs_n = start_n + tl.arange(0, BLOCK_N)
        valid_n = offs_n < seq_len

        ks = tl.load(ks_base + tile_id).to(tl.float32)
        vs = tl.load(vs_base + tile_id).to(tl.float32)

        k_tile = tl.load(
            k_base + offs_n[:, None] * stride_kl + offs_d[None, :],
            mask=valid_n[:, None],
            other=zero_fp8,
        )
        qk = tl.dot(q_fp8, tl.trans(k_tile)) * (q_sm_vec * ks)[:, None]
        qk = tl.where(valid_n[None, :], qk, -float("inf"))

        m_ij = tl.max(qk, axis=1)
        m_new = tl.maximum(m_i, m_ij)
        alpha = tl.exp(m_i - m_new)
        p = tl.exp(qk - m_new[:, None])
        l_i = l_i * alpha + tl.sum(p, axis=1)

        v_tile = tl.load(
            v_base + offs_n[:, None] * stride_vl + offs_d[None, :],
            mask=valid_n[:, None],
            other=zero_fp8,
        )
        acc = acc * alpha[:, None] + tl.dot(p.to(tl.bfloat16), v_tile.to(tl.float32).to(tl.bfloat16)) * vs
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


def triton_ark_per_tile_fp8_selective_fused_decode(
    q: torch.Tensor,
    k_exact_fp8: torch.Tensor,
    v_exact_fp8: torch.Tensor,
    k_tile_scale: torch.Tensor,
    v_tile_scale: torch.Tensor,
    s_lin: torch.Tensor,
    z_lin: torch.Tensor,
    scratch: DecodeScratchBuffers,
    use_hadamard: bool = False,
    h_mat: Optional[torch.Tensor] = None,
    pure_softmax: bool = False,
    block_n: int = 64,
    split_k: int = 8,
    num_warps: int = 4,
    num_stages: int = 2,
    eps: float = 1e-6,
    return_hw_stats: bool = False,
) -> torch.Tensor | Tuple[torch.Tensor, Dict[str, int]]:
    """Per-Tile (`BLOCK_N=64`) FP8 decode supporting both Axis-Aligned and Tile-Hadamard gauges."""
    bsz, h_q, dim = q.shape
    h_kv = k_exact_fp8.shape[1] if pure_softmax else s_lin.shape[1]
    group = h_q // h_kv
    pad_g = max(16, triton.next_power_of_2(group))
    bh = bsz * h_q
    sm_scale = 1.0 / math.sqrt(dim)
    dummy_h = h_mat if h_mat is not None else q

    num_exact = int(k_exact_fp8.shape[2])
    has_exact = num_exact > 0
    hw_stats = {"n_regs": 0, "n_spills": 0, "shared_mem_bytes": 0}

    if has_exact:
        ck1 = _gqa_per_tile_fp8_tensorcore_stage1_kernel[(bsz * h_kv, split_k)](
            q,
            dummy_h,
            k_exact_fp8,
            v_exact_fp8,
            k_tile_scale,
            v_tile_scale,
            scratch.m_part,
            scratch.l_part,
            scratch.o_part,
            num_exact,
            sm_scale,
            q.stride(0),
            q.stride(1),
            k_exact_fp8.stride(0),
            k_exact_fp8.stride(1),
            k_exact_fp8.stride(2),
            v_exact_fp8.stride(0),
            v_exact_fp8.stride(1),
            v_exact_fp8.stride(2),
            k_tile_scale.stride(0),
            k_tile_scale.stride(1),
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
            USE_HADAMARD=use_hadamard,
            num_warps=num_warps,
            num_stages=num_stages,
        )
        hw_stats = _extract_kernel_hw_stats(ck1)

    out_view = scratch.out[:bh].view(bsz, h_q, dim)
    if pure_softmax:
        _standard_splitk_hadamard_reduce_kernel[(bsz * h_kv,)](
            dummy_h,
            scratch.m_part,
            scratch.l_part,
            scratch.o_part,
            out_view,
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
            USE_HADAMARD=use_hadamard,
            num_warps=4,
        )
    else:
        ck2 = _ark_fp8_hadamard_stage2_kernel[(bsz * h_kv,)](
            q,
            dummy_h,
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
            USE_HADAMARD=use_hadamard,
            num_warps=4,
        )
        if not has_exact:
            hw_stats = _extract_kernel_hw_stats(ck2)
    if return_hw_stats:
        return out_view, hw_stats
    return out_view


# ============================================================================
# 8. Fused Write-Time RoPE + Key-DC Centering + H_128 + Per-Tile FP8 Append
# ============================================================================


@triton.jit
def _fused_rope_three_gauge_fp8_append_kernel(
    k_raw_ptr,
    v_raw_ptr,
    cos_ptr,
    sin_ptr,
    k_mean_ptr,
    h_ptr,
    k_fp8_out_ptr,
    v_fp8_out_ptr,
    k_tscale_out_ptr,
    v_tscale_out_ptr,
    seq_len,
    stride_kb,
    stride_kh,
    stride_kl,
    stride_vb,
    stride_vh,
    stride_vl,
    stride_cb,
    stride_cl,
    stride_mb,
    stride_mh,
    stride_ob,
    stride_oh,
    stride_ol,
    stride_tsb,
    stride_tsh,
    H_KV: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_D: tl.constexpr,
    HALF_D: tl.constexpr,
):
    """Fused 1-pass write-time epilogue: Half-Split RoPE + (k - mu_K) + H_128 + Tile-64 E4M3FN."""
    bkv_id = tl.program_id(0)
    tile_id = tl.program_id(1)

    b_id = bkv_id // H_KV
    hkv_id = bkv_id % H_KV

    start_n = tile_id * BLOCK_N
    offs_n = start_n + tl.arange(0, BLOCK_N)
    valid_n = offs_n < seq_len

    offs_lo = tl.arange(0, HALF_D)
    offs_hi = HALF_D + tl.arange(0, HALF_D)
    offs_d = tl.arange(0, BLOCK_D)

    # Load split Hadamard halves H_top [64, 128] and H_bot [64, 128] once into registers
    h_top = tl.load(h_ptr + offs_lo[:, None] * BLOCK_D + offs_d[None, :])
    h_bot = tl.load(h_ptr + offs_hi[:, None] * BLOCK_D + offs_d[None, :])

    # --- Step A: Fuse Half-Split RoPE + Softmax-Shift Key DC Centering + Hadamard + FP8 ---
    k_base = k_raw_ptr + b_id * stride_kb + hkv_id * stride_kh
    c_base = cos_ptr + b_id * stride_cb
    s_base = sin_ptr + b_id * stride_cb
    m_base = k_mean_ptr + b_id * stride_mb + hkv_id * stride_mh

    k_lo = tl.load(k_base + offs_n[:, None] * stride_kl + offs_lo[None, :], mask=valid_n[:, None], other=0.0).to(tl.float32)
    k_hi = tl.load(k_base + offs_n[:, None] * stride_kl + offs_hi[None, :], mask=valid_n[:, None], other=0.0).to(tl.float32)
    c_lo = tl.load(c_base + offs_n[:, None] * stride_cl + offs_lo[None, :], mask=valid_n[:, None], other=1.0).to(tl.float32)
    c_hi = tl.load(c_base + offs_n[:, None] * stride_cl + offs_hi[None, :], mask=valid_n[:, None], other=1.0).to(tl.float32)
    s_lo = tl.load(s_base + offs_n[:, None] * stride_cl + offs_lo[None, :], mask=valid_n[:, None], other=0.0).to(tl.float32)
    s_hi = tl.load(s_base + offs_n[:, None] * stride_cl + offs_hi[None, :], mask=valid_n[:, None], other=0.0).to(tl.float32)
    mu_lo = tl.load(m_base + offs_lo).to(tl.float32)
    mu_hi = tl.load(m_base + offs_hi).to(tl.float32)

    kc_lo = tl.where(valid_n[:, None], (k_lo * c_lo - k_hi * s_lo) - mu_lo[None, :], 0.0)
    kc_hi = tl.where(valid_n[:, None], (k_hi * c_hi + k_lo * s_hi) - mu_hi[None, :], 0.0)

    k_rot = tl.dot(kc_lo.to(tl.bfloat16), h_top) + tl.dot(kc_hi.to(tl.bfloat16), h_bot)
    k_amax = tl.max(tl.max(tl.abs(k_rot), axis=1), axis=0)
    k_scale = tl.maximum(k_amax / 448.0, 1e-6)
    k_fp8 = (k_rot / k_scale).to(tl.float8e4nv)

    ko_base = k_fp8_out_ptr + b_id * stride_ob + hkv_id * stride_oh
    tl.store(
        ko_base + offs_n[:, None] * stride_ol + offs_d[None, :],
        k_fp8,
        mask=valid_n[:, None],
    )
    tl.store(
        k_tscale_out_ptr + b_id * stride_tsb + hkv_id * stride_tsh + tile_id,
        k_scale.to(tl.float16),
    )

    # --- Step B: Fuse V Walsh-Hadamard Rotation + Per-Tile FP8 ---
    v_base = v_raw_ptr + b_id * stride_vb + hkv_id * stride_vh
    v_lo = tl.load(v_base + offs_n[:, None] * stride_vl + offs_lo[None, :], mask=valid_n[:, None], other=0.0)
    v_hi = tl.load(v_base + offs_n[:, None] * stride_vl + offs_hi[None, :], mask=valid_n[:, None], other=0.0)
    v_rot = tl.dot(v_lo.to(tl.bfloat16), h_top) + tl.dot(v_hi.to(tl.bfloat16), h_bot)
    v_amax = tl.max(tl.max(tl.abs(v_rot), axis=1), axis=0)
    v_scale = tl.maximum(v_amax / 448.0, 1e-6)
    v_fp8 = (v_rot / v_scale).to(tl.float8e4nv)

    vo_base = v_fp8_out_ptr + b_id * stride_ob + hkv_id * stride_oh
    tl.store(
        vo_base + offs_n[:, None] * stride_ol + offs_d[None, :],
        v_fp8,
        mask=valid_n[:, None],
    )
    tl.store(
        v_tscale_out_ptr + b_id * stride_tsb + hkv_id * stride_tsh + tile_id,
        v_scale.to(tl.float16),
    )


def triton_fused_rope_three_gauge_fp8_kv_append(
    k_raw: torch.Tensor,
    v_raw: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    k_mean: torch.Tensor,
    h_mat: torch.Tensor,
    k_fp8_out: Optional[torch.Tensor] = None,
    v_fp8_out: Optional[torch.Tensor] = None,
    k_tscale_out: Optional[torch.Tensor] = None,
    v_tscale_out: Optional[torch.Tensor] = None,
    block_n: int = 64,
    return_hw_stats: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor] | Tuple[
    Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor], Dict[str, int]
]:
    """Single-kernel write-time `RoPE + Key-DC Centering + H_128 + Per-Tile E4M3FN` KV quantizer."""
    bsz, h_kv, seq_len, dim = k_raw.shape
    assert dim == 128 and block_n == 64, "Specialized for D=128, BLOCK_N=64 Tensor-Core tiles"
    num_tiles = (seq_len + block_n - 1) // block_n

    cos_3d = cos.squeeze(1) if cos.ndim == 4 else cos
    sin_3d = sin.squeeze(1) if sin.ndim == 4 else sin
    if cos_3d.shape[0] == 1 and bsz > 1:
        cos_3d = cos_3d.expand(bsz, -1, -1)
        sin_3d = sin_3d.expand(bsz, -1, -1)
    mu_3d = k_mean.squeeze(2) if k_mean.ndim == 4 else k_mean
    if mu_3d.shape[0] == 1 and bsz > 1:
        mu_3d = mu_3d.expand(bsz, -1, -1)

    if k_fp8_out is None:
        k_fp8_out = torch.empty((bsz, h_kv, seq_len, dim), device=k_raw.device, dtype=torch.float8_e4m3fn)
    if v_fp8_out is None:
        v_fp8_out = torch.empty((bsz, h_kv, seq_len, dim), device=v_raw.device, dtype=torch.float8_e4m3fn)
    if k_tscale_out is None:
        k_tscale_out = torch.empty((bsz, h_kv, num_tiles), device=k_raw.device, dtype=torch.float16)
    if v_tscale_out is None:
        v_tscale_out = torch.empty((bsz, h_kv, num_tiles), device=v_raw.device, dtype=torch.float16)

    ck = _fused_rope_three_gauge_fp8_append_kernel[(bsz * h_kv, num_tiles)](
        k_raw,
        v_raw,
        cos_3d,
        sin_3d,
        mu_3d,
        h_mat,
        k_fp8_out,
        v_fp8_out,
        k_tscale_out,
        v_tscale_out,
        seq_len,
        k_raw.stride(0),
        k_raw.stride(1),
        k_raw.stride(2),
        v_raw.stride(0),
        v_raw.stride(1),
        v_raw.stride(2),
        cos_3d.stride(0),
        cos_3d.stride(1),
        mu_3d.stride(0),
        mu_3d.stride(1),
        k_fp8_out.stride(0),
        k_fp8_out.stride(1),
        k_fp8_out.stride(2),
        k_tscale_out.stride(0),
        k_tscale_out.stride(1),
        H_KV=h_kv,
        BLOCK_N=block_n,
        BLOCK_D=dim,
        HALF_D=dim // 2,
        num_warps=4,
        num_stages=2,
    )
    res = (k_fp8_out, v_fp8_out, k_tscale_out, v_tscale_out)
    if return_hw_stats:
        return res, _extract_kernel_hw_stats(ck)
    return res


# ============================================================================
# 9. 11th Handwritten Triton 3.6 Kernel: Paged + 2D Ancestor-Bitmask FP8 Tree Verify
# ============================================================================


class PagedTreeScratchBuffers:
    """Fixed-address device workspace for zero-allocation CUDA Graph Paged-Tree FP8 Verification."""

    def __init__(
        self,
        max_bkv_pad_gm: int,
        max_split_k: int,
        head_dim: int,
        device: torch.device | str = "cuda",
        out_dtype: torch.dtype = torch.bfloat16,
    ) -> None:
        self.m_part = torch.empty((max_bkv_pad_gm, max_split_k), device=device, dtype=torch.float32)
        self.l_part = torch.empty((max_bkv_pad_gm, max_split_k), device=device, dtype=torch.float32)
        self.o_part = torch.empty((max_bkv_pad_gm, max_split_k, head_dim), device=device, dtype=torch.float32)
        self.out = torch.empty((max_bkv_pad_gm, head_dim), device=device, dtype=out_dtype)


@triton.jit
def _paged_tree_fp8_gqa_stage1_kernel(
    q_tree_ptr,
    h_ptr,
    k_pages_fp8_ptr,
    v_pages_fp8_ptr,
    k_pscale_ptr,
    v_pscale_ptr,
    page_table_ptr,
    m_part_ptr,
    l_part_ptr,
    o_part_ptr,
    num_active_pages,
    sm_scale,
    stride_qb,
    stride_qm,
    stride_qh,
    stride_kp_p,
    stride_kp_h,
    stride_kp_l,
    stride_vp_p,
    stride_vp_h,
    stride_vp_l,
    stride_ps_p,
    stride_pt_b,
    stride_mp_row,
    stride_op_row,
    stride_op_s,
    H_KV: tl.constexpr,
    GQA_GROUP: tl.constexpr,
    M_TREE: tl.constexpr,
    PAD_GM: tl.constexpr,
    PAGE_SIZE: tl.constexpr,
    BLOCK_D: tl.constexpr,
    SPLIT_K: tl.constexpr,
):
    """Packs `GQA_GROUP * M_TREE` tree queries into 1 Tensor-Core tile (`[64, 128]`), reading Paged FP8 KV ONCE."""
    bkv_id = tl.program_id(0)
    split_id = tl.program_id(1)

    b_id = bkv_id // H_KV
    hkv_id = bkv_id % H_KV

    offs_r = tl.arange(0, PAD_GM)
    valid_r = offs_r < (GQA_GROUP * M_TREE)
    m_idx = offs_r // GQA_GROUP
    g_idx = offs_r % GQA_GROUP
    hq_ids = hkv_id * GQA_GROUP + g_idx
    offs_d = tl.arange(0, BLOCK_D)

    q_ptrs = (
        q_tree_ptr
        + b_id * stride_qb
        + m_idx[:, None] * stride_qm
        + hq_ids[:, None] * stride_qh
        + offs_d[None, :]
    )
    q_raw = tl.load(q_ptrs, mask=valid_r[:, None], other=0.0)
    h_mat = tl.load(h_ptr + offs_d[:, None] * BLOCK_D + offs_d[None, :])
    q_rot = tl.dot(q_raw.to(tl.bfloat16), h_mat)

    q_amax = tl.max(tl.abs(q_rot), axis=1)
    q_scale = tl.maximum(q_amax / 448.0, 1e-8)
    q_fp8 = (q_rot / q_scale[:, None]).to(tl.float8e4nv)
    q_sm_vec = q_scale * sm_scale

    pages_per_split = tl.cdiv(num_active_pages, SPLIT_K)
    start_page = split_id * pages_per_split
    end_page = tl.minimum(start_page + pages_per_split, num_active_pages)

    m_i = tl.full([PAD_GM], -float("inf"), dtype=tl.float32)
    l_i = tl.zeros([PAD_GM], dtype=tl.float32)
    acc = tl.zeros([PAD_GM, BLOCK_D], dtype=tl.float32)
    offs_n = tl.arange(0, PAGE_SIZE)

    pt_base = page_table_ptr + b_id * stride_pt_b
    for log_p in range(start_page, end_page):
        phys_p = tl.load(pt_base + log_p).to(tl.int64)
        ks = tl.load(k_pscale_ptr + phys_p * stride_ps_p + hkv_id).to(tl.float32)
        vs = tl.load(v_pscale_ptr + phys_p * stride_ps_p + hkv_id).to(tl.float32)

        k_base = k_pages_fp8_ptr + phys_p * stride_kp_p + hkv_id * stride_kp_h
        k_tile = tl.load(k_base + offs_n[:, None] * stride_kp_l + offs_d[None, :])
        qk = tl.dot(q_fp8, tl.trans(k_tile)) * (q_sm_vec * ks)[:, None]

        m_ij = tl.max(qk, axis=1)
        m_new = tl.maximum(m_i, m_ij)
        alpha = tl.exp(m_i - m_new)
        p = tl.exp(qk - m_new[:, None])
        l_i = l_i * alpha + tl.sum(p, axis=1)

        v_base = v_pages_fp8_ptr + phys_p * stride_vp_p + hkv_id * stride_vp_h
        v_tile = tl.load(v_base + offs_n[:, None] * stride_vp_l + offs_d[None, :])
        acc = acc * alpha[:, None] + tl.dot(p.to(tl.bfloat16), v_tile.to(tl.float32).to(tl.bfloat16)) * vs
        m_i = m_new

    row_ids = bkv_id * PAD_GM + offs_r
    tl.store(m_part_ptr + row_ids * stride_mp_row + split_id, m_i, mask=valid_r)
    tl.store(l_part_ptr + row_ids * stride_mp_row + split_id, l_i, mask=valid_r)
    tl.store(
        o_part_ptr + row_ids[:, None] * stride_op_row + split_id * stride_op_s + offs_d[None, :],
        acc,
        mask=valid_r[:, None],
    )


@triton.jit
def _paged_tree_fp8_gqa_stage2_kernel(
    q_tree_ptr,
    k_tree_ptr,
    v_tree_ptr,
    k_mean_ptr,
    anc_bitmask_ptr,
    h_ptr,
    m_part_ptr,
    l_part_ptr,
    o_part_ptr,
    out_ptr,
    sm_scale,
    stride_qb,
    stride_qm,
    stride_qh,
    stride_ktb,
    stride_ktm,
    stride_kth,
    stride_vtb,
    stride_vtm,
    stride_vth,
    stride_mb,
    stride_mh,
    stride_ab,
    stride_mp_row,
    stride_op_row,
    stride_op_s,
    stride_ob,
    stride_om,
    stride_oh,
    H_KV: tl.constexpr,
    GQA_GROUP: tl.constexpr,
    M_TREE: tl.constexpr,
    PAD_GM: tl.constexpr,
    PAD_M: tl.constexpr,
    BLOCK_D: tl.constexpr,
    SPLIT_K: tl.constexpr,
    HAS_PREFIX: tl.constexpr,
):
    """Fuses Split-K Paged FP8 prefix reduction + Register-Bitmask 2D Ancestor Tree Suffix + Inverse H_128."""
    bkv_id = tl.program_id(0)
    b_id = bkv_id // H_KV
    hkv_id = bkv_id % H_KV

    offs_r = tl.arange(0, PAD_GM)
    valid_r = offs_r < (GQA_GROUP * M_TREE)
    m_idx = offs_r // GQA_GROUP
    g_idx = offs_r % GQA_GROUP
    hq_ids = hkv_id * GQA_GROUP + g_idx
    offs_d = tl.arange(0, BLOCK_D)

    h_mat = tl.load(h_ptr + offs_d[:, None] * BLOCK_D + offs_d[None, :])

    q_ptrs = (
        q_tree_ptr
        + b_id * stride_qb
        + m_idx[:, None] * stride_qm
        + hq_ids[:, None] * stride_qh
        + offs_d[None, :]
    )
    q_raw = tl.load(q_ptrs, mask=valid_r[:, None], other=0.0)
    q_rot = tl.dot(q_raw.to(tl.bfloat16), h_mat)

    # Load M_TREE suffix KV, apply Softmax-shift Key DC centering (k - mu_K), and rotate into H_128 basis
    offs_j = tl.arange(0, PAD_M)
    valid_j = offs_j < M_TREE
    mu_vec = tl.load(k_mean_ptr + b_id * stride_mb + hkv_id * stride_mh + offs_d).to(tl.float32)

    kt_ptrs = k_tree_ptr + b_id * stride_ktb + offs_j[:, None] * stride_ktm + hkv_id * stride_kth + offs_d[None, :]
    vt_ptrs = v_tree_ptr + b_id * stride_vtb + offs_j[:, None] * stride_vtm + hkv_id * stride_vth + offs_d[None, :]
    kt_raw = tl.load(kt_ptrs, mask=valid_j[:, None], other=0.0).to(tl.float32)
    vt_raw = tl.load(vt_ptrs, mask=valid_j[:, None], other=0.0)

    kt_c = tl.where(valid_j[:, None], kt_raw - mu_vec[None, :], 0.0)
    kt_rot = tl.dot(kt_c.to(tl.bfloat16), h_mat)
    vt_rot = tl.dot(vt_raw.to(tl.bfloat16), h_mat)

    # Evaluate exact 2D ancestor tree mask from 1 int32 bitmask register per row!
    qk_tree = tl.dot(q_rot.to(tl.bfloat16), tl.trans(kt_rot.to(tl.bfloat16))) * sm_scale
    anc_bits = tl.load(anc_bitmask_ptr + b_id * stride_ab + m_idx, mask=valid_r, other=0)
    allow = (((anc_bits[:, None] >> offs_j[None, :]) & 1) != 0) & valid_j[None, :] & valid_r[:, None]
    qk_tree = tl.where(allow, qk_tree, -float("inf"))

    m_tree = tl.max(qk_tree, axis=1)
    m_safe = tl.where(valid_r, m_tree, 0.0)
    p_tree = tl.where(allow, tl.exp(qk_tree - m_safe[:, None]), 0.0)
    l_tree = tl.sum(p_tree, axis=1)
    acc_tree = tl.dot(p_tree.to(tl.bfloat16), vt_rot.to(tl.bfloat16))

    if HAS_PREFIX:
        row_ids = bkv_id * PAD_GM + offs_r
        offs_s = tl.arange(0, SPLIT_K)
        m_s = tl.load(
            m_part_ptr + row_ids[:, None] * stride_mp_row + offs_s[None, :],
            mask=valid_r[:, None],
            other=-float("inf"),
        )
        l_s = tl.load(
            l_part_ptr + row_ids[:, None] * stride_mp_row + offs_s[None, :],
            mask=valid_r[:, None],
            other=0.0,
        )
        m_pref = tl.max(m_s, axis=1)
        m_global = tl.maximum(m_safe, m_pref)

        w_tree = tl.exp(m_safe - m_global)
        numer = acc_tree * w_tree[:, None]
        denom = l_tree * w_tree

        for s_idx in range(SPLIT_K):
            ms_c = tl.load(m_part_ptr + row_ids * stride_mp_row + s_idx, mask=valid_r, other=-float("inf"))
            ls_c = tl.load(l_part_ptr + row_ids * stride_mp_row + s_idx, mask=valid_r, other=0.0)
            ws_c = tl.where(ls_c > 0.0, tl.exp(ms_c - m_global), 0.0)
            o_c = tl.load(
                o_part_ptr + row_ids[:, None] * stride_op_row + s_idx * stride_op_s + offs_d[None, :],
                mask=valid_r[:, None],
                other=0.0,
            )
            numer += ws_c[:, None] * o_c
            denom += ws_c * ls_c
        out_rot = numer / tl.maximum(denom[:, None], 1e-12)
    else:
        out_rot = acc_tree / tl.maximum(l_tree[:, None], 1e-12)

    out_orig = tl.dot(out_rot.to(tl.bfloat16), h_mat)
    out_ptrs = (
        out_ptr
        + b_id * stride_ob
        + m_idx[:, None] * stride_om
        + hq_ids[:, None] * stride_oh
        + offs_d[None, :]
    )
    tl.store(out_ptrs, out_orig, mask=valid_r[:, None])


def triton_paged_tree_fp8_gqa_verify(
    q_tree: torch.Tensor,
    k_pages_fp8: torch.Tensor,
    v_pages_fp8: torch.Tensor,
    k_page_scale: torch.Tensor,
    v_page_scale: torch.Tensor,
    page_table: torch.Tensor,
    num_active_pages: int,
    k_tree: torch.Tensor,
    v_tree: torch.Tensor,
    k_mean: torch.Tensor,
    anc_bitmask: torch.Tensor,
    h_mat: torch.Tensor,
    scratch: PagedTreeScratchBuffers,
    out_buf: Optional[torch.Tensor] = None,
    split_k: int = 16,
    num_warps: int = 4,
    num_stages: int = 2,
    return_hw_stats: bool = False,
) -> torch.Tensor | Tuple[torch.Tensor, Dict[str, int]]:
    """Single-read Paged Three-Gauge `FP8` + Register-Bitmask 2D Ancestor Tree Verification (`M_tree <= 31`)."""
    bsz, m_tree, h_q, dim = q_tree.shape
    h_kv = k_pages_fp8.shape[1]
    page_size = k_pages_fp8.shape[2]
    group = h_q // h_kv
    pad_gm = max(16, triton.next_power_of_2(group * m_tree))
    pad_m = max(16, triton.next_power_of_2(m_tree))
    eff_warps = max(num_warps, 8) if pad_gm >= 64 else num_warps
    sm_scale = 1.0 / math.sqrt(dim)

    mu_3d = k_mean.view(bsz, h_kv, dim) if k_mean.shape[0] == bsz else k_mean.view(1, h_kv, dim).expand(bsz, -1, -1)
    anc_2d = anc_bitmask.view(1, m_tree).expand(bsz, -1) if anc_bitmask.ndim == 1 else anc_bitmask

    if out_buf is None:
        out_buf = torch.empty_like(q_tree)

    has_prefix = num_active_pages > 0
    hw_stats = {"n_regs": 0, "n_spills": 0, "shared_mem_bytes": 0}
    if has_prefix:
        ck1 = _paged_tree_fp8_gqa_stage1_kernel[(bsz * h_kv, split_k)](
            q_tree,
            h_mat,
            k_pages_fp8,
            v_pages_fp8,
            k_page_scale,
            v_page_scale,
            page_table,
            scratch.m_part,
            scratch.l_part,
            scratch.o_part,
            num_active_pages,
            sm_scale,
            q_tree.stride(0),
            q_tree.stride(1),
            q_tree.stride(2),
            k_pages_fp8.stride(0),
            k_pages_fp8.stride(1),
            k_pages_fp8.stride(2),
            v_pages_fp8.stride(0),
            v_pages_fp8.stride(1),
            v_pages_fp8.stride(2),
            k_page_scale.stride(0),
            page_table.stride(0),
            scratch.m_part.stride(0),
            scratch.o_part.stride(0),
            scratch.o_part.stride(1),
            H_KV=h_kv,
            GQA_GROUP=group,
            M_TREE=m_tree,
            PAD_GM=pad_gm,
            PAGE_SIZE=page_size,
            BLOCK_D=dim,
            SPLIT_K=split_k,
            num_warps=eff_warps,
            num_stages=num_stages,
        )
        hw_stats = _extract_kernel_hw_stats(ck1)

    ck2 = _paged_tree_fp8_gqa_stage2_kernel[(bsz * h_kv,)](
        q_tree,
        k_tree,
        v_tree,
        mu_3d,
        anc_2d,
        h_mat,
        scratch.m_part,
        scratch.l_part,
        scratch.o_part,
        out_buf,
        sm_scale,
        q_tree.stride(0),
        q_tree.stride(1),
        q_tree.stride(2),
        k_tree.stride(0),
        k_tree.stride(1),
        k_tree.stride(2),
        v_tree.stride(0),
        v_tree.stride(1),
        v_tree.stride(2),
        mu_3d.stride(0),
        mu_3d.stride(1),
        anc_2d.stride(0),
        scratch.m_part.stride(0),
        scratch.o_part.stride(0),
        scratch.o_part.stride(1),
        out_buf.stride(0),
        out_buf.stride(1),
        out_buf.stride(2),
        H_KV=h_kv,
        GQA_GROUP=group,
        M_TREE=m_tree,
        PAD_GM=pad_gm,
        PAD_M=pad_m,
        BLOCK_D=dim,
        SPLIT_K=split_k,
        HAS_PREFIX=has_prefix,
        num_warps=eff_warps,
    )
    if not has_prefix:
        hw_stats = _extract_kernel_hw_stats(ck2)
    if return_hw_stats:
        return out_buf, hw_stats
    return out_buf


# ============================================================================
# 10. 12th Handwritten Triton 3.6 Kernel: Token-Coalesced W4A16 Group-32 MoE GEMM
# ============================================================================


def align_moe_tokens_to_blocks_torch(
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    block_m: int = 16,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Group `(M, top_k)` routed pairs by expert into `BLOCK_M=16` Tensor-Core tiles.

    Each active expert's packed INT4 weights are loaded strictly ONCE per tile rather than per token!
    Returns `(sorted_pair_ids [T * block_m], expert_block_ids [T], sorted_weights [T * block_m])`
    where `sorted_pair_ids == -1` marks padded rows within partially filled expert tiles.
    """
    device = topk_ids.device
    flat_ids = topk_ids.reshape(-1)
    flat_w = topk_weights.reshape(-1).float()
    num_pairs = int(flat_ids.numel())

    # Fast GPU argsort + unique_consecutive avoids 128-bucket Python scanning
    order = torch.argsort(flat_ids)
    sorted_e = flat_ids[order]
    sorted_p = order.to(torch.int32)
    sorted_rw = flat_w[order]

    uniq_e, counts = torch.unique_consecutive(sorted_e, return_counts=True)
    e_list = uniq_e.cpu().tolist()
    c_list = counts.cpu().tolist()
    p_list = sorted_p.cpu().tolist()
    w_list = sorted_rw.cpu().tolist()

    out_pairs: List[int] = []
    out_w: List[float] = []
    block_experts: List[int] = []
    cursor = 0
    for eid, cnt in zip(e_list, c_list):
        n_blks = (cnt + block_m - 1) // block_m
        cap = n_blks * block_m
        block_experts.extend([int(eid)] * n_blks)
        out_pairs.extend(p_list[cursor : cursor + cnt])
        out_w.extend(w_list[cursor : cursor + cnt])
        pad = cap - cnt
        if pad > 0:
            out_pairs.extend([-1] * pad)
            out_w.extend([0.0] * pad)
        cursor += cnt

    return (
        torch.tensor(out_pairs, device=device, dtype=torch.int32),
        torch.tensor(block_experts, device=device, dtype=torch.int32),
        torch.tensor(out_w, device=device, dtype=torch.float32),
    )


class MoEDispatchScratchBuffers:
    """Zero-allocation device workspace for zero-`.cpu()`-sync GPU MoE block packing & SwiGLU."""

    def __init__(
        self,
        max_tokens: int = 32,
        top_k: int = 8,
        num_experts: int = 128,
        block_m: int = 16,
        moe_inter: int = 768,
        hidden_size: int = 2048,
        device: torch.device | str = "cuda",
    ) -> None:
        max_pairs = max_tokens * top_k
        max_blocks = min(num_experts, max_pairs) + (max_pairs // block_m) + 2
        self.max_blocks = max_blocks
        self.block_m = block_m
        self.sorted_pair_ids = torch.empty((max_blocks * block_m,), device=device, dtype=torch.int32)
        self.expert_block_ids = torch.empty((max_blocks,), device=device, dtype=torch.int32)
        self.sorted_weights = torch.empty((max_blocks * block_m,), device=device, dtype=torch.float32)
        self.num_valid_blocks = torch.empty((1,), device=device, dtype=torch.int32)
        self.inter_buf = torch.empty((max_pairs, 2 * moe_inter), device=device, dtype=torch.bfloat16)
        self.act_buf = torch.empty((max_pairs, moe_inter), device=device, dtype=torch.bfloat16)
        self.out_f32_buf = torch.empty((max_tokens, hidden_size), device=device, dtype=torch.float32)


@triton.jit
def _pack_moe_expert_blocks_kernel(
    topk_ids_ptr,
    topk_weights_ptr,
    sorted_pair_ids_ptr,
    expert_block_ids_ptr,
    sorted_weights_ptr,
    num_valid_blocks_ptr,
    num_pairs,
    NUM_EXPERTS: tl.constexpr,
    BLOCK_M: tl.constexpr,
):
    """Single-CTA (`128` threads = `128` experts) zero-CPU-sync GPU MoE tile packer (`CUDAGraph`-safe)."""
    offs_e = tl.arange(0, NUM_EXPERTS)
    counts = tl.zeros([NUM_EXPERTS], dtype=tl.int32)
    for p_idx in range(0, num_pairs):
        eid = tl.load(topk_ids_ptr + p_idx)
        counts += tl.where(offs_e == eid, 1, 0)

    n_blks = (counts + BLOCK_M - 1) // BLOCK_M
    incl_blks = tl.cumsum(n_blks, axis=0)
    start_blk = incl_blks - n_blks
    tot_blks = tl.sum(n_blks, axis=0)
    tl.store(num_valid_blocks_ptr, tot_blks)

    tot_slots = tot_blks * BLOCK_M
    for base_s in range(0, tot_slots, NUM_EXPERTS):
        s_idx = base_s + offs_e
        m_s = s_idx < tot_slots
        tl.store(sorted_pair_ids_ptr + s_idx, -1, mask=m_s)
        tl.store(sorted_weights_ptr + s_idx, 0.0, mask=m_s)

    max_b_per_e = tl.cdiv(num_pairs, BLOCK_M)
    for kb in range(0, max_b_per_e):
        act_e = kb < n_blks
        tl.store(expert_block_ids_ptr + start_blk + kb, offs_e, mask=act_e)

    running = tl.zeros([NUM_EXPERTS], dtype=tl.int32)
    for p_idx in range(0, num_pairs):
        eid = tl.load(topk_ids_ptr + p_idx)
        w_val = tl.load(topk_weights_ptr + p_idx).to(tl.float32)
        is_e = offs_e == eid
        slot = tl.sum(tl.where(is_e, start_blk * BLOCK_M + running, 0), axis=0)
        tl.store(sorted_pair_ids_ptr + slot, p_idx)
        tl.store(sorted_weights_ptr + slot, w_val)
        running += tl.where(is_e, 1, 0)


@triton.jit
def _fused_w4a16_grouped_moe_gemm_kernel(
    x_ptr,
    w_packed_ptr,
    w_scale_ptr,
    sorted_pair_ids_ptr,
    expert_block_ids_ptr,
    sorted_weights_ptr,
    num_valid_blocks_ptr,
    out_ptr,
    n_out,
    k_in,
    stride_xm,
    stride_we,
    stride_wn,
    stride_wk,
    stride_se,
    stride_sn,
    stride_sk,
    stride_om,
    TOP_K: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    INPUT_IS_TOKEN: tl.constexpr,
    ACCUMULATE_TO_TOKEN: tl.constexpr,
    CHECK_VALID_BLOCKS: tl.constexpr,
):
    """In-register `compressed-tensors` offset-binary (`+8`) INT4 Group-32 Tensor-Core Grouped MoE GEMM."""
    m_blk = tl.program_id(0)
    if CHECK_VALID_BLOCKS:
        n_valid = tl.load(num_valid_blocks_ptr)
        if m_blk >= n_valid:
            return
    n_blk = tl.program_id(1)

    expert_id = tl.load(expert_block_ids_ptr + m_blk).to(tl.int64)
    offs_m = m_blk * BLOCK_M + tl.arange(0, BLOCK_M)
    pair_ids = tl.load(sorted_pair_ids_ptr + offs_m)
    valid_m = pair_ids >= 0
    safe_pair = tl.where(valid_m, pair_ids, 0).to(tl.int64)

    if INPUT_IS_TOKEN:
        in_rows = safe_pair // TOP_K
    else:
        in_rows = safe_pair

    offs_n = n_blk * BLOCK_N + tl.arange(0, BLOCK_N)
    valid_n = offs_n < n_out

    w_ebase = w_packed_ptr + expert_id * stride_we
    s_ebase = w_scale_ptr + expert_id * stride_se

    acc = tl.zeros([BLOCK_M, BLOCK_N], dtype=tl.float32)
    offs_w = tl.arange(0, 8)
    offs_g = tl.arange(0, 2)
    shifts = (tl.arange(0, 8) * 4)[None, None, :]

    # Each k_step processes BLOCK_K = 64 input dims = 8 packed int32 words = 2 Group-32 scales!
    num_k_steps = tl.cdiv(k_in, 64)
    for ks in range(0, num_k_steps):
        k_off = ks * 64
        offs_k = k_off + tl.arange(0, 64)

        x_tile = tl.load(
            x_ptr + in_rows[:, None] * stride_xm + offs_k[None, :],
            mask=valid_m[:, None],
            other=0.0,
        ).to(tl.bfloat16)

        w_word_cols = ks * 8 + offs_w
        w_i32 = tl.load(
            w_ebase + offs_n[:, None] * stride_wn + w_word_cols[None, :] * stride_wk,
            mask=valid_n[:, None],
            other=0,
        )
        # Bit-exact offset-binary (+8) signed INT4 unpack in registers: [BLOCK_N, 8, 8] -> [BLOCK_N, 64]
        w_unp = (((w_i32[:, :, None] >> shifts) & 0xF) - 8).to(tl.bfloat16)
        w_nibs = tl.reshape(w_unp, [BLOCK_N, 64])

        s_grp_cols = ks * 2 + offs_g
        s_tile = tl.load(
            s_ebase + offs_n[:, None] * stride_sn + s_grp_cols[None, :] * stride_sk,
            mask=valid_n[:, None],
            other=0.0,
        ).to(tl.bfloat16)
        s_exp = tl.reshape(tl.broadcast_to(s_tile[:, :, None], [BLOCK_N, 2, 32]), [BLOCK_N, 64])

        w_deq = w_nibs * s_exp
        acc += tl.dot(x_tile, tl.trans(w_deq))

    if ACCUMULATE_TO_TOKEN:
        rw = tl.load(sorted_weights_ptr + offs_m, mask=valid_m, other=0.0)
        weighted = acc * rw[:, None]
        tok_rows = safe_pair // TOP_K
        tl.atomic_add(
            out_ptr + tok_rows[:, None] * stride_om + offs_n[None, :],
            weighted,
            mask=valid_m[:, None] & valid_n[None, :],
        )
    else:
        tl.store(
            out_ptr + safe_pair[:, None] * stride_om + offs_n[None, :],
            acc.to(tl.bfloat16),
            mask=valid_m[:, None] & valid_n[None, :],
        )


def triton_fused_w4a16_grouped_moe_swiglu(
    x: torch.Tensor,
    gate_up_packed: torch.Tensor,
    gate_up_scale: torch.Tensor,
    down_packed: torch.Tensor,
    down_scale: torch.Tensor,
    sorted_pair_ids: torch.Tensor,
    expert_block_ids: torch.Tensor,
    sorted_weights: torch.Tensor,
    top_k: int = 8,
    inter_buf: Optional[torch.Tensor] = None,
    act_buf: Optional[torch.Tensor] = None,
    out_f32_buf: Optional[torch.Tensor] = None,
    num_valid_blocks: Optional[torch.Tensor] = None,
    grid_m_blocks: Optional[int] = None,
    block_m: int = 16,
    block_n: int = 64,
    return_hw_stats: bool = False,
) -> torch.Tensor | Tuple[torch.Tensor, Dict[str, int]]:
    """CUDA-Graph-safe Token-Coalesced W4A16 Group-32 Sparse MoE Layer (`Gate+Up -> SwiGLU -> Down`)."""
    m_tok, hidden = x.shape
    num_pairs = m_tok * top_k
    two_inter = gate_up_packed.shape[1]
    inter = two_inter // 2
    num_m_blocks = int(grid_m_blocks) if grid_m_blocks is not None else int(expert_block_ids.shape[0])
    check_valid = num_valid_blocks is not None
    dummy_valid = num_valid_blocks if check_valid else expert_block_ids

    if inter_buf is None:
        inter_buf = torch.empty((num_pairs, two_inter), device=x.device, dtype=torch.bfloat16)
    else:
        inter_buf = inter_buf[:num_pairs]
    if out_f32_buf is None:
        out_f32_buf = torch.zeros((m_tok, hidden), device=x.device, dtype=torch.float32)
    else:
        out_f32_buf = out_f32_buf[:m_tok]
        out_f32_buf.zero_()

    ck_gu = _fused_w4a16_grouped_moe_gemm_kernel[(num_m_blocks, triton.cdiv(two_inter, block_n))](
        x,
        gate_up_packed,
        gate_up_scale,
        sorted_pair_ids,
        expert_block_ids,
        sorted_weights,
        dummy_valid,
        inter_buf,
        two_inter,
        hidden,
        x.stride(0),
        gate_up_packed.stride(0),
        gate_up_packed.stride(1),
        gate_up_packed.stride(2),
        gate_up_scale.stride(0),
        gate_up_scale.stride(1),
        gate_up_scale.stride(2),
        inter_buf.stride(0),
        TOP_K=top_k,
        BLOCK_M=block_m,
        BLOCK_N=block_n,
        INPUT_IS_TOKEN=True,
        ACCUMULATE_TO_TOKEN=False,
        CHECK_VALID_BLOCKS=check_valid,
        num_warps=4,
        num_stages=2,
    )

    gate_part = inter_buf[:, :inter]
    up_part = inter_buf[:, inter:]
    if act_buf is None:
        act_buf = (torch.nn.functional.silu(gate_part.float()) * up_part.float()).to(torch.bfloat16)
    else:
        act_buf = act_buf[:num_pairs]
        torch.mul(torch.nn.functional.silu(gate_part), up_part, out=act_buf)

    _fused_w4a16_grouped_moe_gemm_kernel[(num_m_blocks, triton.cdiv(hidden, block_n))](
        act_buf,
        down_packed,
        down_scale,
        sorted_pair_ids,
        expert_block_ids,
        sorted_weights,
        dummy_valid,
        out_f32_buf,
        hidden,
        inter,
        act_buf.stride(0),
        down_packed.stride(0),
        down_packed.stride(1),
        down_packed.stride(2),
        down_scale.stride(0),
        down_scale.stride(1),
        down_scale.stride(2),
        out_f32_buf.stride(0),
        TOP_K=top_k,
        BLOCK_M=block_m,
        BLOCK_N=block_n,
        INPUT_IS_TOKEN=False,
        ACCUMULATE_TO_TOKEN=True,
        CHECK_VALID_BLOCKS=check_valid,
        num_warps=4,
        num_stages=2,
    )
    out_bf16 = out_f32_buf.to(x.dtype)
    if return_hw_stats:
        return out_bf16, _extract_kernel_hw_stats(ck_gu)
    return out_bf16


def triton_fused_w4a16_grouped_moe_swiglu_zerosync(
    x: torch.Tensor,
    topk_ids_i32: torch.Tensor,
    topk_weights_f32: torch.Tensor,
    gate_up_packed: torch.Tensor,
    gate_up_scale: torch.Tensor,
    down_packed: torch.Tensor,
    down_scale: torch.Tensor,
    moe_scratch: MoEDispatchScratchBuffers,
    top_k: int = 8,
    num_experts: int = 128,
) -> torch.Tensor:
    """100% GPU-native, zero-`.cpu()`-sync W4A16 Sparse MoE dispatch + SwiGLU (`CUDAGraph`-capturable)."""
    m_tok = int(x.shape[0])
    num_pairs = m_tok * top_k
    max_grid_blks = min(num_experts, num_pairs) + (num_pairs // moe_scratch.block_m)

    _pack_moe_expert_blocks_kernel[(1,)](
        topk_ids_i32.reshape(-1),
        topk_weights_f32.reshape(-1),
        moe_scratch.sorted_pair_ids,
        moe_scratch.expert_block_ids,
        moe_scratch.sorted_weights,
        moe_scratch.num_valid_blocks,
        num_pairs,
        NUM_EXPERTS=num_experts,
        BLOCK_M=moe_scratch.block_m,
        num_warps=4,
    )
    return triton_fused_w4a16_grouped_moe_swiglu(
        x,
        gate_up_packed,
        gate_up_scale,
        down_packed,
        down_scale,
        moe_scratch.sorted_pair_ids,
        moe_scratch.expert_block_ids,
        moe_scratch.sorted_weights,
        top_k=top_k,
        inter_buf=moe_scratch.inter_buf,
        act_buf=moe_scratch.act_buf,
        out_f32_buf=moe_scratch.out_f32_buf,
        num_valid_blocks=moe_scratch.num_valid_blocks,
        grid_m_blocks=max_grid_blks,
        block_m=moe_scratch.block_m,
    )


# ============================================================================
# 11. 14th & 15th Handwritten Triton Kernels: Gated DeltaNet FP8 State & Zero-Clone Tree Verify (v0.7)
# ============================================================================


def quantize_deltanet_state_fp8_torch(
    state: torch.Tensor,
    eps: float = 1e-30,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Quantize `[B, H_v, D_k, D_v]` recurrent DeltaNet state to Per-Column `float8_e4m3fn` + `float32` scale."""
    sf = state.float()
    col_amax = sf.abs().amax(dim=-2)  # [B, H_v, D_v]
    col_scale = torch.clamp(col_amax / 448.0, min=eps).to(torch.float32).contiguous()
    s_fp8 = torch.clamp(sf / col_scale.unsqueeze(-2), -448.0, 448.0).to(torch.float8_e4m3fn).contiguous()
    return s_fp8, col_scale


def dequantize_deltanet_state_fp8_torch(
    s_fp8: torch.Tensor,
    col_scale: torch.Tensor,
) -> torch.Tensor:
    """Dequantize Per-Column `float8_e4m3fn` DeltaNet recurrent state back to `float32`."""
    return s_fp8.float() * col_scale.float().unsqueeze(-2)


@triton.jit
def _gated_deltanet_recurrent_step_kernel(
    q_ptr,
    k_ptr,
    v_ptr,
    g_ptr,
    beta_ptr,
    s_ptr,
    s_scale_ptr,
    out_ptr,
    stride_qb,
    stride_qh,
    stride_kb,
    stride_kh,
    stride_vb,
    stride_vh,
    stride_gb,
    stride_bb,
    stride_sb,
    stride_sh,
    stride_sk,
    stride_ss_b,
    stride_ss_h,
    stride_ob,
    stride_oh,
    inv_sqrt_dk,
    eps,
    H_V: tl.constexpr,
    KV_GROUP: tl.constexpr,
    BLOCK_K: tl.constexpr,
    BLOCK_V: tl.constexpr,
    USE_QK_L2NORM: tl.constexpr,
    USE_FP8_STATE: tl.constexpr,
):
    """14th Handwritten Triton Kernel: Fused Single-Pass Gated DeltaNet Recurrent Step (`FP32` or `FP8` State).

    Grid `(B * H_v, D_v // BLOCK_V)` (`256` CTAs at `B=1, H_v=32, D_v=128, BLOCK_V=16` -> `2.33` waves on `110` SMs!).
    Holds `[BLOCK_K=128, BLOCK_V=16]` (`16` FP32 regs/thread) completely in registers (`0` spills), fusing:
      1. Grouped value-head mapping (`hk = hv // KV_GROUP`) + `q, k` L2-norm + `1/sqrt(D_k)` scaling
      2. Exponential decay + associative memory retrieval `kv_mem = S^T k`
      3. Error-correcting Delta erase-write `S <- S + k * (beta * (v - kv_mem))`
      4. Query readout `o = S^T q` + optional in-register Per-Column `OCP E4M3FN` (`3.94x`) state writeback!
    """
    bhv_id = tl.program_id(0)
    v_blk = tl.program_id(1)

    b_id = bhv_id // H_V
    hv_id = bhv_id % H_V
    hk_id = hv_id // KV_GROUP

    offs_k = tl.arange(0, BLOCK_K)
    offs_v = v_blk * BLOCK_V + tl.arange(0, BLOCK_V)

    q_vec = tl.load(q_ptr + b_id * stride_qb + hk_id * stride_qh + offs_k).to(tl.float32)
    k_vec = tl.load(k_ptr + b_id * stride_kb + hk_id * stride_kh + offs_k).to(tl.float32)
    if USE_QK_L2NORM:
        q_vec = q_vec * (1.0 / tl.sqrt(tl.sum(q_vec * q_vec, axis=0) + eps))
        k_vec = k_vec * (1.0 / tl.sqrt(tl.sum(k_vec * k_vec, axis=0) + eps))
    q_vec = q_vec * inv_sqrt_dk

    v_vec = tl.load(v_ptr + b_id * stride_vb + hv_id * stride_vh + offs_v).to(tl.float32)
    g_val = tl.load(g_ptr + b_id * stride_gb + hv_id).to(tl.float32)
    beta_val = tl.load(beta_ptr + b_id * stride_bb + hv_id).to(tl.float32)

    s_ptrs = s_ptr + b_id * stride_sb + hv_id * stride_sh + offs_k[:, None] * stride_sk + offs_v[None, :]
    if USE_FP8_STATE:
        sc_ptrs = s_scale_ptr + b_id * stride_ss_b + hv_id * stride_ss_h + offs_v
        s_prev_sc = tl.load(sc_ptrs).to(tl.float32)
        s_mat = tl.load(s_ptrs).to(tl.float32) * s_prev_sc[None, :]
    else:
        s_mat = tl.load(s_ptrs).to(tl.float32)

    s_mat = s_mat * tl.exp(g_val)
    kv_mem = tl.sum(s_mat * k_vec[:, None], axis=0)
    delta = (v_vec - kv_mem) * beta_val
    s_mat = s_mat + k_vec[:, None] * delta[None, :]
    out_vec = tl.sum(s_mat * q_vec[:, None], axis=0)

    tl.store(out_ptr + b_id * stride_ob + hv_id * stride_oh + offs_v, out_vec)

    if USE_FP8_STATE:
        col_amax = tl.max(tl.abs(s_mat), axis=0)
        new_sc_f32 = tl.maximum(col_amax / 448.0, 1e-30)
        s_q = tl.minimum(tl.maximum(s_mat / new_sc_f32[None, :], -448.0), 448.0).to(tl.float8e4nv)
        tl.store(s_ptrs, s_q)
        tl.store(s_scale_ptr + b_id * stride_ss_b + hv_id * stride_ss_h + offs_v, new_sc_f32)
    else:
        tl.store(s_ptrs, s_mat)


@triton.jit
def _gated_deltanet_tree_verify_kernel(
    q_tree_ptr,
    k_tree_ptr,
    v_tree_ptr,
    g_tree_ptr,
    beta_tree_ptr,
    s_root_ptr,
    s_scale_ptr,
    anc_bitmask_ptr,
    win_bitmask_ptr,
    out_tree_ptr,
    m_tree,
    stride_qb,
    stride_qm,
    stride_qh,
    stride_kb,
    stride_km,
    stride_kh,
    stride_vb,
    stride_vm,
    stride_vh,
    stride_gb,
    stride_gm,
    stride_bb,
    stride_bm,
    stride_sb,
    stride_sh,
    stride_sk,
    stride_ss_b,
    stride_ss_h,
    stride_anc_b,
    stride_ob,
    stride_om,
    stride_oh,
    inv_sqrt_dk,
    eps,
    H_V: tl.constexpr,
    KV_GROUP: tl.constexpr,
    BLOCK_K: tl.constexpr,
    BLOCK_V: tl.constexpr,
    USE_QK_L2NORM: tl.constexpr,
    USE_FP8_STATE: tl.constexpr,
    DO_VERIFY: tl.constexpr,
    DO_COMMIT: tl.constexpr,
):
    """15th Handwritten Triton Kernel: Zero-Clone Ancestor-Bitmask Speculative Tree Verify & Commit.

    Eliminates the `M_tree * 48 MiB = 384 MiB` linear-attention speculative state-clone wall!
    Loads `S_root[:, offs_v]` (`[128, 16]` = `16` regs/thread) strictly ONCE from HBM, walks arbitrary
    `M_tree`-node prefix trees in registers via `(anc[i] & ~(1 << i)) == anc[i - 1]` with `0` HBM
    branch state clones (`0` spills!), and optionally commits the winning branch `win_bitmask[b]` in-place.
    """
    bhv_id = tl.program_id(0)
    v_blk = tl.program_id(1)

    b_id = bhv_id // H_V
    hv_id = bhv_id % H_V
    hk_id = hv_id // KV_GROUP

    offs_k = tl.arange(0, BLOCK_K)
    offs_v = v_blk * BLOCK_V + tl.arange(0, BLOCK_V)

    s_ptrs = s_root_ptr + b_id * stride_sb + hv_id * stride_sh + offs_k[:, None] * stride_sk + offs_v[None, :]
    if USE_FP8_STATE:
        sc_ptrs = s_scale_ptr + b_id * stride_ss_b + hv_id * stride_ss_h + offs_v
        s_prev_sc = tl.load(sc_ptrs).to(tl.float32)
        s_root = tl.load(s_ptrs).to(tl.float32) * s_prev_sc[None, :]
    else:
        s_root = tl.load(s_ptrs).to(tl.float32)

    if DO_VERIFY:
        s_cur = s_root
        prev_anc = 0
        for i in range(0, m_tree):
            anc_i = tl.load(anc_bitmask_ptr + b_id * stride_anc_b + i).to(tl.int32)
            anc_parent = anc_i & (~(1 << i))
            if i == 0:
                s_cur = s_root
            elif anc_parent != prev_anc:
                # Branch jump: reconstruct exact parent state in registers from read-only s_root (0 HBM state reads!)
                s_cur = s_root
                for j in range(0, i):
                    if ((anc_parent >> j) & 1) != 0:
                        kj = tl.load(k_tree_ptr + b_id * stride_kb + j * stride_km + hk_id * stride_kh + offs_k).to(tl.float32)
                        if USE_QK_L2NORM:
                            kj = kj * (1.0 / tl.sqrt(tl.sum(kj * kj, axis=0) + eps))
                        vj = tl.load(v_tree_ptr + b_id * stride_vb + j * stride_vm + hv_id * stride_vh + offs_v).to(tl.float32)
                        gj = tl.load(g_tree_ptr + b_id * stride_gb + j * stride_gm + hv_id).to(tl.float32)
                        bj = tl.load(beta_tree_ptr + b_id * stride_bb + j * stride_bm + hv_id).to(tl.float32)
                        s_cur = s_cur * tl.exp(gj)
                        kvm_j = tl.sum(s_cur * kj[:, None], axis=0)
                        dj = (vj - kvm_j) * bj
                        s_cur = s_cur + kj[:, None] * dj[None, :]

            qi = tl.load(q_tree_ptr + b_id * stride_qb + i * stride_qm + hk_id * stride_qh + offs_k).to(tl.float32)
            ki = tl.load(k_tree_ptr + b_id * stride_kb + i * stride_km + hk_id * stride_kh + offs_k).to(tl.float32)
            if USE_QK_L2NORM:
                qi = qi * (1.0 / tl.sqrt(tl.sum(qi * qi, axis=0) + eps))
                ki = ki * (1.0 / tl.sqrt(tl.sum(ki * ki, axis=0) + eps))
            qi = qi * inv_sqrt_dk

            vi = tl.load(v_tree_ptr + b_id * stride_vb + i * stride_vm + hv_id * stride_vh + offs_v).to(tl.float32)
            gi = tl.load(g_tree_ptr + b_id * stride_gb + i * stride_gm + hv_id).to(tl.float32)
            bi = tl.load(beta_tree_ptr + b_id * stride_bb + i * stride_bm + hv_id).to(tl.float32)

            s_cur = s_cur * tl.exp(gi)
            kvm_i = tl.sum(s_cur * ki[:, None], axis=0)
            di = (vi - kvm_i) * bi
            s_cur = s_cur + ki[:, None] * di[None, :]
            out_i = tl.sum(s_cur * qi[:, None], axis=0)

            tl.store(out_tree_ptr + b_id * stride_ob + i * stride_om + hv_id * stride_oh + offs_v, out_i)
            prev_anc = anc_i

    if DO_COMMIT:
        wbits = tl.load(win_bitmask_ptr + b_id).to(tl.int32)
        s_win = s_root
        for j in range(0, m_tree):
            if ((wbits >> j) & 1) != 0:
                kj = tl.load(k_tree_ptr + b_id * stride_kb + j * stride_km + hk_id * stride_kh + offs_k).to(tl.float32)
                if USE_QK_L2NORM:
                    kj = kj * (1.0 / tl.sqrt(tl.sum(kj * kj, axis=0) + eps))
                vj = tl.load(v_tree_ptr + b_id * stride_vb + j * stride_vm + hv_id * stride_vh + offs_v).to(tl.float32)
                gj = tl.load(g_tree_ptr + b_id * stride_gb + j * stride_gm + hv_id).to(tl.float32)
                bj = tl.load(beta_tree_ptr + b_id * stride_bb + j * stride_bm + hv_id).to(tl.float32)
                s_win = s_win * tl.exp(gj)
                kvm_j = tl.sum(s_win * kj[:, None], axis=0)
                dj = (vj - kvm_j) * bj
                s_win = s_win + kj[:, None] * dj[None, :]

        if USE_FP8_STATE:
            col_amax = tl.max(tl.abs(s_win), axis=0)
            new_sc_f32 = tl.maximum(col_amax / 448.0, 1e-30)
            s_q = tl.minimum(tl.maximum(s_win / new_sc_f32[None, :], -448.0), 448.0).to(tl.float8e4nv)
            tl.store(s_ptrs, s_q)
            tl.store(s_scale_ptr + b_id * stride_ss_b + hv_id * stride_ss_h + offs_v, new_sc_f32)
        else:
            tl.store(s_ptrs, s_win)


def triton_gated_deltanet_recurrent_step(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    state: torch.Tensor,
    state_scale: Optional[torch.Tensor] = None,
    out: Optional[torch.Tensor] = None,
    use_qk_l2norm: bool = True,
    block_v: int = 16,
    eps: float = 1e-6,
    num_warps: int = 4,
    return_hw_stats: bool = False,
) -> torch.Tensor | Tuple[torch.Tensor, Dict[str, int]]:
    """Single-step Gated DeltaNet recurrent update mutating `state` (and `state_scale` if `FP8`) in-place.

    Supports both `torch.float32` state (`48.0 MiB/seq` across 24 layers) and `torch.float8_e4m3fn`
    Per-Column state (`12.19 MiB/seq`, `3.94x` compression keeping `B <= 7` inside `96 MiB` L2!).
    """
    bsz, h_k, d_k = q.shape
    _, h_v, d_v = v.shape
    if d_v % block_v != 0:
        raise ValueError(f"d_v={d_v} must be divisible by block_v={block_v}")
    use_fp8 = state.dtype == torch.float8_e4m3fn
    if use_fp8 and state_scale is None:
        raise ValueError("state_scale [B, H_v, D_v] is required when state is float8_e4m3fn")
    if out is None:
        out = torch.empty((bsz, h_v, d_v), device=v.device, dtype=v.dtype)

    dummy_scale = state_scale if use_fp8 else out
    ss_b = state_scale.stride(0) if use_fp8 else 0
    ss_h = state_scale.stride(1) if use_fp8 else 0

    ck = _gated_deltanet_recurrent_step_kernel[(bsz * h_v, d_v // block_v)](
        q,
        k,
        v,
        g,
        beta,
        state,
        dummy_scale,
        out,
        q.stride(0),
        q.stride(1),
        k.stride(0),
        k.stride(1),
        v.stride(0),
        v.stride(1),
        g.stride(0),
        beta.stride(0),
        state.stride(0),
        state.stride(1),
        state.stride(2),
        ss_b,
        ss_h,
        out.stride(0),
        out.stride(1),
        1.0 / math.sqrt(d_k),
        eps,
        H_V=h_v,
        KV_GROUP=h_v // h_k,
        BLOCK_K=d_k,
        BLOCK_V=block_v,
        USE_QK_L2NORM=use_qk_l2norm,
        USE_FP8_STATE=use_fp8,
        num_warps=num_warps,
    )
    if return_hw_stats:
        return out, _extract_kernel_hw_stats(ck)
    return out


def triton_gated_deltanet_tree_verify(
    q_tree: torch.Tensor,
    k_tree: torch.Tensor,
    v_tree: torch.Tensor,
    g_tree: torch.Tensor,
    beta_tree: torch.Tensor,
    state_root: torch.Tensor,
    anc_bitmask: torch.Tensor,
    state_scale: Optional[torch.Tensor] = None,
    win_anc_bitmask: Optional[torch.Tensor] = None,
    out_tree: Optional[torch.Tensor] = None,
    do_verify: bool = True,
    use_qk_l2norm: bool = True,
    block_v: int = 16,
    eps: float = 1e-6,
    num_warps: int = 4,
    return_hw_stats: bool = False,
) -> torch.Tensor | Tuple[torch.Tensor, Dict[str, int]]:
    """Zero-Clone Prefix-Tree Verification (and optional Winning-Branch Commit) for Gated DeltaNet.

    - When `do_verify=True, win_anc_bitmask=None`: verifies all `M_tree` candidate nodes from read-only
      `state_root` with **`0` branch state-clone allocations or writes**!
    - When `do_verify=False, win_anc_bitmask=<int32 [B]>`: commits the accepted path `win_anc_bitmask`
      into `state_root` (and `state_scale` if `FP8`) in 1 zero-sync `CUDA Graph`-capturable pass!
    - When both are active: verifies all `M_tree` nodes AND commits `win_anc_bitmask` in a single launch!
    """
    bsz, m_tree, h_k, d_k = q_tree.shape
    _, _, h_v, d_v = v_tree.shape
    if d_v % block_v != 0:
        raise ValueError(f"d_v={d_v} must be divisible by block_v={block_v}")
    use_fp8 = state_root.dtype == torch.float8_e4m3fn
    if use_fp8 and state_scale is None:
        raise ValueError("state_scale [B, H_v, D_v] is required when state_root is float8_e4m3fn")
    do_commit = win_anc_bitmask is not None
    if out_tree is None:
        out_tree = torch.empty((bsz, m_tree, h_v, d_v), device=v_tree.device, dtype=v_tree.dtype)

    dummy_scale = state_scale if use_fp8 else out_tree
    ss_b = state_scale.stride(0) if use_fp8 else 0
    ss_h = state_scale.stride(1) if use_fp8 else 0
    dummy_win = win_anc_bitmask if do_commit else anc_bitmask

    ck = _gated_deltanet_tree_verify_kernel[(bsz * h_v, d_v // block_v)](
        q_tree,
        k_tree,
        v_tree,
        g_tree,
        beta_tree,
        state_root,
        dummy_scale,
        anc_bitmask,
        dummy_win,
        out_tree,
        m_tree,
        q_tree.stride(0),
        q_tree.stride(1),
        q_tree.stride(2),
        k_tree.stride(0),
        k_tree.stride(1),
        k_tree.stride(2),
        v_tree.stride(0),
        v_tree.stride(1),
        v_tree.stride(2),
        g_tree.stride(0),
        g_tree.stride(1),
        beta_tree.stride(0),
        beta_tree.stride(1),
        state_root.stride(0),
        state_root.stride(1),
        state_root.stride(2),
        ss_b,
        ss_h,
        anc_bitmask.stride(0),
        out_tree.stride(0),
        out_tree.stride(1),
        out_tree.stride(2),
        1.0 / math.sqrt(d_k),
        eps,
        H_V=h_v,
        KV_GROUP=h_v // h_k,
        BLOCK_K=d_k,
        BLOCK_V=block_v,
        USE_QK_L2NORM=use_qk_l2norm,
        USE_FP8_STATE=use_fp8,
        DO_VERIFY=do_verify,
        DO_COMMIT=do_commit,
        num_warps=num_warps,
    )
    if return_hw_stats:
        return out_tree, _extract_kernel_hw_stats(ck)
    return out_tree


# ============================================================================
# 12. 16th & 17th Handwritten Triton Kernels:
#     - 16th: Fused (1+w) RMSNorm + Block-32 Walsh-Hadamard + Dual-Exponent MSE
#             OCP Microscaling Quantizer (`MXFP4 E2M1` & `MXFP8 E4M3` + `UE8M0`)
#     - 17th: Polymorphic 5th-Gen Blackwell `sm_120` Hardware Block-Scaled
#             (`mma.sync.aligned.kind::mxf4nvf4 / mxf8f6f4.block_scale`) &
#             Ada `sm_89` Register-Fallback Split-K Linear Engine
# ============================================================================

from dataclasses import dataclass

_HAS_TL_DOT_SCALED = hasattr(tl, "dot_scaled")


@dataclass
class PackedMXFPWeight:
    """Coalesced HBM layout `[K_packed, N]` + `[K // 32, N]` `UE8M0` for 100% burst-aligned `tl.dot_scaled`."""

    w_q_t: torch.Tensor       # [K // 2, N] uint8 for e2m1, or [K, N] float8_e4m3fn for e4m3
    w_scale_t: torch.Tensor   # [K // 32, N] uint8 UE8M0 (contiguous along N!)
    rows_n: int
    cols_k: int
    fmt: str                  # "e2m1" or "e4m3"
    use_hadamard32: bool
    scale_mode: str

    @property
    def total_bytes(self) -> int:
        return int(self.w_q_t.numel() * self.w_q_t.element_size() + self.w_scale_t.numel() * self.w_scale_t.element_size())


def build_hadamard32_torch(
    device: torch.device | str = "cuda",
    dtype: torch.dtype = torch.bfloat16,
) -> torch.Tensor:
    """Return orthonormal `[32, 32]` Walsh-Hadamard matrix on `device`."""
    return build_hadamard_matrix_torch(32, device=device, dtype=dtype)


@triton.jit
def _encode_e2m1_nibble_triton(x_scaled):
    """IEEE round-to-nearest-even `float32 -> uint8 E2M1 nibble (0..15)` in branchless register ALU."""
    sign_bit = tl.where(x_scaled < 0.0, 8, 0).to(tl.uint8)
    ax = tl.abs(x_scaled)
    mag = tl.zeros(ax.shape, dtype=tl.uint8)
    mag = tl.where(ax > 0.25, 1, mag).to(tl.uint8)
    mag = tl.where(ax >= 0.75, 2, mag).to(tl.uint8)
    mag = tl.where(ax > 1.25, 3, mag).to(tl.uint8)
    mag = tl.where(ax >= 1.75, 4, mag).to(tl.uint8)
    mag = tl.where(ax > 2.50, 5, mag).to(tl.uint8)
    mag = tl.where(ax >= 3.50, 6, mag).to(tl.uint8)
    mag = tl.where(ax > 5.00, 7, mag).to(tl.uint8)
    return sign_bit | mag


@triton.jit
def _decode_e2m1_nibble_triton(nib):
    """Branchless arithmetic decode of 4-bit `E2M1` nibble (`0..15`) to `float32` without shared-mem LUT."""
    mag_i = (nib & 7).to(tl.int32)
    # Exact polynomial/piecewise mapping for 0..7 -> [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0]:
    val = mag_i.to(tl.float32) * 0.5
    val = tl.where(mag_i == 5, 3.0, val)
    val = tl.where(mag_i == 6, 4.0, val)
    val = tl.where(mag_i == 7, 6.0, val)
    return tl.where((nib & 8) != 0, -val, val)


@triton.jit
def _ue8m0_to_f32_triton(u_u8):
    """Exact 1-shift IEEE-754 conversion `2^(u - 127)` for `u in [1, 254]`."""
    u_i32 = tl.maximum(u_u8.to(tl.int32), 1)
    return (u_i32 << 23).to(tl.float32, bitcast=True)


@triton.jit
def _amax_to_ue8m0_ceil_triton(amax, VMAX: tl.constexpr):
    """Exact bit-extracted `clamp(ceil(log2(amax / VMAX)) + 127, 1, 254)` with zero transcendental drift."""
    ratio = tl.maximum(amax / VMAX, 1.1754944e-38)
    bits = ratio.to(tl.int32, bitcast=True)
    exp_floor = (bits >> 23) & 0xFF
    mant = bits & 0x7FFFFF
    u_ceil = exp_floor + tl.where(mant > 0, 1, 0)
    return tl.minimum(tl.maximum(u_ceil, 1), 254).to(tl.uint8)


@triton.jit
def _fused_rmsnorm_h32_mxfp_quant_kernel(
    x_ptr,
    norm_w_ptr,
    h32_ptr,
    q_out_ptr,
    scale_out_ptr,
    cols_k,
    stride_xm,
    stride_qm,
    stride_sm,
    eps,
    N_BLOCKS32: tl.constexpr,
    HAS_RMSNORM: tl.constexpr,
    ZERO_CENTERED_NORM: tl.constexpr,
    USE_HADAMARD32: tl.constexpr,
    USE_MSE2: tl.constexpr,
    IS_MXFP4: tl.constexpr,
):
    """16th Handwritten Triton Kernel: 1-pass `(1+w) RMSNorm + H_32 + Dual-Exponent MSE2 MXFP4/MXFP8`."""
    row_id = tl.program_id(0)
    x_row = x_ptr + row_id * stride_xm

    rstd = 1.0
    if HAS_RMSNORM:
        sq_acc = tl.zeros([32], dtype=tl.float32)
        offs_32 = tl.arange(0, 32)
        for b_idx in range(N_BLOCKS32):
            col_offs = b_idx * 32 + offs_32
            xv = tl.load(x_row + col_offs, mask=col_offs < cols_k, other=0.0).to(tl.float32)
            sq_acc += xv * xv
        mean_sq = tl.sum(sq_acc, axis=0) / cols_k.to(tl.float32)
        rstd = tl.rsqrt(mean_sq + eps)

    # Process 16 blocks of 32 (`512` elements) per vector step so `tl.dot([16, 32], [32, 32])` hits Tensor Cores!
    offs_b16 = tl.arange(0, 16)
    offs_c32 = tl.arange(0, 32)
    offs_half = tl.arange(0, 16)

    if USE_HADAMARD32:
        h32 = tl.load(h32_ptr + offs_c32[:, None] * 32 + offs_c32[None, :])

    n_chunks = tl.cdiv(N_BLOCKS32, 16)
    for chunk_id in range(n_chunks):
        blk_ids = chunk_id * 16 + offs_b16
        valid_blk = blk_ids < N_BLOCKS32
        col_2d = blk_ids[:, None] * 32 + offs_c32[None, :]
        valid_2d = valid_blk[:, None] & (col_2d < cols_k)

        x_tile = tl.load(x_row + col_2d, mask=valid_2d, other=0.0).to(tl.float32)
        if HAS_RMSNORM:
            nw = tl.load(norm_w_ptr + col_2d, mask=valid_2d, other=0.0).to(tl.float32)
            w_eff = (1.0 + nw) if ZERO_CENTERED_NORM else nw
            x_tile = x_tile * rstd * w_eff

        if USE_HADAMARD32:
            x_tile = tl.dot(x_tile.to(tl.bfloat16), h32)

        amax = tl.max(tl.abs(x_tile), axis=1)
        if IS_MXFP4:
            u_ceil = _amax_to_ue8m0_ceil_triton(amax, 6.0)
            s_ceil = _ue8m0_to_f32_triton(u_ceil)
            # Load even/odd columns directly for 2-per-byte packing
            col_even = blk_ids[:, None] * 32 + (offs_half[None, :] * 2)
            col_odd = col_even + 1
            # Extract even & odd via reshape `[16, 16, 2]`
            x_pair = tl.reshape(x_tile, [16, 16, 2])
            nib_ceil = _encode_e2m1_nibble_triton(x_tile / s_ceil[:, None])
            u_best = u_ceil
            nib_best = nib_ceil

            if USE_MSE2:
                u_lo = tl.maximum(u_ceil.to(tl.int32) - 1, 1).to(tl.uint8)
                s_lo = _ue8m0_to_f32_triton(u_lo)
                nib_lo = _encode_e2m1_nibble_triton(x_tile / s_lo[:, None])
                rec_ceil = _decode_e2m1_nibble_triton(nib_ceil) * s_ceil[:, None]
                rec_lo = _decode_e2m1_nibble_triton(nib_lo) * s_lo[:, None]
                err_ceil = tl.sum((x_tile - rec_ceil) * (x_tile - rec_ceil), axis=1)
                err_lo = tl.sum((x_tile - rec_lo) * (x_tile - rec_lo), axis=1)
                pick_lo = err_lo < err_ceil
                u_best = tl.where(pick_lo, u_lo, u_ceil)
                nib_best = tl.where(pick_lo[:, None], nib_lo, nib_ceil)

            # Pack `[16, 32]` nibbles -> `[16, 16]` packed uint8 (`low = 2j, high = 2j+1`)
            nib_3d = tl.reshape(nib_best, [16, 16, 2])
            # Reduce along size-2 pair axis using bit-shift weights `[1, 16]`:
            pair_shift = tl.arange(0, 2)[None, None, :] * 4
            packed_u8 = tl.sum((nib_3d.to(tl.int32) << pair_shift), axis=2).to(tl.uint8)
            q_cols = blk_ids[:, None] * 16 + offs_half[None, :]
            tl.store(
                q_out_ptr + row_id * stride_qm + q_cols,
                packed_u8,
                mask=valid_blk[:, None] & (q_cols < (cols_k // 2)),
            )
            tl.store(scale_out_ptr + row_id * stride_sm + blk_ids, u_best, mask=valid_blk)
        else:
            u_ceil = _amax_to_ue8m0_ceil_triton(amax, 448.0)
            s_ceil = _ue8m0_to_f32_triton(u_ceil)
            q_fp8 = tl.minimum(tl.maximum(x_tile / s_ceil[:, None], -448.0), 448.0).to(tl.float8e4nv)
            tl.store(q_out_ptr + row_id * stride_qm + col_2d, q_fp8, mask=valid_2d)
            tl.store(scale_out_ptr + row_id * stride_sm + blk_ids, u_ceil, mask=valid_blk)


def triton_fused_hadamard32_mxfp_quantize(
    x: torch.Tensor,
    fmt: str = "e2m1",
    use_hadamard32: bool = True,
    scale_mode: str = "mse2",
    norm_weight: Optional[torch.Tensor] = None,
    zero_centered_norm: bool = True,
    eps: float = 1e-6,
    h32: Optional[torch.Tensor] = None,
    q_out: Optional[torch.Tensor] = None,
    scale_out: Optional[torch.Tensor] = None,
    return_hw_stats: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor] | Tuple[Tuple[torch.Tensor, torch.Tensor], Dict[str, int]]:
    """Fused 1-pass `(optional RMSNorm) + H_32 + Dual-Exponent MSE2` `MXFP4/MXFP8` quantizer."""
    orig_shape = x.shape
    cols_k = orig_shape[-1]
    if cols_k % 32 != 0:
        raise ValueError(f"cols_k={cols_k} must be divisible by 32")
    x_2d = x.reshape(-1, cols_k)
    rows_m = x_2d.shape[0]
    n_blocks = cols_k // 32
    is_mxfp4 = fmt == "e2m1"
    if fmt not in ("e2m1", "e4m3"):
        raise ValueError(f"Unsupported fmt={fmt}")

    if use_hadamard32 and h32 is None:
        h32 = build_hadamard32_torch(device=x.device, dtype=torch.bfloat16)
    dummy_h = h32 if h32 is not None else x_2d
    has_norm = norm_weight is not None
    dummy_nw = norm_weight if has_norm else x_2d

    if q_out is None:
        if is_mxfp4:
            q_out = torch.empty((rows_m, cols_k // 2), device=x.device, dtype=torch.uint8)
        else:
            q_out = torch.empty((rows_m, cols_k), device=x.device, dtype=torch.float8_e4m3fn)
    else:
        q_out = q_out.view(rows_m, -1)

    if scale_out is None:
        scale_out = torch.empty((rows_m, n_blocks), device=x.device, dtype=torch.uint8)
    else:
        scale_out = scale_out.view(rows_m, n_blocks)

    ck = _fused_rmsnorm_h32_mxfp_quant_kernel[(rows_m,)](
        x_2d,
        dummy_nw,
        dummy_h,
        q_out,
        scale_out,
        cols_k,
        x_2d.stride(0),
        q_out.stride(0),
        scale_out.stride(0),
        eps,
        N_BLOCKS32=n_blocks,
        HAS_RMSNORM=has_norm,
        ZERO_CENTERED_NORM=zero_centered_norm,
        USE_HADAMARD32=use_hadamard32,
        USE_MSE2=(scale_mode == "mse2"),
        IS_MXFP4=is_mxfp4,
        num_warps=4,
    )
    q_res = q_out.view(*orig_shape[:-1], cols_k // 2 if is_mxfp4 else cols_k)
    s_res = scale_out.view(*orig_shape[:-1], n_blocks)
    if return_hw_stats:
        return (q_res, s_res), _extract_kernel_hw_stats(ck)
    return q_res, s_res


def pack_weight_mxfp_torch(
    weight: torch.Tensor,
    fmt: str = "e2m1",
    use_hadamard32: bool = True,
    scale_mode: str = "mse2",
    h32: Optional[torch.Tensor] = None,
) -> PackedMXFPWeight:
    """Offline-quantize `[N, K]` weight into coalesced `[K_packed, N]` + `[K // 32, N]` `PackedMXFPWeight`."""
    rows_n, cols_k = weight.shape
    wq, ws = triton_fused_hadamard32_mxfp_quantize(
        weight,
        fmt=fmt,
        use_hadamard32=use_hadamard32,
        scale_mode=scale_mode,
        h32=h32,
    )
    return PackedMXFPWeight(
        w_q_t=wq.t().contiguous(),
        w_scale_t=ws.t().contiguous(),
        rows_n=rows_n,
        cols_k=cols_k,
        fmt=fmt,
        use_hadamard32=use_hadamard32,
        scale_mode=scale_mode,
    )


if _HAS_TL_DOT_SCALED:
    @triton.jit
    def _blackwell_mxfp_block_scaled_linear_kernel(
        xq_ptr,
        xs_ptr,
        wqt_ptr,
        wst_ptr,
        out_ptr,
        rows_m,
        rows_n,
        cols_k,
        stride_xqm,
        stride_xsm,
        stride_wqk,
        stride_wsk,
        stride_os,
        stride_om,
        FMT: tl.constexpr,
        IS_MXFP4: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_K: tl.constexpr,
        SPLIT_K: tl.constexpr,
    ):
        """17th Handwritten Triton Kernel (Blackwell `sm_120` Hardware `block_scale` Tensor-Core Path)."""
        pid_n = tl.program_id(0)
        pid_m = tl.program_id(1)
        pid_sk = tl.program_id(2)

        offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        valid_m = offs_m < rows_m
        valid_n = offs_n < rows_n

        PACK_K: tl.constexpr = BLOCK_K // 2 if IS_MXFP4 else BLOCK_K
        SCALE_K: tl.constexpr = BLOCK_K // 32

        total_k_tiles = tl.cdiv(cols_k, BLOCK_K)
        tiles_per_sk = tl.cdiv(total_k_tiles, SPLIT_K)
        start_kt = pid_sk * tiles_per_sk
        end_kt = tl.minimum(start_kt + tiles_per_sk, total_k_tiles)

        acc = tl.zeros([BLOCK_M, BLOCK_N], dtype=tl.float32)
        offs_pk = tl.arange(0, PACK_K)
        offs_sk = tl.arange(0, SCALE_K)
        zero_s = tl.full([1, 1], 127, dtype=tl.uint8)
        zero_ab = tl.zeros([1, 1], dtype=tl.uint8 if IS_MXFP4 else tl.float8e4nv)

        for kt in range(start_kt, end_kt):
            pk_idx = kt * PACK_K + offs_pk
            sk_idx = kt * SCALE_K + offs_sk
            valid_pk = pk_idx < (cols_k // 2 if IS_MXFP4 else cols_k)
            valid_sk = sk_idx < (cols_k // 32)

            a_tile = tl.load(
                xq_ptr + offs_m[:, None] * stride_xqm + pk_idx[None, :],
                mask=valid_m[:, None] & valid_pk[None, :],
                other=zero_ab,
            )
            b_tile = tl.load(
                wqt_ptr + pk_idx[:, None] * stride_wqk + offs_n[None, :],
                mask=valid_pk[:, None] & valid_n[None, :],
                other=zero_ab,
            )
            sa_tile = tl.load(
                xs_ptr + offs_m[:, None] * stride_xsm + sk_idx[None, :],
                mask=valid_m[:, None] & valid_sk[None, :],
                other=zero_s,
            )
            # Coalesced load along offs_n `[SCALE_K, BLOCK_N]`, transposed in registers to `[BLOCK_N, SCALE_K]`!
            sb_t = tl.load(
                wst_ptr + sk_idx[:, None] * stride_wsk + offs_n[None, :],
                mask=valid_sk[:, None] & valid_n[None, :],
                other=zero_s,
            )
            sb_tile = tl.trans(sb_t)
            acc = tl.dot_scaled(a_tile, sa_tile, FMT, b_tile, sb_tile, FMT, acc=acc)

        out_base = out_ptr + (pid_sk * stride_os if SPLIT_K > 1 else 0)
        tl.store(
            out_base + offs_m[:, None] * stride_om + offs_n[None, :],
            acc.to(out_ptr.dtype.element_ty),
            mask=valid_m[:, None] & valid_n[None, :],
        )


@triton.jit
def _ada_mxfp_emulated_linear_kernel(
    xq_ptr,
    xs_ptr,
    wqt_ptr,
    wst_ptr,
    out_ptr,
    rows_m,
    rows_n,
    cols_k,
    stride_xqm,
    stride_xsm,
    stride_wqk,
    stride_wsk,
    stride_os,
    stride_om,
    IS_MXFP4: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    SPLIT_K: tl.constexpr,
):
    """Polymorphic Ada `sm_89` Fallback for `MXFP4/MXFP8` (register `UE8M0 + E2M1` dequant -> `BF16` MMA)."""
    pid_n = tl.program_id(0)
    pid_m = tl.program_id(1)
    pid_sk = tl.program_id(2)

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    valid_m = offs_m < rows_m
    valid_n = offs_n < rows_n

    # Process one 32-element MX block (`BLOCK_K=32`) per step so `UE8M0` scale applies cleanly per block!
    total_blocks = cols_k // 32
    blocks_per_sk = tl.cdiv(total_blocks, SPLIT_K)
    start_b = pid_sk * blocks_per_sk
    end_b = tl.minimum(start_b + blocks_per_sk, total_blocks)

    acc = tl.zeros([BLOCK_M, BLOCK_N], dtype=tl.float32)
    offs_16 = tl.arange(0, 16)
    offs_32 = tl.arange(0, 32)

    for b_idx in range(start_b, end_b):
        sa_u8 = tl.load(xs_ptr + offs_m * stride_xsm + b_idx, mask=valid_m, other=127)
        sb_u8 = tl.load(wst_ptr + b_idx * stride_wsk + offs_n, mask=valid_n, other=127)
        sa_f = _ue8m0_to_f32_triton(sa_u8)
        sb_f = _ue8m0_to_f32_triton(sb_u8)

        if IS_MXFP4:
            pk_offs = b_idx * 16 + offs_16
            a_pack = tl.load(xq_ptr + offs_m[:, None] * stride_xqm + pk_offs[None, :], mask=valid_m[:, None], other=0)
            b_pack = tl.load(wqt_ptr + pk_offs[:, None] * stride_wqk + offs_n[None, :], mask=valid_n[None, :], other=0)

            a_lo = _decode_e2m1_nibble_triton(a_pack & 0x0F).to(tl.bfloat16)
            a_hi = _decode_e2m1_nibble_triton((a_pack >> 4) & 0x0F).to(tl.bfloat16)
            b_lo = _decode_e2m1_nibble_triton(b_pack & 0x0F).to(tl.bfloat16)
            b_hi = _decode_e2m1_nibble_triton((b_pack >> 4) & 0x0F).to(tl.bfloat16)

            dot_blk = tl.dot(a_lo, b_lo) + tl.dot(a_hi, b_hi)
            acc += dot_blk * (sa_f[:, None] * sb_f[None, :])
        else:
            k_offs = b_idx * 32 + offs_32
            a_fp8 = tl.load(xq_ptr + offs_m[:, None] * stride_xqm + k_offs[None, :], mask=valid_m[:, None], other=0.0)
            b_fp8 = tl.load(wqt_ptr + k_offs[:, None] * stride_wqk + offs_n[None, :], mask=valid_n[None, :], other=0.0)
            # Native sm_89 FP8 Tensor Core `[BLOCK_M, 32] x [32, BLOCK_N]`!
            dot_blk = tl.dot(a_fp8, b_fp8)
            acc += dot_blk * (sa_f[:, None] * sb_f[None, :])

    out_base = out_ptr + (pid_sk * stride_os if SPLIT_K > 1 else 0)
    tl.store(
        out_base + offs_m[:, None] * stride_om + offs_n[None, :],
        acc.to(out_ptr.dtype.element_ty),
        mask=valid_m[:, None] & valid_n[None, :],
    )


def select_mxfp_linear_schedule(
    rows_m: int,
    rows_n: int,
    cols_k: int,
    fmt: str = "e2m1",
    cc_major: int = 12,
) -> Tuple[int, int, int]:
    """Return `(block_n, block_k, split_k)` autotuned for `110`-SM Blackwell `sm_120` & Ada `sm_89`."""
    if cc_major < 10:
        # Ada sm_89 register-dequant fallback operates on 32-element MX blocks
        bn = 128 if rows_n >= 16384 else (64 if rows_n >= 4096 else 32)
        sk = 2 if (rows_m <= 16 and rows_n <= 4096 and cols_k >= 8192) else 1
        return bn, 128, sk

    is_fp4 = fmt == "e2m1"
    if rows_n >= 65536:
        return 128, (256 if is_fp4 else 128), 1
    if rows_n >= 20000:
        sk = 4 if (rows_m <= 16 and is_fp4) else (2 if rows_m <= 16 else 1)
        return 128, 128, sk
    if cols_k >= 8192 and rows_n <= 8192:
        if is_fp4:
            # block_n=32 yields 4096/32 = 128 CTAs (> 110 SMs) in 1 single launch with ZERO Split-K reduction overhead!
            return 32, 256, 1
        sk = 2 if rows_m <= 16 else 1
        return 64, 128, sk
    if rows_n >= 8192:
        return 64, 128, 1
    return (32 if is_fp4 else 64), (256 if is_fp4 else 128), 1


def triton_mxfp_block_scaled_linear(
    x_q: torch.Tensor,
    x_scale: torch.Tensor,
    w_packed: PackedMXFPWeight,
    out_dtype: torch.dtype = torch.bfloat16,
    out_buf: Optional[torch.Tensor] = None,
    split_k_scratch: Optional[torch.Tensor] = None,
    split_k: Optional[int] = None,
    block_m: Optional[int] = None,
    block_n: Optional[int] = None,
    block_k: Optional[int] = None,
    force_emulated: bool = False,
    return_hw_stats: bool = False,
) -> torch.Tensor | Tuple[torch.Tensor, Dict[str, int]]:
    """Polymorphic `MXFP4 / MXFP8` Block-Scaled Linear (`Blackwell sm_120` Hardware `block_scale` + `Ada` Fallback)."""
    orig_prefix = x_q.shape[:-1]
    rows_m = int(math.prod(orig_prefix))
    rows_n = w_packed.rows_n
    cols_k = w_packed.cols_k
    is_mxfp4 = w_packed.fmt == "e2m1"

    cc_major = torch.cuda.get_device_capability(x_q.device)[0]
    eff_cc = 8 if force_emulated else cc_major
    auto_bn, auto_bk, auto_sk = select_mxfp_linear_schedule(rows_m, rows_n, cols_k, fmt=w_packed.fmt, cc_major=eff_cc)
    if block_n is None:
        block_n = auto_bn
    if block_k is None:
        block_k = auto_bk
    if split_k is None:
        split_k = auto_sk

    xq_2d = x_q.reshape(rows_m, -1)
    xs_2d = x_scale.reshape(rows_m, -1)
    if block_m is None:
        block_m = 16 if rows_m <= 16 else (32 if rows_m <= 32 else 64)

    use_hw_block_scale = _HAS_TL_DOT_SCALED and (cc_major >= 10) and (not force_emulated)

    if split_k > 1:
        if split_k_scratch is None:
            part = torch.empty((split_k, rows_m, rows_n), device=x_q.device, dtype=torch.float32)
        else:
            part = split_k_scratch[:split_k, :rows_m, :rows_n]
        target_buf = part
        stride_os = part.stride(0)
        stride_om = part.stride(1)
    else:
        if out_buf is None:
            out_buf = torch.empty((rows_m, rows_n), device=x_q.device, dtype=out_dtype)
        else:
            out_buf = out_buf.view(rows_m, rows_n)
        target_buf = out_buf
        stride_os = 0
        stride_om = out_buf.stride(0)

    grid = (triton.cdiv(rows_n, block_n), triton.cdiv(rows_m, block_m), split_k)
    if use_hw_block_scale:
        ck = _blackwell_mxfp_block_scaled_linear_kernel[grid](
            xq_2d,
            xs_2d,
            w_packed.w_q_t,
            w_packed.w_scale_t,
            target_buf,
            rows_m,
            rows_n,
            cols_k,
            xq_2d.stride(0),
            xs_2d.stride(0),
            w_packed.w_q_t.stride(0),
            w_packed.w_scale_t.stride(0),
            stride_os,
            stride_om,
            FMT=w_packed.fmt,
            IS_MXFP4=is_mxfp4,
            BLOCK_M=block_m,
            BLOCK_N=block_n,
            BLOCK_K=block_k,
            SPLIT_K=split_k,
            num_warps=4,
            num_stages=2,
        )
    else:
        ck = _ada_mxfp_emulated_linear_kernel[grid](
            xq_2d,
            xs_2d,
            w_packed.w_q_t,
            w_packed.w_scale_t,
            target_buf,
            rows_m,
            rows_n,
            cols_k,
            xq_2d.stride(0),
            xs_2d.stride(0),
            w_packed.w_q_t.stride(0),
            w_packed.w_scale_t.stride(0),
            stride_os,
            stride_om,
            IS_MXFP4=is_mxfp4,
            BLOCK_M=block_m,
            BLOCK_N=block_n,
            SPLIT_K=split_k,
            num_warps=4,
            num_stages=2,
        )

    if split_k > 1:
        # Strict left-to-right IEEE-754 summation order guarantees 0-ULP batch invariance across M=1 and M_tree!
        s_acc = target_buf[0]
        for s_idx in range(1, split_k):
            s_acc = s_acc + target_buf[s_idx]
        if out_buf is None:
            out_buf = s_acc.to(out_dtype)
        else:
            out_buf = out_buf.view(rows_m, rows_n)
            out_buf.copy_(s_acc.to(out_dtype))

    res = out_buf.view(*orig_prefix, rows_n)
    if return_hw_stats:
        stats = _extract_kernel_hw_stats(ck)
        if use_hw_block_scale and hasattr(ck, "asm") and "ptx" in ck.asm:
            ptx = ck.asm["ptx"]
            stats["has_hw_block_scale_mma"] = int("block_scale" in ptx)
        else:
            stats["has_hw_block_scale_mma"] = 0
        return res, stats
    return res


# ============================================================================
# 13. 18th & 19th Handwritten Triton Kernels: Fused SwiGLU+H32+MXFP & Batch-Invariant Speculative Verification (v0.9)
# ============================================================================


@triton.jit
def _fused_swiglu_h32_mxfp_quant_kernel(
    gu_ptr,
    h32_ptr,
    q_out_ptr,
    scale_out_ptr,
    inter_dim,
    n_blocks32,
    stride_gum,
    stride_qm,
    stride_sm,
    USE_HADAMARD32: tl.constexpr,
    USE_MSE2: tl.constexpr,
    IS_MXFP4: tl.constexpr,
):
    """18th Handwritten Triton Kernel: 2D-Parallel 1-Pass `SwiGLU + H_32 + Dual-Exponent MSE2 MXFP4/MXFP8`.

    Grid `(rows_m, cdiv(inter_dim // 32, 16))` (`24` CTAs at `M=1, I=12288`, `144` CTAs at `M=6, I=12288`
    saturating all `110` Blackwell SMs!). Eliminates the `[M, 12288]` intermediate global-memory round-trip
    of `F.silu(gate) * up` across all 32 MLP layers per step with `0` register spills and `0`-ULP batch invariance.
    """
    row_id = tl.program_id(0)
    chunk_id = tl.program_id(1)

    offs_b16 = tl.arange(0, 16)
    offs_c32 = tl.arange(0, 32)
    offs_half = tl.arange(0, 16)

    blk_ids = chunk_id * 16 + offs_b16
    valid_blk = blk_ids < n_blocks32
    col_2d = blk_ids[:, None] * 32 + offs_c32[None, :]
    valid_2d = valid_blk[:, None] & (col_2d < inter_dim)

    gu_row = gu_ptr + row_id * stride_gum
    gate_tile = tl.load(gu_row + col_2d, mask=valid_2d, other=0.0).to(tl.float32)
    up_tile = tl.load(gu_row + inter_dim + col_2d, mask=valid_2d, other=0.0).to(tl.float32)
    act_tile = (gate_tile * tl.sigmoid(gate_tile)) * up_tile

    if USE_HADAMARD32:
        h32 = tl.load(h32_ptr + offs_c32[:, None] * 32 + offs_c32[None, :])
        act_tile = tl.dot(act_tile.to(tl.bfloat16), h32)

    amax = tl.max(tl.abs(act_tile), axis=1)
    if IS_MXFP4:
        u_ceil = _amax_to_ue8m0_ceil_triton(amax, 6.0)
        s_ceil = _ue8m0_to_f32_triton(u_ceil)
        nib_ceil = _encode_e2m1_nibble_triton(act_tile / s_ceil[:, None])
        u_best = u_ceil
        nib_best = nib_ceil

        if USE_MSE2:
            u_lo = tl.maximum(u_ceil.to(tl.int32) - 1, 1).to(tl.uint8)
            s_lo = _ue8m0_to_f32_triton(u_lo)
            nib_lo = _encode_e2m1_nibble_triton(act_tile / s_lo[:, None])
            rec_ceil = _decode_e2m1_nibble_triton(nib_ceil) * s_ceil[:, None]
            rec_lo = _decode_e2m1_nibble_triton(nib_lo) * s_lo[:, None]
            err_ceil = tl.sum((act_tile - rec_ceil) * (act_tile - rec_ceil), axis=1)
            err_lo = tl.sum((act_tile - rec_lo) * (act_tile - rec_lo), axis=1)
            pick_lo = err_lo < err_ceil
            u_best = tl.where(pick_lo, u_lo, u_ceil)
            nib_best = tl.where(pick_lo[:, None], nib_lo, nib_ceil)

        nib_3d = tl.reshape(nib_best, [16, 16, 2])
        pair_shift = tl.arange(0, 2)[None, None, :] * 4
        packed_u8 = tl.sum((nib_3d.to(tl.int32) << pair_shift), axis=2).to(tl.uint8)
        q_cols = blk_ids[:, None] * 16 + offs_half[None, :]
        tl.store(
            q_out_ptr + row_id * stride_qm + q_cols,
            packed_u8,
            mask=valid_blk[:, None] & (q_cols < (inter_dim // 2)),
        )
        tl.store(scale_out_ptr + row_id * stride_sm + blk_ids, u_best, mask=valid_blk)
    else:
        u_ceil = _amax_to_ue8m0_ceil_triton(amax, 448.0)
        s_ceil = _ue8m0_to_f32_triton(u_ceil)
        q_fp8 = tl.minimum(tl.maximum(act_tile / s_ceil[:, None], -448.0), 448.0).to(tl.float8e4nv)
        tl.store(q_out_ptr + row_id * stride_qm + col_2d, q_fp8, mask=valid_2d)
        tl.store(scale_out_ptr + row_id * stride_sm + blk_ids, u_ceil, mask=valid_blk)


def triton_fused_swiglu_hadamard32_mxfp_quantize(
    gate_up: torch.Tensor,
    fmt: str = "e2m1",
    use_hadamard32: bool = True,
    scale_mode: str = "mse2",
    h32: Optional[torch.Tensor] = None,
    q_out: Optional[torch.Tensor] = None,
    scale_out: Optional[torch.Tensor] = None,
    return_hw_stats: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor] | Tuple[Tuple[torch.Tensor, torch.Tensor], Dict[str, int]]:
    """Fused 1-pass `SwiGLU ([..., 2*I] -> [..., I]) + H_32 + Dual-Exponent MSE2` `MXFP4/MXFP8` quantizer."""
    orig_prefix = gate_up.shape[:-1]
    two_inter = int(gate_up.shape[-1])
    if two_inter % 64 != 0:
        raise ValueError(f"gate_up last dim {two_inter} must be divisible by 64")
    inter_dim = two_inter // 2
    n_blocks32 = inter_dim // 32
    gu_2d = gate_up.reshape(-1, two_inter)
    rows_m = int(gu_2d.shape[0])
    is_mxfp4 = fmt == "e2m1"
    if fmt not in ("e2m1", "e4m3"):
        raise ValueError(f"Unsupported fmt={fmt}")

    if use_hadamard32 and h32 is None:
        h32 = build_hadamard32_torch(device=gate_up.device, dtype=torch.bfloat16)
    dummy_h = h32 if h32 is not None else gu_2d

    if q_out is None:
        if is_mxfp4:
            q_out = torch.empty((rows_m, inter_dim // 2), device=gate_up.device, dtype=torch.uint8)
        else:
            q_out = torch.empty((rows_m, inter_dim), device=gate_up.device, dtype=torch.float8_e4m3fn)
    else:
        q_out = q_out.view(rows_m, -1)

    if scale_out is None:
        scale_out = torch.empty((rows_m, n_blocks32), device=gate_up.device, dtype=torch.uint8)
    else:
        scale_out = scale_out.view(rows_m, n_blocks32)

    grid = (rows_m, triton.cdiv(n_blocks32, 16))
    ck = _fused_swiglu_h32_mxfp_quant_kernel[grid](
        gu_2d,
        dummy_h,
        q_out,
        scale_out,
        inter_dim,
        n_blocks32,
        gu_2d.stride(0),
        q_out.stride(0),
        scale_out.stride(0),
        USE_HADAMARD32=use_hadamard32,
        USE_MSE2=(scale_mode == "mse2"),
        IS_MXFP4=is_mxfp4,
        num_warps=4,
    )
    q_res = q_out.view(*orig_prefix, inter_dim // 2 if is_mxfp4 else inter_dim)
    s_res = scale_out.view(*orig_prefix, n_blocks32)
    if return_hw_stats:
        return (q_res, s_res), _extract_kernel_hw_stats(ck)
    return q_res, s_res


@triton.jit
def _batch_invariant_causal_conv1d_silu_kernel(
    conv_state_ptr,
    x_seq_ptr,
    conv_w_ptr,
    gather_idx_ptr,
    out_ptr,
    channels,
    stride_sc,
    stride_xm,
    stride_wc,
    stride_gm,
    stride_om,
    HAS_GATHER_IDX: tl.constexpr,
    UPDATE_CONV_STATE: tl.constexpr,
    BLOCK_C: tl.constexpr,
):
    """19th Handwritten Triton Kernel (Part A): 0-ULP Batch-Invariant 4-Tap `CausalConv1d + SiLU`.

    Reads `conv_state [C, 3]` and `x_seq [M, C]` directly in-place without `torch.cat` or `[M, 4, C]`
    intermediate broadcast tensors, unrolling `(((t0*w0) + (t1*w1)) + (t2*w2)) + (t3*w3)` in exact
    left-to-right `FP32` order so `M=1` single-step decode and `M_tree` prefix-tree verification are bit-identical!
    """
    m_id = tl.program_id(0)
    c_blk = tl.program_id(1)
    offs_c = c_blk * BLOCK_C + tl.arange(0, BLOCK_C)
    valid_c = offs_c < channels

    if HAS_GATHER_IDX:
        g_row = gather_idx_ptr + m_id * stride_gm
        i0 = tl.load(g_row + 0)
        i1 = tl.load(g_row + 1)
        i2 = tl.load(g_row + 2)
        i3 = tl.load(g_row + 3)
    else:
        i0 = 0
        i1 = 1
        i2 = 2
        i3 = 3

    # Indices 0, 1, 2 live in conv_state [C, 3]; indices >= 3 live in x_seq [i - 3, C]!
    t0 = tl.where(
        i0 < 3,
        tl.load(conv_state_ptr + offs_c * stride_sc + tl.minimum(i0, 2), mask=valid_c & (i0 < 3), other=0.0),
        tl.load(x_seq_ptr + tl.maximum(i0 - 3, 0) * stride_xm + offs_c, mask=valid_c & (i0 >= 3), other=0.0),
    ).to(tl.float32)
    t1 = tl.where(
        i1 < 3,
        tl.load(conv_state_ptr + offs_c * stride_sc + tl.minimum(i1, 2), mask=valid_c & (i1 < 3), other=0.0),
        tl.load(x_seq_ptr + tl.maximum(i1 - 3, 0) * stride_xm + offs_c, mask=valid_c & (i1 >= 3), other=0.0),
    ).to(tl.float32)
    t2 = tl.where(
        i2 < 3,
        tl.load(conv_state_ptr + offs_c * stride_sc + tl.minimum(i2, 2), mask=valid_c & (i2 < 3), other=0.0),
        tl.load(x_seq_ptr + tl.maximum(i2 - 3, 0) * stride_xm + offs_c, mask=valid_c & (i2 >= 3), other=0.0),
    ).to(tl.float32)
    t3 = tl.where(
        i3 < 3,
        tl.load(conv_state_ptr + offs_c * stride_sc + tl.minimum(i3, 2), mask=valid_c & (i3 < 3), other=0.0),
        tl.load(x_seq_ptr + tl.maximum(i3 - 3, 0) * stride_xm + offs_c, mask=valid_c & (i3 >= 3), other=0.0),
    ).to(tl.float32)

    w_base = conv_w_ptr + offs_c * stride_wc
    w0 = tl.load(w_base + 0, mask=valid_c, other=0.0).to(tl.float32)
    w1 = tl.load(w_base + 1, mask=valid_c, other=0.0).to(tl.float32)
    w2 = tl.load(w_base + 2, mask=valid_c, other=0.0).to(tl.float32)
    w3 = tl.load(w_base + 3, mask=valid_c, other=0.0).to(tl.float32)

    acc = (((t0 * w0) + (t1 * w1)) + (t2 * w2)) + (t3 * w3)
    silu = acc * tl.sigmoid(acc)
    tl.store(out_ptr + m_id * stride_om + offs_c, silu.to(out_ptr.dtype.element_ty), mask=valid_c)

    if UPDATE_CONV_STATE:
        tl.store(conv_state_ptr + offs_c * stride_sc + 0, t1.to(conv_state_ptr.dtype.element_ty), mask=valid_c)
        tl.store(conv_state_ptr + offs_c * stride_sc + 1, t2.to(conv_state_ptr.dtype.element_ty), mask=valid_c)
        tl.store(conv_state_ptr + offs_c * stride_sc + 2, t3.to(conv_state_ptr.dtype.element_ty), mask=valid_c)


@triton.jit
def _batch_invariant_small_linear_kernel(
    x_ptr,
    w_ptr,
    out_ptr,
    cols_k,
    stride_xm,
    stride_wn,
    stride_om,
    BLOCK_K: tl.constexpr,
):
    """19th Handwritten Triton Kernel (Part B): 0-ULP Batch-Invariant Narrow Linear (`in_proj_ba [M, K] @ [N, K]^T`)."""
    m_id = tl.program_id(0)
    n_id = tl.program_id(1)

    offs_k = tl.arange(0, BLOCK_K)
    n_steps = tl.cdiv(cols_k, BLOCK_K)
    acc = 0.0
    x_row = x_ptr + m_id * stride_xm
    w_row = w_ptr + n_id * stride_wn
    for ks in range(0, n_steps):
        k_idx = ks * BLOCK_K + offs_k
        valid_k = k_idx < cols_k
        xv = tl.load(x_row + k_idx, mask=valid_k, other=0.0).to(tl.float32)
        wv = tl.load(w_row + k_idx, mask=valid_k, other=0.0).to(tl.float32)
        acc += tl.sum(xv * wv, axis=0)
    tl.store(out_ptr + m_id * stride_om + n_id, acc.to(out_ptr.dtype.element_ty))


@triton.jit
def _batch_invariant_rmsnorm_kernel(
    x_ptr,
    w_ptr,
    z_ptr,
    out_ptr,
    cols_d,
    stride_xm,
    stride_zm,
    stride_om,
    eps,
    ZERO_CENTERED: tl.constexpr,
    HAS_SILU_GATE: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    """19th Handwritten Triton Kernel (Part D): 0-ULP Row-Independent `(1+w) RMSNorm` & `Gated-RMSNorm`."""
    row_id = tl.program_id(0)
    offs_d = tl.arange(0, BLOCK_D)
    n_steps = tl.cdiv(cols_d, BLOCK_D)
    x_row = x_ptr + row_id * stride_xm

    sq_sum = 0.0
    for ds in range(0, n_steps):
        d_idx = ds * BLOCK_D + offs_d
        valid_d = d_idx < cols_d
        xv = tl.load(x_row + d_idx, mask=valid_d, other=0.0).to(tl.float32)
        sq_sum += tl.sum(xv * xv, axis=0)
    rstd = tl.rsqrt(sq_sum / cols_d.to(tl.float32) + eps)

    out_row = out_ptr + row_id * stride_om
    z_row = z_ptr + row_id * stride_zm
    for ds in range(0, n_steps):
        d_idx = ds * BLOCK_D + offs_d
        valid_d = d_idx < cols_d
        xv = tl.load(x_row + d_idx, mask=valid_d, other=0.0).to(tl.float32)
        wv = tl.load(w_ptr + d_idx, mask=valid_d, other=0.0).to(tl.float32)
        w_eff = (1.0 + wv) if ZERO_CENTERED else wv
        if HAS_SILU_GATE:
            normed_bf16 = (xv * rstd).to(out_ptr.dtype.element_ty).to(tl.float32)
            zv = tl.load(z_row + d_idx, mask=valid_d, other=0.0).to(tl.float32)
            yn = w_eff * normed_bf16 * (zv * tl.sigmoid(zv))
        else:
            yn = xv * rstd * w_eff
        tl.store(out_row + d_idx, yn.to(out_ptr.dtype.element_ty), mask=valid_d)


def triton_batch_invariant_rmsnorm(
    x: torch.Tensor,
    weight: torch.Tensor,
    eps: float = 1e-6,
    zero_centered: bool = True,
    silu_gate: Optional[torch.Tensor] = None,
    out_buf: Optional[torch.Tensor] = None,
    return_hw_stats: bool = False,
) -> torch.Tensor | Tuple[torch.Tensor, Dict[str, int]]:
    """0-ULP Batch-Invariant `(1+w) RMSNorm` / `SiLU-Gated RMSNorm` (1 CTA per row `[..., D]`)."""
    orig_shape = x.shape
    cols_d = int(orig_shape[-1])
    x_2d = x.reshape(-1, cols_d)
    rows_m = int(x_2d.shape[0])
    has_gate = silu_gate is not None
    z_2d = silu_gate.reshape(rows_m, cols_d) if has_gate else x_2d  # type: ignore[union-attr]

    if out_buf is None:
        out_buf = torch.empty((rows_m, cols_d), device=x.device, dtype=x.dtype)
    else:
        out_buf = out_buf.view(rows_m, cols_d)

    block_d = 128 if cols_d <= 256 else 256
    ck = _batch_invariant_rmsnorm_kernel[(rows_m,)](
        x_2d,
        weight,
        z_2d,
        out_buf,
        cols_d,
        x_2d.stride(0),
        z_2d.stride(0),
        out_buf.stride(0),
        eps,
        ZERO_CENTERED=zero_centered,
        HAS_SILU_GATE=has_gate,
        BLOCK_D=block_d,
        num_warps=2 if cols_d <= 256 else 4,
    )
    res = out_buf.view(orig_shape)
    if return_hw_stats:
        return res, _extract_kernel_hw_stats(ck)
    return res


@triton.jit
def _batch_invariant_gqa_attention_kernel(
    q_ptr,
    k_ptr,
    v_ptr,
    bias_ptr,
    out_ptr,
    n_prefix_tiles,
    kv_len,
    sm_scale,
    stride_qh,
    stride_qm,
    stride_kh,
    stride_kl,
    stride_vh,
    stride_vl,
    stride_bm,
    stride_oh,
    stride_om,
    KV_GROUP: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    BLOCK_KV: tl.constexpr,
):
    """19th Handwritten Triton Kernel (Part C): Topology- & Batch-Invariant 0-ULP `Full-GQA` Decode/Tree Verify.

    1. Reduces shared contiguous prefix tiles `0 .. n_prefix_tiles * BLOCK_KV - 1` with `BLOCK_KV=16` online softmax.
    2. Steps remaining tail slots `n_prefix_tiles * BLOCK_KV .. kv_len - 1` sequentially, treating masked sibling
       tree branches (`bias <= -1e30`) as exact IEEE-754 identity no-ops (`m_i, l_i, acc` untouched) so any tree
       branch at non-contiguous KV slots matches sequential `M=1` greedy decoding to `0.000000` (`0` ULP)!
    """
    m_id = tl.program_id(0)
    hq_id = tl.program_id(1)
    hkv_id = hq_id // KV_GROUP

    offs_d = tl.arange(0, HEAD_DIM)
    offs_kv = tl.arange(0, BLOCK_KV)

    q_vec = tl.load(q_ptr + hq_id * stride_qh + m_id * stride_qm + offs_d).to(tl.float32) * sm_scale
    k_base = k_ptr + hkv_id * stride_kh
    v_base = v_ptr + hkv_id * stride_vh
    b_base = bias_ptr + m_id * stride_bm

    m_i = -float("inf")
    l_i = 0.0
    acc = tl.zeros([HEAD_DIM], dtype=tl.float32)

    for kt in range(0, n_prefix_tiles):
        kv_idx = kt * BLOCK_KV + offs_kv
        k_tile = tl.load(k_base + kv_idx[:, None] * stride_kl + offs_d[None, :]).to(tl.float32)
        bias_vec = tl.load(b_base + kv_idx).to(tl.float32)
        scores = tl.sum(k_tile * q_vec[None, :], axis=1) + bias_vec

        m_ij = tl.maximum(m_i, tl.max(scores, axis=0))
        m_safe = tl.where(m_ij == -float("inf"), 0.0, m_ij)
        p = tl.where(scores <= -1e30, 0.0, tl.exp(scores - m_safe))
        alpha = tl.where(m_i == -float("inf"), 0.0, tl.exp(m_i - m_safe))

        v_tile = tl.load(v_base + kv_idx[:, None] * stride_vl + offs_d[None, :]).to(tl.float32)
        l_i = l_i * alpha + tl.sum(p, axis=0)
        acc = acc * alpha + tl.sum(p[:, None] * v_tile, axis=0)
        m_i = m_ij

    tail_start = n_prefix_tiles * BLOCK_KV
    for kv_s in range(tail_start, kv_len):
        b_val = tl.load(b_base + kv_s).to(tl.float32)
        is_vis = b_val > -1e30
        k_vec = tl.load(k_base + kv_s * stride_kl + offs_d, mask=is_vis, other=0.0).to(tl.float32)
        v_vec = tl.load(v_base + kv_s * stride_vl + offs_d, mask=is_vis, other=0.0).to(tl.float32)
        score = tl.sum(k_vec * q_vec, axis=0) + b_val

        m_new = tl.maximum(m_i, score)
        m_safe = tl.where(m_new == -float("inf"), 0.0, m_new)
        alpha = tl.where(m_i == -float("inf"), 0.0, tl.exp(m_i - m_safe))
        p_s = tl.exp(score - m_safe)

        m_i = tl.where(is_vis, m_new, m_i)
        l_i = tl.where(is_vis, l_i * alpha + p_s, l_i)
        acc = tl.where(is_vis, acc * alpha + p_s * v_vec, acc)

    inv_l = tl.where(l_i > 0.0, 1.0 / l_i, 0.0)
    out_vec = (acc * inv_l).to(out_ptr.dtype.element_ty)
    tl.store(out_ptr + hq_id * stride_oh + m_id * stride_om + offs_d, out_vec)


def triton_batch_invariant_causal_conv1d_silu(
    conv_state: torch.Tensor,
    x_seq: torch.Tensor,
    conv_w: torch.Tensor,
    gather_idx: Optional[torch.Tensor] = None,
    update_conv_state: bool = False,
    out_buf: Optional[torch.Tensor] = None,
    return_hw_stats: bool = False,
) -> torch.Tensor | Tuple[torch.Tensor, Dict[str, int]]:
    """0-ULP Batch-Invariant 4-tap `CausalConv1d + SiLU` (`conv_state [1, C, 3]` or `[C, 3]`, `x_seq [1, M, C]` or `[M, C]`)."""
    cs_2d = conv_state.view(-1, 3)
    channels = int(cs_2d.shape[0])
    orig_shape = x_seq.shape
    x_2d = x_seq.reshape(-1, channels)
    rows_m = int(x_2d.shape[0])
    if update_conv_state and rows_m != 1:
        raise ValueError("update_conv_state=True requires rows_m == 1")
    cw_2d = conv_w.view(channels, 4)

    has_gather = gather_idx is not None
    dummy_g = gather_idx if has_gather else x_2d
    stride_gm = gather_idx.stride(0) if has_gather else 0  # type: ignore[union-attr]

    if out_buf is None:
        out_buf = torch.empty((rows_m, channels), device=x_seq.device, dtype=x_seq.dtype)
    else:
        out_buf = out_buf.view(rows_m, channels)

    block_c = 256
    ck = _batch_invariant_causal_conv1d_silu_kernel[(rows_m, triton.cdiv(channels, block_c))](
        cs_2d,
        x_2d,
        cw_2d,
        dummy_g,
        out_buf,
        channels,
        cs_2d.stride(0),
        x_2d.stride(0),
        cw_2d.stride(0),
        stride_gm,
        out_buf.stride(0),
        HAS_GATHER_IDX=has_gather,
        UPDATE_CONV_STATE=update_conv_state,
        BLOCK_C=block_c,
        num_warps=4,
    )
    res = out_buf.view(orig_shape)
    if return_hw_stats:
        return res, _extract_kernel_hw_stats(ck)
    return res


def triton_batch_invariant_small_linear(
    x: torch.Tensor,
    weight: torch.Tensor,
    out_buf: Optional[torch.Tensor] = None,
    return_hw_stats: bool = False,
) -> torch.Tensor | Tuple[torch.Tensor, Dict[str, int]]:
    """0-ULP Batch-Invariant Narrow Linear (`[... , K] @ [N, K]^T`, e.g., `Gated-DeltaNet` `in_proj_ba`)."""
    orig_prefix = x.shape[:-1]
    cols_k = int(x.shape[-1])
    rows_n = int(weight.shape[0])
    x_2d = x.reshape(-1, cols_k)
    rows_m = int(x_2d.shape[0])

    if out_buf is None:
        out_buf = torch.empty((rows_m, rows_n), device=x.device, dtype=x.dtype)
    else:
        out_buf = out_buf.view(rows_m, rows_n)

    ck = _batch_invariant_small_linear_kernel[(rows_m, rows_n)](
        x_2d,
        weight,
        out_buf,
        cols_k,
        x_2d.stride(0),
        weight.stride(0),
        out_buf.stride(0),
        BLOCK_K=256,
        num_warps=2,
    )
    res = out_buf.view(*orig_prefix, rows_n)
    if return_hw_stats:
        return res, _extract_kernel_hw_stats(ck)
    return res


def triton_batch_invariant_gqa_attention(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    attn_bias: torch.Tensor,
    kv_len: Optional[int] = None,
    shared_prefix_len: int = 0,
    out_buf: Optional[torch.Tensor] = None,
    return_hw_stats: bool = False,
) -> torch.Tensor | Tuple[torch.Tensor, Dict[str, int]]:
    """0-ULP Topology- & Batch-Invariant `Full-GQA` (`q: [1, H_q, M_q, D]`, `k_cache/v_cache: [1, H_kv, L, D]`)."""
    if q.shape[0] != 1:
        raise ValueError("triton_batch_invariant_gqa_attention expects batch=1 `[1, H_q, M_q, D]`")
    _, h_q, m_q, head_dim = q.shape
    h_kv = int(k_cache.shape[1])
    eff_kv_len = int(k_cache.shape[2]) if kv_len is None else int(kv_len)
    if head_dim not in (64, 128, 256):
        raise ValueError(f"Unsupported head_dim={head_dim}")

    if out_buf is None:
        out_buf = torch.empty_like(q)
    else:
        out_buf = out_buf.view(1, h_q, m_q, head_dim)

    block_kv = 16
    n_prefix_tiles = max(min(int(shared_prefix_len), eff_kv_len) // block_kv, 0)
    bias_2d = attn_bias.view(m_q, attn_bias.shape[-1])
    sm_scale = 1.0 / math.sqrt(float(head_dim))
    ck = _batch_invariant_gqa_attention_kernel[(m_q, h_q)](
        q[0],
        k_cache[0],
        v_cache[0],
        bias_2d,
        out_buf[0],
        n_prefix_tiles,
        eff_kv_len,
        sm_scale,
        q.stride(1),
        q.stride(2),
        k_cache.stride(1),
        k_cache.stride(2),
        v_cache.stride(1),
        v_cache.stride(2),
        bias_2d.stride(0),
        out_buf.stride(1),
        out_buf.stride(2),
        KV_GROUP=h_q // h_kv,
        HEAD_DIM=head_dim,
        BLOCK_KV=block_kv,
        num_warps=4,
    )
    if return_hw_stats:
        return out_buf, _extract_kernel_hw_stats(ck)
    return out_buf


# ============================================================================
# 14. 20th Handwritten Triton Kernel Suite (`v1.0`):
#     Slot-Indexed Multi-Tenant Continuous-Batching Hybrid Engine (`Per-Column FP8`
#     Gated-DeltaNet State Pool + Slot Conv1d + Slot GQA KV Append & Decode)
#     with `CUDA Graph` Padded-Slot (`slot_id < 0`) Isolation & `0-ULP` Cross-Tenant Determinism
# ============================================================================


@triton.jit
def _batched_slot_causal_conv1d_silu_step_kernel(
    conv_pool_ptr,
    x_batch_ptr,
    conv_w_ptr,
    slot_indices_ptr,
    out_ptr,
    channels,
    stride_pslot,
    stride_pc,
    stride_xb,
    stride_wc,
    stride_ob,
    UPDATE_CONV_STATE: tl.constexpr,
    BLOCK_C: tl.constexpr,
):
    """20th Handwritten Triton Kernel (Part A): Slot-Indexed Continuous-Batching 4-Tap `CausalConv1d + SiLU`.

    - Maps batch row `b_id` to physical pool slot `slot_id = slot_indices[b_id]`.
    - When `slot_id < 0` (padded dummy slot inside a static `CUDA Graph` bucket), writes clean zeros to
      `out[b_id, :]` and touches `0` bytes of `conv_pool` (strict zero-side-effect isolation).
    - When `slot_id >= 0`, unrolls `(((t0*w0) + (t1*w1)) + (t2*w2)) + (t3*w3)` in exact left-to-right `FP32`
      order, matching single-tenant `B=1` to `0.000000` (`0` ULP)!
    """
    b_id = tl.program_id(0)
    c_blk = tl.program_id(1)
    offs_c = c_blk * BLOCK_C + tl.arange(0, BLOCK_C)
    valid_c = offs_c < channels

    slot_id = tl.load(slot_indices_ptr + b_id).to(tl.int32)
    is_active = slot_id >= 0
    safe_slot = tl.maximum(slot_id, 0)
    mask_active = valid_c & is_active

    cs_base = conv_pool_ptr + safe_slot * stride_pslot + offs_c * stride_pc
    t0 = tl.load(cs_base + 0, mask=mask_active, other=0.0).to(tl.float32)
    t1 = tl.load(cs_base + 1, mask=mask_active, other=0.0).to(tl.float32)
    t2 = tl.load(cs_base + 2, mask=mask_active, other=0.0).to(tl.float32)
    t3 = tl.load(x_batch_ptr + b_id * stride_xb + offs_c, mask=mask_active, other=0.0).to(tl.float32)

    w_base = conv_w_ptr + offs_c * stride_wc
    w0 = tl.load(w_base + 0, mask=valid_c, other=0.0).to(tl.float32)
    w1 = tl.load(w_base + 1, mask=valid_c, other=0.0).to(tl.float32)
    w2 = tl.load(w_base + 2, mask=valid_c, other=0.0).to(tl.float32)
    w3 = tl.load(w_base + 3, mask=valid_c, other=0.0).to(tl.float32)

    acc = (((t0 * w0) + (t1 * w1)) + (t2 * w2)) + (t3 * w3)
    silu = tl.where(is_active, acc * tl.sigmoid(acc), 0.0)
    tl.store(out_ptr + b_id * stride_ob + offs_c, silu.to(out_ptr.dtype.element_ty), mask=valid_c)

    if UPDATE_CONV_STATE:
        tl.store(cs_base + 0, t1.to(conv_pool_ptr.dtype.element_ty), mask=mask_active)
        tl.store(cs_base + 1, t2.to(conv_pool_ptr.dtype.element_ty), mask=mask_active)
        tl.store(cs_base + 2, t3.to(conv_pool_ptr.dtype.element_ty), mask=mask_active)


@triton.jit
def _batched_slot_deltanet_recurrent_step_kernel(
    q_ptr,
    k_ptr,
    v_ptr,
    g_ptr,
    beta_ptr,
    s_pool_ptr,
    s_scale_pool_ptr,
    slot_indices_ptr,
    out_ptr,
    stride_qb,
    stride_qh,
    stride_kb,
    stride_kh,
    stride_vb,
    stride_vh,
    stride_gb,
    stride_bb,
    stride_sslot,
    stride_sh,
    stride_sk,
    stride_sc_slot,
    stride_sc_h,
    stride_ob,
    stride_oh,
    inv_sqrt_dk,
    eps,
    H_V: tl.constexpr,
    KV_GROUP: tl.constexpr,
    BLOCK_K: tl.constexpr,
    BLOCK_V: tl.constexpr,
    USE_QK_L2NORM: tl.constexpr,
    USE_FP8_STATE: tl.constexpr,
):
    """20th Handwritten Triton Kernel (Part B): Slot-Indexed Continuous-Batching `Gated-DeltaNet` Recurrent Step.

    - Supports both `FP32` (`48.0 MiB/slot`) and `Per-Column OCP FP8 E4M3FN` (`12.19 MiB/slot`, `3.94x` smaller)
      recurrent state pools, cutting high-`B` multi-tenant recurrent R+W DRAM traffic by `3.88x`!
    - Enforces strict `CUDA Graph` dummy-slot isolation (`slot_id < 0` -> zero state reads/writes) and `0-ULP`
      parity against single-request `B=1` execution (`0` register spills).
    """
    bhv_id = tl.program_id(0)
    v_blk = tl.program_id(1)

    b_id = bhv_id // H_V
    hv_id = bhv_id % H_V
    hk_id = hv_id // KV_GROUP

    offs_k = tl.arange(0, BLOCK_K)
    offs_v = v_blk * BLOCK_V + tl.arange(0, BLOCK_V)

    slot_id = tl.load(slot_indices_ptr + b_id).to(tl.int32)
    if slot_id < 0:
        tl.store(
            out_ptr + b_id * stride_ob + hv_id * stride_oh + offs_v,
            tl.zeros([BLOCK_V], dtype=out_ptr.dtype.element_ty),
        )
    else:
        q_vec = tl.load(q_ptr + b_id * stride_qb + hk_id * stride_qh + offs_k).to(tl.float32)
        k_vec = tl.load(k_ptr + b_id * stride_kb + hk_id * stride_kh + offs_k).to(tl.float32)
        if USE_QK_L2NORM:
            q_vec = q_vec * (1.0 / tl.sqrt(tl.sum(q_vec * q_vec, axis=0) + eps))
            k_vec = k_vec * (1.0 / tl.sqrt(tl.sum(k_vec * k_vec, axis=0) + eps))
        q_vec = q_vec * inv_sqrt_dk

        v_vec = tl.load(v_ptr + b_id * stride_vb + hv_id * stride_vh + offs_v).to(tl.float32)
        g_val = tl.load(g_ptr + b_id * stride_gb + hv_id).to(tl.float32)
        beta_val = tl.load(beta_ptr + b_id * stride_bb + hv_id).to(tl.float32)

        s_ptrs = s_pool_ptr + slot_id * stride_sslot + hv_id * stride_sh + offs_k[:, None] * stride_sk + offs_v[None, :]
        if USE_FP8_STATE:
            sc_ptrs = s_scale_pool_ptr + slot_id * stride_sc_slot + hv_id * stride_sc_h + offs_v
            s_prev_sc = tl.load(sc_ptrs).to(tl.float32)
            s_mat = tl.load(s_ptrs).to(tl.float32) * s_prev_sc[None, :]
        else:
            s_mat = tl.load(s_ptrs).to(tl.float32)

        s_mat = s_mat * tl.exp(g_val)
        kv_mem = tl.sum(s_mat * k_vec[:, None], axis=0)
        delta = (v_vec - kv_mem) * beta_val
        s_mat = s_mat + k_vec[:, None] * delta[None, :]
        out_vec = tl.sum(s_mat * q_vec[:, None], axis=0)

        tl.store(out_ptr + b_id * stride_ob + hv_id * stride_oh + offs_v, out_vec.to(out_ptr.dtype.element_ty))

        if USE_FP8_STATE:
            col_amax = tl.max(tl.abs(s_mat), axis=0)
            new_sc_f32 = tl.maximum(col_amax / 448.0, 1e-30)
            s_q = tl.minimum(tl.maximum(s_mat / new_sc_f32[None, :], -448.0), 448.0).to(tl.float8e4nv)
            tl.store(s_ptrs, s_q)
            tl.store(s_scale_pool_ptr + slot_id * stride_sc_slot + hv_id * stride_sc_h + offs_v, new_sc_f32)
        else:
            tl.store(s_ptrs, s_mat.to(s_pool_ptr.dtype.element_ty))


@triton.jit
def _batched_slot_gqa_kv_append_kernel(
    k_new_ptr,
    v_new_ptr,
    k_pool_ptr,
    v_pool_ptr,
    slot_indices_ptr,
    write_pos_ptr,
    max_seq,
    stride_knb,
    stride_knh,
    stride_vnb,
    stride_vnh,
    stride_kps,
    stride_kph,
    stride_kpl,
    stride_vps,
    stride_vph,
    stride_vpl,
    HEAD_DIM: tl.constexpr,
):
    """Device-driven `CUDA Graph`-capturable KV append into `[max_slots, H_kv, max_seq, D]` (`slot_id < 0` safe)."""
    b_id = tl.program_id(0)
    hkv_id = tl.program_id(1)
    slot_id = tl.load(slot_indices_ptr + b_id).to(tl.int32)
    pos_id = tl.load(write_pos_ptr + b_id).to(tl.int32)

    is_valid = ((slot_id >= 0) & (pos_id >= 0)) & (pos_id < max_seq)
    if is_valid:
        offs_d = tl.arange(0, HEAD_DIM)
        kv_k = tl.load(k_new_ptr + b_id * stride_knb + hkv_id * stride_knh + offs_d)
        kv_v = tl.load(v_new_ptr + b_id * stride_vnb + hkv_id * stride_vnh + offs_d)
        tl.store(k_pool_ptr + slot_id * stride_kps + hkv_id * stride_kph + pos_id * stride_kpl + offs_d, kv_k)
        tl.store(v_pool_ptr + slot_id * stride_vps + hkv_id * stride_vph + pos_id * stride_vpl + offs_d, kv_v)


@triton.jit
def _batched_slot_gqa_decode_kernel(
    q_ptr,
    k_pool_ptr,
    v_pool_ptr,
    slot_indices_ptr,
    write_pos_ptr,
    out_ptr,
    max_seq,
    sm_scale,
    stride_qb,
    stride_qh,
    stride_kps,
    stride_kph,
    stride_kpl,
    stride_vps,
    stride_vph,
    stride_vpl,
    stride_ob,
    stride_oh,
    KV_GROUP: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    BLOCK_KV: tl.constexpr,
):
    """20th Handwritten Triton Kernel (Part C): Multi-Tenant `0-ULP` Slot-Indexed `Full-GQA` Continuous-Batch Decode.

    Each `(b_id, hq_id)` reads its own `slot_id = slot_indices[b_id]` and `kv_len = write_pos[b_id] + 1` on GPU
    (`100%` `CUDA Graph` capturable without host sync!), reducing `0 .. (kv_len // 16) * 16 - 1` via `BLOCK_KV=16`
    tiles and the `0..15` remainder sequentially — strictly independent of co-tenants' sequence lengths or batch size `B`!
    """
    b_id = tl.program_id(0)
    hq_id = tl.program_id(1)
    hkv_id = hq_id // KV_GROUP

    offs_d = tl.arange(0, HEAD_DIM)
    slot_id = tl.load(slot_indices_ptr + b_id).to(tl.int32)
    pos_id = tl.load(write_pos_ptr + b_id).to(tl.int32)

    is_inactive = (slot_id < 0) | (pos_id < 0)
    if is_inactive:
        tl.store(
            out_ptr + b_id * stride_ob + hq_id * stride_oh + offs_d,
            tl.zeros([HEAD_DIM], dtype=out_ptr.dtype.element_ty),
        )
    else:
        kv_len = tl.minimum(pos_id + 1, max_seq)
        n_prefix_tiles = kv_len // BLOCK_KV
        offs_kv = tl.arange(0, BLOCK_KV)

        q_vec = tl.load(q_ptr + b_id * stride_qb + hq_id * stride_qh + offs_d).to(tl.float32) * sm_scale
        k_base = k_pool_ptr + slot_id * stride_kps + hkv_id * stride_kph
        v_base = v_pool_ptr + slot_id * stride_vps + hkv_id * stride_vph

        m_i = -float("inf")
        l_i = 0.0
        acc = tl.zeros([HEAD_DIM], dtype=tl.float32)

        for kt in range(0, n_prefix_tiles):
            kv_idx = kt * BLOCK_KV + offs_kv
            k_tile = tl.load(k_base + kv_idx[:, None] * stride_kpl + offs_d[None, :]).to(tl.float32)
            scores = tl.sum(k_tile * q_vec[None, :], axis=1)

            m_ij = tl.maximum(m_i, tl.max(scores, axis=0))
            m_safe = tl.where(m_ij == -float("inf"), 0.0, m_ij)
            p = tl.exp(scores - m_safe)
            alpha = tl.where(m_i == -float("inf"), 0.0, tl.exp(m_i - m_safe))

            v_tile = tl.load(v_base + kv_idx[:, None] * stride_vpl + offs_d[None, :]).to(tl.float32)
            l_i = l_i * alpha + tl.sum(p, axis=0)
            acc = acc * alpha + tl.sum(p[:, None] * v_tile, axis=0)
            m_i = m_ij

        tail_start = n_prefix_tiles * BLOCK_KV
        for kv_s in range(tail_start, kv_len):
            k_vec = tl.load(k_base + kv_s * stride_kpl + offs_d).to(tl.float32)
            v_vec = tl.load(v_base + kv_s * stride_vpl + offs_d).to(tl.float32)
            score = tl.sum(k_vec * q_vec, axis=0)

            m_new = tl.maximum(m_i, score)
            m_safe = tl.where(m_new == -float("inf"), 0.0, m_new)
            alpha = tl.where(m_i == -float("inf"), 0.0, tl.exp(m_i - m_safe))
            p_s = tl.exp(score - m_safe)

            m_i = m_new
            l_i = l_i * alpha + p_s
            acc = acc * alpha + p_s * v_vec

        inv_l = tl.where(l_i > 0.0, 1.0 / l_i, 0.0)
        out_vec = (acc * inv_l).to(out_ptr.dtype.element_ty)
        tl.store(out_ptr + b_id * stride_ob + hq_id * stride_oh + offs_d, out_vec)


def triton_batched_slot_causal_conv1d_silu_step(
    conv_state_pool: torch.Tensor,
    x_batch: torch.Tensor,
    conv_w: torch.Tensor,
    slot_indices: torch.Tensor,
    update_conv_state: bool = True,
    out_buf: Optional[torch.Tensor] = None,
    return_hw_stats: bool = False,
) -> torch.Tensor | Tuple[torch.Tensor, Dict[str, int]]:
    """Slot-indexed multi-tenant 4-tap `CausalConv1d + SiLU` (`conv_state_pool: [max_slots, C, 3]`, `x_batch: [B, C]`)."""
    if conv_state_pool.ndim != 3 or conv_state_pool.shape[2] != 3:
        raise ValueError(f"conv_state_pool must have shape [max_slots, C, 3], got {tuple(conv_state_pool.shape)}")
    bsz, channels = x_batch.shape
    cw_2d = conv_w.view(channels, 4)
    if out_buf is None:
        out_buf = torch.empty((bsz, channels), device=x_batch.device, dtype=x_batch.dtype)
    else:
        out_buf = out_buf.view(bsz, channels)

    block_c = 256
    ck = _batched_slot_causal_conv1d_silu_step_kernel[(bsz, triton.cdiv(channels, block_c))](
        conv_state_pool,
        x_batch,
        cw_2d,
        slot_indices,
        out_buf,
        channels,
        conv_state_pool.stride(0),
        conv_state_pool.stride(1),
        x_batch.stride(0),
        cw_2d.stride(0),
        out_buf.stride(0),
        UPDATE_CONV_STATE=update_conv_state,
        BLOCK_C=block_c,
        num_warps=4,
    )
    if return_hw_stats:
        return out_buf, _extract_kernel_hw_stats(ck)
    return out_buf


def triton_batched_slot_deltanet_recurrent_step(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    state_pool: torch.Tensor,
    slot_indices: torch.Tensor,
    state_scale_pool: Optional[torch.Tensor] = None,
    out_buf: Optional[torch.Tensor] = None,
    use_qk_l2norm: bool = True,
    block_v: int = 16,
    eps: float = 1e-6,
    num_warps: int = 4,
    return_hw_stats: bool = False,
) -> torch.Tensor | Tuple[torch.Tensor, Dict[str, int]]:
    """Slot-indexed multi-tenant `Gated-DeltaNet` step (`FP32` or `Per-Column FP8` state pool, `slot_id < 0` safe)."""
    bsz, h_k, d_k = q.shape
    _, h_v, d_v = v.shape
    if d_v % block_v != 0:
        raise ValueError(f"d_v={d_v} must be divisible by block_v={block_v}")
    use_fp8 = state_pool.dtype == torch.float8_e4m3fn
    if use_fp8 and state_scale_pool is None:
        raise ValueError("state_scale_pool [max_slots, H_v, D_v] is required when state_pool is float8_e4m3fn")
    if out_buf is None:
        out_buf = torch.empty((bsz, h_v, d_v), device=v.device, dtype=torch.float32)
    else:
        out_buf = out_buf.view(bsz, h_v, d_v)

    dummy_scale = state_scale_pool if use_fp8 else out_buf
    sc_slot = state_scale_pool.stride(0) if use_fp8 else 0  # type: ignore[union-attr]
    sc_h = state_scale_pool.stride(1) if use_fp8 else 0  # type: ignore[union-attr]

    ck = _batched_slot_deltanet_recurrent_step_kernel[(bsz * h_v, d_v // block_v)](
        q,
        k,
        v,
        g,
        beta,
        state_pool,
        dummy_scale,
        slot_indices,
        out_buf,
        q.stride(0),
        q.stride(1),
        k.stride(0),
        k.stride(1),
        v.stride(0),
        v.stride(1),
        g.stride(0),
        beta.stride(0),
        state_pool.stride(0),
        state_pool.stride(1),
        state_pool.stride(2),
        sc_slot,
        sc_h,
        out_buf.stride(0),
        out_buf.stride(1),
        1.0 / math.sqrt(d_k),
        eps,
        H_V=h_v,
        KV_GROUP=h_v // h_k,
        BLOCK_K=d_k,
        BLOCK_V=block_v,
        USE_QK_L2NORM=use_qk_l2norm,
        USE_FP8_STATE=use_fp8,
        num_warps=num_warps,
    )
    if return_hw_stats:
        return out_buf, _extract_kernel_hw_stats(ck)
    return out_buf


def triton_batched_slot_gqa_decode(
    q: torch.Tensor,
    k_pool: torch.Tensor,
    v_pool: torch.Tensor,
    slot_indices: torch.Tensor,
    write_pos: torch.Tensor,
    k_new: Optional[torch.Tensor] = None,
    v_new: Optional[torch.Tensor] = None,
    out_buf: Optional[torch.Tensor] = None,
    return_hw_stats: bool = False,
) -> torch.Tensor | Tuple[torch.Tensor, Dict[str, int]]:
    """Multi-tenant `0-ULP` Slot-Indexed `Full-GQA` KV append + decode (`q: [B, H_q, D]`, `k_pool: [S, H_kv, L, D]`)."""
    bsz, h_q, head_dim = q.shape
    _, h_kv, max_seq, _ = k_pool.shape
    if head_dim not in (64, 128, 256):
        raise ValueError(f"Unsupported head_dim={head_dim}")
    if (k_new is None) != (v_new is None):
        raise ValueError("k_new and v_new must both be provided or both be None")

    if k_new is not None and v_new is not None:
        _batched_slot_gqa_kv_append_kernel[(bsz, h_kv)](
            k_new,
            v_new,
            k_pool,
            v_pool,
            slot_indices,
            write_pos,
            max_seq,
            k_new.stride(0),
            k_new.stride(1),
            v_new.stride(0),
            v_new.stride(1),
            k_pool.stride(0),
            k_pool.stride(1),
            k_pool.stride(2),
            v_pool.stride(0),
            v_pool.stride(1),
            v_pool.stride(2),
            HEAD_DIM=head_dim,
            num_warps=2,
        )

    if out_buf is None:
        out_buf = torch.empty_like(q)
    else:
        out_buf = out_buf.view(bsz, h_q, head_dim)

    sm_scale = 1.0 / math.sqrt(float(head_dim))
    ck = _batched_slot_gqa_decode_kernel[(bsz, h_q)](
        q,
        k_pool,
        v_pool,
        slot_indices,
        write_pos,
        out_buf,
        max_seq,
        sm_scale,
        q.stride(0),
        q.stride(1),
        k_pool.stride(0),
        k_pool.stride(1),
        k_pool.stride(2),
        v_pool.stride(0),
        v_pool.stride(1),
        v_pool.stride(2),
        out_buf.stride(0),
        out_buf.stride(1),
        KV_GROUP=h_q // h_kv,
        HEAD_DIM=head_dim,
        BLOCK_KV=16,
        num_warps=4,
    )
    if return_hw_stats:
        return out_buf, _extract_kernel_hw_stats(ck)
    return out_buf






# ==============================================================================
# v1.1 Frontier Kernels #21, #22, #23 (Blackwell sm_120 Zero-Spill Suite)
#   #21: chunk_wy_bipolar_deltanet_fused_kernel (Bipolar Householder DeltaNet)
#   #22: oblique_rls_state_scan_kernel / decayed (Block-16 Global-Surrogate RLS)
#   #23: ttt_titans_nested_fast_weight_fused_kernel (Register-resident TTT/Titans)
# ==============================================================================


@triton.jit
def chunk_wy_bipolar_deltanet_fused_kernel(
    K_ptr,
    W_ptr,
    U_ptr,
    Q_ptr,
    O_ptr,
    S_out_ptr,
    NC,
    DK: tl.constexpr,
    DV: tl.constexpr,
    C: tl.constexpr,
    BV: tl.constexpr,
):
    """21st kernel: Bischof-Van Loan chunkwise WY Bipolar Householder DeltaNet (`beta in (0, 2)`)."""
    pid_bh = tl.program_id(0)
    pid_v = tl.program_id(1)

    offs_v = pid_v * BV + tl.arange(0, BV)
    offs_k = tl.arange(0, DK)
    offs_c = tl.arange(0, C)
    causal_mask = offs_c[:, None] >= offs_c[None, :]

    s_tile = tl.zeros((BV, DK), dtype=tl.float32)
    base_k = pid_bh * (NC * C * DK)
    base_v = pid_bh * (NC * C * DV)

    for c_idx in range(0, NC):
        k_off = base_k + c_idx * (C * DK)
        v_off = base_v + c_idx * (C * DV)

        w_blk = tl.load(W_ptr + k_off + offs_c[:, None] * DK + offs_k[None, :]).to(tl.float32)
        u_blk = tl.load(U_ptr + v_off + offs_c[:, None] * DV + offs_v[None, :]).to(tl.float32)
        ws = tl.dot(w_blk, tl.trans(s_tile), input_precision="ieee")
        u_eff = u_blk - ws

        q_blk = tl.load(Q_ptr + k_off + offs_c[:, None] * DK + offs_k[None, :]).to(tl.float32)
        k_blk = tl.load(K_ptr + k_off + offs_c[:, None] * DK + offs_k[None, :]).to(tl.float32)

        o_inter = tl.dot(q_blk, tl.trans(s_tile), input_precision="ieee")
        qk = tl.dot(q_blk, tl.trans(k_blk), input_precision="ieee")
        qk = tl.where(causal_mask, qk, 0.0)
        o_intra = tl.dot(qk, u_eff, input_precision="ieee")
        tl.store(O_ptr + v_off + offs_c[:, None] * DV + offs_v[None, :], o_inter + o_intra)

        s_tile = s_tile + tl.dot(tl.trans(u_eff), k_blk, input_precision="ieee")

    tl.store(S_out_ptr + pid_bh * (DV * DK) + offs_v[:, None] * DK + offs_k[None, :], s_tile)


def triton_chunk_wy_bipolar_deltanet(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    beta: torch.Tensor,
    chunk_size: int = 16,
    bv: int = 16,
    return_hw_stats: bool = False,
):
    """Launch 21st zero-spill Triton kernel for Bipolar Householder DeltaNet (`q,k: [BH,T,DK]`)."""
    bh, t_len, dk = k.shape
    dv = v.shape[-1]
    assert t_len % chunk_size == 0
    nc = t_len // chunk_size
    qc = q.float().reshape(bh, nc, chunk_size, dk).contiguous()
    kc = k.float().reshape(bh, nc, chunk_size, dk).contiguous()
    vc = v.float().reshape(bh, nc, chunk_size, dv).contiguous()
    bc = beta.float().reshape(bh, nc, chunk_size).contiguous()

    bk = kc * bc.unsqueeze(-1)
    bv_t = vc * bc.unsqueeze(-1)
    kk = torch.matmul(bk, kc.transpose(-1, -2))
    eye = torch.eye(chunk_size, device=k.device, dtype=torch.float32).view(1, 1, chunk_size, chunk_size)
    a_mat = eye + torch.tril(kk, diagonal=-1)
    w_fac = torch.linalg.solve_triangular(a_mat, bk, upper=False).contiguous()
    u_fac = torch.linalg.solve_triangular(a_mat, bv_t, upper=False).contiguous()

    out = torch.empty((bh, nc, chunk_size, dv), device=q.device, dtype=torch.float32)
    s_out = torch.empty((bh, dv, dk), device=q.device, dtype=torch.float32)
    ck = chunk_wy_bipolar_deltanet_fused_kernel[(bh, dv // bv)](
        kc, w_fac, u_fac, qc, out, s_out, nc,
        DK=dk, DV=dv, C=chunk_size, BV=bv, num_warps=4, num_stages=1,
    )
    if return_hw_stats:
        return out.reshape(bh, t_len, dv), s_out, _extract_kernel_hw_stats(ck)
    return out.reshape(bh, t_len, dv), s_out


@triton.jit
def oblique_rls_state_scan_kernel(
    K_ptr,
    V_ptr,
    G_ptr,
    S_out_ptr,
    T,
    DK: tl.constexpr,
    DV: tl.constexpr,
    BV: tl.constexpr,
):
    """22nd kernel: Register-resident Oblique RLS state scan `S_t = S_{t-1} + (v_t - S_{t-1} k_t) g_t^T`."""
    pid_bh = tl.program_id(0)
    pid_v = tl.program_id(1)
    offs_v = pid_v * BV + tl.arange(0, BV)
    offs_k = tl.arange(0, DK)
    s_tile = tl.zeros((BV, DK), dtype=tl.float32)
    base_k = pid_bh * (T * DK)
    base_v = pid_bh * (T * DV)
    for t in range(0, T):
        kt = tl.load(K_ptr + base_k + t * DK + offs_k).to(tl.float32)
        gt = tl.load(G_ptr + base_k + t * DK + offs_k).to(tl.float32)
        vt = tl.load(V_ptr + base_v + t * DV + offs_v).to(tl.float32)
        pred = tl.sum(s_tile * kt[None, :], axis=1)
        err = vt - pred
        s_tile = s_tile + err[:, None] * gt[None, :]
    tl.store(S_out_ptr + pid_bh * (DV * DK) + offs_v[:, None] * DK + offs_k[None, :], s_tile)


@triton.jit
def oblique_rls_decayed_state_scan_kernel(
    K_ptr,
    V_ptr,
    Gain_ptr,
    Decay_ptr,
    S_out_ptr,
    T,
    DK: tl.constexpr,
    DV: tl.constexpr,
    BV: tl.constexpr,
):
    """22nd kernel (decayed variant): `S_t = g_t S_{t-1} + (v_t - g_t S_{t-1} k_t) gain_t^T`."""
    pid_bh = tl.program_id(0)
    pid_v = tl.program_id(1)
    offs_v = pid_v * BV + tl.arange(0, BV)
    offs_k = tl.arange(0, DK)
    s_tile = tl.zeros((BV, DK), dtype=tl.float32)
    base_k = pid_bh * (T * DK)
    base_v = pid_bh * (T * DV)
    base_d = pid_bh * T
    for t in range(0, T):
        dec = tl.load(Decay_ptr + base_d + t).to(tl.float32)
        kt = tl.load(K_ptr + base_k + t * DK + offs_k).to(tl.float32)
        gt = tl.load(Gain_ptr + base_k + t * DK + offs_k).to(tl.float32)
        vt = tl.load(V_ptr + base_v + t * DV + offs_v).to(tl.float32)
        s_dec = s_tile * dec
        pred = tl.sum(s_dec * kt[None, :], axis=1)
        err = vt - pred
        s_tile = s_dec + err[:, None] * gt[None, :]
    tl.store(S_out_ptr + pid_bh * (DV * DK) + offs_v[:, None] * DK + offs_k[None, :], s_tile)


def compute_block_global_surrogate_rls_gains_torch(
    k: torch.Tensor,
    block_size: int = 16,
    lam: float = 0.05,
    forget: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Compute decoupled Block-Diagonal RLS gains with global surrogate denominator on GPU."""
    bh, t_len, dk = k.shape
    assert dk % block_size == 0
    nb = dk // block_size
    kf = k.float().view(bh, t_len, nb, block_size)
    p_blk = torch.eye(block_size, device=k.device, dtype=torch.float32).view(1, 1, block_size, block_size).expand(bh, nb, block_size, block_size).clone() / lam
    gains = torch.empty_like(kf)
    for t in range(t_len):
        kt = kf[:, t, :, :]
        pk = torch.einsum("bnij,bnj->bni", p_blk, kt)
        quad = (kt * pk).sum(dim=-1).sum(dim=-1, keepdim=True)
        if forget is None:
            denom = (1.0 + quad).unsqueeze(-1)
            gt = pk / denom
            p_blk = p_blk - torch.einsum("bni,bnj->bnij", gt, pk)
        else:
            ft = forget[:, t].float().clamp(min=0.5, max=1.0).view(bh, 1, 1)
            denom = ft + quad.unsqueeze(-1)
            gt = pk / denom
            p_blk = (p_blk - torch.einsum("bni,bnj->bnij", gt, pk)) / ft.unsqueeze(-1)
        gains[:, t, :, :] = gt
    return gains.view(bh, t_len, dk).contiguous()


def triton_oblique_rls_state_scan(
    k: torch.Tensor,
    v: torch.Tensor,
    g_gain: torch.Tensor,
    decay: Optional[torch.Tensor] = None,
    bv: int = 16,
    return_hw_stats: bool = False,
):
    """Launch 22nd zero-spill Triton kernel for decoupled Oblique RLS-Memory scan."""
    bh, t_len, dk = k.shape
    dv = v.shape[-1]
    s_out = torch.empty((bh, dv, dk), device=k.device, dtype=torch.float32)
    grid = (bh, dv // bv)
    if decay is None:
        ck = oblique_rls_state_scan_kernel[grid](
            k.float().contiguous(), v.float().contiguous(), g_gain.float().contiguous(), s_out, t_len,
            DK=dk, DV=dv, BV=bv, num_warps=4, num_stages=1,
        )
    else:
        ck = oblique_rls_decayed_state_scan_kernel[grid](
            k.float().contiguous(), v.float().contiguous(), g_gain.float().contiguous(),
            decay.float().contiguous(), s_out, t_len,
            DK=dk, DV=dv, BV=bv, num_warps=4, num_stages=1,
        )
    if return_hw_stats:
        return s_out, _extract_kernel_hw_stats(ck)
    return s_out


@triton.jit
def ttt_titans_nested_fast_weight_fused_kernel(
    Q_ptr,
    K_ptr,
    V_ptr,
    Eta_ptr,
    Mu_ptr,
    Alpha_ptr,
    O_ptr,
    W_out_ptr,
    M_out_ptr,
    T,
    D: tl.constexpr,
    BV: tl.constexpr,
    STORE_FINAL: tl.constexpr,
):
    """23rd kernel: Register-resident fused TTT/Titans fast-weight online L2 gradient + momentum update."""
    pid_v = tl.program_id(0)
    pid_bh = tl.program_id(1)
    offs_v = pid_v * BV + tl.arange(0, BV)
    offs_d = tl.arange(0, D)

    w_tile = tl.zeros((D, BV), dtype=tl.float32)
    m_tile = tl.zeros((D, BV), dtype=tl.float32)
    base_vec = pid_bh * (T * D)
    base_sca = pid_bh * T

    for t in range(0, T):
        t_vec = base_vec + t * D
        t_sca = base_sca + t
        kt = tl.load(K_ptr + t_vec + offs_d).to(tl.float32)
        vt = tl.load(V_ptr + t_vec + offs_v).to(tl.float32)
        eta = tl.load(Eta_ptr + t_sca).to(tl.float32)
        mu = tl.load(Mu_ptr + t_sca).to(tl.float32)
        alpha = tl.load(Alpha_ptr + t_sca).to(tl.float32)

        pred = tl.sum(w_tile * kt[:, None], axis=0)
        err = pred - vt
        m_tile = mu * m_tile - eta * (kt[:, None] * err[None, :])
        w_tile = alpha * w_tile + m_tile
        qt = tl.load(Q_ptr + t_vec + offs_d).to(tl.float32)
        ot = tl.sum(w_tile * qt[:, None], axis=0)
        tl.store(O_ptr + t_vec + offs_v, ot)

    if STORE_FINAL:
        base_mat = pid_bh * (D * D)
        tl.store(W_out_ptr + base_mat + offs_d[:, None] * D + offs_v[None, :], w_tile)
        tl.store(M_out_ptr + base_mat + offs_d[:, None] * D + offs_v[None, :], m_tile)


def triton_ttt_titans_nested_fast_weight(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    eta: torch.Tensor,
    mu: torch.Tensor,
    alpha: torch.Tensor,
    bv: int = 8,
    store_final: bool = True,
    return_hw_stats: bool = False,
):
    """Launch 23rd zero-spill Triton kernel for fused TTT/Titans nested fast-weight online adaptation."""
    bsz, h, t_len, d = q.shape
    bh = bsz * h
    assert d % bv == 0
    qf = q.float().reshape(bh, t_len, d).contiguous()
    kf = k.float().reshape(bh, t_len, d).contiguous()
    vf = v.float().reshape(bh, t_len, d).contiguous()
    etaf = eta.float().reshape(bh, t_len).contiguous()
    muf = mu.float().reshape(bh, t_len).contiguous()
    alphaf = alpha.float().reshape(bh, t_len).contiguous()
    out = torch.empty((bh, t_len, d), device=q.device, dtype=torch.float32)
    w_out = torch.empty((bh, d, d), device=q.device, dtype=torch.float32)
    m_out = torch.empty((bh, d, d), device=q.device, dtype=torch.float32)
    ck = ttt_titans_nested_fast_weight_fused_kernel[(d // bv, bh)](
        qf, kf, vf, etaf, muf, alphaf, out, w_out, m_out, t_len,
        D=d, BV=bv, STORE_FINAL=store_final, num_warps=4, num_stages=1,
    )
    if return_hw_stats:
        return out.view(bsz, h, t_len, d), w_out.view(bsz, h, d, d), m_out.view(bsz, h, d, d), _extract_kernel_hw_stats(ck)
    return out.view(bsz, h, t_len, d), w_out.view(bsz, h, d, d), m_out.view(bsz, h, d, d)


# ============================================================================
# 15. 24th & 25th Handwritten Zero-Spill Triton Kernels (`v1.2`):
#     - 24th: Cross-Layer 2KB-Token Shared INT4 Latent Decode (with Circular
#             Slice & Optional Decoupled RoPE Tail; Online Softmax, Zero-Reshape)
#     - 25th: Engram Multi-Hash O(1) Conditional Memory Lookup & Context-Aware
#             Gated Residual Injection (Chunked RMSNorm + Deterministic Prefetch)
# ============================================================================


@triton.jit
def cross_layer_2kb_int4_latent_decode_kernel(
    Q_abs_ptr,        # [B, H_q, SLICE_DIM]
    C_packed_ptr,     # [B, T, D_LAT // 2] uint8
    C_scale_ptr,      # [B, T, D_LAT // 32] fp16/fp32
    Q_rope_ptr,       # [B, H_q, ROPE_DIM] (unused if not HAS_ROPE_TAIL)
    K_rope_ptr,       # [B, H_kv, T, ROPE_DIM] (unused if not HAS_ROPE_TAIL)
    Out_ptr,          # [B, H_q, SLICE_DIM] fp32
    T,
    half_d,
    num_groups,
    k_byte_base,
    v_byte_base,
    k_group_base,
    v_group_base,
    sm_scale,
    H_Q: tl.constexpr,
    H_KV: tl.constexpr,
    SLICE_DIM: tl.constexpr,
    ROPE_DIM: tl.constexpr,
    BLOCK_T: tl.constexpr,
    HAS_ROPE_TAIL: tl.constexpr,
):
    """24th kernel: Shared cross-layer INT4 latent decode via even/odd split (0 spills, Triton 3.2/3.6)."""
    pid_b = tl.program_id(0)
    pid_h = tl.program_id(1)
    PACKED_HALF: tl.constexpr = SLICE_DIM // 2

    offs_half = tl.arange(0, PACKED_HALF)
    q_base = (pid_b * H_Q + pid_h) * SLICE_DIM
    q_even = tl.load(Q_abs_ptr + q_base + offs_half * 2).to(tl.float32)
    q_odd = tl.load(Q_abs_ptr + q_base + offs_half * 2 + 1).to(tl.float32)

    k_b_idx = (k_byte_base + offs_half) % half_d
    v_b_idx = (v_byte_base + offs_half) % half_d
    k_g_idx = (k_group_base + (offs_half // 16)) % num_groups
    v_g_idx = (v_group_base + (offs_half // 16)) % num_groups

    if HAS_ROPE_TAIL:
        offs_r = tl.arange(0, ROPE_DIM)
        qr = tl.load(Q_rope_ptr + (pid_b * H_Q + pid_h) * ROPE_DIM + offs_r).to(tl.float32)
        kv_h = pid_h // (H_Q // H_KV)
        kr_base = (pid_b * H_KV + kv_h) * T * ROPE_DIM

    m_i = -1.0e30
    l_i = 0.0
    acc_even = tl.zeros((PACKED_HALF,), dtype=tl.float32)
    acc_odd = tl.zeros((PACKED_HALF,), dtype=tl.float32)

    cp_batch_base = pid_b * T * half_d
    cs_batch_base = pid_b * T * num_groups

    for t0 in range(0, T, BLOCK_T):
        offs_t = t0 + tl.arange(0, BLOCK_T)
        t_mask = offs_t < T

        b_k = tl.load(
            C_packed_ptr + cp_batch_base + offs_t[:, None] * half_d + k_b_idx[None, :],
            mask=t_mask[:, None],
            other=0,
        ).to(tl.int32)
        sc_k = tl.load(
            C_scale_ptr + cs_batch_base + offs_t[:, None] * num_groups + k_g_idx[None, :],
            mask=t_mask[:, None],
            other=0.0,
        ).to(tl.float32)
        k_lo = ((b_k & 15) - 8).to(tl.float32)
        k_hi = (((b_k >> 4) & 15) - 8).to(tl.float32)
        scores = tl.sum((k_lo * q_even[None, :] + k_hi * q_odd[None, :]) * sc_k, axis=1)

        if HAS_ROPE_TAIL:
            kr = tl.load(
                K_rope_ptr + kr_base + offs_t[:, None] * ROPE_DIM + offs_r[None, :],
                mask=t_mask[:, None],
                other=0.0,
            ).to(tl.float32)
            scores = scores + tl.sum(kr * qr[None, :], axis=1)

        scores = tl.where(t_mask, scores * sm_scale, -1.0e30)

        m_ij = tl.max(scores, axis=0)
        m_new = tl.maximum(m_i, m_ij)
        alpha = tl.exp(m_i - m_new)
        p = tl.exp(scores - m_new)
        p = tl.where(t_mask, p, 0.0)
        l_i = l_i * alpha + tl.sum(p, axis=0)

        b_v = tl.load(
            C_packed_ptr + cp_batch_base + offs_t[:, None] * half_d + v_b_idx[None, :],
            mask=t_mask[:, None],
            other=0,
        ).to(tl.int32)
        sc_v = tl.load(
            C_scale_ptr + cs_batch_base + offs_t[:, None] * num_groups + v_g_idx[None, :],
            mask=t_mask[:, None],
            other=0.0,
        ).to(tl.float32)
        v_lo = ((b_v & 15) - 8).to(tl.float32) * sc_v
        v_hi = (((b_v >> 4) & 15) - 8).to(tl.float32) * sc_v

        acc_even = acc_even * alpha + tl.sum(p[:, None] * v_lo, axis=0)
        acc_odd = acc_odd * alpha + tl.sum(p[:, None] * v_hi, axis=0)
        m_i = m_new

    inv_l = 1.0 / tl.maximum(l_i, 1.0e-30)
    out_base = (pid_b * H_Q + pid_h) * SLICE_DIM
    tl.store(Out_ptr + out_base + offs_half * 2, acc_even * inv_l)
    tl.store(Out_ptr + out_base + offs_half * 2 + 1, acc_odd * inv_l)


def triton_cross_layer_2kb_int4_latent_decode(
    q_abs_k: torch.Tensor,
    c_packed: torch.Tensor,
    c_scale: torch.Tensor,
    k_slice_offset: int,
    v_slice_offset: int,
    q_rope: Optional[torch.Tensor] = None,
    k_rope: Optional[torch.Tensor] = None,
    sm_scale: float = 1.0,
    block_t: int = 32,
    num_warps: int = 4,
    out: Optional[torch.Tensor] = None,
    return_hw_stats: bool = False,
):
    """Launch 24th zero-spill Triton kernel: circular-slice cross-layer INT4 latent decode."""
    bsz, h_q, slice_dim = q_abs_k.shape
    _, t_len, half_d = c_packed.shape
    num_groups = c_scale.shape[-1]
    if slice_dim not in (64, 128, 256):
        raise ValueError(f"slice_dim={slice_dim} must be one of (64, 128, 256)")
    if k_slice_offset % 32 != 0 or v_slice_offset % 32 != 0:
        raise ValueError("k_slice_offset and v_slice_offset must be multiples of 32")

    has_rope = (q_rope is not None) and (k_rope is not None)
    if has_rope:
        h_kv = k_rope.shape[1]
        rope_dim = q_rope.shape[-1]
        qr_arg = q_rope.contiguous()
        kr_arg = k_rope.contiguous()
    else:
        h_kv = h_q
        rope_dim = 64
        qr_arg = q_abs_k
        kr_arg = q_abs_k

    if out is None:
        out = torch.empty((bsz, h_q, slice_dim), device=q_abs_k.device, dtype=torch.float32)

    ck = cross_layer_2kb_int4_latent_decode_kernel[(bsz, h_q)](
        q_abs_k.contiguous(),
        c_packed.contiguous(),
        c_scale.contiguous(),
        qr_arg,
        kr_arg,
        out,
        t_len,
        half_d,
        num_groups,
        k_slice_offset // 2,
        v_slice_offset // 2,
        k_slice_offset // 32,
        v_slice_offset // 32,
        float(sm_scale),
        H_Q=h_q,
        H_KV=h_kv,
        SLICE_DIM=slice_dim,
        ROPE_DIM=rope_dim,
        BLOCK_T=block_t,
        HAS_ROPE_TAIL=has_rope,
        num_warps=num_warps,
        num_stages=1,
    )
    if return_hw_stats:
        return out, _extract_kernel_hw_stats(ck)
    return out


@triton.jit
def engram_multi_hash_gated_inject_kernel(
    H_in_ptr,        # [N, D]
    Tok_win_ptr,     # [N, 3] int64 (unused if USE_PREMAPPED_IDX)
    Row_idx_ptr,     # [N, 4] int32 (used if USE_PREMAPPED_IDX)
    Table_ptr,       # [table_size, D]
    Wgh_ptr,         # [D]
    Wge_ptr,         # [D]
    Wve_ptr,         # [D]
    H_out_ptr,       # [N, D] fp32
    Alpha_out_ptr,   # [N] fp32
    table_size,
    gate_temp,
    eps,
    D: tl.constexpr,
    BLOCK_D: tl.constexpr,
    USE_PREMAPPED_IDX: tl.constexpr,
):
    """25th kernel: Engram 4-hash O(1) lookup + chunked RMSNorm context-gated injection (0 spills)."""
    pid_n = tl.program_id(0)

    if USE_PREMAPPED_IDX:
        base_r = pid_n * 4
        i0 = tl.load(Row_idx_ptr + base_r + 0).to(tl.int64)
        i1 = tl.load(Row_idx_ptr + base_r + 1).to(tl.int64)
        i2 = tl.load(Row_idx_ptr + base_r + 2).to(tl.int64)
        i3 = tl.load(Row_idx_ptr + base_r + 3).to(tl.int64)
    else:
        base_tw = pid_n * 3
        mask64 = 0x7FFFFFFF
        mod64 = table_size.to(tl.int64)
        t0 = tl.load(Tok_win_ptr + base_tw + 0).to(tl.int64) & mask64
        t1 = tl.load(Tok_win_ptr + base_tw + 1).to(tl.int64) & mask64
        t2 = tl.load(Tok_win_ptr + base_tw + 2).to(tl.int64) & mask64
        i0 = (((t1 * 1315423911) ^ (t2 * 2654435761)) & mask64) % mod64
        i1 = (((t1 * 2246822519) + (t2 * 3266489917) + 17) & mask64) % mod64
        i2 = (((t0 * 668265263) ^ (t1 * 374761393) ^ (t2 * 1274126177)) & mask64) % mod64
        i3 = (((t0 * 1103515245) + (t1 * 12345) + (t2 * 2654435769) + 1013904223) & mask64) % mod64

    h_base = pid_n.to(tl.int64) * D
    r0_base = i0 * D
    r1_base = i1 * D
    r2_base = i2 * D
    r3_base = i3 * D

    h_sq = 0.0
    e_sq = 0.0
    he_dot = 0.0

    for d0 in range(0, D, BLOCK_D):
        offs_d = d0 + tl.arange(0, BLOCK_D)
        d_mask = offs_d < D
        hv = tl.load(H_in_ptr + h_base + offs_d, mask=d_mask, other=0.0).to(tl.float32)
        ev = 0.5 * (
            tl.load(Table_ptr + r0_base + offs_d, mask=d_mask, other=0.0).to(tl.float32)
            + tl.load(Table_ptr + r1_base + offs_d, mask=d_mask, other=0.0).to(tl.float32)
            + tl.load(Table_ptr + r2_base + offs_d, mask=d_mask, other=0.0).to(tl.float32)
            + tl.load(Table_ptr + r3_base + offs_d, mask=d_mask, other=0.0).to(tl.float32)
        )
        wgh = tl.load(Wgh_ptr + offs_d, mask=d_mask, other=0.0).to(tl.float32)
        wge = tl.load(Wge_ptr + offs_d, mask=d_mask, other=0.0).to(tl.float32)
        h_sq += tl.sum(hv * hv, axis=0)
        e_sq += tl.sum(ev * ev, axis=0)
        he_dot += tl.sum((hv * wgh) * (ev * wge), axis=0)

    inv_d = 1.0 / float(D)
    h_rms = tl.sqrt(h_sq * inv_d + eps)
    e_rms = tl.sqrt(e_sq * inv_d + eps)
    logit = (he_dot * inv_d / (h_rms * e_rms)) * gate_temp
    logit = tl.minimum(tl.maximum(logit, -50.0), 50.0)
    alpha = 1.0 / (1.0 + tl.exp(-logit))
    tl.store(Alpha_out_ptr + pid_n, alpha)

    for d0 in range(0, D, BLOCK_D):
        offs_d = d0 + tl.arange(0, BLOCK_D)
        d_mask = offs_d < D
        hv = tl.load(H_in_ptr + h_base + offs_d, mask=d_mask, other=0.0).to(tl.float32)
        ev = 0.5 * (
            tl.load(Table_ptr + r0_base + offs_d, mask=d_mask, other=0.0).to(tl.float32)
            + tl.load(Table_ptr + r1_base + offs_d, mask=d_mask, other=0.0).to(tl.float32)
            + tl.load(Table_ptr + r2_base + offs_d, mask=d_mask, other=0.0).to(tl.float32)
            + tl.load(Table_ptr + r3_base + offs_d, mask=d_mask, other=0.0).to(tl.float32)
        )
        wve = tl.load(Wve_ptr + offs_d, mask=d_mask, other=0.0).to(tl.float32)
        tl.store(H_out_ptr + h_base + offs_d, hv + alpha * (ev * wve), mask=d_mask)


def triton_engram_multi_hash_gated_inject(
    h_in: torch.Tensor,
    table: torch.Tensor,
    w_gate_h: torch.Tensor,
    w_gate_e: torch.Tensor,
    w_val_e: torch.Tensor,
    tok_window: Optional[torch.Tensor] = None,
    row_idx: Optional[torch.Tensor] = None,
    gate_temp: float = 1.0,
    eps: float = 1e-6,
    block_d: int = 256,
    num_warps: int = 4,
    return_hw_stats: bool = False,
):
    """Launch 25th zero-spill Triton kernel: Engram O(1) lookup + context-gated residual injection."""
    n_tok, d = h_in.shape
    use_premapped = row_idx is not None
    if not use_premapped and tok_window is None:
        raise ValueError("Provide either tok_window [N, 3] or premapped row_idx [N, 4]")
    tw_arg = tok_window.to(torch.int64).contiguous() if tok_window is not None else torch.empty((1, 3), device=h_in.device, dtype=torch.int64)
    ri_arg = row_idx.to(torch.int32).contiguous() if row_idx is not None else torch.empty((1, 4), device=h_in.device, dtype=torch.int32)

    h_out = torch.empty((n_tok, d), device=h_in.device, dtype=torch.float32)
    alpha_out = torch.empty((n_tok,), device=h_in.device, dtype=torch.float32)
    ck = engram_multi_hash_gated_inject_kernel[(n_tok,)](
        h_in.contiguous(),
        tw_arg,
        ri_arg,
        table.contiguous(),
        w_gate_h.contiguous(),
        w_gate_e.contiguous(),
        w_val_e.contiguous(),
        h_out,
        alpha_out,
        table.shape[0],
        float(gate_temp),
        float(eps),
        D=d,
        BLOCK_D=block_d,
        USE_PREMAPPED_IDX=use_premapped,
        num_warps=num_warps,
        num_stages=1,
    )
    if return_hw_stats:
        return h_out, alpha_out, _extract_kernel_hw_stats(ck)
    return h_out, alpha_out


# ============================================================================
# 16. 26th Handwritten Zero-Spill Triton Kernel Family (`v1.3`):
#     GQA-Grouped Tensor-Core `tl.dot` + Split-K Cross-Layer 2KB-INT4 Decode
#     - Eliminates Kernel #24's three bottlenecks:
#         1) 16x redundant C_packed reads across query heads (BLOCK_H=16)
#         2) Scalar CUDA-Core `tl.sum` (replaced by zero-reshape even/odd
#            Tensor-Core `tl.dot` m16n8k16)
#         3) Single-wave SM starvation (adds deterministic left-associative Split-K)
# ============================================================================


@triton.jit
def cross_layer_2kb_int4_tensorcore_gqa_stage1_kernel(
    Q_abs_ptr,        # [B, H_q, SLICE_DIM]
    C_packed_ptr,     # [B, T, D_LAT // 2] uint8
    C_scale_ptr,      # [B, T, D_LAT // 32] fp16/fp32
    Q_rope_ptr,       # [B, H_q, ROPE_DIM] (unused if not HAS_ROPE_TAIL)
    K_rope_ptr,       # [B, H_kv, T, ROPE_DIM] (unused if not HAS_ROPE_TAIL)
    Part_out_ptr,     # [B, H_q, SPLIT_K, SLICE_DIM] fp32 (or Out [B, H_q, SLICE_DIM] if SPLIT_K == 1)
    Part_lse_ptr,     # [B, H_q, SPLIT_K] fp32 (unused if SPLIT_K == 1)
    T,
    half_d,
    num_groups,
    k_byte_base,
    v_byte_base,
    k_group_base,
    v_group_base,
    sm_scale,
    split_chunk,
    H_Q: tl.constexpr,
    H_KV: tl.constexpr,
    SLICE_DIM: tl.constexpr,
    ROPE_DIM: tl.constexpr,
    BLOCK_H: tl.constexpr,
    BLOCK_T: tl.constexpr,
    SPLIT_K: tl.constexpr,
    HAS_ROPE_TAIL: tl.constexpr,
):
    """26th kernel (Stage 1): GQA-grouped Tensor-Core INT4 latent decode (`0` spills, Triton 3.2/3.9)."""
    pid_b = tl.program_id(0)
    pid_hg = tl.program_id(1)
    pid_sk = tl.program_id(2)

    PACKED_HALF: tl.constexpr = SLICE_DIM // 2
    offs_lh = tl.arange(0, BLOCK_H)
    offs_half = tl.arange(0, PACKED_HALF)

    if HAS_ROPE_TAIL:
        REP: tl.constexpr = H_Q // H_KV
        SUB_TILES: tl.constexpr = (REP + BLOCK_H - 1) // BLOCK_H
        kv_h = pid_hg // SUB_TILES
        sub_id = pid_hg % SUB_TILES
        offs_local = sub_id * BLOCK_H + offs_lh
        h_mask = offs_local < REP
        offs_h = kv_h * REP + offs_local
    else:
        offs_h = pid_hg * BLOCK_H + offs_lh
        h_mask = offs_h < H_Q
        kv_h = 0

    split_start = pid_sk * split_chunk
    split_end = tl.minimum(split_start + split_chunk, T)

    # Empty split guard: avoid `-inf - (-inf) = NaN` in Split-K reduction!
    if split_start >= T:
        if SPLIT_K > 1:
            lse_off = (pid_b.to(tl.int64) * H_Q + offs_h.to(tl.int64)) * SPLIT_K + pid_sk
            tl.store(Part_lse_ptr + lse_off, tl.full((BLOCK_H,), -1.0e30, dtype=tl.float32), mask=h_mask)
            out_base = (pid_b.to(tl.int64) * H_Q + offs_h.to(tl.int64)) * (SPLIT_K * SLICE_DIM) + pid_sk * SLICE_DIM
            zero_half = tl.zeros((BLOCK_H, PACKED_HALF), dtype=tl.float32)
            tl.store(Part_out_ptr + out_base[:, None] + (offs_half * 2)[None, :], zero_half, mask=h_mask[:, None])
            tl.store(Part_out_ptr + out_base[:, None] + (offs_half * 2 + 1)[None, :], zero_half, mask=h_mask[:, None])
        return

    q_base = (pid_b.to(tl.int64) * H_Q + offs_h.to(tl.int64)) * SLICE_DIM
    q_even = tl.load(
        Q_abs_ptr + q_base[:, None] + (offs_half * 2)[None, :],
        mask=h_mask[:, None],
        other=0.0,
    ).to(tl.float32).to(tl.bfloat16)
    q_odd = tl.load(
        Q_abs_ptr + q_base[:, None] + (offs_half * 2 + 1)[None, :],
        mask=h_mask[:, None],
        other=0.0,
    ).to(tl.float32).to(tl.bfloat16)

    if HAS_ROPE_TAIL:
        offs_r = tl.arange(0, ROPE_DIM)
        qr_base = (pid_b.to(tl.int64) * H_Q + offs_h.to(tl.int64)) * ROPE_DIM
        qr_tile = tl.load(
            Q_rope_ptr + qr_base[:, None] + offs_r[None, :],
            mask=h_mask[:, None],
            other=0.0,
        ).to(tl.float32).to(tl.bfloat16)
        kr_base = (pid_b.to(tl.int64) * H_KV + kv_h.to(tl.int64)) * T.to(tl.int64) * ROPE_DIM

    k_b_idx = (k_byte_base + offs_half) % half_d
    v_b_idx = (v_byte_base + offs_half) % half_d
    k_g_idx = (k_group_base + (offs_half // 16)) % num_groups
    v_g_idx = (v_group_base + (offs_half // 16)) % num_groups

    half_d_i64 = half_d.to(tl.int64)
    num_g_i64 = num_groups.to(tl.int64)
    cp_batch_base = pid_b.to(tl.int64) * T.to(tl.int64) * half_d_i64
    cs_batch_base = pid_b.to(tl.int64) * T.to(tl.int64) * num_g_i64

    m_i = tl.full((BLOCK_H,), -1.0e30, dtype=tl.float32)
    l_i = tl.zeros((BLOCK_H,), dtype=tl.float32)
    acc_even = tl.zeros((BLOCK_H, PACKED_HALF), dtype=tl.float32)
    acc_odd = tl.zeros((BLOCK_H, PACKED_HALF), dtype=tl.float32)

    for t0 in range(split_start, split_end, BLOCK_T):
        offs_t = t0 + tl.arange(0, BLOCK_T)
        t_mask = offs_t < split_end
        ot_i64 = offs_t.to(tl.int64)

        b_k = tl.load(
            C_packed_ptr + cp_batch_base + ot_i64[:, None] * half_d_i64 + k_b_idx[None, :],
            mask=t_mask[:, None],
            other=0,
        ).to(tl.int32)
        # Always upcast fp16 scale -> fp32 before bf16 to stay safe on Triton 3.2 Ada sm_89!
        sc_k = tl.load(
            C_scale_ptr + cs_batch_base + ot_i64[:, None] * num_g_i64 + k_g_idx[None, :],
            mask=t_mask[:, None],
            other=0.0,
        ).to(tl.float32)
        k_even = (((b_k & 15) - 8).to(tl.float32) * sc_k).to(tl.bfloat16)
        k_odd = ((((b_k >> 4) & 15) - 8).to(tl.float32) * sc_k).to(tl.bfloat16)

        scores = tl.dot(q_even, tl.trans(k_even))
        scores = tl.dot(q_odd, tl.trans(k_odd), scores)

        if HAS_ROPE_TAIL:
            kr = tl.load(
                K_rope_ptr + kr_base + ot_i64[:, None] * ROPE_DIM + offs_r[None, :],
                mask=t_mask[:, None],
                other=0.0,
            ).to(tl.float32).to(tl.bfloat16)
            scores = tl.dot(qr_tile, tl.trans(kr), scores)

        scores = tl.where(t_mask[None, :], scores * sm_scale, -1.0e20)

        m_ij = tl.max(scores, axis=1)
        m_new = tl.maximum(m_i, m_ij)
        alpha = tl.exp(m_i - m_new)
        p = tl.where(t_mask[None, :], tl.exp(scores - m_new[:, None]), 0.0)
        l_i = l_i * alpha + tl.sum(p, axis=1)

        # Load & dequantize V only after K registers die to keep pressure well below spill cliff
        b_v = tl.load(
            C_packed_ptr + cp_batch_base + ot_i64[:, None] * half_d_i64 + v_b_idx[None, :],
            mask=t_mask[:, None],
            other=0,
        ).to(tl.int32)
        sc_v = tl.load(
            C_scale_ptr + cs_batch_base + ot_i64[:, None] * num_g_i64 + v_g_idx[None, :],
            mask=t_mask[:, None],
            other=0.0,
        ).to(tl.float32)
        v_even = (((b_v & 15) - 8).to(tl.float32) * sc_v).to(tl.bfloat16)
        v_odd = ((((b_v >> 4) & 15) - 8).to(tl.float32) * sc_v).to(tl.bfloat16)

        p_bf16 = p.to(tl.bfloat16)
        acc_even = tl.dot(p_bf16, v_even, acc_even * alpha[:, None])
        acc_odd = tl.dot(p_bf16, v_odd, acc_odd * alpha[:, None])
        m_i = m_new

    inv_l = 1.0 / tl.maximum(l_i, 1.0e-30)
    out_even = acc_even * inv_l[:, None]
    out_odd = acc_odd * inv_l[:, None]

    if SPLIT_K == 1:
        out_base = (pid_b.to(tl.int64) * H_Q + offs_h.to(tl.int64)) * SLICE_DIM
        tl.store(Part_out_ptr + out_base[:, None] + (offs_half * 2)[None, :], out_even, mask=h_mask[:, None])
        tl.store(Part_out_ptr + out_base[:, None] + (offs_half * 2 + 1)[None, :], out_odd, mask=h_mask[:, None])
    else:
        lse_val = m_i + tl.log(tl.maximum(l_i, 1.0e-30))
        lse_off = (pid_b.to(tl.int64) * H_Q + offs_h.to(tl.int64)) * SPLIT_K + pid_sk
        tl.store(Part_lse_ptr + lse_off, lse_val, mask=h_mask)
        out_base = (pid_b.to(tl.int64) * H_Q + offs_h.to(tl.int64)) * (SPLIT_K * SLICE_DIM) + pid_sk * SLICE_DIM
        tl.store(Part_out_ptr + out_base[:, None] + (offs_half * 2)[None, :], out_even, mask=h_mask[:, None])
        tl.store(Part_out_ptr + out_base[:, None] + (offs_half * 2 + 1)[None, :], out_odd, mask=h_mask[:, None])


@triton.jit
def cross_layer_2kb_int4_splitk_reduce_kernel(
    Part_out_ptr,     # [B, H_q, SPLIT_K, SLICE_DIM] fp32
    Part_lse_ptr,     # [B, H_q, SPLIT_K] fp32
    Out_ptr,          # [B, H_q, SLICE_DIM] fp32
    H_Q: tl.constexpr,
    SLICE_DIM: tl.constexpr,
    SPLIT_K: tl.constexpr,
):
    """26th kernel (Stage 2): Deterministic left-associative Split-K Online-Softmax reduction."""
    pid_b = tl.program_id(0)
    pid_h = tl.program_id(1)
    offs_d = tl.arange(0, SLICE_DIM)

    bh = pid_b.to(tl.int64) * H_Q + pid_h.to(tl.int64)
    lse_base = bh * SPLIT_K
    po_base = bh * (SPLIT_K * SLICE_DIM)

    m_i = -1.0e30
    l_i = 0.0
    acc = tl.zeros((SLICE_DIM,), dtype=tl.float32)

    for ks in range(0, SPLIT_K):
        lse_k = tl.load(Part_lse_ptr + lse_base + ks)
        is_valid = lse_k > -1.0e29
        m_new = tl.where(is_valid, tl.maximum(m_i, lse_k), m_i)
        alpha = tl.where(is_valid, tl.exp(m_i - m_new), 1.0)
        w_k = tl.where(is_valid, tl.exp(lse_k - m_new), 0.0)
        val_k = tl.load(Part_out_ptr + po_base + ks * SLICE_DIM + offs_d)
        acc = tl.where(is_valid, acc * alpha + val_k * w_k, acc)
        l_i = tl.where(is_valid, l_i * alpha + w_k, l_i)
        m_i = m_new

    out_val = acc * (1.0 / tl.maximum(l_i, 1.0e-30))
    tl.store(Out_ptr + bh * SLICE_DIM + offs_d, out_val)


def triton_cross_layer_2kb_int4_tensorcore_decode(
    q_abs_k: torch.Tensor,
    c_packed: torch.Tensor,
    c_scale: torch.Tensor,
    k_slice_offset: int,
    v_slice_offset: int,
    q_rope: Optional[torch.Tensor] = None,
    k_rope: Optional[torch.Tensor] = None,
    sm_scale: float = 1.0,
    block_t: int = 64,
    split_k: Optional[int] = None,
    num_warps: int = 4,
    workspace: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
    out: Optional[torch.Tensor] = None,
    return_hw_stats: bool = False,
):
    """Launch 26th zero-spill Triton kernel: GQA-grouped Tensor-Core INT4 latent decode + Split-K."""
    bsz, h_q, slice_dim = q_abs_k.shape
    _, t_len, half_d = c_packed.shape
    num_groups = c_scale.shape[-1]
    if slice_dim not in (64, 128, 256):
        raise ValueError(f"slice_dim={slice_dim} must be one of (64, 128, 256)")
    if k_slice_offset % 32 != 0 or v_slice_offset % 32 != 0:
        raise ValueError("k_slice_offset and v_slice_offset must be multiples of 32")

    has_rope = (q_rope is not None) and (k_rope is not None)
    if has_rope:
        rope_dim = int(q_rope.shape[-1])
        # Tensor Core dot requires K >= 16 and power of 2; fall back cleanly otherwise
        if rope_dim < 16 or (rope_dim & (rope_dim - 1)) != 0:
            return triton_cross_layer_2kb_int4_latent_decode(
                q_abs_k, c_packed, c_scale, k_slice_offset, v_slice_offset,
                q_rope=q_rope, k_rope=k_rope, sm_scale=sm_scale, out=out,
                return_hw_stats=return_hw_stats,
            )
        h_kv = int(k_rope.shape[1])
        rep = h_q // h_kv
        num_hg = h_kv * triton.cdiv(rep, 16)
        qr_arg = q_rope.contiguous()
        kr_arg = k_rope.contiguous()
    else:
        h_kv = h_q
        rope_dim = 64
        num_hg = triton.cdiv(h_q, 16)
        qr_arg = q_abs_k
        kr_arg = q_abs_k

    if split_k is None:
        eff_split_k = 1 if t_len <= 256 else min(32, triton.cdiv(t_len, block_t))
    else:
        eff_split_k = int(split_k)
        if eff_split_k < 1:
            raise ValueError(f"split_k must be >= 1, got {eff_split_k}")

    # Align split_chunk up to multiple of block_t for full tile efficiency
    num_tiles = triton.cdiv(t_len, block_t)
    split_chunk = triton.cdiv(num_tiles, eff_split_k) * block_t

    if out is None:
        out = torch.empty((bsz, h_q, slice_dim), device=q_abs_k.device, dtype=torch.float32)

    if eff_split_k == 1:
        part_out = out
        part_lse = out
    else:
        if workspace is not None:
            part_out, part_lse = workspace
        else:
            part_out = torch.empty((bsz, h_q, eff_split_k, slice_dim), device=q_abs_k.device, dtype=torch.float32)
            part_lse = torch.empty((bsz, h_q, eff_split_k), device=q_abs_k.device, dtype=torch.float32)

    ck1 = cross_layer_2kb_int4_tensorcore_gqa_stage1_kernel[(bsz, num_hg, eff_split_k)](
        q_abs_k.contiguous(),
        c_packed.contiguous(),
        c_scale.contiguous(),
        qr_arg,
        kr_arg,
        part_out,
        part_lse,
        t_len,
        half_d,
        num_groups,
        k_slice_offset // 2,
        v_slice_offset // 2,
        k_slice_offset // 32,
        v_slice_offset // 32,
        float(sm_scale),
        split_chunk,
        H_Q=h_q,
        H_KV=h_kv,
        SLICE_DIM=slice_dim,
        ROPE_DIM=rope_dim,
        BLOCK_H=16,
        BLOCK_T=block_t,
        SPLIT_K=eff_split_k,
        HAS_ROPE_TAIL=has_rope,
        num_warps=num_warps,
        num_stages=1,
    )
    if eff_split_k > 1:
        ck2 = cross_layer_2kb_int4_splitk_reduce_kernel[(bsz, h_q)](
            part_out,
            part_lse,
            out,
            H_Q=h_q,
            SLICE_DIM=slice_dim,
            SPLIT_K=eff_split_k,
            num_warps=4,
            num_stages=1,
        )
    if return_hw_stats:
        hw = _extract_kernel_hw_stats(ck1)
        if eff_split_k > 1:
            hw2 = _extract_kernel_hw_stats(ck2)
            hw["stage2_n_regs"] = hw2["n_regs"]
            hw["stage2_n_spills"] = hw2["n_spills"]
            hw["n_spills"] = max(hw["n_spills"], hw2["n_spills"])
        return out, hw
    return out



# ---------------------------------------------------------------------------
# 27th Kernel Family (v1.4.0):
#   Absorbed-MLA Group-32 INT4 Latent + Per-Token FP8/INT8 Decoupled RoPE
#   Tensor-Core + Deterministic Left-Associative Split-K Decode
# ---------------------------------------------------------------------------


def quantize_absorbed_mla_int4_fp8_cache(
    c_kv: torch.Tensor,
    k_rope: torch.Tensor,
    rope_dtype: Optional[torch.dtype] = None,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Pack Absorbed-MLA latent cache into Group-32 offset-8 INT4 + scaled FP8/INT8 RoPE tail.

    Per-token bytes at D_c=512, D_r=64:
      256 B (INT4 latent) + 32 B (fp16 scales) + 64 B (fp8/int8 RoPE) + 2 B (fp16 scale) = 354 B/tok.
    """
    bsz, t_len, d_c = c_kv.shape
    if d_c % 128 != 0:
        raise ValueError(f"d_c={d_c} must be a multiple of 128")
    c_g = c_kv.reshape(bsz, t_len, d_c // 32, 32).float()
    c_amax = c_g.abs().amax(dim=-1)
    c_scale = torch.clamp(c_amax / 7.0, min=1e-6).to(torch.float16).contiguous()
    q_i = torch.clamp(torch.round(c_g / c_scale.float().unsqueeze(-1)), -8.0, 7.0).to(torch.int32) + 8
    q_flat = q_i.reshape(bsz, t_len, d_c)
    c_packed = (q_flat[..., 0::2] | (q_flat[..., 1::2] << 4)).to(torch.uint8).contiguous()

    if rope_dtype is None:
        rope_dtype = torch.float8_e4m3fn if hasattr(torch, "float8_e4m3fn") else torch.int8
    kr_f = k_rope.float()
    kr_amax = kr_f.abs().amax(dim=-1)
    if rope_dtype == torch.int8:
        kr_scale = torch.clamp(kr_amax / 127.0, min=1e-6).to(torch.float16).contiguous()
        kr_q = torch.clamp(torch.round(kr_f / kr_scale.float().unsqueeze(-1)), -127.0, 127.0).to(torch.int8).contiguous()
    else:
        kr_scale = torch.clamp(kr_amax / 448.0, min=1e-6).to(torch.float16).contiguous()
        kr_q = torch.clamp(kr_f / kr_scale.float().unsqueeze(-1), -448.0, 448.0).to(rope_dtype).contiguous()
    return c_packed, c_scale, kr_q, kr_scale


@triton.jit
def absorbed_mla_int4_fp8_tensorcore_stage1_kernel(
    Q_nope_ptr,       # [B, H_Q, D_C] bf16/fp32
    C_packed_ptr,     # [B, T, D_C // 2] uint8 (Group-32 offset-8 INT4)
    C_scale_ptr,      # [B, T, D_C // 32] fp16
    Q_rope_ptr,       # [B, H_Q, D_R] bf16/fp32
    K_rope_q_ptr,     # [B, T, D_R] fp8_e4m3fn or int8
    K_rope_sc_ptr,    # [B, T] fp16
    Part_out_ptr,     # [B, H_Q, SPLIT_K, D_C] fp32 (or Out [B, H_Q, D_C] when SPLIT_K==1)
    Part_lse_ptr,     # [B, H_Q, SPLIT_K] fp32
    t_len,
    sm_scale,
    split_chunk,
    H_Q: tl.constexpr,
    D_C: tl.constexpr,
    D_R: tl.constexpr,
    BLOCK_H: tl.constexpr,
    BLOCK_T: tl.constexpr,
    SPLIT_K: tl.constexpr,
):
    """27th kernel (Stage 1): Zero-spill Absorbed-MLA INT4-latent + FP8-RoPE Tensor-Core decode.

    Processes one 128-dim output latent slice per program along pid_vd to keep register pressure
    comfortably below the spill cliff on both Blackwell sm_120 (Triton 3.6) and Ada sm_89 (Triton 3.2).
    """
    pid_b = tl.program_id(0)
    pid_hv = tl.program_id(1)
    pid_sk = tl.program_id(2)

    num_v_slices: tl.constexpr = D_C // 128
    pid_hg = pid_hv // num_v_slices
    pid_vd = pid_hv % num_v_slices

    t_start = pid_sk * split_chunk
    t_end = tl.minimum(t_start + split_chunk, t_len)

    offs_h = pid_hg * BLOCK_H + tl.arange(0, BLOCK_H)
    h_mask = offs_h < H_Q
    offs_half = tl.arange(0, 64)   # 64 packed bytes = 128 latent dims per slice
    offs_r = tl.arange(0, D_R)

    half_dc: tl.constexpr = D_C // 2
    num_groups: tl.constexpr = D_C // 32

    b_i64 = pid_b.to(tl.int64)
    cp_batch = b_i64 * t_len * half_dc
    cs_batch = b_i64 * t_len * num_groups
    kr_batch = b_i64 * t_len * D_R
    krs_batch = b_i64 * t_len

    q_row_base = (b_i64 * H_Q + offs_h.to(tl.int64)) * D_C
    qr_base = (b_i64 * H_Q + offs_h.to(tl.int64)) * D_R

    # Load Q_rope tile once (16 x 64 bf16)
    qr_tile = tl.load(
        Q_rope_ptr + qr_base[:, None] + offs_r[None, :],
        mask=h_mask[:, None],
        other=0.0,
    ).to(tl.bfloat16)

    vd_b_off = pid_vd * 64
    vd_g_off = pid_vd * 4
    v_b_idx = vd_b_off + offs_half
    v_g_idx = vd_g_off + (offs_half // 16)

    m_i = tl.full((BLOCK_H,), -1.0e30, dtype=tl.float32)
    l_i = tl.zeros((BLOCK_H,), dtype=tl.float32)
    acc_even = tl.zeros((BLOCK_H, 64), dtype=tl.float32)
    acc_odd = tl.zeros((BLOCK_H, 64), dtype=tl.float32)

    for t0 in range(t_start, t_end, BLOCK_T):
        ot = t0 + tl.arange(0, BLOCK_T)
        t_mask = ot < t_end
        ot_i64 = ot.to(tl.int64)

        scores = tl.zeros((BLOCK_H, BLOCK_T), dtype=tl.float32)

        # Accumulate latent dot product in 128-dim chunks to stay well under register spill cliff
        for cg in range(0, num_v_slices):
            q_col_base = cg * 128
            c_b_idx = cg * 64 + offs_half
            c_g_idx = cg * 4 + (offs_half // 16)

            q_even = tl.load(
                Q_nope_ptr + q_row_base[:, None] + (q_col_base + offs_half * 2)[None, :],
                mask=h_mask[:, None],
                other=0.0,
            ).to(tl.bfloat16)
            q_odd = tl.load(
                Q_nope_ptr + q_row_base[:, None] + (q_col_base + offs_half * 2 + 1)[None, :],
                mask=h_mask[:, None],
                other=0.0,
            ).to(tl.bfloat16)

            b_c = tl.load(
                C_packed_ptr + cp_batch + ot_i64[:, None] * half_dc + c_b_idx[None, :],
                mask=t_mask[:, None],
                other=0,
            ).to(tl.int32)
            sc_c = tl.load(
                C_scale_ptr + cs_batch + ot_i64[:, None] * num_groups + c_g_idx[None, :],
                mask=t_mask[:, None],
                other=0.0,
            ).to(tl.float32)

            c_even = (((b_c & 15) - 8).to(tl.float32) * sc_c).to(tl.bfloat16)
            c_odd = ((((b_c >> 4) & 15) - 8).to(tl.float32) * sc_c).to(tl.bfloat16)

            scores = tl.dot(q_even, tl.trans(c_even), scores)
            scores = tl.dot(q_odd, tl.trans(c_odd), scores)

        # Decoupled FP8/INT8 RoPE tail dot product
        kr_raw = tl.load(
            K_rope_q_ptr + kr_batch + ot_i64[:, None] * D_R + offs_r[None, :],
            mask=t_mask[:, None],
            other=0.0,
        ).to(tl.float32)
        kr_sc = tl.load(
            K_rope_sc_ptr + krs_batch + ot_i64,
            mask=t_mask,
            other=0.0,
        ).to(tl.float32)
        kr_bf16 = (kr_raw * kr_sc[:, None]).to(tl.bfloat16)
        scores = tl.dot(qr_tile, tl.trans(kr_bf16), scores)

        scores = tl.where(t_mask[None, :], scores * sm_scale, -1.0e20)

        m_ij = tl.max(scores, axis=1)
        m_new = tl.maximum(m_i, m_ij)
        alpha = tl.exp(m_i - m_new)
        p = tl.where(t_mask[None, :], tl.exp(scores - m_new[:, None]), 0.0)
        l_i = l_i * alpha + tl.sum(p, axis=1)

        # Load ONLY this CTA's assigned 128-dim output latent slice for PV accumulation
        b_v = tl.load(
            C_packed_ptr + cp_batch + ot_i64[:, None] * half_dc + v_b_idx[None, :],
            mask=t_mask[:, None],
            other=0,
        ).to(tl.int32)
        sc_v = tl.load(
            C_scale_ptr + cs_batch + ot_i64[:, None] * num_groups + v_g_idx[None, :],
            mask=t_mask[:, None],
            other=0.0,
        ).to(tl.float32)
        v_even = (((b_v & 15) - 8).to(tl.float32) * sc_v).to(tl.bfloat16)
        v_odd = ((((b_v >> 4) & 15) - 8).to(tl.float32) * sc_v).to(tl.bfloat16)

        p_bf16 = p.to(tl.bfloat16)
        acc_even = tl.dot(p_bf16, v_even, acc_even * alpha[:, None])
        acc_odd = tl.dot(p_bf16, v_odd, acc_odd * alpha[:, None])
        m_i = m_new

    inv_l = 1.0 / tl.maximum(l_i, 1.0e-30)
    out_even = acc_even * inv_l[:, None]
    out_odd = acc_odd * inv_l[:, None]

    vd_col_off = pid_vd * 128
    if SPLIT_K == 1:
        out_base = (b_i64 * H_Q + offs_h.to(tl.int64)) * D_C + vd_col_off
        tl.store(Part_out_ptr + out_base[:, None] + (offs_half * 2)[None, :], out_even, mask=h_mask[:, None])
        tl.store(Part_out_ptr + out_base[:, None] + (offs_half * 2 + 1)[None, :], out_odd, mask=h_mask[:, None])
    else:
        if pid_vd == 0:
            lse_val = m_i + tl.log(tl.maximum(l_i, 1.0e-30))
            lse_off = (b_i64 * H_Q + offs_h.to(tl.int64)) * SPLIT_K + pid_sk
            tl.store(Part_lse_ptr + lse_off, lse_val, mask=h_mask)
        out_base = (b_i64 * H_Q + offs_h.to(tl.int64)) * (SPLIT_K * D_C) + pid_sk * D_C + vd_col_off
        tl.store(Part_out_ptr + out_base[:, None] + (offs_half * 2)[None, :], out_even, mask=h_mask[:, None])
        tl.store(Part_out_ptr + out_base[:, None] + (offs_half * 2 + 1)[None, :], out_odd, mask=h_mask[:, None])


@triton.jit
def absorbed_mla_splitk_reduce_kernel(
    Part_out_ptr,     # [B, H_Q, SPLIT_K, D_C] fp32
    Part_lse_ptr,     # [B, H_Q, SPLIT_K] fp32
    Out_ptr,          # [B, H_Q, D_C] fp32
    H_Q: tl.constexpr,
    D_C: tl.constexpr,
    SPLIT_K: tl.constexpr,
):
    """27th kernel (Stage 2): Deterministic left-associative Split-K LSE reduction (128-dim slice)."""
    pid_b = tl.program_id(0)
    pid_h = tl.program_id(1)
    pid_vd = tl.program_id(2)

    offs_d = pid_vd * 128 + tl.arange(0, 128)
    bh = pid_b.to(tl.int64) * H_Q + pid_h.to(tl.int64)
    lse_base = bh * SPLIT_K
    po_base = bh * (SPLIT_K * D_C)

    m_i = -1.0e30
    l_i = 0.0
    acc = tl.zeros((128,), dtype=tl.float32)

    for ks in range(0, SPLIT_K):
        lse_k = tl.load(Part_lse_ptr + lse_base + ks)
        is_valid = lse_k > -1.0e29
        m_new = tl.where(is_valid, tl.maximum(m_i, lse_k), m_i)
        alpha = tl.where(is_valid, tl.exp(m_i - m_new), 1.0)
        w_k = tl.where(is_valid, tl.exp(lse_k - m_new), 0.0)
        val_k = tl.load(Part_out_ptr + po_base + ks * D_C + offs_d)
        acc = tl.where(is_valid, acc * alpha + val_k * w_k, acc)
        l_i = tl.where(is_valid, l_i * alpha + w_k, l_i)
        m_i = m_new

    out_val = acc * (1.0 / tl.maximum(l_i, 1.0e-30))
    tl.store(Out_ptr + bh * D_C + offs_d, out_val)


def triton_absorbed_mla_int4_fp8_decode(
    q_nope: torch.Tensor,
    c_packed: torch.Tensor,
    c_scale: torch.Tensor,
    q_rope: torch.Tensor,
    k_rope_q: torch.Tensor,
    k_rope_scale: torch.Tensor,
    sm_scale: float = 1.0,
    block_t: int = 64,
    split_k: Optional[int] = None,
    num_warps: int = 4,
    workspace: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
    out: Optional[torch.Tensor] = None,
    return_hw_stats: bool = False,
):
    """Launch 27th zero-spill Triton kernel: Absorbed-MLA INT4-latent + FP8-RoPE Tensor-Core decode."""
    bsz, h_q, d_c = q_nope.shape
    _, t_len, _ = c_packed.shape
    d_r = int(q_rope.shape[-1])
    if d_c % 128 != 0:
        raise ValueError(f"d_c={d_c} must be a multiple of 128")
    if d_r < 16 or (d_r & (d_r - 1)) != 0:
        raise ValueError(f"d_r={d_r} must be a power of 2 >= 16")

    if split_k is None:
        eff_split_k = 1 if t_len <= 256 else min(16, triton.cdiv(t_len, block_t))
    else:
        eff_split_k = int(split_k)
        if eff_split_k < 1:
            raise ValueError(f"split_k must be >= 1, got {eff_split_k}")

    num_tiles = triton.cdiv(t_len, block_t)
    split_chunk = triton.cdiv(num_tiles, eff_split_k) * block_t
    num_hg = triton.cdiv(h_q, 16)
    num_v_slices = d_c // 128

    if out is None:
        out = torch.empty((bsz, h_q, d_c), device=q_nope.device, dtype=torch.float32)

    if eff_split_k == 1:
        part_out = out
        part_lse = out
    else:
        if workspace is not None:
            part_out, part_lse = workspace
        else:
            part_out = torch.empty((bsz, h_q, eff_split_k, d_c), device=q_nope.device, dtype=torch.float32)
            part_lse = torch.empty((bsz, h_q, eff_split_k), device=q_nope.device, dtype=torch.float32)

    ck1 = absorbed_mla_int4_fp8_tensorcore_stage1_kernel[(bsz, num_hg * num_v_slices, eff_split_k)](
        q_nope.contiguous(),
        c_packed.contiguous(),
        c_scale.contiguous(),
        q_rope.contiguous(),
        k_rope_q.contiguous(),
        k_rope_scale.contiguous(),
        part_out,
        part_lse,
        t_len,
        float(sm_scale),
        split_chunk,
        H_Q=h_q,
        D_C=d_c,
        D_R=d_r,
        BLOCK_H=16,
        BLOCK_T=block_t,
        SPLIT_K=eff_split_k,
        num_warps=num_warps,
        num_stages=1,
    )
    if eff_split_k > 1:
        ck2 = absorbed_mla_splitk_reduce_kernel[(bsz, h_q, num_v_slices)](
            part_out,
            part_lse,
            out,
            H_Q=h_q,
            D_C=d_c,
            SPLIT_K=eff_split_k,
            num_warps=4,
            num_stages=1,
        )
    if return_hw_stats:
        hw = _extract_kernel_hw_stats(ck1)
        if eff_split_k > 1:
            hw2 = _extract_kernel_hw_stats(ck2)
            hw["stage2_n_regs"] = hw2["n_regs"]
            hw["stage2_n_spills"] = hw2["n_spills"]
            hw["n_spills"] = max(hw["n_spills"], hw2["n_spills"])
        return out, hw
    return out



# ---------------------------------------------------------------------------
# 28th Kernel Family (v1.5.0):
#   Fused Single-Pass Absorbed-MLA INT4-Latent + FP8/INT8 Decoupled RoPE
#   (1.00x KV read traffic, uint8->int32 8-nibble register packing, num_warps=8)
#   + Zero-Strawman Fused FlashMLA-BF16 Baseline
# ---------------------------------------------------------------------------


@triton.jit
def _unpack_int4_slice128_bf16(w_i32, sc_fp16, BLOCK_T: tl.constexpr):
    """Unpack [BLOCK_T, 16] little-endian int32 words (128 offset-8 INT4 dims) -> [BLOCK_T, 128] bf16."""
    sh = (tl.arange(0, 8) * 4)[None, None, :]
    q = (((w_i32[:, :, None] >> sh) & 15) - 8).to(tl.bfloat16)
    q_g = tl.reshape(q, (BLOCK_T, 4, 32))
    v_g = q_g * sc_fp16.to(tl.bfloat16)[:, :, None]
    return tl.reshape(v_g, (BLOCK_T, 128))


@triton.jit
def absorbed_mla_int4_fp8_fused_singlepass_stage1_kernel(
    Q_nope_ptr,       # [B, H_Q, D_C] bf16/fp32
    C_i32_ptr,        # [B, T, D_C // 8] int32 view of C_packed (uint8)
    C_scale_ptr,      # [B, T, D_C // 32] fp16
    Q_rope_ptr,       # [B, H_Q, D_R] bf16/fp32
    K_rope_q_ptr,     # [B, T, D_R] fp8_e4m3fn or int8
    K_rope_sc_ptr,    # [B, T] fp16
    Part_out_ptr,     # [B, H_Q, SPLIT_K, D_C] fp32 (or Out [B, H_Q, D_C] when SPLIT_K==1)
    Part_lse_ptr,     # [B, H_Q, SPLIT_K] fp32
    t_len,
    sm_scale,
    split_chunk,
    H_Q: tl.constexpr,
    D_C: tl.constexpr,
    D_R: tl.constexpr,
    BLOCK_H: tl.constexpr,
    BLOCK_T: tl.constexpr,
    SPLIT_K: tl.constexpr,
):
    """28th kernel (Stage 1): Single-pass fused Absorbed-MLA INT4-latent + FP8-RoPE decode.

    Eliminates Kernel #27's pid_vd=4 redundant Q@C^T recomputation and second C_packed read:
    every packed KV byte is loaded into registers STRICTLY ONCE (1.00x = 354 B/tok at D_c=512, D_r=64),
    staying packed as int32 words across online softmax and unpacked on-the-fly for both Q@C^T and P@V.
    """
    pid_b = tl.program_id(0)
    pid_hg = tl.program_id(1)
    pid_sk = tl.program_id(2)

    t_start = pid_sk * split_chunk
    t_end = tl.minimum(t_start + split_chunk, t_len)

    offs_h = pid_hg * BLOCK_H + tl.arange(0, BLOCK_H)
    h_mask = offs_h < H_Q
    offs_w = tl.arange(0, 16)    # 16 int32 words = 128 INT4 dims
    offs_g = tl.arange(0, 4)     # 4 Group-32 fp16 scales per 128 dims
    offs_d = tl.arange(0, 128)
    offs_r = tl.arange(0, D_R)

    w_dc: tl.constexpr = D_C // 8
    g_dc: tl.constexpr = D_C // 32

    b_i64 = pid_b.to(tl.int64)
    cw_batch = b_i64 * t_len * w_dc
    cs_batch = b_i64 * t_len * g_dc
    kr_batch = b_i64 * t_len * D_R
    krs_batch = b_i64 * t_len

    q_base = (b_i64 * H_Q + offs_h.to(tl.int64)) * D_C
    qr_base = (b_i64 * H_Q + offs_h.to(tl.int64)) * D_R

    # Preload full Q_nope & Q_rope ONCE outside the token loop
    q0 = tl.load(Q_nope_ptr + q_base[:, None] + offs_d[None, :], mask=h_mask[:, None], other=0.0).to(tl.bfloat16)
    q1 = tl.load(Q_nope_ptr + q_base[:, None] + (128 + offs_d)[None, :], mask=h_mask[:, None], other=0.0).to(tl.bfloat16)
    if D_C == 512:
        q2 = tl.load(Q_nope_ptr + q_base[:, None] + (256 + offs_d)[None, :], mask=h_mask[:, None], other=0.0).to(tl.bfloat16)
        q3 = tl.load(Q_nope_ptr + q_base[:, None] + (384 + offs_d)[None, :], mask=h_mask[:, None], other=0.0).to(tl.bfloat16)
    qr = tl.load(Q_rope_ptr + qr_base[:, None] + offs_r[None, :], mask=h_mask[:, None], other=0.0).to(tl.bfloat16)

    m_i = tl.full((BLOCK_H,), -1.0e30, dtype=tl.float32)
    l_i = tl.zeros((BLOCK_H,), dtype=tl.float32)
    acc0 = tl.zeros((BLOCK_H, 128), dtype=tl.float32)
    acc1 = tl.zeros((BLOCK_H, 128), dtype=tl.float32)
    if D_C == 512:
        acc2 = tl.zeros((BLOCK_H, 128), dtype=tl.float32)
        acc3 = tl.zeros((BLOCK_H, 128), dtype=tl.float32)

    for t0 in range(t_start, t_end, BLOCK_T):
        ot = t0 + tl.arange(0, BLOCK_T)
        t_mask = ot < t_end
        ot_i64 = ot.to(tl.int64)
        row_w = cw_batch + ot_i64[:, None] * w_dc
        row_g = cs_batch + ot_i64[:, None] * g_dc

        # Single-pass load of packed INT4 latent words + Group-32 scales into registers
        w0 = tl.load(C_i32_ptr + row_w + offs_w[None, :], mask=t_mask[:, None], other=0)
        sc0 = tl.load(C_scale_ptr + row_g + offs_g[None, :], mask=t_mask[:, None], other=0.0)
        w1 = tl.load(C_i32_ptr + row_w + (16 + offs_w)[None, :], mask=t_mask[:, None], other=0)
        sc1 = tl.load(C_scale_ptr + row_g + (4 + offs_g)[None, :], mask=t_mask[:, None], other=0.0)

        c0 = _unpack_int4_slice128_bf16(w0, sc0, BLOCK_T)
        scores = tl.dot(q0, tl.trans(c0))
        c1 = _unpack_int4_slice128_bf16(w1, sc1, BLOCK_T)
        scores = tl.dot(q1, tl.trans(c1), scores)

        if D_C == 512:
            w2 = tl.load(C_i32_ptr + row_w + (32 + offs_w)[None, :], mask=t_mask[:, None], other=0)
            sc2 = tl.load(C_scale_ptr + row_g + (8 + offs_g)[None, :], mask=t_mask[:, None], other=0.0)
            w3 = tl.load(C_i32_ptr + row_w + (48 + offs_w)[None, :], mask=t_mask[:, None], other=0)
            sc3 = tl.load(C_scale_ptr + row_g + (12 + offs_g)[None, :], mask=t_mask[:, None], other=0.0)
            c2 = _unpack_int4_slice128_bf16(w2, sc2, BLOCK_T)
            scores = tl.dot(q2, tl.trans(c2), scores)
            c3 = _unpack_int4_slice128_bf16(w3, sc3, BLOCK_T)
            scores = tl.dot(q3, tl.trans(c3), scores)

        kr_raw = tl.load(K_rope_q_ptr + kr_batch + ot_i64[:, None] * D_R + offs_r[None, :], mask=t_mask[:, None], other=0.0).to(tl.float32)
        kr_sc = tl.load(K_rope_sc_ptr + krs_batch + ot_i64, mask=t_mask, other=0.0).to(tl.float32)
        kr_bf16 = (kr_raw * kr_sc[:, None]).to(tl.bfloat16)
        scores = tl.dot(qr, tl.trans(kr_bf16), scores)
        scores = tl.where(t_mask[None, :], scores * sm_scale, -1.0e20)

        m_ij = tl.max(scores, axis=1)
        m_new = tl.maximum(m_i, m_ij)
        alpha = tl.exp(m_i - m_new)
        p = tl.where(t_mask[None, :], tl.exp(scores - m_new[:, None]), 0.0)
        l_i = l_i * alpha + tl.sum(p, axis=1)
        p_bf16 = p.to(tl.bfloat16)

        # Reuse packed w0..w3 & sc0..sc3 already in registers — ZERO second HBM/L2 load!
        acc0 = tl.dot(p_bf16, _unpack_int4_slice128_bf16(w0, sc0, BLOCK_T), acc0 * alpha[:, None])
        acc1 = tl.dot(p_bf16, _unpack_int4_slice128_bf16(w1, sc1, BLOCK_T), acc1 * alpha[:, None])
        if D_C == 512:
            acc2 = tl.dot(p_bf16, _unpack_int4_slice128_bf16(w2, sc2, BLOCK_T), acc2 * alpha[:, None])
            acc3 = tl.dot(p_bf16, _unpack_int4_slice128_bf16(w3, sc3, BLOCK_T), acc3 * alpha[:, None])
        m_i = m_new

    inv_l = 1.0 / tl.maximum(l_i, 1.0e-30)
    if SPLIT_K == 1:
        out_base = (b_i64 * H_Q + offs_h.to(tl.int64)) * D_C
        tl.store(Part_out_ptr + out_base[:, None] + offs_d[None, :], acc0 * inv_l[:, None], mask=h_mask[:, None])
        tl.store(Part_out_ptr + out_base[:, None] + (128 + offs_d)[None, :], acc1 * inv_l[:, None], mask=h_mask[:, None])
        if D_C == 512:
            tl.store(Part_out_ptr + out_base[:, None] + (256 + offs_d)[None, :], acc2 * inv_l[:, None], mask=h_mask[:, None])
            tl.store(Part_out_ptr + out_base[:, None] + (384 + offs_d)[None, :], acc3 * inv_l[:, None], mask=h_mask[:, None])
    else:
        lse_val = m_i + tl.log(tl.maximum(l_i, 1.0e-30))
        lse_off = (b_i64 * H_Q + offs_h.to(tl.int64)) * SPLIT_K + pid_sk
        tl.store(Part_lse_ptr + lse_off, lse_val, mask=h_mask)
        out_base = (b_i64 * H_Q + offs_h.to(tl.int64)) * (SPLIT_K * D_C) + pid_sk * D_C
        tl.store(Part_out_ptr + out_base[:, None] + offs_d[None, :], acc0 * inv_l[:, None], mask=h_mask[:, None])
        tl.store(Part_out_ptr + out_base[:, None] + (128 + offs_d)[None, :], acc1 * inv_l[:, None], mask=h_mask[:, None])
        if D_C == 512:
            tl.store(Part_out_ptr + out_base[:, None] + (256 + offs_d)[None, :], acc2 * inv_l[:, None], mask=h_mask[:, None])
            tl.store(Part_out_ptr + out_base[:, None] + (384 + offs_d)[None, :], acc3 * inv_l[:, None], mask=h_mask[:, None])


def triton_absorbed_mla_int4_fp8_fused_decode(
    q_nope: torch.Tensor,
    c_packed: torch.Tensor,
    c_scale: torch.Tensor,
    q_rope: torch.Tensor,
    k_rope_q: torch.Tensor,
    k_rope_scale: torch.Tensor,
    sm_scale: float = 1.0,
    block_h: int = 16,
    block_t: Optional[int] = None,
    split_k: Optional[int] = None,
    num_warps: Optional[int] = None,
    workspace: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
    out: Optional[torch.Tensor] = None,
    return_hw_stats: bool = False,
):
    """Launch 28th zero-spill Triton kernel: single-pass fused Absorbed-MLA INT4+FP8 decode."""
    bsz, h_q, d_c = q_nope.shape
    _, t_len, _ = c_packed.shape
    d_r = int(q_rope.shape[-1])
    if d_c not in (256, 512):
        raise ValueError(f"Kernel #28 supports d_c in (256, 512), got {d_c}")
    if block_h not in (16, 32):
        raise ValueError(f"block_h must be 16 or 32, got {block_h}")
    if d_r < 16 or (d_r & (d_r - 1)) != 0:
        raise ValueError(f"d_r={d_r} must be a power of 2 >= 16")

    eff_block_t = (16 if block_h == 32 else 64) if block_t is None else int(block_t)
    eff_num_warps = 8 if num_warps is None else int(num_warps)
    num_hg = triton.cdiv(h_q, block_h)
    num_tiles = triton.cdiv(t_len, eff_block_t)
    if split_k is None:
        eff_split_k = 1 if t_len <= 256 else min(64, num_tiles)
    else:
        eff_split_k = int(split_k)
        if eff_split_k < 1:
            raise ValueError(f"split_k must be >= 1, got {eff_split_k}")
    split_chunk = triton.cdiv(num_tiles, eff_split_k) * eff_block_t

    cp_contig = c_packed.contiguous()
    c_i32 = cp_contig.view(torch.int32)
    num_v_slices = d_c // 128

    if out is None:
        out = torch.empty((bsz, h_q, d_c), device=q_nope.device, dtype=torch.float32)

    if eff_split_k == 1:
        part_out = out
        part_lse = out
    elif workspace is not None:
        part_out, part_lse = workspace
    else:
        part_out = torch.empty((bsz, h_q, eff_split_k, d_c), device=q_nope.device, dtype=torch.float32)
        part_lse = torch.empty((bsz, h_q, eff_split_k), device=q_nope.device, dtype=torch.float32)

    ck1 = absorbed_mla_int4_fp8_fused_singlepass_stage1_kernel[(bsz, num_hg, eff_split_k)](
        q_nope.contiguous(),
        c_i32,
        c_scale.contiguous(),
        q_rope.contiguous(),
        k_rope_q.contiguous(),
        k_rope_scale.contiguous(),
        part_out,
        part_lse,
        t_len,
        float(sm_scale),
        split_chunk,
        H_Q=h_q,
        D_C=d_c,
        D_R=d_r,
        BLOCK_H=block_h,
        BLOCK_T=eff_block_t,
        SPLIT_K=eff_split_k,
        num_warps=eff_num_warps,
        num_stages=1,
    )
    if eff_split_k > 1:
        ck2 = absorbed_mla_splitk_reduce_kernel[(bsz, h_q, num_v_slices)](
            part_out,
            part_lse,
            out,
            H_Q=h_q,
            D_C=d_c,
            SPLIT_K=eff_split_k,
            num_warps=4,
            num_stages=1,
        )
    if return_hw_stats:
        hw = _extract_kernel_hw_stats(ck1)
        if eff_split_k > 1:
            hw2 = _extract_kernel_hw_stats(ck2)
            hw["stage2_n_regs"] = hw2["n_regs"]
            hw["stage2_n_spills"] = hw2["n_spills"]
            hw["n_spills"] = max(hw["n_spills"], hw2["n_spills"])
        return out, hw
    return out


@triton.jit
def absorbed_mla_bf16_flash_stage1_kernel(
    Q_nope_ptr,       # [B, H_Q, D_C] bf16
    C_kv_ptr,         # [B, T, D_C] bf16
    Q_rope_ptr,       # [B, H_Q, D_R] bf16
    K_rope_ptr,       # [B, T, D_R] bf16
    Part_out_ptr,     # [B, H_Q, SPLIT_K, D_C] fp32
    Part_lse_ptr,     # [B, H_Q, SPLIT_K] fp32
    t_len,
    sm_scale,
    split_chunk,
    H_Q: tl.constexpr,
    D_C: tl.constexpr,
    D_R: tl.constexpr,
    BLOCK_H: tl.constexpr,
    BLOCK_T: tl.constexpr,
    SPLIT_K: tl.constexpr,
):
    """Zero-strawman fused single-pass BF16 FlashMLA baseline (reads C_kv & K_rope strictly once)."""
    pid_b = tl.program_id(0)
    pid_hg = tl.program_id(1)
    pid_sk = tl.program_id(2)

    t_start = pid_sk * split_chunk
    t_end = tl.minimum(t_start + split_chunk, t_len)

    offs_h = pid_hg * BLOCK_H + tl.arange(0, BLOCK_H)
    h_mask = offs_h < H_Q
    offs_d = tl.arange(0, 128)
    offs_r = tl.arange(0, D_R)

    b_i64 = pid_b.to(tl.int64)
    c_batch = b_i64 * t_len * D_C
    kr_batch = b_i64 * t_len * D_R
    q_base = (b_i64 * H_Q + offs_h.to(tl.int64)) * D_C
    qr_base = (b_i64 * H_Q + offs_h.to(tl.int64)) * D_R

    q0 = tl.load(Q_nope_ptr + q_base[:, None] + offs_d[None, :], mask=h_mask[:, None], other=0.0).to(tl.bfloat16)
    q1 = tl.load(Q_nope_ptr + q_base[:, None] + (128 + offs_d)[None, :], mask=h_mask[:, None], other=0.0).to(tl.bfloat16)
    if D_C == 512:
        q2 = tl.load(Q_nope_ptr + q_base[:, None] + (256 + offs_d)[None, :], mask=h_mask[:, None], other=0.0).to(tl.bfloat16)
        q3 = tl.load(Q_nope_ptr + q_base[:, None] + (384 + offs_d)[None, :], mask=h_mask[:, None], other=0.0).to(tl.bfloat16)
    qr = tl.load(Q_rope_ptr + qr_base[:, None] + offs_r[None, :], mask=h_mask[:, None], other=0.0).to(tl.bfloat16)

    m_i = tl.full((BLOCK_H,), -1.0e30, dtype=tl.float32)
    l_i = tl.zeros((BLOCK_H,), dtype=tl.float32)
    acc0 = tl.zeros((BLOCK_H, 128), dtype=tl.float32)
    acc1 = tl.zeros((BLOCK_H, 128), dtype=tl.float32)
    if D_C == 512:
        acc2 = tl.zeros((BLOCK_H, 128), dtype=tl.float32)
        acc3 = tl.zeros((BLOCK_H, 128), dtype=tl.float32)

    for t0 in range(t_start, t_end, BLOCK_T):
        ot = t0 + tl.arange(0, BLOCK_T)
        t_mask = ot < t_end
        ot_i64 = ot.to(tl.int64)
        row_c = c_batch + ot_i64[:, None] * D_C

        c0 = tl.load(C_kv_ptr + row_c + offs_d[None, :], mask=t_mask[:, None], other=0.0).to(tl.bfloat16)
        c1 = tl.load(C_kv_ptr + row_c + (128 + offs_d)[None, :], mask=t_mask[:, None], other=0.0).to(tl.bfloat16)
        scores = tl.dot(q0, tl.trans(c0))
        scores = tl.dot(q1, tl.trans(c1), scores)
        if D_C == 512:
            c2 = tl.load(C_kv_ptr + row_c + (256 + offs_d)[None, :], mask=t_mask[:, None], other=0.0).to(tl.bfloat16)
            c3 = tl.load(C_kv_ptr + row_c + (384 + offs_d)[None, :], mask=t_mask[:, None], other=0.0).to(tl.bfloat16)
            scores = tl.dot(q2, tl.trans(c2), scores)
            scores = tl.dot(q3, tl.trans(c3), scores)
        kr = tl.load(K_rope_ptr + kr_batch + ot_i64[:, None] * D_R + offs_r[None, :], mask=t_mask[:, None], other=0.0).to(tl.bfloat16)
        scores = tl.dot(qr, tl.trans(kr), scores)
        scores = tl.where(t_mask[None, :], scores * sm_scale, -1.0e20)

        m_ij = tl.max(scores, axis=1)
        m_new = tl.maximum(m_i, m_ij)
        alpha = tl.exp(m_i - m_new)
        p = tl.where(t_mask[None, :], tl.exp(scores - m_new[:, None]), 0.0)
        l_i = l_i * alpha + tl.sum(p, axis=1)
        p_bf16 = p.to(tl.bfloat16)

        acc0 = tl.dot(p_bf16, c0, acc0 * alpha[:, None])
        acc1 = tl.dot(p_bf16, c1, acc1 * alpha[:, None])
        if D_C == 512:
            acc2 = tl.dot(p_bf16, c2, acc2 * alpha[:, None])
            acc3 = tl.dot(p_bf16, c3, acc3 * alpha[:, None])
        m_i = m_new

    inv_l = 1.0 / tl.maximum(l_i, 1.0e-30)
    if SPLIT_K == 1:
        out_base = (b_i64 * H_Q + offs_h.to(tl.int64)) * D_C
        tl.store(Part_out_ptr + out_base[:, None] + offs_d[None, :], acc0 * inv_l[:, None], mask=h_mask[:, None])
        tl.store(Part_out_ptr + out_base[:, None] + (128 + offs_d)[None, :], acc1 * inv_l[:, None], mask=h_mask[:, None])
        if D_C == 512:
            tl.store(Part_out_ptr + out_base[:, None] + (256 + offs_d)[None, :], acc2 * inv_l[:, None], mask=h_mask[:, None])
            tl.store(Part_out_ptr + out_base[:, None] + (384 + offs_d)[None, :], acc3 * inv_l[:, None], mask=h_mask[:, None])
    else:
        lse_val = m_i + tl.log(tl.maximum(l_i, 1.0e-30))
        lse_off = (b_i64 * H_Q + offs_h.to(tl.int64)) * SPLIT_K + pid_sk
        tl.store(Part_lse_ptr + lse_off, lse_val, mask=h_mask)
        out_base = (b_i64 * H_Q + offs_h.to(tl.int64)) * (SPLIT_K * D_C) + pid_sk * D_C
        tl.store(Part_out_ptr + out_base[:, None] + offs_d[None, :], acc0 * inv_l[:, None], mask=h_mask[:, None])
        tl.store(Part_out_ptr + out_base[:, None] + (128 + offs_d)[None, :], acc1 * inv_l[:, None], mask=h_mask[:, None])
        if D_C == 512:
            tl.store(Part_out_ptr + out_base[:, None] + (256 + offs_d)[None, :], acc2 * inv_l[:, None], mask=h_mask[:, None])
            tl.store(Part_out_ptr + out_base[:, None] + (384 + offs_d)[None, :], acc3 * inv_l[:, None], mask=h_mask[:, None])


def triton_absorbed_mla_bf16_flash_decode(
    q_nope: torch.Tensor,
    c_kv: torch.Tensor,
    q_rope: torch.Tensor,
    k_rope: torch.Tensor,
    sm_scale: float = 1.0,
    block_h: int = 16,
    block_t: int = 32,
    split_k: Optional[int] = None,
    num_warps: int = 8,
    workspace: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
    out: Optional[torch.Tensor] = None,
    return_hw_stats: bool = False,
):
    """Launch fused single-pass BF16 FlashMLA baseline (zero-strawman reference vs Kernel #28)."""
    bsz, h_q, d_c = q_nope.shape
    _, t_len, _ = c_kv.shape
    d_r = int(q_rope.shape[-1])
    if d_c not in (256, 512):
        raise ValueError(f"FlashMLA-BF16 baseline supports d_c in (256, 512), got {d_c}")

    num_hg = triton.cdiv(h_q, block_h)
    num_tiles = triton.cdiv(t_len, block_t)
    eff_split_k = (1 if t_len <= 256 else min(64, num_tiles)) if split_k is None else int(split_k)
    split_chunk = triton.cdiv(num_tiles, eff_split_k) * block_t
    num_v_slices = d_c // 128

    if out is None:
        out = torch.empty((bsz, h_q, d_c), device=q_nope.device, dtype=torch.float32)

    if eff_split_k == 1:
        part_out = out
        part_lse = out
    elif workspace is not None:
        part_out, part_lse = workspace
    else:
        part_out = torch.empty((bsz, h_q, eff_split_k, d_c), device=q_nope.device, dtype=torch.float32)
        part_lse = torch.empty((bsz, h_q, eff_split_k), device=q_nope.device, dtype=torch.float32)

    ck1 = absorbed_mla_bf16_flash_stage1_kernel[(bsz, num_hg, eff_split_k)](
        q_nope.contiguous(),
        c_kv.contiguous(),
        q_rope.contiguous(),
        k_rope.contiguous(),
        part_out,
        part_lse,
        t_len,
        float(sm_scale),
        split_chunk,
        H_Q=h_q,
        D_C=d_c,
        D_R=d_r,
        BLOCK_H=block_h,
        BLOCK_T=block_t,
        SPLIT_K=eff_split_k,
        num_warps=num_warps,
        num_stages=1,
    )
    if eff_split_k > 1:
        ck2 = absorbed_mla_splitk_reduce_kernel[(bsz, h_q, num_v_slices)](
            part_out,
            part_lse,
            out,
            H_Q=h_q,
            D_C=d_c,
            SPLIT_K=eff_split_k,
            num_warps=4,
            num_stages=1,
        )
    if return_hw_stats:
        hw = _extract_kernel_hw_stats(ck1)
        if eff_split_k > 1:
            hw2 = _extract_kernel_hw_stats(ck2)
            hw["stage2_n_regs"] = hw2["n_regs"]
            hw["stage2_n_spills"] = hw2["n_spills"]
            hw["n_spills"] = max(hw["n_spills"], hw2["n_spills"])
        return out, hw
    return out


# =============================================================================
# Kernel #29 (v1.6.0): Single-Pass Bitmask Tree-Verify Absorbed-MLA INT4+FP8
#   - Packs R_Q = H_Q * M_tree rows (`row = h * M_tree + m`) into [BLOCK_QH=16, 128]
#     Tensor-Core tiles so all M_tree candidate nodes share a SINGLE pass over the
#     354 B/tok historical prefix (88.50 MiB < 96 MiB L2 at 128K).
#   - Stage 2 merges Split-K prefix partials with the M_tree speculative tree suffix
#     masked strictly by a 1-int32 ancestor bitmask (`0` HBM 2D mask bytes).
# =============================================================================

@triton.jit
def absorbed_mla_int4_fp8_tree_prefix_stage1_kernel(
    Q_nope_flat_ptr,  # [B, R_Q, D_C] bf16/fp32 where R_Q = H_Q * M_TREE
    C_i32_ptr,        # [B, T_prefix, D_C // 8] int32 view of C_packed (uint8)
    C_scale_ptr,      # [B, T_prefix, D_C // 32] fp16
    Q_rope_flat_ptr,  # [B, R_Q, D_R] bf16/fp32
    K_rope_q_ptr,     # [B, T_prefix, D_R] fp8_e4m3fn or int8
    K_rope_sc_ptr,    # [B, T_prefix] fp16
    Part_out_ptr,     # [B, R_Q, SPLIT_K, D_C] fp32
    Part_lse_ptr,     # [B, R_Q, SPLIT_K] fp32
    t_prefix,
    sm_scale,
    split_chunk,
    R_Q: tl.constexpr,
    D_C: tl.constexpr,
    D_R: tl.constexpr,
    BLOCK_QH: tl.constexpr,
    BLOCK_T: tl.constexpr,
    SPLIT_K: tl.constexpr,
):
    """29th kernel (Stage 1): Single-pass INT4+FP8 Absorbed-MLA prefix pass for speculative trees."""
    pid_b = tl.program_id(0)
    pid_qg = tl.program_id(1)
    pid_sk = tl.program_id(2)

    t_start = pid_sk * split_chunk
    t_end = tl.minimum(t_start + split_chunk, t_prefix)

    offs_q = pid_qg * BLOCK_QH + tl.arange(0, BLOCK_QH)
    q_mask = offs_q < R_Q
    offs_w = tl.arange(0, 16)
    offs_g = tl.arange(0, 4)
    offs_d = tl.arange(0, 128)
    offs_r = tl.arange(0, D_R)

    w_dc: tl.constexpr = D_C // 8
    g_dc: tl.constexpr = D_C // 32

    b_i64 = pid_b.to(tl.int64)
    cw_batch = b_i64 * t_prefix * w_dc
    cs_batch = b_i64 * t_prefix * g_dc
    kr_batch = b_i64 * t_prefix * D_R
    krs_batch = b_i64 * t_prefix

    q_base = (b_i64 * R_Q + offs_q.to(tl.int64)) * D_C
    qr_base = (b_i64 * R_Q + offs_q.to(tl.int64)) * D_R

    q0 = tl.load(Q_nope_flat_ptr + q_base[:, None] + offs_d[None, :], mask=q_mask[:, None], other=0.0).to(tl.bfloat16)
    q1 = tl.load(Q_nope_flat_ptr + q_base[:, None] + (128 + offs_d)[None, :], mask=q_mask[:, None], other=0.0).to(tl.bfloat16)
    if D_C == 512:
        q2 = tl.load(Q_nope_flat_ptr + q_base[:, None] + (256 + offs_d)[None, :], mask=q_mask[:, None], other=0.0).to(tl.bfloat16)
        q3 = tl.load(Q_nope_flat_ptr + q_base[:, None] + (384 + offs_d)[None, :], mask=q_mask[:, None], other=0.0).to(tl.bfloat16)
    qr = tl.load(Q_rope_flat_ptr + qr_base[:, None] + offs_r[None, :], mask=q_mask[:, None], other=0.0).to(tl.bfloat16)

    m_i = tl.full((BLOCK_QH,), -1.0e30, dtype=tl.float32)
    l_i = tl.zeros((BLOCK_QH,), dtype=tl.float32)
    acc0 = tl.zeros((BLOCK_QH, 128), dtype=tl.float32)
    acc1 = tl.zeros((BLOCK_QH, 128), dtype=tl.float32)
    if D_C == 512:
        acc2 = tl.zeros((BLOCK_QH, 128), dtype=tl.float32)
        acc3 = tl.zeros((BLOCK_QH, 128), dtype=tl.float32)

    for t0 in range(t_start, t_end, BLOCK_T):
        ot = t0 + tl.arange(0, BLOCK_T)
        t_mask = ot < t_end
        ot_i64 = ot.to(tl.int64)
        row_w = cw_batch + ot_i64[:, None] * w_dc
        row_g = cs_batch + ot_i64[:, None] * g_dc

        w0 = tl.load(C_i32_ptr + row_w + offs_w[None, :], mask=t_mask[:, None], other=0)
        sc0 = tl.load(C_scale_ptr + row_g + offs_g[None, :], mask=t_mask[:, None], other=0.0)
        w1 = tl.load(C_i32_ptr + row_w + (16 + offs_w)[None, :], mask=t_mask[:, None], other=0)
        sc1 = tl.load(C_scale_ptr + row_g + (4 + offs_g)[None, :], mask=t_mask[:, None], other=0.0)

        c0 = _unpack_int4_slice128_bf16(w0, sc0, BLOCK_T)
        scores = tl.dot(q0, tl.trans(c0))
        c1 = _unpack_int4_slice128_bf16(w1, sc1, BLOCK_T)
        scores = tl.dot(q1, tl.trans(c1), scores)

        if D_C == 512:
            w2 = tl.load(C_i32_ptr + row_w + (32 + offs_w)[None, :], mask=t_mask[:, None], other=0)
            sc2 = tl.load(C_scale_ptr + row_g + (8 + offs_g)[None, :], mask=t_mask[:, None], other=0.0)
            w3 = tl.load(C_i32_ptr + row_w + (48 + offs_w)[None, :], mask=t_mask[:, None], other=0)
            sc3 = tl.load(C_scale_ptr + row_g + (12 + offs_g)[None, :], mask=t_mask[:, None], other=0.0)
            c2 = _unpack_int4_slice128_bf16(w2, sc2, BLOCK_T)
            scores = tl.dot(q2, tl.trans(c2), scores)
            c3 = _unpack_int4_slice128_bf16(w3, sc3, BLOCK_T)
            scores = tl.dot(q3, tl.trans(c3), scores)

        kr_raw = tl.load(K_rope_q_ptr + kr_batch + ot_i64[:, None] * D_R + offs_r[None, :], mask=t_mask[:, None], other=0.0).to(tl.float32)
        kr_sc = tl.load(K_rope_sc_ptr + krs_batch + ot_i64, mask=t_mask, other=0.0).to(tl.float32)
        kr_bf16 = (kr_raw * kr_sc[:, None]).to(tl.bfloat16)
        scores = tl.dot(qr, tl.trans(kr_bf16), scores)
        scores = tl.where(t_mask[None, :], scores * sm_scale, -1.0e20)

        m_ij = tl.max(scores, axis=1)
        m_new = tl.maximum(m_i, m_ij)
        alpha = tl.exp(m_i - m_new)
        p = tl.where(t_mask[None, :], tl.exp(scores - m_new[:, None]), 0.0)
        l_i = l_i * alpha + tl.sum(p, axis=1)
        p_bf16 = p.to(tl.bfloat16)

        acc0 = tl.dot(p_bf16, _unpack_int4_slice128_bf16(w0, sc0, BLOCK_T), acc0 * alpha[:, None])
        acc1 = tl.dot(p_bf16, _unpack_int4_slice128_bf16(w1, sc1, BLOCK_T), acc1 * alpha[:, None])
        if D_C == 512:
            acc2 = tl.dot(p_bf16, _unpack_int4_slice128_bf16(w2, sc2, BLOCK_T), acc2 * alpha[:, None])
            acc3 = tl.dot(p_bf16, _unpack_int4_slice128_bf16(w3, sc3, BLOCK_T), acc3 * alpha[:, None])
        m_i = m_new

    inv_l = 1.0 / tl.maximum(l_i, 1.0e-30)
    lse_val = tl.where(l_i > 0.0, m_i + tl.log(tl.maximum(l_i, 1.0e-30)), -1.0e30)
    lse_off = (b_i64 * R_Q + offs_q.to(tl.int64)) * SPLIT_K + pid_sk
    tl.store(Part_lse_ptr + lse_off, lse_val, mask=q_mask)

    out_base = (b_i64 * R_Q + offs_q.to(tl.int64)) * (SPLIT_K * D_C) + pid_sk * D_C
    tl.store(Part_out_ptr + out_base[:, None] + offs_d[None, :], acc0 * inv_l[:, None], mask=q_mask[:, None])
    tl.store(Part_out_ptr + out_base[:, None] + (128 + offs_d)[None, :], acc1 * inv_l[:, None], mask=q_mask[:, None])
    if D_C == 512:
        tl.store(Part_out_ptr + out_base[:, None] + (256 + offs_d)[None, :], acc2 * inv_l[:, None], mask=q_mask[:, None])
        tl.store(Part_out_ptr + out_base[:, None] + (384 + offs_d)[None, :], acc3 * inv_l[:, None], mask=q_mask[:, None])


@triton.jit
def absorbed_mla_tree_splitk_suffix_reduce_kernel(
    Part_out_ptr,     # [B, R_Q, SPLIT_K, D_C] fp32
    Part_lse_ptr,     # [B, R_Q, SPLIT_K] fp32
    Q_nope_flat_ptr,  # [B, R_Q, D_C] bf16/fp32
    Q_rope_flat_ptr,  # [B, R_Q, D_R] bf16/fp32
    C_tree_ptr,       # [B, M_TREE, D_C] bf16/fp32
    K_rope_tree_ptr,  # [B, M_TREE, D_R] bf16/fp32
    Anc_mask_ptr,     # [B, M_TREE] int32 bitmask (bit j = 1 iff node j is ancestor-or-self of m)
    Out_ptr,          # [B, M_TREE, H_Q, D_C] fp32
    sm_scale,
    H_Q: tl.constexpr,
    M_TREE: tl.constexpr,
    D_C: tl.constexpr,
    D_R: tl.constexpr,
    SPLIT_K: tl.constexpr,
    HAS_PREFIX: tl.constexpr,
):
    """29th kernel (Stage 2): Reduce Split-K prefix + exact 1-int32 bitmask tree-suffix merge."""
    pid_b = tl.program_id(0)
    pid_rq = tl.program_id(1)
    pid_vd = tl.program_id(2)

    b_i64 = pid_b.to(tl.int64)
    rq_i64 = pid_rq.to(tl.int64)
    h_idx = pid_rq // M_TREE
    m_idx = pid_rq % M_TREE
    offs_d = tl.arange(0, 128)
    vd_off = pid_vd * 128 + offs_d

    # 1. Exact online reduction over Split-K prefix partials (when prefix non-empty)
    m_pref = -1.0e30
    l_pref = 0.0
    acc_pref = tl.zeros((128,), dtype=tl.float32)
    if HAS_PREFIX:
        lse_base = (b_i64 * (H_Q * M_TREE) + rq_i64) * SPLIT_K
        out_base = (b_i64 * (H_Q * M_TREE) + rq_i64) * (SPLIT_K * D_C)
        for sk in range(0, SPLIT_K):
            lse_k = tl.load(Part_lse_ptr + lse_base + sk)
            valid = lse_k > -1.0e29
            m_new = tl.maximum(m_pref, lse_k)
            alpha = tl.where(m_pref > -1.0e29, tl.exp(m_pref - m_new), 0.0)
            w_k = tl.where(valid, tl.exp(lse_k - m_new), 0.0)
            p_v = tl.load(Part_out_ptr + out_base + sk * D_C + vd_off)
            acc_pref = acc_pref * alpha + p_v * w_k
            l_pref = l_pref * alpha + w_k
            m_pref = m_new

    # 2. Exact speculative tree-suffix attention using 1-int32 ancestor bitmask (0 HBM mask matrix)
    anc_i32 = tl.load(Anc_mask_ptr + b_i64 * M_TREE + m_idx)
    q_row_base = (b_i64 * (H_Q * M_TREE) + rq_i64) * D_C
    qr_row_base = (b_i64 * (H_Q * M_TREE) + rq_i64) * D_R
    ct_batch = b_i64 * M_TREE * D_C
    kt_batch = b_i64 * M_TREE * D_R

    m_all = m_pref
    l_all = l_pref
    acc_all = acc_pref

    for j in range(0, M_TREE):
        is_anc = ((anc_i32 >> j) & 1) != 0
        if is_anc:
            dot_val = 0.0
            for d0 in tl.static_range(0, D_C, 128):
                qd = tl.load(Q_nope_flat_ptr + q_row_base + d0 + offs_d).to(tl.float32)
                cd = tl.load(C_tree_ptr + ct_batch + j * D_C + d0 + offs_d).to(tl.float32)
                dot_val += tl.sum(qd * cd, axis=0)
            offs_r = tl.arange(0, D_R)
            qrd = tl.load(Q_rope_flat_ptr + qr_row_base + offs_r).to(tl.float32)
            krd = tl.load(K_rope_tree_ptr + kt_batch + j * D_R + offs_r).to(tl.float32)
            score_j = (dot_val + tl.sum(qrd * krd, axis=0)) * sm_scale

            m_new = tl.maximum(m_all, score_j)
            alpha = tl.where(m_all > -1.0e29, tl.exp(m_all - m_new), 0.0)
            p_j = tl.exp(score_j - m_new)
            v_slice = tl.load(C_tree_ptr + ct_batch + j * D_C + vd_off).to(tl.float32)
            acc_all = acc_all * alpha + v_slice * p_j
            l_all = l_all * alpha + p_j
            m_all = m_new

    out_off = ((b_i64 * M_TREE + m_idx) * H_Q + h_idx) * D_C + vd_off
    tl.store(Out_ptr + out_off, acc_all / tl.maximum(l_all, 1.0e-30))


def triton_absorbed_mla_int4_fp8_tree_verify(
    q_nope: torch.Tensor,
    c_packed: torch.Tensor,
    c_scale: torch.Tensor,
    q_rope: torch.Tensor,
    k_rope_q: torch.Tensor,
    k_rope_scale: torch.Tensor,
    c_tree: torch.Tensor,
    k_rope_tree: torch.Tensor,
    anc_mask_i32: torch.Tensor,
    sm_scale: float = 1.0,
    block_qh: int = 16,
    block_t: int = 64,
    split_k: Optional[int] = None,
    num_warps: int = 8,
    workspace: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
    out: Optional[torch.Tensor] = None,
    return_hw_stats: bool = False,
):
    """Launch 29th zero-spill Triton kernel: single-pass bitmask tree-verify Absorbed-MLA INT4+FP8."""
    bsz, m_tree, h_q, d_c = q_nope.shape
    t_prefix = int(c_packed.shape[1])
    d_r = int(q_rope.shape[-1])
    if d_c not in (256, 512):
        raise ValueError(f"Kernel #29 supports d_c in (256, 512), got {d_c}")
    if m_tree < 1 or m_tree > 16:
        raise ValueError(f"m_tree must be in [1, 16], got {m_tree}")
    if block_qh != 16:
        raise ValueError(f"block_qh must be 16 for zero-spill Tensor-Core tile, got {block_qh}")
    if d_r < 16 or (d_r & (d_r - 1)) != 0:
        raise ValueError(f"d_r={d_r} must be a power of 2 >= 16")

    r_q = h_q * m_tree
    num_qg = triton.cdiv(r_q, block_qh)
    has_prefix = t_prefix > 0
    num_tiles = triton.cdiv(t_prefix, block_t) if has_prefix else 1
    if split_k is None:
        eff_split_k = 1 if (not has_prefix or t_prefix <= 256) else min(32, num_tiles)
    else:
        eff_split_k = int(split_k)
        if eff_split_k < 1:
            raise ValueError(f"split_k must be >= 1, got {eff_split_k}")
    split_chunk = triton.cdiv(num_tiles, eff_split_k) * block_t if has_prefix else 0

    q_nope_flat = q_nope.permute(0, 2, 1, 3).contiguous().view(bsz, r_q, d_c)
    q_rope_flat = q_rope.permute(0, 2, 1, 3).contiguous().view(bsz, r_q, d_r)

    if out is None:
        out = torch.empty((bsz, m_tree, h_q, d_c), device=q_nope.device, dtype=torch.float32)

    if workspace is not None:
        part_out, part_lse = workspace
    else:
        part_out = torch.empty((bsz, r_q, eff_split_k, d_c), device=q_nope.device, dtype=torch.float32)
        part_lse = torch.empty((bsz, r_q, eff_split_k), device=q_nope.device, dtype=torch.float32)

    ck1 = None
    if has_prefix:
        c_i32 = c_packed.contiguous().view(torch.int32)
        ck1 = absorbed_mla_int4_fp8_tree_prefix_stage1_kernel[(bsz, num_qg, eff_split_k)](
            q_nope_flat,
            c_i32,
            c_scale.contiguous(),
            q_rope_flat,
            k_rope_q.contiguous(),
            k_rope_scale.contiguous(),
            part_out,
            part_lse,
            t_prefix,
            float(sm_scale),
            split_chunk,
            R_Q=r_q,
            D_C=d_c,
            D_R=d_r,
            BLOCK_QH=block_qh,
            BLOCK_T=block_t,
            SPLIT_K=eff_split_k,
            num_warps=num_warps,
            num_stages=1,
        )

    ck2 = absorbed_mla_tree_splitk_suffix_reduce_kernel[(bsz, r_q, d_c // 128)](
        part_out,
        part_lse,
        q_nope_flat,
        q_rope_flat,
        c_tree.contiguous(),
        k_rope_tree.contiguous(),
        anc_mask_i32.contiguous(),
        out,
        float(sm_scale),
        H_Q=h_q,
        M_TREE=m_tree,
        D_C=d_c,
        D_R=d_r,
        SPLIT_K=eff_split_k,
        HAS_PREFIX=has_prefix,
        num_warps=4,
        num_stages=1,
    )

    if return_hw_stats:
        hw2 = _extract_kernel_hw_stats(ck2)
        if ck1 is not None:
            hw = _extract_kernel_hw_stats(ck1)
            hw["stage2_n_regs"] = hw2["n_regs"]
            hw["stage2_n_spills"] = hw2["n_spills"]
            hw["n_spills"] = max(hw["n_spills"], hw2["n_spills"])
        else:
            hw = hw2
        return out, hw
    return out


# =============================================================================
# Kernel #30 (v1.6.0): Single-CTA Fused EBM MALA / ULA Langevin Step
# =============================================================================

@triton.jit
def ebm_mala_langevin_fused_step_kernel(
    X_ptr,            # [N, D] fp32
    Means_ptr,        # [K, D] fp32
    LogW_ptr,         # [K] fp32
    Noise_ptr,        # [N, D] fp32 standard normal
    U_rand_ptr,       # [N] fp32 uniform (0, 1)
    X_next_ptr,       # [N, D] fp32
    Accepted_ptr,     # [N] fp32 (0.0 / 1.0)
    Energy_ptr,       # [N] fp32
    n_chains,
    step_size,
    sqrt_step,
    inv_var,
    K_MODES: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_D: tl.constexpr,
    USE_MH: tl.constexpr,
):
    """30th kernel: Single-CTA fused EBM Metropolis-Adjusted Langevin (MALA) / ULA MCMC step."""
    pid = tl.program_id(0)
    offs_n = pid * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_d = tl.arange(0, BLOCK_D)
    n_mask = offs_n < n_chains

    row_off = offs_n[:, None] * BLOCK_D + offs_d[None, :]
    x = tl.load(X_ptr + row_off, mask=n_mask[:, None], other=0.0).to(tl.float32)
    z = tl.load(Noise_ptr + row_off, mask=n_mask[:, None], other=0.0).to(tl.float32)

    m_x = tl.full((BLOCK_N,), -1.0e30, dtype=tl.float32)
    l_x = tl.zeros((BLOCK_N,), dtype=tl.float32)
    mu_acc_x = tl.zeros((BLOCK_N, BLOCK_D), dtype=tl.float32)

    for k in range(0, K_MODES):
        mu_k = tl.load(Means_ptr + k * BLOCK_D + offs_d).to(tl.float32)
        lw_k = tl.load(LogW_ptr + k).to(tl.float32)
        diff = x - mu_k[None, :]
        dist2 = tl.sum(diff * diff, axis=1)
        log_comp = lw_k - 0.5 * dist2 * inv_var
        m_new = tl.maximum(m_x, log_comp)
        alpha = tl.where(m_x > -1.0e29, tl.exp(m_x - m_new), 0.0)
        w = tl.exp(log_comp - m_new)
        mu_acc_x = mu_acc_x * alpha[:, None] + w[:, None] * mu_k[None, :]
        l_x = l_x * alpha + w
        m_x = m_new

    e_x = -(m_x + tl.log(tl.maximum(l_x, 1.0e-30)))
    mu_bar_x = mu_acc_x / tl.maximum(l_x, 1.0e-30)[:, None]
    score_x = (mu_bar_x - x) * inv_var

    drift_x = 0.5 * step_size * score_x
    y = x + drift_x + sqrt_step * z

    if USE_MH:
        m_y = tl.full((BLOCK_N,), -1.0e30, dtype=tl.float32)
        l_y = tl.zeros((BLOCK_N,), dtype=tl.float32)
        mu_acc_y = tl.zeros((BLOCK_N, BLOCK_D), dtype=tl.float32)

        for k in range(0, K_MODES):
            mu_k = tl.load(Means_ptr + k * BLOCK_D + offs_d).to(tl.float32)
            lw_k = tl.load(LogW_ptr + k).to(tl.float32)
            diff = y - mu_k[None, :]
            dist2 = tl.sum(diff * diff, axis=1)
            log_comp = lw_k - 0.5 * dist2 * inv_var
            m_new = tl.maximum(m_y, log_comp)
            alpha = tl.where(m_y > -1.0e29, tl.exp(m_y - m_new), 0.0)
            w = tl.exp(log_comp - m_new)
            mu_acc_y = mu_acc_y * alpha[:, None] + w[:, None] * mu_k[None, :]
            l_y = l_y * alpha + w
            m_y = m_new

        e_y = -(m_y + tl.log(tl.maximum(l_y, 1.0e-30)))
        mu_bar_y = mu_acc_y / tl.maximum(l_y, 1.0e-30)[:, None]
        score_y = (mu_bar_y - y) * inv_var

        fwd = y - x - drift_x
        bwd = x - y - 0.5 * step_size * score_y
        inv_2tau = 0.5 / step_size
        log_q_fwd = -tl.sum(fwd * fwd, axis=1) * inv_2tau
        log_q_bwd = -tl.sum(bwd * bwd, axis=1) * inv_2tau
        log_alpha = -e_y + e_x + log_q_bwd - log_q_fwd

        u = tl.load(U_rand_ptr + offs_n, mask=n_mask, other=1.0).to(tl.float32)
        accept = tl.log(tl.maximum(u, 1.0e-30)) < tl.minimum(0.0, log_alpha)
        x_out = tl.where(accept[:, None], y, x)
        acc_out = accept.to(tl.float32)
        e_out = tl.where(accept, e_y, e_x)
    else:
        x_out = y
        acc_out = tl.full((BLOCK_N,), 1.0, dtype=tl.float32)
        e_out = e_x

    tl.store(X_next_ptr + row_off, x_out, mask=n_mask[:, None])
    tl.store(Accepted_ptr + offs_n, acc_out, mask=n_mask)
    tl.store(Energy_ptr + offs_n, e_out, mask=n_mask)


def triton_ebm_mala_langevin_step(
    x: torch.Tensor,
    means: torch.Tensor,
    log_weights: torch.Tensor,
    noise: torch.Tensor,
    u_rand: torch.Tensor,
    step_size: float,
    inv_var: float = 1.0,
    use_mh: bool = True,
    block_n: int = 32,
    num_warps: int = 4,
    out_buffers: Optional[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = None,
    return_hw_stats: bool = False,
):
    """Launch 30th zero-spill Triton kernel: fused single-CTA EBM MALA / ULA Langevin step."""
    n_chains, dim = x.shape
    k_modes = int(means.shape[0])
    if dim not in (16, 32, 64):
        raise ValueError(f"Kernel #30 supports D in (16, 32, 64), got {dim}")
    if k_modes < 1 or k_modes > 32:
        raise ValueError(f"k_modes must be in [1, 32], got {k_modes}")
    if step_size <= 0.0 or inv_var <= 0.0:
        raise ValueError("step_size and inv_var must be > 0")

    if out_buffers is not None:
        x_next, accepted, energy = out_buffers
    else:
        x_next = torch.empty_like(x)
        accepted = torch.empty((n_chains,), device=x.device, dtype=torch.float32)
        energy = torch.empty((n_chains,), device=x.device, dtype=torch.float32)

    grid = (triton.cdiv(n_chains, block_n),)
    ck = ebm_mala_langevin_fused_step_kernel[grid](
        x.contiguous(),
        means.contiguous(),
        log_weights.contiguous(),
        noise.contiguous(),
        u_rand.contiguous(),
        x_next,
        accepted,
        energy,
        n_chains,
        float(step_size),
        float(step_size ** 0.5),
        float(inv_var),
        K_MODES=k_modes,
        BLOCK_N=block_n,
        BLOCK_D=dim,
        USE_MH=bool(use_mh),
        num_warps=num_warps,
        num_stages=1,
    )
    if return_hw_stats:
        return (x_next, accepted, energy), _extract_kernel_hw_stats(ck)
    return x_next, accepted, energy


# =============================================================================
# Kernel #31 (v1.7.0): Fused s-means Spherical-Energy Clustering Assignment
# =============================================================================


@triton.jit
def smeans_spherical_energy_assign_kernel(
    X_ptr,            # [N, D] fp32
    CEff_ptr,         # [K, D] fp32 pre-scaled centroids: c_k * (2 + gamma_s / ||c_k||)
    CBias_ptr,        # [K] fp32 bias: -(1 - lambda_e) * ||c_k||^2
    Labels_ptr,       # [N] int32
    BestScore_ptr,    # [N] fp32
    NewCSum_ptr,      # [K, D] fp32 (used only when ACCUMULATE_CENTROIDS=True)
    NewCCount_ptr,    # [K] fp32 (used only when ACCUMULATE_CENTROIDS=True)
    n_points,
    n_clusters,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    BLOCK_D: tl.constexpr,
    ACCUMULATE_CENTROIDS: tl.constexpr,
):
    """31st kernel: Fused dual-limb BF16 Tensor-Core s-means assignment (zero [N, K] HBM buffer)."""
    pid = tl.program_id(0)
    offs_n = pid * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_d = tl.arange(0, BLOCK_D)
    n_mask = offs_n < n_points

    x_ptrs = X_ptr + offs_n[:, None] * BLOCK_D + offs_d[None, :]
    x = tl.load(x_ptrs, mask=n_mask[:, None], other=0.0).to(tl.float32)
    x_hi = x.to(tl.bfloat16)
    x_lo = (x - x_hi.to(tl.float32)).to(tl.bfloat16)

    best_score = tl.full((BLOCK_N,), -1.0e30, dtype=tl.float32)
    best_label = tl.zeros((BLOCK_N,), dtype=tl.int32)

    for k0 in range(0, n_clusters, BLOCK_K):
        offs_k = k0 + tl.arange(0, BLOCK_K)
        k_mask = offs_k < n_clusters
        ce_ptrs = CEff_ptr + offs_k[:, None] * BLOCK_D + offs_d[None, :]
        ce = tl.load(ce_ptrs, mask=k_mask[:, None], other=0.0).to(tl.float32)
        ce_hi = ce.to(tl.bfloat16)
        ce_lo = (ce - ce_hi.to(tl.float32)).to(tl.bfloat16)
        bias = tl.load(CBias_ptr + offs_k, mask=k_mask, other=-1.0e30).to(tl.float32)

        scores = (
            tl.dot(x_hi, tl.trans(ce_hi))
            + tl.dot(x_hi, tl.trans(ce_lo))
            + tl.dot(x_lo, tl.trans(ce_hi))
            + bias[None, :]
        )
        scores = tl.where(k_mask[None, :], scores, -1.0e30)
        tile_max = tl.max(scores, axis=1)
        tile_arg = tl.argmax(scores, axis=1).to(tl.int32) + k0

        better = tile_max > best_score
        best_score = tl.where(better, tile_max, best_score)
        best_label = tl.where(better, tile_arg, best_label)

    tl.store(Labels_ptr + offs_n, best_label, mask=n_mask)
    tl.store(BestScore_ptr + offs_n, best_score, mask=n_mask)

    if ACCUMULATE_CENTROIDS:
        x_reload = tl.load(x_ptrs, mask=n_mask[:, None], other=0.0).to(tl.float32)
        tl.atomic_add(NewCCount_ptr + best_label, 1.0, mask=n_mask)
        tl.atomic_add(
            NewCSum_ptr + best_label[:, None] * BLOCK_D + offs_d[None, :],
            x_reload,
            mask=n_mask[:, None],
        )


def triton_smeans_spherical_energy_step(
    x: torch.Tensor,
    centroids: torch.Tensor,
    lambda_e: float = 0.25,
    gamma_s: float = 0.5,
    lr: float = 1.0,
    accumulate: bool = True,
    block_n: int = 16,
    block_k: int = 32,
    num_warps: int = 4,
    out_buffers: Optional[Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]] = None,
    return_hw_stats: bool = False,
):
    """Launch 31st zero-spill Triton kernel: fused s-means spherical-energy assignment & update."""
    n_points, dim = x.shape
    n_clusters, c_dim = centroids.shape
    if dim != c_dim or dim not in (64, 128):
        raise ValueError(f"Kernel #31 requires matching D in (64, 128), got {dim} and {c_dim}")

    x_f = x.contiguous().float()
    c_f = centroids.contiguous().float()
    c_norms = torch.linalg.norm(c_f, dim=1)
    c_eff = c_f * (2.0 + float(gamma_s) / (c_norms + 1.0e-8)).unsqueeze(1)
    c_bias = -(1.0 - float(lambda_e)) * (c_norms * c_norms)

    if out_buffers is not None:
        labels, best_scores, new_c_sum, new_c_count = out_buffers
        if accumulate:
            new_c_sum.zero_()
            new_c_count.zero_()
    else:
        labels = torch.empty((n_points,), device=x.device, dtype=torch.int32)
        best_scores = torch.empty((n_points,), device=x.device, dtype=torch.float32)
        new_c_sum = torch.zeros((n_clusters, dim), device=x.device, dtype=torch.float32)
        new_c_count = torch.zeros((n_clusters,), device=x.device, dtype=torch.float32)

    grid = (triton.cdiv(n_points, block_n),)
    ck = smeans_spherical_energy_assign_kernel[grid](
        x_f,
        c_eff.contiguous(),
        c_bias.contiguous(),
        labels,
        best_scores,
        new_c_sum,
        new_c_count,
        n_points,
        n_clusters,
        BLOCK_N=block_n,
        BLOCK_K=block_k,
        BLOCK_D=dim,
        ACCUMULATE_CENTROIDS=bool(accumulate),
        num_warps=num_warps,
        num_stages=1,
    )

    if accumulate:
        non_empty = new_c_count > 0.0
        safe_cnt = torch.clamp(new_c_count, min=1.0).unsqueeze(1)
        target_c = torch.where(non_empty.unsqueeze(1), new_c_sum / safe_cnt, c_f)
        next_centroids = (1.0 - float(lr)) * c_f + float(lr) * target_c
    else:
        next_centroids = c_f

    if return_hw_stats:
        return (labels, best_scores, next_centroids), _extract_kernel_hw_stats(ck)
    return labels, best_scores, next_centroids


# =============================================================================
# Kernel #32 (v1.7.0): Fused Princen-Bradley MDCT + CodeAudio + SynthID + IMDCT
# =============================================================================


def build_mdct_princen_bradley_basis_torch(
    m_bins: int = 64,
    device: str | torch.device = "cuda",
) -> torch.Tensor:
    """Build exact FP64->FP32 Princen-Bradley sine-window MDCT basis of shape `[2*M, M]`."""
    win_len = 2 * m_bins
    n = torch.arange(win_len, dtype=torch.float64)
    k = torch.arange(m_bins, dtype=torch.float64)
    window = torch.sin(math.pi / win_len * (n + 0.5))
    phase = (math.pi / m_bins) * (n[:, None] + 0.5 + 0.5 * m_bins) * (k[None, :] + 0.5)
    basis = math.sqrt(2.0 / m_bins) * window[:, None] * torch.cos(phase)
    return basis.to(device=device, dtype=torch.float32).contiguous()


def overlap_add_50pct_torch(recon_frames: torch.Tensor) -> torch.Tensor:
    """50% overlap-add synthesis from `[n_frames, 2*M]` windowed IMDCT frames."""
    n_frames, win_len = recon_frames.shape
    hop = win_len // 2
    out_len = (n_frames + 1) * hop
    sig = torch.zeros((out_len,), device=recon_frames.device, dtype=torch.float32)
    idx = torch.arange(win_len, device=recon_frames.device)
    starts = torch.arange(n_frames, device=recon_frames.device) * hop
    flat_idx = (starts[:, None] + idx[None, :]).reshape(-1)
    sig.scatter_add_(0, flat_idx, recon_frames.float().reshape(-1))
    return sig


@triton.jit
def mdct_codeaudio_synthid_fused_kernel(
    Frames_ptr,       # [F, 128] fp32
    Basis_ptr,        # [128, 64] fp32
    WmKey_ptr,        # [64] fp32 ({-1, 0, +1})
    CoeffsOut_ptr,    # [F, 64] fp32
    ReconOut_ptr,     # [F, 128] fp32
    ZScoreOut_ptr,    # [F] fp32
    n_frames,
    wm_strength,
    quant_max,
    BLOCK_F: tl.constexpr,
    WIN_LEN: tl.constexpr,
    M_BINS: tl.constexpr,
    EMBED_WM: tl.constexpr,
    DO_QUANT: tl.constexpr,
):
    """32nd kernel: Single-CTA fused MDCT + SynthID spread-spectrum + CodeAudio quant + IMDCT."""
    pid = tl.program_id(0)
    offs_f = pid * BLOCK_F + tl.arange(0, BLOCK_F)
    offs_n = tl.arange(0, WIN_LEN)
    offs_k = tl.arange(0, M_BINS)
    f_mask = offs_f < n_frames

    frames = tl.load(
        Frames_ptr + offs_f[:, None] * WIN_LEN + offs_n[None, :],
        mask=f_mask[:, None],
        other=0.0,
    ).to(tl.float32)
    basis = tl.load(Basis_ptr + offs_n[:, None] * M_BINS + offs_k[None, :]).to(tl.float32)
    wm_key = tl.load(WmKey_ptr + offs_k).to(tl.float32)

    f_hi = frames.to(tl.bfloat16)
    f_lo = (frames - f_hi.to(tl.float32)).to(tl.bfloat16)
    b_hi = basis.to(tl.bfloat16)
    b_lo = (basis - b_hi.to(tl.float32)).to(tl.bfloat16)

    coeffs = (
        tl.dot(f_hi, b_hi)
        + tl.dot(f_hi, b_lo)
        + tl.dot(f_lo, b_hi)
    )

    wm_mask_f = (wm_key != 0.0).to(tl.float32)
    wm_count = tl.maximum(tl.sum(wm_mask_f), 1.0)

    if EMBED_WM:
        frame_rms = tl.sqrt(tl.sum(coeffs * coeffs, axis=1) / M_BINS + 1.0e-12)
        coeffs = coeffs + wm_strength * frame_rms[:, None] * wm_key[None, :]

    if DO_QUANT:
        abs_c = tl.abs(coeffs)
        scale = tl.maximum(tl.max(abs_c, axis=1) / quant_max, 1.0e-8)
        u = coeffs / scale[:, None]
        q_mag = tl.floor(tl.abs(u) + 0.5)
        q = q_mag * tl.where(u >= 0.0, 1.0, -1.0)
        q = tl.minimum(tl.maximum(q, -quant_max), quant_max)
        coeffs = q * scale[:, None]

    dot_wm = tl.sum(coeffs * wm_key[None, :], axis=1)
    mid_e = tl.sum((coeffs * coeffs) * wm_mask_f[None, :], axis=1)
    mid_std = tl.sqrt(mid_e / wm_count + 1.0e-12)
    z_score = dot_wm / (mid_std * tl.sqrt(wm_count) + 1.0e-12)

    c_hi = coeffs.to(tl.bfloat16)
    c_lo = (coeffs - c_hi.to(tl.float32)).to(tl.bfloat16)
    basis_r = tl.load(Basis_ptr + offs_n[:, None] * M_BINS + offs_k[None, :]).to(tl.float32)
    br_hi = basis_r.to(tl.bfloat16)
    br_lo = (basis_r - br_hi.to(tl.float32)).to(tl.bfloat16)
    recon = (
        tl.dot(c_hi, tl.trans(br_hi))
        + tl.dot(c_hi, tl.trans(br_lo))
        + tl.dot(c_lo, tl.trans(br_hi))
    )

    tl.store(
        CoeffsOut_ptr + offs_f[:, None] * M_BINS + offs_k[None, :],
        coeffs,
        mask=f_mask[:, None],
    )
    tl.store(
        ReconOut_ptr + offs_f[:, None] * WIN_LEN + offs_n[None, :],
        recon,
        mask=f_mask[:, None],
    )
    tl.store(ZScoreOut_ptr + offs_f, z_score, mask=f_mask)


def triton_mdct_codeaudio_synthid(
    frames: torch.Tensor,
    basis: torch.Tensor,
    wm_key: torch.Tensor,
    wm_strength: float = 0.0,
    quant_max: float = 0.0,
    block_f: int = 16,
    num_warps: int = 8,
    out_buffers: Optional[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = None,
    return_hw_stats: bool = False,
):
    """Launch 32nd zero-spill Triton kernel: fused MDCT + SynthID + CodeAudio quant + IMDCT."""
    n_frames, win_len = frames.shape
    m_bins = int(basis.shape[1])
    if win_len != 128 or m_bins != 64:
        raise ValueError(f"Kernel #32 supports WIN_LEN=128, M_BINS=64; got ({win_len}, {m_bins})")

    if out_buffers is not None:
        coeffs_out, recon_out, z_out = out_buffers
    else:
        coeffs_out = torch.empty((n_frames, m_bins), device=frames.device, dtype=torch.float32)
        recon_out = torch.empty((n_frames, win_len), device=frames.device, dtype=torch.float32)
        z_out = torch.empty((n_frames,), device=frames.device, dtype=torch.float32)

    grid = (triton.cdiv(n_frames, block_f),)
    ck = mdct_codeaudio_synthid_fused_kernel[grid](
        frames.contiguous().float(),
        basis.contiguous().float(),
        wm_key.contiguous().float(),
        coeffs_out,
        recon_out,
        z_out,
        n_frames,
        float(wm_strength),
        float(quant_max),
        BLOCK_F=block_f,
        WIN_LEN=128,
        M_BINS=64,
        EMBED_WM=bool(wm_strength > 0.0),
        DO_QUANT=bool(quant_max > 0.0),
        num_warps=num_warps,
        num_stages=1,
    )
    if return_hw_stats:
        return (coeffs_out, recon_out, z_out), _extract_kernel_hw_stats(ck)
    return coeffs_out, recon_out, z_out
