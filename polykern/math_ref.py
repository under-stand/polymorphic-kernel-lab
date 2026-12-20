"""Exact FP32/FP64 mathematical reference and roofline memory-traffic analyzer.

Implements:
1. Pure-NumPy exact FP64/FP32 reference for GQA dense attention decode and
   Ark selective-softmax + recurrent linear-summary hybrid decode with the
   overflow-proof shared log-domain normalizer:
       m_* = max(m_exact, 0.0)
       y = (exp(m_exact - m_*) * u_exact + exp(-m_*) * u_lin)
           / (exp(m_exact - m_*) * l_exact + exp(-m_*) * d_lin + eps)
2. Analytical SIMT tile activation probability `1 - (1 - p)^BLOCK_N` showing why
   fine-grained scattered token sparsity (`p = 12.5%`, i.e., 87.5% token sparsity)
   still activates 99.98% of `BLOCK_N=64` tiles (the "Sparse Attention Trap"),
   whereas write-time stream compaction reduces active KV bytes linearly to `p`.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import math
from typing import Dict

import numpy as np


def elu_plus_one(x: np.ndarray) -> np.ndarray:
    """Strictly positive feature map phi(x) = ELU(x) + 1 > 0 for linear attention."""
    x64 = np.asarray(x, dtype=np.float64)
    return np.where(x64 >= 0.0, x64 + 1.0, np.exp(np.clip(x64, -80.0, 0.0)))


def tile_activation_rate(keep_ratio: float, block_n: int) -> float:
    """Probability that a tile of size `block_n` contains >= 1 kept token under IID keep_ratio."""
    if not (0.0 <= keep_ratio <= 1.0):
        raise ValueError("keep_ratio must be in [0, 1]")
    if block_n <= 0:
        raise ValueError("block_n must be positive")
    if keep_ratio == 0.0:
        return 0.0
    if keep_ratio == 1.0:
        return 1.0
    return float(1.0 - ((1.0 - keep_ratio) ** block_n))


@dataclass(frozen=True)
class AnalyticalBandwidthReport:
    batch_size: int
    num_q_heads: int
    num_kv_heads: int
    head_dim: int
    seq_len: int
    keep_ratio: float
    block_n: int
    dense_gqa_kv_bytes: int
    naive_per_head_kv_bytes: int
    scattered_sparse_effective_kv_bytes: int
    ark_compacted_total_bytes: int
    scattered_tile_active_prob: float
    theoretical_ark_bandwidth_speedup_vs_dense: float

    def to_dict(self) -> Dict[str, object]:
        return asdict(self)


def analyze_attention_memory_traffic(
    batch_size: int,
    num_q_heads: int,
    num_kv_heads: int,
    head_dim: int,
    seq_len: int,
    keep_ratio: float = 0.125,
    block_n: int = 64,
    elem_bytes: int = 2,
) -> AnalyticalBandwidthReport:
    """Compute exact byte traffic across naive per-head, GQA dense, sparse-trap, and Ark."""
    gqa_group = num_q_heads // num_kv_heads
    if gqa_group * num_kv_heads != num_q_heads:
        raise ValueError("num_q_heads must be divisible by num_kv_heads")

    # 1) GQA-shared dense FlashDecoding reads K and V once per (batch, kv_head)
    dense_kv_bytes = batch_size * num_kv_heads * seq_len * head_dim * 2 * elem_bytes
    # 2) Naive per-q-head kernel without GQA group sharing reads K and V `gqa_group` times
    naive_kv_bytes = dense_kv_bytes * gqa_group

    # 3) Fine-grained scattered token mask: reads mask (1B/token) + every tile with >=1 hit
    active_prob = tile_activation_rate(keep_ratio, block_n)
    mask_bytes = batch_size * num_kv_heads * seq_len * 1
    scattered_kv_bytes = int(round(dense_kv_bytes * active_prob)) + mask_bytes

    # 4) Ark write-time stream-compacted landmarks + O(D^2) recurrent state (S_lin, z_lin)
    kept_tokens = int(round(seq_len * keep_ratio))
    compacted_kv_bytes = (
        batch_size * num_kv_heads * kept_tokens * head_dim * 2 * elem_bytes
    )
    linear_state_bytes = (
        batch_size * num_kv_heads * (head_dim * head_dim + head_dim) * elem_bytes
    )
    ark_total = compacted_kv_bytes + linear_state_bytes
    speedup = dense_kv_bytes / max(1, ark_total)

    return AnalyticalBandwidthReport(
        batch_size=batch_size,
        num_q_heads=num_q_heads,
        num_kv_heads=num_kv_heads,
        head_dim=head_dim,
        seq_len=seq_len,
        keep_ratio=keep_ratio,
        block_n=block_n,
        dense_gqa_kv_bytes=dense_kv_bytes,
        naive_per_head_kv_bytes=naive_kv_bytes,
        scattered_sparse_effective_kv_bytes=scattered_kv_bytes,
        ark_compacted_total_bytes=ark_total,
        scattered_tile_active_prob=active_prob,
        theoretical_ark_bandwidth_speedup_vs_dense=speedup,
    )


def reference_dense_decode_np(
    q: np.ndarray,
    k: np.ndarray,
    v: np.ndarray,
) -> np.ndarray:
    """Exact FP64 GQA dense attention decode reference.

    Args:
        q: [B, H_q, D]
        k: [B, H_kv, L, D]
        v: [B, H_kv, L, D]
    Returns:
        out: [B, H_q, D] in float32
    """
    q64 = np.asarray(q, dtype=np.float64)
    k64 = np.asarray(k, dtype=np.float64)
    v64 = np.asarray(v, dtype=np.float64)
    bsz, h_q, dim = q64.shape
    _, h_kv, _, _ = k64.shape
    group = h_q // h_kv
    scale = 1.0 / math.sqrt(dim)

    out = np.zeros((bsz, h_q, dim), dtype=np.float64)
    for b in range(bsz):
        for hk in range(h_kv):
            q_grp = q64[b, hk * group : (hk + 1) * group, :]  # [G, D]
            scores = (q_grp @ k64[b, hk].T) * scale  # [G, L]
            m = np.max(scores, axis=-1, keepdims=True)
            w = np.exp(scores - m)
            p = w / np.sum(w, axis=-1, keepdims=True)
            out[b, hk * group : (hk + 1) * group, :] = p @ v64[b, hk]
    return out.astype(np.float32)


def build_linear_summary_np(
    k_residual: np.ndarray,
    v_residual: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Pre-accumulate O(D^2) linear state S_lin [B, H_kv, D, D] and z_lin [B, H_kv, D]."""
    k64 = np.asarray(k_residual, dtype=np.float64)
    v64 = np.asarray(v_residual, dtype=np.float64)
    bsz, h_kv, seq_r, dim = k64.shape
    if seq_r == 0:
        return (
            np.zeros((bsz, h_kv, dim, dim), dtype=np.float32),
            np.zeros((bsz, h_kv, dim), dtype=np.float32),
        )
    phi_k = elu_plus_one(k64)  # [B, H_kv, R, D]
    s_lin = np.einsum("bhrd,bhre->bhde", phi_k, v64)
    z_lin = np.sum(phi_k, axis=2)
    return s_lin.astype(np.float32), z_lin.astype(np.float32)


def reference_ark_selective_decode_np(
    q: np.ndarray,
    k_exact: np.ndarray,
    v_exact: np.ndarray,
    s_lin: np.ndarray,
    z_lin: np.ndarray,
    eps: float = 1e-6,
) -> np.ndarray:
    """Exact FP64 reference for Ark selective-softmax + linear-summary shared normalizer.

    Args:
        q: [B, H_q, D]
        k_exact: [B, H_kv, M, D] (stream-compacted exact landmark keys, M >= 0)
        v_exact: [B, H_kv, M, D]
        s_lin: [B, H_kv, D, D] recurrent linear state over non-landmark tokens
        z_lin: [B, H_kv, D] recurrent normalizer vector over non-landmark tokens
    Returns:
        out: [B, H_q, D] in float32
    """
    q64 = np.asarray(q, dtype=np.float64)
    ke64 = np.asarray(k_exact, dtype=np.float64)
    ve64 = np.asarray(v_exact, dtype=np.float64)
    sl64 = np.asarray(s_lin, dtype=np.float64)
    zl64 = np.asarray(z_lin, dtype=np.float64)

    bsz, h_q, dim = q64.shape
    _, h_kv, num_exact, _ = ke64.shape
    group = h_q // h_kv
    scale = 1.0 / math.sqrt(dim)

    out = np.zeros((bsz, h_q, dim), dtype=np.float64)
    for b in range(bsz):
        for hk in range(h_kv):
            q_grp = q64[b, hk * group : (hk + 1) * group, :]  # [G, D]
            phi_q = elu_plus_one(q_grp * scale)  # [G, D], normalized query scale
            u_lin = phi_q @ sl64[b, hk]  # [G, D]
            d_lin = phi_q @ zl64[b, hk]  # [G]

            if num_exact > 0:
                scores = (q_grp @ ke64[b, hk].T) * scale  # [G, M]
                m_ex = np.max(scores, axis=-1)  # [G]
                m_star = np.maximum(m_ex, 0.0)  # [G]
                w_ex = np.exp(scores - m_ex[:, None])  # [G, M]
                u_ex = w_ex @ ve64[b, hk]  # [G, D]
                l_ex = np.sum(w_ex, axis=-1)  # [G]
                alpha_ex = np.exp(m_ex - m_star)  # [G] in (0, 1]
                alpha_lin = np.exp(-m_star)  # [G] in (0, 1]
            else:
                u_ex = np.zeros_like(u_lin)
                l_ex = np.zeros_like(d_lin)
                alpha_ex = np.zeros_like(d_lin)
                alpha_lin = np.ones_like(d_lin)

            numer = alpha_ex[:, None] * u_ex + alpha_lin[:, None] * u_lin
            denom = alpha_ex * l_ex + alpha_lin * d_lin + eps
            out[b, hk * group : (hk + 1) * group, :] = numer / denom[:, None]

    return out.astype(np.float32)
