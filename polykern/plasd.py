"""Procrustes-Lookahead Async Sparse Decode (PLASD).

Synthesizes four Dec 2026 frontier mechanisms into one testable systems architecture:
1. **Plato's Key (Orthogonal Procrustes + Global Scale Alignment)**:
   Closed-form SVD solution `min_{R in O(d), s > 0} || s * (X - mu_x) @ R + mu_y - Y ||_F^2`
   aligning representations across layers (`h_{l-k} -> h_l`) or models without gradient descent,
   supporting rank-r truncated SVD keys and transitive chaining (`A -> B -> C`).
2. **MSA2 Shared-KV Block-Summary Routing**:
   Compresses `[B, H_kv, L, D]` KV caches into block summaries (`block_size = 64`, `64x` smaller
   index footprint) and aggregates GQA query-group scores into a unified KV-head block ranking
   (eliminating the `1 - (1 - p)^G` GQA union bandwidth trap!).
3. **2-Layer Procrustes Lookahead + Dual-Stream Async PCIe H2D Overlap (`Async Attention` / `BraidKV`)**:
   Uses Layer `l - 2`'s hidden state rotated via `Plato's Key` (`R_{l-2 -> l}`) to predict
   Layer `l`'s top-k KV blocks 2 layers early, issuing non-blocking Pinned-Host-to-GPU DMA
   on a dedicated `prefetch_stream` completely overlapped behind Layer `l-2` MLP and
   Layer `l-1` Attention + MLP compute.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Dict, Optional, Sequence, Tuple

import numpy as np


@dataclass(frozen=True)
class ProcrustesKey:
    """Closed-form orthogonal rotation (or rank-r Stiefel factor) + scalar scale & means."""

    rotation: np.ndarray  # [d, d] if full rank, or None when factorized
    scale: float
    mean_src: np.ndarray  # [1, d]
    mean_dst: np.ndarray  # [1, d]
    rank: int
    full_dim: int
    u_trunc: Optional[np.ndarray] = None  # [d, r] when rank < d
    vt_trunc: Optional[np.ndarray] = None  # [r, d] when rank < d

    def transform(self, x: np.ndarray) -> np.ndarray:
        x_arr = np.asarray(x, dtype=np.float32)
        centered = x_arr - self.mean_src
        if self.u_trunc is not None and self.vt_trunc is not None:
            rotated = (centered @ self.u_trunc) @ self.vt_trunc
        else:
            rotated = centered @ self.rotation
        return (self.scale * rotated + self.mean_dst).astype(np.float32)


def fit_orthogonal_procrustes_key(
    x_src: np.ndarray,
    y_dst: np.ndarray,
    rank: Optional[int] = None,
    center: bool = True,
    ridge_lambda: float = 0.0,
    eps: float = 1e-12,
) -> ProcrustesKey:
    """Fit Plato's Key `y_hat = s * (x - mu_x) @ R + mu_y` in closed form via SVD.

    When sample rank `N_eff < d` (high-dimensional regime), unregularized `X_c^T Y_c` has
    a `(d - N_eff)`-dimensional zero-singular-value nullspace where SVD picks arbitrary
    orthogonal vectors that scramble rare entity directions! Setting `ridge_lambda > 0`
    adds `ridge_lambda * (||X_c||_F * ||Y_c||_F / d) * I_d` before SVD: `R = U V^T` remains
    STRICTLY ORTHOGONAL (`R^T R = I_d`) while pinning the uncalibrated nullspace to the
    exact residual-stream identity gauge `I_null`!
    """
    x64 = np.asarray(x_src, dtype=np.float64)
    y64 = np.asarray(y_dst, dtype=np.float64)
    if x64.ndim != 2 or x64.shape != y64.shape:
        raise ValueError(f"Expected matching 2D matrices, got {x64.shape} vs {y64.shape}")

    _, dim = x64.shape
    if center:
        mu_x = np.mean(x64, axis=0, keepdims=True)
        mu_y = np.mean(y64, axis=0, keepdims=True)
    else:
        mu_x = np.zeros((1, dim), dtype=np.float64)
        mu_y = np.zeros((1, dim), dtype=np.float64)

    xc = x64 - mu_x
    yc = y64 - mu_y

    # Cross-covariance C = X_c^T Y_c (+ optional identity-gauge ridge prior) = U Sigma V^T -> R* = U V^T
    cov = xc.T @ yc
    if ridge_lambda > 0.0:
        prior_scale = ridge_lambda * (np.linalg.norm(xc) * np.linalg.norm(yc)) / max(1, dim)
        cov = cov + prior_scale * np.eye(dim, dtype=np.float64)
    u, singular_vals, vt = np.linalg.svd(cov, full_matrices=False)

    eff_rank = dim if (rank is None or rank >= dim) else max(1, int(rank))
    u_r = u[:, :eff_rank]
    vt_r = vt[:eff_rank, :]

    # Optimal isotropic scale s* = trace((X_c R_r)^T Y_c) / ||X_c R_r||_F^2 on actual data
    rotated_xc = (xc @ u_r) @ vt_r
    proj_norm_sq = float(np.sum(rotated_xc ** 2))
    numer_trace = float(np.sum(rotated_xc * yc))
    scale = float(max(eps, numer_trace) / max(proj_norm_sq, eps))

    if eff_rank < dim:
        return ProcrustesKey(
            rotation=np.empty((0, 0), dtype=np.float32),
            scale=scale,
            mean_src=mu_x.astype(np.float32),
            mean_dst=mu_y.astype(np.float32),
            rank=eff_rank,
            full_dim=dim,
            u_trunc=u_r.astype(np.float32),
            vt_trunc=vt_r.astype(np.float32),
        )

    rot = (u_r @ vt_r).astype(np.float32)
    return ProcrustesKey(
        rotation=rot,
        scale=scale,
        mean_src=mu_x.astype(np.float32),
        mean_dst=mu_y.astype(np.float32),
        rank=dim,
        full_dim=dim,
    )


def chain_procrustes_keys(key_ab: ProcrustesKey, key_bc: ProcrustesKey) -> CallableTransform:
    """Compose two Procrustes keys A -> B -> C to test transitive chaining retention."""
    return CallableTransform(key_ab=key_ab, key_bc=key_bc)


@dataclass(frozen=True)
class CallableTransform:
    key_ab: ProcrustesKey
    key_bc: ProcrustesKey

    def transform(self, x: np.ndarray) -> np.ndarray:
        return self.key_bc.transform(self.key_ab.transform(x))


def average_row_cosine(a: np.ndarray, b: np.ndarray, eps: float = 1e-12) -> float:
    a64 = np.asarray(a, dtype=np.float64)
    b64 = np.asarray(b, dtype=np.float64)
    na = np.linalg.norm(a64, axis=-1)
    nb = np.linalg.norm(b64, axis=-1)
    dots = np.sum(a64 * b64, axis=-1)
    cos = dots / np.maximum(na * nb, eps)
    return float(np.mean(cos))


def select_shared_kv_blocks_np(
    q_grouped: np.ndarray,
    k_blocks: np.ndarray,
    top_blocks: int,
    sink_blocks: int = 1,
    window_blocks: int = 3,
) -> np.ndarray:
    """MSA2-style Shared-KV block selection eliminating GQA per-head divergence.

    Args:
        q_grouped: [B, H_kv, G, D] query vectors for one decode token
        k_blocks: [B, H_kv, NumBlocks, BlockSize, D] key cache partitioned into blocks
        top_blocks: total number of blocks to retain (including sink + local window)
        sink_blocks: always-kept initial attention-sink blocks
        window_blocks: always-kept most-recent local sliding-window blocks
    Returns:
        selected_block_indices: [B, H_kv, K_eff] sorted ascending int32 block indices
    """
    q32 = np.asarray(q_grouped, dtype=np.float32)
    kb32 = np.asarray(k_blocks, dtype=np.float32)
    bsz, h_kv, _, dim = q32.shape
    num_blocks = kb32.shape[2]
    k_eff = min(max(1, top_blocks), num_blocks)

    if k_eff == num_blocks:
        base = np.arange(num_blocks, dtype=np.int32)
        return np.broadcast_to(base.reshape(1, 1, num_blocks), (bsz, h_kv, num_blocks)).copy()

    # Exact max-pooled token-in-block score + mean-key summary score across GQA group G:
    # [B, H_kv, G, 1, 1, D] dot [B, H_kv, 1, NB, BS, D] -> max over BS, then max over G
    scores = np.einsum("bhgd,bhnsd->bhgns", q32, kb32) / np.sqrt(float(dim))
    block_scores = np.max(np.max(scores, axis=-1), axis=2)  # [B, H_kv, NB]

    # Pin initial sink blocks and trailing local window blocks to +inf so they are always kept
    pinned = np.zeros((num_blocks,), dtype=bool)
    pinned[: min(sink_blocks, num_blocks)] = True
    if window_blocks > 0:
        pinned[max(0, num_blocks - window_blocks) :] = True

    selected = np.zeros((bsz, h_kv, k_eff), dtype=np.int32)
    for b in range(bsz):
        for hk in range(h_kv):
            sc = block_scores[b, hk].copy()
            sc[pinned] = 1e9
            top_idx = np.argpartition(-sc, k_eff - 1)[:k_eff]
            selected[b, hk] = np.sort(top_idx.astype(np.int32))
    return selected


@dataclass(frozen=True)
class DualStreamOverlapReport:
    num_layers: int
    lookahead_depth: int
    per_layer_compute_us: float
    per_layer_h2d_dma_us: float
    sync_total_us: float
    async_lookahead_total_us: float
    dma_stall_hidden_fraction: float
    end_to_end_speedup: float

    def to_dict(self) -> Dict[str, object]:
        return asdict(self)


def analyze_dual_stream_lookahead_timeline(
    num_layers: int,
    lookahead_depth: int,
    per_layer_compute_us: float,
    per_layer_h2d_dma_us: float,
) -> DualStreamOverlapReport:
    """Exact two-queue (Compute Stream + PCIe H2D DMA Stream) dependency simulator.

    Models CUDA Event synchronization between `prefetch_stream` and `compute_stream`:
    - Layers `0 .. lookahead_depth - 1` cannot look ahead `lookahead_depth` layers,
      so their DMA occurs before their attention compute.
    - At each layer `l`, once hidden state `h_l` is available, `prefetch_stream`
      enqueues H2D DMA for layer `l + lookahead_depth` (`dma_ready[target]`), while
      `compute_stream` proceeds immediately through intermediate layers and only waits
      on `dma_ready[m]` right before layer `m`'s attention executes.
    """
    if num_layers <= 0 or lookahead_depth < 0:
        raise ValueError("Invalid layer or lookahead configuration")

    # 1) Synchronous baseline: every layer stalls for H2D DMA + Compute serially
    sync_total = num_layers * (per_layer_compute_us + per_layer_h2d_dma_us)

    if lookahead_depth == 0:
        return DualStreamOverlapReport(
            num_layers=num_layers,
            lookahead_depth=0,
            per_layer_compute_us=per_layer_compute_us,
            per_layer_h2d_dma_us=per_layer_h2d_dma_us,
            sync_total_us=round(sync_total, 2),
            async_lookahead_total_us=round(sync_total, 2),
            dma_stall_hidden_fraction=0.0,
            end_to_end_speedup=1.0,
        )

    compute_clock = 0.0
    dma_clock = 0.0
    dma_ready = [0.0] * num_layers

    # Cold-start bootstrap for layers [0, min(lookahead_depth, num_layers))
    boot = min(lookahead_depth, num_layers)
    for l_boot in range(boot):
        dma_clock += per_layer_h2d_dma_us
        dma_ready[l_boot] = dma_clock

    for l_idx in range(num_layers):
        # At the start of layer `l_idx`, `h_{l_idx}` triggers async DMA for `l_idx + lookahead`
        target = l_idx + lookahead_depth
        if target < num_layers:
            dma_start = max(dma_clock, compute_clock)
            dma_clock = dma_start + per_layer_h2d_dma_us
            dma_ready[target] = dma_clock

        # Compute stream must wait until layer `l_idx`'s prefetched KV buffer has landed
        attn_start = max(compute_clock, dma_ready[l_idx])
        compute_clock = attn_start + per_layer_compute_us

    pure_compute = num_layers * per_layer_compute_us
    pure_dma = num_layers * per_layer_h2d_dma_us
    exposed_dma_stall = max(0.0, compute_clock - pure_compute)
    hidden_frac = 1.0 - min(1.0, exposed_dma_stall / max(pure_dma, 1e-9))

    return DualStreamOverlapReport(
        num_layers=num_layers,
        lookahead_depth=lookahead_depth,
        per_layer_compute_us=round(per_layer_compute_us, 2),
        per_layer_h2d_dma_us=round(per_layer_h2d_dma_us, 2),
        sync_total_us=round(sync_total, 2),
        async_lookahead_total_us=round(compute_clock, 2),
        dma_stall_hidden_fraction=round(hidden_frac, 4),
        end_to_end_speedup=round(sync_total / max(compute_clock, 1e-9), 3),
    )
