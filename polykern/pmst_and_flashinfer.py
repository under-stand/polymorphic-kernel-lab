"""v0.5 Mathematical References & Algorithms:
1. Polymorphic Multiplexed Speculative Tree (`PMST`):
   - Prefix-trie deduplication multiplexing $O(1)$ `PLD` suffix candidates with
     `Plato-EAGLE (OPD)` Top-K dynamic neural branches into a single `M <= 8`
     (`<= 16` single Tensor-Core MMA tile) tree-masked verification pass.
   - Exact 2D ancestor causal attention mask construction & deterministic lossless
     greedy tree-walk verification with $O(\\text{depth})$ winning-path KV compaction.
2. CPU Reference for Fused Write-Time `RoPE + Key-DC Centering + H_128 + Per-Tile FP8` Append.
3. Batch-Aware Roofline Speculative Tree-Throttling & Crossover Model ($B \\in [1, 32]$).
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from polykern.fp8_and_eagle import (
    FP8_E4M3FN_MAX,
    fast_walsh_hadamard_np,
    quantize_fp8_e4m3fn_np,
)


@dataclass(frozen=True)
class SpeculativeDraftTree:
    """Deduplicated prefix-trie draft tree rooted at current verified token `root_token`."""

    node_tokens: Tuple[int, ...]
    parent_indices: Tuple[int, ...]
    node_depths: Tuple[int, ...]
    children_map: Tuple[Tuple[Tuple[int, int], ...], ...]
    ancestor_mask_bool: np.ndarray  # [M, M] bool: True iff j is ancestor of i (including j == i)
    has_pld_branch: bool
    num_neural_nodes: int

    @property
    def num_nodes(self) -> int:
        return len(self.node_tokens)

    @property
    def num_draft_nodes(self) -> int:
        return len(self.node_tokens) - 1


def build_ancestor_attention_mask_np(parent_indices: Sequence[int]) -> np.ndarray:
    """Construct `[M, M]` boolean ancestor causal mask for tree attention verification.

    `mask[i, j] == True` iff tree node `j` lies on the unique root-to-node path of `i`
    (including `j == 0` root and `j == i` self). Guarantees zero cross-branch leakage.
    """
    m = len(parent_indices)
    mask = np.zeros((m, m), dtype=bool)
    for i in range(m):
        curr = i
        while curr >= 0:
            mask[i, curr] = True
            p = int(parent_indices[curr])
            if p == curr:
                break
            curr = p
    return mask


def build_polymorphic_multiplexed_tree(
    root_token: int,
    pld_branch: Optional[Sequence[int]],
    neural_chains: Sequence[Sequence[int]],
    max_draft_nodes: int = 7,
) -> SpeculativeDraftTree:
    """Multiplex an optional `PLD` suffix branch and `Plato-EAGLE` top-k neural chains into one prefix trie.

    Node `0` is always `root_token` (`parent = -1, depth = 0`).
    Candidate sequences are inserted in priority order (`PLD` prefix first when present, interleaved
    with high-probability `Plato-EAGLE` top-1/top-2/top-3 branches) with automatic prefix sharing
    so shared prefixes consume zero duplicate draft slots!
    """
    if max_draft_nodes < 1:
        raise ValueError("max_draft_nodes must be >= 1")

    tokens: List[int] = [int(root_token)]
    parents: List[int] = [-1]
    depths: List[int] = [0]
    trie_children: List[Dict[int, int]] = [{}]
    neural_added = 0
    used_pld = False

    def _insert_chain(chain: Sequence[int], max_len: int, is_neural: bool) -> None:
        nonlocal neural_added, used_pld
        curr = 0
        for step_idx, raw_tok in enumerate(chain[:max_len]):
            tok = int(raw_tok)
            existing = trie_children[curr].get(tok)
            if existing is not None:
                curr = existing
                continue
            if len(tokens) - 1 >= max_draft_nodes:
                return
            new_idx = len(tokens)
            tokens.append(tok)
            parents.append(curr)
            depths.append(depths[curr] + 1)
            trie_children.append({})
            trie_children[curr][tok] = new_idx
            curr = new_idx
            if is_neural:
                neural_added += 1
            else:
                used_pld = True

    def _insert_breadth_first(chains: Sequence[Sequence[int]]) -> None:
        nonlocal neural_added
        if not chains:
            return
        max_c_len = max((len(c) for c in chains), default=0)
        # Track current trie node cursor for each chain (`0` = root, `-1` = terminated)
        cursors = [0] * len(chains)
        for depth_step in range(max_c_len):
            for c_idx, chain in enumerate(chains):
                if depth_step >= len(chain) or cursors[c_idx] < 0:
                    continue
                parent_node = cursors[c_idx]
                tok = int(chain[depth_step])
                existing = trie_children[parent_node].get(tok)
                if existing is not None:
                    cursors[c_idx] = existing
                    continue
                if len(tokens) - 1 >= max_draft_nodes:
                    cursors[c_idx] = -1
                    continue
                new_idx = len(tokens)
                tokens.append(tok)
                parents.append(parent_node)
                depths.append(depths[parent_node] + 1)
                trie_children.append({})
                trie_children[parent_node][tok] = new_idx
                cursors[c_idx] = new_idx
                neural_added += 1

    # Level-order multiplexing ensures PLD never starves Depth-1 neural top-1/top-2/top-3 coverage!
    if pld_branch is not None and len(pld_branch) > 0:
        pld_budget = (
            min(len(pld_branch), max_draft_nodes)
            if len(neural_chains) == 0
            else min(len(pld_branch), max(1, max_draft_nodes - 4))
        )
        _insert_chain(pld_branch, max_len=pld_budget, is_neural=False)
        _insert_breadth_first(neural_chains)
        if len(tokens) - 1 < max_draft_nodes and len(pld_branch) > pld_budget:
            _insert_chain(pld_branch, max_len=len(pld_branch), is_neural=False)
    else:
        _insert_breadth_first(neural_chains)

    frozen_children = tuple(
        tuple(sorted(ch.items(), key=lambda kv: kv[1])) for ch in trie_children
    )
    anc_mask = build_ancestor_attention_mask_np(parents)
    return SpeculativeDraftTree(
        node_tokens=tuple(tokens),
        parent_indices=tuple(parents),
        node_depths=tuple(depths),
        children_map=frozen_children,
        ancestor_mask_bool=anc_mask,
        has_pld_branch=used_pld,
        num_neural_nodes=neural_added,
    )


def greedy_tree_walk_verify(
    tree: SpeculativeDraftTree,
    target_argmax_per_node: Sequence[int],
) -> Tuple[List[int], List[int]]:
    """Deterministic lossless greedy tree verification from `node 0`.

    At `curr` (starting at `0`), target predicts `want = target_argmax_per_node[curr]`.
    If `curr` has a child `c` in `tree` with `node_tokens[c] == want`, we accept `c`,
    advance `curr = c`, and repeat; otherwise we stop and emit `want` as the final
    guaranteed target-verified bonus token.

    Returns:
      - `committed_tokens`: `[tok_1, ..., tok_{k}, bonus_tok]` (`k + 1` lossless greedy tokens)
      - `accepted_node_path`: `[0, c_1, ..., c_k]` (indices into the verified tree batch whose
        KV states correspond to positions `[cur_len, cur_len + 1, ..., cur_len + k]`).
    """
    if len(target_argmax_per_node) != tree.num_nodes:
        raise ValueError("target_argmax_per_node length must equal tree.num_nodes")

    curr = 0
    accepted_path: List[int] = [0]
    committed: List[int] = []

    while True:
        want = int(target_argmax_per_node[curr])
        matched_child = -1
        for child_tok, child_idx in tree.children_map[curr]:
            if child_tok == want:
                matched_child = child_idx
                break
        if matched_child < 0:
            committed.append(want)
            break
        committed.append(want)
        accepted_path.append(matched_child)
        curr = matched_child

    return committed, accepted_path


def rotate_half_np(x: np.ndarray) -> np.ndarray:
    d2 = x.shape[-1] // 2
    return np.concatenate([-x[..., d2:], x[..., :d2]], axis=-1)


def reference_fused_rope_three_gauge_fp8_append_np(
    k_raw: np.ndarray,
    v_raw: np.ndarray,
    cos: np.ndarray,
    sin: np.ndarray,
    k_mean: np.ndarray,
    block_n: int = 64,
    eps: float = 1e-6,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Exact CPU reference for fused write-time `RoPE + Key-DC Centering + H_128 + Per-Tile FP8`.

    Args:
      k_raw, v_raw: `[B, H_kv, S, D]` (`S` is a multiple of `block_n` or padded last tile)
      cos, sin: `[B, 1, S, D]` or `[1, 1, S, D]`
      k_mean: `[B, H_kv, 1, D]` or `[B, H_kv, D]` per-head Key DC bias `mu_K`
    Returns:
      `(k_fp8_grid, v_fp8_grid, k_tile_scale, v_tile_scale)`
    """
    kf = np.asarray(k_raw, dtype=np.float32)
    vf = np.asarray(v_raw, dtype=np.float32)
    cf = np.asarray(cos, dtype=np.float32)
    sf = np.asarray(sin, dtype=np.float32)
    mf = np.asarray(k_mean, dtype=np.float32)
    if cf.ndim == 3:
        cf = cf[:, None, :, :]
        sf = sf[:, None, :, :]
    if mf.ndim == 3:
        mf = mf[:, :, None, :]

    # 1) Half-split RoPE
    k_rope = (kf * cf) + (rotate_half_np(kf) * sf)
    # 2) Softmax shift-invariant Key DC centering
    k_centered = k_rope - mf
    # 3) Orthogonal Walsh-Hadamard channel dispersion
    k_rot = fast_walsh_hadamard_np(k_centered)
    v_rot = fast_walsh_hadamard_np(vf)

    bsz, h_kv, seq_len, dim = k_rot.shape
    num_tiles = (seq_len + block_n - 1) // block_n
    k_q = np.zeros_like(k_rot, dtype=np.float32)
    v_q = np.zeros_like(v_rot, dtype=np.float32)
    k_scales = np.zeros((bsz, h_kv, num_tiles), dtype=np.float32)
    v_scales = np.zeros((bsz, h_kv, num_tiles), dtype=np.float32)

    for t in range(num_tiles):
        st = t * block_n
        ed = min(seq_len, st + block_n)
        kt = k_rot[:, :, st:ed, :]
        vt = v_rot[:, :, st:ed, :]
        ks = np.maximum(np.max(np.abs(kt), axis=(-2, -1)) / FP8_E4M3FN_MAX, eps)
        vs = np.maximum(np.max(np.abs(vt), axis=(-2, -1)) / FP8_E4M3FN_MAX, eps)
        k_scales[:, :, t] = ks
        v_scales[:, :, t] = vs
        k_q[:, :, st:ed, :] = quantize_fp8_e4m3fn_np(kt / ks[:, :, None, None])
        v_q[:, :, st:ed, :] = quantize_fp8_e4m3fn_np(vt / vs[:, :, None, None])

    return k_q, v_q, k_scales, v_scales


@dataclass(frozen=True)
class BatchTreeOperatingPoint:
    batch_size: int
    draft_nodes: int
    verify_batch_tokens: int
    expected_tokens_per_req_cycle: float
    cycle_latency_ms: float
    per_req_tok_per_sec: float
    total_system_tok_per_sec: float
    speedup_vs_standard_batch: float


def recommend_batch_adaptive_tree_budget(
    batch_size: int,
    forward_ms_by_m: Dict[int, float],
    draft_ms_by_nodes: Dict[int, float],
    expected_accept_by_nodes: Dict[int, float],
    candidate_budgets: Sequence[int] = (0, 1, 3, 5, 7),
) -> Tuple[BatchTreeOperatingPoint, List[BatchTreeOperatingPoint]]:
    """Select Pareto-optimal speculative tree size `B_nodes*(B)` across concurrent batch size `B`.

    `draft_nodes == 0` corresponds to standard non-speculative batched greedy decoding
    (`verify_batch_tokens = B`, `expected_tokens = 1.0`, `draft_ms = 0.0`).
    Interpolates `T_fwd(M)` piecewise-linearly over measured token batch sizes `M`.
    """
    sorted_ms = sorted(forward_ms_by_m.items(), key=lambda kv: kv[0])
    if not sorted_ms:
        raise ValueError("forward_ms_by_m must not be empty")

    def _interp_fwd_ms(m_tokens: int) -> float:
        if m_tokens <= sorted_ms[0][0]:
            return float(sorted_ms[0][1])
        for (m0, t0), (m1, t1) in zip(sorted_ms[:-1], sorted_ms[1:]):
            if m0 <= m_tokens <= m1:
                w = (m_tokens - m0) / float(max(1, m1 - m0))
                return float(t0 + w * (t1 - t0))
        # Linear slope extrapolation past largest measured M
        if len(sorted_ms) >= 2:
            (m0, t0), (m1, t1) = sorted_ms[-2], sorted_ms[-1]
            slope = (t1 - t0) / float(max(1, m1 - m0))
            return float(t1 + slope * (m_tokens - m1))
        return float(sorted_ms[-1][1])

    base_ms = _interp_fwd_ms(batch_size)
    base_total_tps = batch_size / (base_ms / 1000.0)

    points: List[BatchTreeOperatingPoint] = []
    for b_nodes in candidate_budgets:
        m_tot = batch_size * (1 + b_nodes)
        if b_nodes == 0:
            exp_tok = 1.0
            d_ms = 0.0
        else:
            exp_tok = float(expected_accept_by_nodes[b_nodes])
            d_ms = float(draft_ms_by_nodes[b_nodes])
        cyc_ms = _interp_fwd_ms(m_tot) + d_ms
        per_req_tps = exp_tok / (cyc_ms / 1000.0)
        tot_tps = batch_size * per_req_tps
        points.append(
            BatchTreeOperatingPoint(
                batch_size=batch_size,
                draft_nodes=b_nodes,
                verify_batch_tokens=m_tot,
                expected_tokens_per_req_cycle=exp_tok,
                cycle_latency_ms=cyc_ms,
                per_req_tok_per_sec=per_req_tps,
                total_system_tok_per_sec=tot_tps,
                speedup_vs_standard_batch=tot_tps / max(1e-9, base_total_tps),
            )
        )

    best = max(points, key=lambda p: p.total_system_tok_per_sec)
    return best, points
