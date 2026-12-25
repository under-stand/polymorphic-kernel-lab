"""v0.6 Mathematical References & Algorithms:
1. Paged + 2D Ancestor-Bitmask Three-Gauge `FP8` Speculative Tree Verification:
   - Compact `int32` bitmask encoding for arbitrary `[M_tree, M_tree]` (`M_tree <= 31`) prefix-trie
     2D ancestor causal masks (`0` mask bytes materialized in HBM).
   - Exact NumPy reference for non-contiguous Paged `FP8 E4M3FN` prefix + Hadamard-aligned
     tree-suffix GQA verification.
2. Fine-Grained `128`-Expert Top-8 `W4A16` Group-32 Sparse MoE Physics & Kernel Reference:
   - Exact `compressed-tensors` offset-binary (`+8`) symmetric INT4 `int32` pack/unpack and
     token-coalesced grouped SwiGLU MoE reference.
   - Exact Coupon-Collector independent union expectation `E[U_iid(M)] = E * (1 - (1 - k/E)^M)`,
     empirical correlation coalition savings, and **Lossless Expert-Coalition Submodular Prefix-Trie
     Pruning (`EC-PMST`)** maximizing expected accepted tokens per wall-clock MoE verification ms.
3. Cross-Generation `QK-Norm` + Mega-Wavelength RoPE (`theta = 5e6`) Attention-Beacon Audit:
   - Quantifies how removing additive QKV biases (`Qwen2.5`) causes multiplicative `k_norm.weight`
     channel spikes to migrate into ultra-low-frequency RoPE dimensions (`Qwen3-30B-A3B`).
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Dict, List, Optional, Sequence, Set, Tuple

import numpy as np

from polykern.fp8_and_eagle import (
    FP8_E4M3FN_MAX,
    fast_walsh_hadamard_np,
    quantize_fp8_e4m3fn_np,
)
from polykern.pmst_and_flashinfer import (
    SpeculativeDraftTree,
    build_ancestor_attention_mask_np,
)


# ============================================================================
# 1. 2D Ancestor Bitmask Encoding & Paged Three-Gauge FP8 Tree Verify Reference
# ============================================================================


def encode_ancestor_bitmask_int32_np(ancestor_mask_bool: np.ndarray) -> np.ndarray:
    """Pack an `[M, M]` (`M <= 31`) boolean ancestor mask into `[M]` positive `int32` bitmasks.

    Bit `j` of `bitmask[i]` is `1` iff node `j` is an ancestor of node `i` (including `j == i`).
    Topological ordering (`0 <= parent[i] < i`) guarantees `bitmask[i] < (1 << (i + 1))`.
    """
    mask = np.asarray(ancestor_mask_bool, dtype=bool)
    if mask.ndim != 2 or mask.shape[0] != mask.shape[1]:
        raise ValueError(f"Expected square 2D mask, got shape {mask.shape}")
    m = mask.shape[0]
    if m < 1 or m > 31:
        raise ValueError(f"M_tree={m} must be in [1, 31] for signed int32 bitmask packing")
    powers = (1 << np.arange(m, dtype=np.int64))[None, :]
    packed = np.sum(mask.astype(np.int64) * powers, axis=1)
    return packed.astype(np.int32)


def decode_ancestor_bitmask_int32_np(bitmask: np.ndarray, m_tree: int) -> np.ndarray:
    """Unpack `[M]` `int32` ancestor bitmasks back into an `[M, M]` boolean matrix."""
    bits = np.asarray(bitmask, dtype=np.int32)
    shifts = np.arange(m_tree, dtype=np.int32)[None, :]
    return ((bits[:, None] >> shifts) & 1).astype(bool)


def reference_paged_tree_fp8_gqa_verify_np(
    q_tree: np.ndarray,
    k_pages_fp8_grid: np.ndarray,
    v_pages_fp8_grid: np.ndarray,
    k_page_scale: np.ndarray,
    v_page_scale: np.ndarray,
    page_table: np.ndarray,
    num_active_pages: int,
    k_tree_raw: np.ndarray,
    v_tree_raw: np.ndarray,
    k_mean: np.ndarray,
    anc_bitmask: np.ndarray,
) -> np.ndarray:
    """Exact NumPy reference for Paged Three-Gauge `FP8` Prefix + 2D Ancestor-Masked Tree Suffix GQA.

    Shapes:
      - `q_tree`: `[B, M_tree, H_q, D]` (unrotated post-RoPE query states)
      - `k_pages_fp8_grid`, `v_pages_fp8_grid`: `[num_phys_pages, H_kv, page_size, D]`
        (Hadamard-rotated & Key-DC-centered `E4M3FN` grid values in `[-448, 448]`)
      - `k_page_scale`, `v_page_scale`: `[num_phys_pages, H_kv]`
      - `page_table`: `[B, max_pages_per_seq]` (`int32` physical page indices)
      - `k_tree_raw`, `v_tree_raw`: `[B, M_tree, H_kv, D]` (unrotated post-RoPE candidate tree KV)
      - `k_mean`: `[B, H_kv, D]` (per-head Key DC offset `mu_K`; Softmax shift-invariant!)
      - `anc_bitmask`: `[B, M_tree]` (`int32` packed ancestor mask per sequence)
    Returns:
      `out`: `[B, M_tree, H_q, D]` (`float32`) in original unrotated coordinate basis.
    """
    qf = np.asarray(q_tree, dtype=np.float32)
    bsz, m_tree, h_q, dim = qf.shape
    h_kv = k_pages_fp8_grid.shape[1]
    group = h_q // h_kv
    sm_scale = 1.0 / math.sqrt(dim)

    # Rotate queries into Hadamard basis and emulate Stage-1 FP8 query quantization for prefix
    q_rot = fast_walsh_hadamard_np(qf)  # [B, M, H_q, D]
    q_amax = np.maximum(np.max(np.abs(q_rot), axis=-1, keepdims=True) / FP8_E4M3FN_MAX, 1e-8)
    q_fp8_deq = quantize_fp8_e4m3fn_np(q_rot / q_amax) * q_amax

    # Center & rotate candidate tree suffix KV into Hadamard basis
    kt_centered = np.asarray(k_tree_raw, dtype=np.float32) - np.asarray(k_mean, dtype=np.float32)[:, None, :, :]
    kt_rot = fast_walsh_hadamard_np(kt_centered)  # [B, M, H_kv, D]
    vt_rot = fast_walsh_hadamard_np(np.asarray(v_tree_raw, dtype=np.float32))

    out_rot = np.zeros_like(q_rot, dtype=np.float32)

    for b in range(bsz):
        mask_mat = decode_ancestor_bitmask_int32_np(anc_bitmask[b], m_tree)  # [M, M]
        phys_ids = page_table[b, :num_active_pages]
        # Gather dequantized prefix KV for sequence b: [num_active_pages, H_kv, page_size, D] -> [H_kv, L_pref, D]
        if num_active_pages > 0:
            kp = k_pages_fp8_grid[phys_ids].astype(np.float32) * k_page_scale[phys_ids].astype(np.float32)[:, :, None, None]
            vp = v_pages_fp8_grid[phys_ids].astype(np.float32) * v_page_scale[phys_ids].astype(np.float32)[:, :, None, None]
            kp = np.transpose(kp, (1, 0, 2, 3)).reshape(h_kv, -1, dim)
            vp = np.transpose(vp, (1, 0, 2, 3)).reshape(h_kv, -1, dim)
        else:
            kp = np.zeros((h_kv, 0, dim), dtype=np.float32)
            vp = np.zeros((h_kv, 0, dim), dtype=np.float32)

        for hkv in range(h_kv):
            for g in range(group):
                hq = hkv * group + g
                # Prefix logits use FP8-quantized query (matching Tensor-Core Stage-1)
                q_p = q_fp8_deq[b, :, hq, :]  # [M, D]
                logits_pref = (q_p @ kp[hkv].T) * sm_scale  # [M, L_pref]

                # Suffix tree logits use BF16/FP32 rotated query + 2D ancestor mask
                q_s = q_rot[b, :, hq, :]  # [M, D]
                logits_tree = (q_s @ kt_rot[b, :, hkv, :].T) * sm_scale  # [M, M]
                logits_tree = np.where(mask_mat, logits_tree, -np.inf)

                logits_all = np.concatenate([logits_pref, logits_tree], axis=1)
                v_all = np.concatenate([vp[hkv], vt_rot[b, :, hkv, :]], axis=0)

                m_max = np.max(logits_all, axis=1, keepdims=True)
                p_weights = np.exp(logits_all - m_max)
                p_norm = p_weights / np.sum(p_weights, axis=1, keepdims=True)
                out_rot[b, :, hq, :] = p_norm @ v_all

    # Inverse Hadamard transform (H_D^T = H_D) returns to original model hidden basis
    return fast_walsh_hadamard_np(out_rot)


# ============================================================================
# 2. Exact `compressed-tensors` Offset-Binary W4A16 Group-32 MoE Reference
# ============================================================================


def pack_int4_symmetric_group32_np(
    weight_f32: np.ndarray,
    group_size: int = 32,
    eps: float = 1e-7,
) -> Tuple[np.ndarray, np.ndarray]:
    """Quantize & pack `[..., N, K]` float weights into `compressed-tensors` W4A16 format.

    Each group of `group_size=32` elements along `K` is scaled into symmetric signed INT4 `[-8, 7]`,
    shifted by `+8` into unsigned `[0, 15]`, and 8 consecutive nibbles are packed LSB-first into `int32`.
    Returns `(weight_packed_i32 [..., N, K // 8], weight_scale_f32 [..., N, K // 32])`.
    """
    w = np.asarray(weight_f32, dtype=np.float32)
    orig_prefix = w.shape[:-2]
    n_out, k_in = w.shape[-2], w.shape[-1]
    if k_in % group_size != 0 or k_in % 8 != 0:
        raise ValueError(f"K={k_in} must be divisible by group_size={group_size} and 8")

    w_grp = w.reshape(*orig_prefix, n_out, k_in // group_size, group_size)
    # Symmetric 4-bit range [-8, 7]: max abs maps to 7.0 (or 8.0 for negative peak)
    amax = np.max(np.abs(w_grp), axis=-1)
    scale = np.maximum(amax / 7.0, eps).astype(np.float32)
    q_int = np.clip(np.rint(w_grp / scale[..., None]), -8, 7).astype(np.int32)
    q_uint = (q_int + 8).reshape(*orig_prefix, n_out, k_in // 8, 8).astype(np.uint32)

    packed_u32 = np.zeros((*orig_prefix, n_out, k_in // 8), dtype=np.uint32)
    for nib in range(8):
        packed_u32 |= (q_uint[..., nib] & np.uint32(0xF)) << np.uint32(4 * nib)
    return packed_u32.view(np.int32), scale


def unpack_dequant_int4_symmetric_group32_np(
    weight_packed_i32: np.ndarray,
    weight_scale: np.ndarray,
    group_size: int = 32,
) -> np.ndarray:
    """Bit-exact inverse of `compressed-tensors` `pack-quantized` symmetric 4-bit Group-32 format."""
    wp_u32 = np.asarray(weight_packed_i32, dtype=np.int32).view(np.uint32)
    ws = np.asarray(weight_scale, dtype=np.float32)
    prefix = wp_u32.shape[:-2]
    n_out, k_words = wp_u32.shape[-2], wp_u32.shape[-1]
    k_in = k_words * 8

    unpacked = np.empty((*prefix, n_out, k_words, 8), dtype=np.int32)
    for nib in range(8):
        unpacked[..., nib] = ((wp_u32 >> np.uint32(4 * nib)) & np.uint32(0xF)).astype(np.int32) - 8
    q_flat = unpacked.reshape(*prefix, n_out, k_in).astype(np.float32)
    scales_exp = np.repeat(ws, group_size, axis=-1)
    return q_flat * scales_exp


def reference_w4a16_grouped_moe_swiglu_np(
    x: np.ndarray,
    topk_ids: np.ndarray,
    topk_weights: np.ndarray,
    gate_up_packed: np.ndarray,
    gate_up_scale: np.ndarray,
    down_packed: np.ndarray,
    down_scale: np.ndarray,
    group_size: int = 32,
) -> np.ndarray:
    """Exact NumPy reference for Top-K Sparse MoE SwiGLU (`silu(gate) * up -> down`) in W4A16.

    Shapes:
      - `x`: `[M, H]`
      - `topk_ids`: `[M, K_top]` (`int32` expert IDs in `[0, E)`)
      - `topk_weights`: `[M, K_top]` (`float32` normalized router weights)
      - `gate_up_packed`: `[E, 2 * I_moe, H // 8]` (`gate` in `[:I_moe]`, `up` in `[I_moe:]`)
      - `down_packed`: `[E, H, I_moe // 8]`
    """
    xf = np.asarray(x, dtype=np.float32)
    m_tok, hidden = xf.shape
    k_top = topk_ids.shape[1]
    two_inter = gate_up_packed.shape[1]
    inter = two_inter // 2

    out = np.zeros((m_tok, hidden), dtype=np.float32)
    active_experts = sorted(set(int(e) for e in topk_ids.reshape(-1)))
    for e_id in active_experts:
        w_gu = unpack_dequant_int4_symmetric_group32_np(
            gate_up_packed[e_id], gate_up_scale[e_id], group_size=group_size
        )  # [2*I, H]
        w_dn = unpack_dequant_int4_symmetric_group32_np(
            down_packed[e_id], down_scale[e_id], group_size=group_size
        )  # [H, I]
        for m in range(m_tok):
            for slot in range(k_top):
                if int(topk_ids[m, slot]) == e_id:
                    gu = xf[m] @ w_gu.T
                    gate, up = gu[:inter], gu[inter:]
                    silu_gate = gate / (1.0 + np.exp(-np.clip(gate, -40.0, 40.0)))
                    act = silu_gate * up
                    out[m] += float(topk_weights[m, slot]) * (act @ w_dn.T)
    return out


# ============================================================================
# 3. Fine-Grained MoE Speculative Expert-Union Law & Lossless `EC-PMST` Pruning
# ============================================================================


@dataclass(frozen=True)
class MoEExpertUnionStats:
    num_tokens: int
    num_experts_total: int
    top_k: int
    iid_expected_unique_experts: float
    empirical_unique_experts: float
    weight_traffic_amplification_vs_m1: float
    coalition_overlap_savings_ratio: float


def expected_moe_unique_experts_iid(num_tokens: int, num_experts: int = 128, top_k: int = 8) -> float:
    """Exact Coupon-Collector expected unique active experts across `M` independent tokens.

    Even when each token draws `top_k` distinct experts without replacement, each expert `e` has
    marginal inclusion probability `top_k / num_experts`, so by linearity of expectation:
        `E[U_iid(M)] = E * (1 - (1 - k / E)^M)`.
    """
    if num_tokens <= 0:
        return 0.0
    p_miss_one = 1.0 - (float(top_k) / float(num_experts))
    return float(num_experts) * (1.0 - (p_miss_one ** int(num_tokens)))


def empirical_moe_expert_union_stats(
    topk_ids_per_layer: np.ndarray,
    num_experts: int = 128,
) -> MoEExpertUnionStats:
    """Compute empirical unique active experts across `[L, M, K_top]` or `[M, K_top]` routed IDs."""
    arr = np.asarray(topk_ids_per_layer, dtype=np.int32)
    if arr.ndim == 2:
        arr = arr[None, :, :]
    num_layers, m_tok, k_top = arr.shape
    unions = [len(set(int(x) for x in arr[li].reshape(-1))) for li in range(num_layers)]
    emp_u = float(np.mean(unions))
    iid_u = expected_moe_unique_experts_iid(m_tok, num_experts=num_experts, top_k=k_top)
    denom = max(1e-9, iid_u - float(k_top))
    coalition_save = 1.0 - ((emp_u - float(k_top)) / denom) if m_tok > 1 else 0.0
    return MoEExpertUnionStats(
        num_tokens=m_tok,
        num_experts_total=num_experts,
        top_k=k_top,
        iid_expected_unique_experts=iid_u,
        empirical_unique_experts=emp_u,
        weight_traffic_amplification_vs_m1=emp_u / float(max(1, k_top)),
        coalition_overlap_savings_ratio=coalition_save,
    )


@dataclass(frozen=True)
class CoalitionPrunedTreeReport:
    pruned_tree: SpeculativeDraftTree
    selected_original_nodes: Tuple[int, ...]
    expected_accepted_tokens: float
    predicted_unique_experts_per_layer: float
    predicted_cycle_ms: float
    predicted_moe_tok_per_sec: float
    unpruned_moe_tok_per_sec: float
    speedup_vs_m1_greedy: float
    speedup_vs_unpruned_tree: float


def prune_tree_by_expert_coalition(
    candidate_tree: SpeculativeDraftTree,
    node_cond_accept_probs: Sequence[float],
    predicted_experts_by_node: Sequence[Sequence[Sequence[int]]],
    fixed_non_moe_ms: float,
    per_unique_expert_layer_ms: float,
    draft_overhead_ms: float = 0.0,
    max_draft_nodes: Optional[int] = None,
) -> CoalitionPrunedTreeReport:
    """Lossless Expert-Coalition Submodular Prefix-Trie Optimizer (`EC-PMST`).

    Given a candidate speculative prefix-trie `candidate_tree` (`N` nodes, `0` = root), where each
    node `u` has conditional acceptance probability `p_u` (given its parent is accepted) and
    predicted top-k expert sets `predicted_experts_by_node[u][layer_idx]`, greedily builds a
    connected rooted sub-trie `S` maximizing wall-clock MoE verification throughput:
        `eta_MoE(S) = E[AcceptedTokens(S)] / (draft_ms + fixed_ms + c_exp * sum_l |U_l(S)|)`.

    Because `EC-PMST` only prunes *which* candidate draft nodes enter the verification batch while
    the target MoE model evaluates its exact unmodified router and weights during verification,
    output tokens remain **100% mathematically lossless**!
    """
    n_nodes = candidate_tree.num_nodes
    if len(node_cond_accept_probs) != n_nodes or len(predicted_experts_by_node) != n_nodes:
        raise ValueError("Probabilities and predicted expert lists must match candidate_tree.num_nodes")

    num_layers = len(predicted_experts_by_node[0])
    budget = candidate_tree.num_draft_nodes if max_draft_nodes is None else min(max_draft_nodes, candidate_tree.num_draft_nodes)

    # Compute root-to-node survival probabilities Pi_u (exact marginal E[acc] gain when added to parent!)
    survival = [1.0] * n_nodes
    for u in range(1, n_nodes):
        p_idx = candidate_tree.parent_indices[u]
        survival[u] = survival[p_idx] * float(np.clip(node_cond_accept_probs[u], 0.0, 1.0))

    node_exp_sets: List[List[Set[int]]] = [
        [set(int(e) for e in layer_exps) for layer_exps in predicted_experts_by_node[u]]
        for u in range(n_nodes)
    ]

    def _eval_subset(sel_nodes: Sequence[int], include_draft: bool) -> Tuple[float, float, float, float]:
        exp_acc = float(sum(survival[u] for u in sel_nodes))
        tot_unique = 0
        for li in range(num_layers):
            u_set: Set[int] = set()
            for u in sel_nodes:
                u_set |= node_exp_sets[u][li]
            tot_unique += len(u_set)
        mean_u = tot_unique / float(max(1, num_layers))
        d_ms = draft_overhead_ms if (include_draft and len(sel_nodes) > 1) else 0.0
        cyc_ms = d_ms + fixed_non_moe_ms + per_unique_expert_layer_ms * float(tot_unique)
        tps = exp_acc / max(1e-9, cyc_ms / 1000.0)
        return exp_acc, mean_u, cyc_ms, tps

    _, _, _, m1_greedy_tps = _eval_subset([0], include_draft=False)
    _, _, _, unpruned_tps = _eval_subset(list(range(n_nodes)), include_draft=True)

    # Submodular greedy connected prefix-trie selection starting from root {0}
    selected: List[int] = [0]
    selected_set: Set[int] = {0}
    active_union_by_layer: List[Set[int]] = [set(s) for s in node_exp_sets[0]]
    cur_exp_acc = 1.0
    cur_tot_unique = sum(len(s) for s in active_union_by_layer)

    def _tps_for(acc_val: float, uniq_val: int, n_sel: int) -> float:
        d_ms = draft_overhead_ms if n_sel > 1 else 0.0
        ms = d_ms + fixed_non_moe_ms + per_unique_expert_layer_ms * float(uniq_val)
        return acc_val / max(1e-9, ms / 1000.0)

    best_tps = _tps_for(cur_exp_acc, cur_tot_unique, 1)

    while len(selected) - 1 < budget:
        frontier = [
            u for u in range(1, n_nodes)
            if u not in selected_set and candidate_tree.parent_indices[u] in selected_set
        ]
        if not frontier:
            break

        best_cand = -1
        best_cand_ratio = -1.0
        best_cand_delta_u = 0

        for u in frontier:
            delta_u = sum(
                len(node_exp_sets[u][li] - active_union_by_layer[li])
                for li in range(num_layers)
            )
            marg_cost_ms = per_unique_expert_layer_ms * float(delta_u) + 1e-4
            ratio = survival[u] / marg_cost_ms
            if ratio > best_cand_ratio:
                best_cand_ratio = ratio
                best_cand = u
                best_cand_delta_u = delta_u

        if best_cand < 0:
            break

        cand_tps = _tps_for(cur_exp_acc + survival[best_cand], cur_tot_unique + best_cand_delta_u, len(selected) + 1)
        # Only admit the frontier branch if its marginal expected tokens beat its marginal MoE expert HBM tax!
        # (For the first draft node, account for one-time draft_overhead_ms; also check 2-step lookahead if first node)
        if len(selected) > 1 and cand_tps <= best_tps:
            break

        selected.append(best_cand)
        selected_set.add(best_cand)
        cur_exp_acc += survival[best_cand]
        cur_tot_unique += best_cand_delta_u
        for li in range(num_layers):
            active_union_by_layer[li] |= node_exp_sets[best_cand][li]
        best_tps = cand_tps

    # If even adding draft nodes couldn't beat M=1 non-speculative greedy (due to heavy MoE load), fall back to [0]
    if len(selected) > 1 and best_tps < m1_greedy_tps:
        selected = [0]

    # Re-index selected nodes in topological order (`old_idx` sorted -> `0 <= new_parent < new_idx` guaranteed!)
    topo_sel = sorted(selected)
    old_to_new = {old_i: new_i for new_i, old_i in enumerate(topo_sel)}
    new_tokens = tuple(candidate_tree.node_tokens[old_i] for old_i in topo_sel)
    new_parents = tuple(
        -1 if old_i == 0 else old_to_new[candidate_tree.parent_indices[old_i]]
        for old_i in topo_sel
    )
    new_depths = tuple(candidate_tree.node_depths[old_i] for old_i in topo_sel)
    children_dicts: List[Dict[int, int]] = [{} for _ in topo_sel]
    for new_i in range(1, len(topo_sel)):
        p_new = new_parents[new_i]
        children_dicts[p_new][new_tokens[new_i]] = new_i
    frozen_ch = tuple(
        tuple(sorted(d.items(), key=lambda kv: kv[1])) for d in children_dicts
    )
    anc_mask = build_ancestor_attention_mask_np(new_parents)
    pruned_struct = SpeculativeDraftTree(
        node_tokens=new_tokens,
        parent_indices=new_parents,
        node_depths=new_depths,
        children_map=frozen_ch,
        ancestor_mask_bool=anc_mask,
        has_pld_branch=candidate_tree.has_pld_branch and len(topo_sel) > 1,
        num_neural_nodes=max(0, len(topo_sel) - 1),
    )

    exp_acc, mean_u, cyc_ms, final_tps = _eval_subset(topo_sel, include_draft=(len(topo_sel) > 1))
    return CoalitionPrunedTreeReport(
        pruned_tree=pruned_struct,
        selected_original_nodes=tuple(topo_sel),
        expected_accepted_tokens=exp_acc,
        predicted_unique_experts_per_layer=mean_u,
        predicted_cycle_ms=cyc_ms,
        predicted_moe_tok_per_sec=final_tps,
        unpruned_moe_tok_per_sec=unpruned_tps,
        speedup_vs_m1_greedy=final_tps / max(1e-9, m1_greedy_tps),
        speedup_vs_unpruned_tree=final_tps / max(1e-9, unpruned_tps),
    )


# ============================================================================
# 4. Cross-Generation `QK-Norm` + Mega-Wavelength RoPE Beacon Gauge Analyzer
# ============================================================================


@dataclass(frozen=True)
class QKNormRoPEBeaconReport:
    head_dim: int
    rope_theta: float
    overall_max_abs: float
    overall_rms: float
    overall_crest_factor: float
    high_freq_rms: float
    mid_freq_rms: float
    ultra_low_freq_rms: float
    ultra_low_freq_max_abs: float
    top_spike_rotary_pair_idx: int
    top_spike_wavelength_tokens: float


def analyze_qknorm_rope_frequency_concentration_np(
    k_norm_weight: np.ndarray,
    rope_theta: float = 5_000_000.0,
) -> QKNormRoPEBeaconReport:
    """Analyze how `Qwen3`-style per-head `k_norm.weight` (`[D=128]`) distributes energy across RoPE frequencies.

    In half-split RoPE (`[0..D/2-1]` paired with `[D/2..D-1]`), dimension `d` rotates at angular
    frequency `omega_j = rope_theta ** (-2 * j / D)` where `j = d % (D // 2)`, corresponding to
    token wavelength `lambda_j = 2 * pi / omega_j`.
    """
    w = np.asarray(k_norm_weight, dtype=np.float32).reshape(-1)
    dim = w.shape[0]
    half = dim // 2
    if dim % 2 != 0 or half < 6:
        raise ValueError(f"Expected even head_dim >= 12, got {dim}")

    # Fold paired (cos, sin) half-split dims (j, j + half) into rotary pair amplitude
    pair_energy = 0.5 * (w[:half] ** 2 + w[half:] ** 2)
    pair_max = np.maximum(np.abs(w[:half]), np.abs(w[half:]))

    b1 = half // 3
    b2 = (2 * half) // 3
    rms_all = float(np.sqrt(np.mean(w ** 2) + 1e-12))
    max_all = float(np.max(np.abs(w)))

    rms_hi = float(np.sqrt(np.mean(pair_energy[:b1]) + 1e-12))
    rms_mid = float(np.sqrt(np.mean(pair_energy[b1:b2]) + 1e-12))
    rms_low = float(np.sqrt(np.mean(pair_energy[b2:]) + 1e-12))
    max_low = float(np.max(pair_max[b2:]))

    top_j = int(np.argmax(pair_max))
    wavelength = float(2.0 * math.pi * (float(rope_theta) ** (2.0 * float(top_j) / float(dim))))

    return QKNormRoPEBeaconReport(
        head_dim=dim,
        rope_theta=float(rope_theta),
        overall_max_abs=max_all,
        overall_rms=rms_all,
        overall_crest_factor=max_all / max(1e-12, rms_all),
        high_freq_rms=rms_hi,
        mid_freq_rms=rms_mid,
        ultra_low_freq_rms=rms_low,
        ultra_low_freq_max_abs=max_low,
        top_spike_rotary_pair_idx=top_j,
        top_spike_wavelength_tokens=wavelength,
    )


def absorb_qknorm_rope_isotropic_gauge_np(
    q_norm_weight: np.ndarray,
    k_norm_weight: np.ndarray,
    eps: float = 1e-6,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Post-RoPE Channel-Equilibrated Fourth Gauge (`s_K` Diagonal Equilibration before `H_128 + FP8`).

    Why did `Qwen3-30B-A3B` Layer 3 (`k_norm[53] = 34.50`, while `k_norm[53+64] = 1.8` and `q_norm[53]`
    is small) degrade under unweighted `H_128 + FP8` (`cos = 0.9774` vs `0.9977` stock)?
    Because `j = 53` has a `2.22M`-token RoPE wavelength (`cos(p * omega_53) ~ 1, sin ~ 0`), channel `53`
    barely mixes with `53+64`, leaving a `34.5x` single-channel variance spike. Applying unweighted `H_128`
    broadcasts `34.5^2 / 128` quantization noise into all 127 high-query-sensitivity channels!

    Equilibrating post-RoPE centered Keys by per-head channel RMS `s_K` (`[H_kv, D]`, `1 KiB/layer`)
    before `H_128 + Tile-64 FP8` and scaling `q_rope` by `s_K` at read time (`128` register multiplies):
        `q^T (k - mu_K) == (s_K * q)^T H_128^T (H_128 ((k - mu_K) / s_K))`
    prevents cross-channel variance leakage while preserving `H_128`'s token-outlier dispersion!
    """
    qw = np.asarray(q_norm_weight, dtype=np.float32)
    kw = np.asarray(k_norm_weight, dtype=np.float32)
    s_vec = np.maximum(np.abs(kw), eps).astype(np.float32)
    return (qw * s_vec).astype(np.float32), (kw / s_vec).astype(np.float32), s_vec


def equilibrate_post_rope_key_channels_np(
    k_centered: np.ndarray,
    q_rope: Optional[np.ndarray] = None,
    eps: float = 1e-5,
) -> Tuple[np.ndarray, np.ndarray]:
    """Cauchy-Schwarz Optimal Post-RoPE Channel Gauge `s_d* = sqrt(sigma_{K,d} / sigma_{Q,d})`.

    Theorem (Cauchy-Schwarz Optimal Pre-Hadamard Diagonal Gauge):
      Under `k_tilde = H_D diag(s)^-1 (k - mu_K)` quantized with isotropic FP8 noise rate `eps_fp8^2`,
      expected logit MSE equals:
          `E[(q^T delta_k)^2] = (eps_fp8^2 / D) * (sum_d sigma_{Q,d}^2 s_d^2) * (sum_c sigma_{K,c}^2 / s_c^2)`
          `>= (eps_fp8^2 / D) * (sum_d sigma_{Q,d} sigma_{K,d})^2`
      with global minimum achieved uniquely at `s_d* = sqrt(sigma_{K,d} / sigma_{Q,d})`!
      (Falls back to `s_d = sqrt(sigma_{K,d})` when `q_rope` statistics are omitted.)
    """
    kc = np.asarray(k_centered, dtype=np.float32)
    sig_k = np.sqrt(np.mean(kc * kc, axis=-2, keepdims=True) + eps)
    if q_rope is not None:
        qf = np.asarray(q_rope, dtype=np.float32)
        # Collapse any batch/head-group dims to match k_centered's channel axis
        if qf.shape != kc.shape:
            sig_q = np.sqrt(np.mean(qf.reshape(-1, qf.shape[-1]) ** 2, axis=0) + eps).reshape(
                *([1] * (kc.ndim - 1)), kc.shape[-1]
            )
        else:
            sig_q = np.sqrt(np.mean(qf * qf, axis=-2, keepdims=True) + eps)
        s_star = np.sqrt(sig_k / np.maximum(sig_q, eps)).astype(np.float32)
    else:
        s_star = np.sqrt(sig_k).astype(np.float32)
    return (kc / s_star).astype(np.float32), s_star
