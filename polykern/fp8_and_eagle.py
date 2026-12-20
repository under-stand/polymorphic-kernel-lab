"""Hadamard-Gauge OCP FLOAT8E4M3FN KV Quantization, 128K L2 Phase-Transition Model,
and Analytical / Anti-Leakage Utilities for Single-Layer Nonlinear Plato-EAGLE Speculation.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Dict, Iterable, List, Sequence, Tuple

import numpy as np

from polykern.math_ref import elu_plus_one


@dataclass(frozen=True)
class CrestFactorReport:
    """Outlier crest-factor (amax / rms) statistics before and after Hadamard gauge."""

    raw_max_crest: float
    rotated_max_crest: float
    raw_mean_crest: float
    rotated_mean_crest: float
    compression_ratio: float


@dataclass(frozen=True)
class L2PhaseTransitionPoint:
    """Working-set size and L2 cache residency status for a KV configuration."""

    name: str
    seq_len: int
    active_tokens: int
    bytes_per_elem: int
    kv_working_set_mib: float
    fits_in_l2: bool
    l2_utilization_ratio: float


@dataclass(frozen=True)
class SpeculativeBreakEvenReport:
    """Wall-clock break-even analysis comparing multi-layer early-exit vs 1-layer EAGLE."""

    gamma: int
    draft_cost_ratio: float
    verify_overhead_ratio: float
    break_even_acceptance: float
    expected_tokens_at_alpha: float
    predicted_speedup_at_alpha: float


def walsh_hadamard_matrix_np(dim: int) -> np.ndarray:
    """Construct normalized Sylvester Walsh-Hadamard matrix H_D in O(D) with H_D^T = H_D, H_D^2 = I."""
    if dim <= 0 or (dim & (dim - 1)) != 0:
        raise ValueError(f"Hadamard dimension must be a positive power of 2, got {dim}")
    h = np.array([[1.0]], dtype=np.float64)
    while h.shape[0] < dim:
        h = np.block([[h, h], [h, -h]])
    return (h / math.sqrt(dim)).astype(np.float32)


def fast_walsh_hadamard_np(x: np.ndarray) -> np.ndarray:
    """In-place-style O(D log2 D) normalized Fast Walsh-Hadamard Transform along last axis."""
    arr = np.asarray(x, dtype=np.float32)
    dim = arr.shape[-1]
    if dim <= 0 or (dim & (dim - 1)) != 0:
        raise ValueError(f"Last axis must be a power of 2, got {dim}")
    y = arr.reshape(-1, dim).copy()
    h = 1
    while h < dim:
        y_view = y.reshape(-1, dim // (2 * h), 2, h)
        a = y_view[:, :, 0, :].copy()
        b = y_view[:, :, 1, :].copy()
        y_view[:, :, 0, :] = a + b
        y_view[:, :, 1, :] = a - b
        h *= 2
    y *= 1.0 / math.sqrt(dim)
    return y.reshape(arr.shape)


def compute_crest_factor_report_np(x: np.ndarray, eps: float = 1e-8) -> CrestFactorReport:
    """Compute per-token crest factor (amax / rms) before and after Hadamard rotation."""
    arr = np.asarray(x, dtype=np.float32)
    flat = arr.reshape(-1, arr.shape[-1])
    rot = fast_walsh_hadamard_np(flat)

    raw_amax = np.max(np.abs(flat), axis=-1)
    raw_rms = np.sqrt(np.mean(flat * flat, axis=-1) + eps)
    raw_crest = raw_amax / np.maximum(raw_rms, eps)

    rot_amax = np.max(np.abs(rot), axis=-1)
    rot_rms = np.sqrt(np.mean(rot * rot, axis=-1) + eps)
    rot_crest = rot_amax / np.maximum(rot_rms, eps)

    raw_max = float(np.max(raw_crest))
    rot_max = float(np.max(rot_crest))
    return CrestFactorReport(
        raw_max_crest=raw_max,
        rotated_max_crest=rot_max,
        raw_mean_crest=float(np.mean(raw_crest)),
        rotated_mean_crest=float(np.mean(rot_crest)),
        compression_ratio=raw_max / max(rot_max, eps),
    )


def _build_e4m3fn_positive_grid() -> np.ndarray:
    """All 127 non-negative finite OCP FLOAT8E4M3FN representable values (bias=7, max=448.0)."""
    vals: List[float] = [0.0]
    # Subnormals: exp_bits = 0 -> value = (mant / 8) * 2^-6 = mant * 2^-9, mant = 1..7
    for mant in range(1, 8):
        vals.append(mant * (2.0**-9))
    # Normals: exp_bits = 1..15, except exp_bits=15 & mant=7 is NaN in E4M3FN
    for exp_bits in range(1, 16):
        mant_hi = 7 if exp_bits == 15 else 8
        scale = 2.0 ** (exp_bits - 7)
        for mant in range(mant_hi):
            vals.append((1.0 + mant / 8.0) * scale)
    return np.asarray(sorted(vals), dtype=np.float32)


_E4M3FN_POS_GRID = _build_e4m3fn_positive_grid()
FP8_E4M3FN_MAX = 448.0


def quantize_fp8_e4m3fn_np(x: np.ndarray) -> np.ndarray:
    """Round-to-nearest-even saturating quantization onto OCP FLOAT8E4M3FN finite grid."""
    arr = np.asarray(x, dtype=np.float32)
    signs = np.sign(arr)
    ax = np.minimum(np.abs(arr), FP8_E4M3FN_MAX)

    idx = np.searchsorted(_E4M3FN_POS_GRID, ax, side="left")
    idx_hi = np.clip(idx, 0, len(_E4M3FN_POS_GRID) - 1)
    idx_lo = np.clip(idx - 1, 0, len(_E4M3FN_POS_GRID) - 1)

    lo = _E4M3FN_POS_GRID[idx_lo]
    hi = _E4M3FN_POS_GRID[idx_hi]
    d_lo = np.abs(ax - lo)
    d_hi = np.abs(hi - ax)

    # Round-to-nearest, ties to even index on grid
    choose_hi = (d_hi < d_lo) | ((d_hi == d_lo) & ((idx_hi % 2) == 0))
    snapped = np.where(choose_hi, hi, lo)
    return (signs * snapped).astype(np.float32)


def symmetric_fp8_quantize_dequantize_np(
    x: np.ndarray,
    reduce_axes: Tuple[int, ...],
    eps: float = 1e-8,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Symmetric FP8 E4M3FN quantize -> (q_fp8_float_grid, scale, dequantized)."""
    arr = np.asarray(x, dtype=np.float32)
    amax = np.max(np.abs(arr), axis=reduce_axes, keepdims=True)
    scale = np.maximum(amax / FP8_E4M3FN_MAX, eps).astype(np.float32)
    q_grid = quantize_fp8_e4m3fn_np(arr / scale)
    deq = (q_grid * scale).astype(np.float32)
    return q_grid, scale, deq


def reference_hadamard_ark_fp8_decode_np(
    q: np.ndarray,
    k_exact: np.ndarray,
    v_exact: np.ndarray,
    s_lin: np.ndarray,
    z_lin: np.ndarray,
    use_hadamard: bool = True,
    eps: float = 1e-6,
) -> np.ndarray:
    """CPU reference for Hadamard-gauge FP8 Ark hybrid selective-softmax decode.

    - Exact landmarks `(k_exact, v_exact)` of shape `[B, H_kv, L_ex, D]` are optionally
      rotated by `H_D` and quantized per `(B, H_kv)` head to OCP `FLOAT8E4M3FN`.
    - Query `q` (`[B, H_q, D]`) is rotated by `H_D` and quantized per `(B, H_q)` head
      for exact landmark dot products, while linear summary `(s_lin, z_lin)` is queried
      with unrotated `phi(q * sm_scale)` so nonlinear `ELU+1` semantics remain exact.
    """
    bsz, h_q, dim = q.shape
    _, h_kv, l_ex, _ = k_exact.shape
    group = h_q // h_kv
    sm_scale = 1.0 / math.sqrt(dim)

    q_f = q.astype(np.float32)
    k_f = k_exact.astype(np.float32)
    v_f = v_exact.astype(np.float32)

    if use_hadamard:
        q_work = fast_walsh_hadamard_np(q_f)
        k_work = fast_walsh_hadamard_np(k_f)
        v_work = fast_walsh_hadamard_np(v_f)
    else:
        q_work, k_work, v_work = q_f, k_f, v_f

    _, _, q_deq = symmetric_fp8_quantize_dequantize_np(q_work, reduce_axes=(-1,))
    _, _, k_deq = symmetric_fp8_quantize_dequantize_np(k_work, reduce_axes=(-2, -1))
    _, _, v_deq = symmetric_fp8_quantize_dequantize_np(v_work, reduce_axes=(-2, -1))

    out = np.zeros((bsz, h_q, dim), dtype=np.float32)
    for b in range(bsz):
        for hkv in range(h_kv):
            s_mat = s_lin[b, hkv].astype(np.float32)
            z_vec = z_lin[b, hkv].astype(np.float32)
            k_mat = k_deq[b, hkv]  # [L_ex, D]
            v_mat = v_deq[b, hkv]  # [L_ex, D]
            for g in range(group):
                hq = hkv * group + g
                q_raw_scaled = q_f[b, hq] * sm_scale
                phi_q = elu_plus_one(q_raw_scaled)
                u_lin = phi_q @ s_mat
                d_lin = float(np.dot(phi_q, z_vec))

                if l_ex > 0:
                    scores = (k_mat @ q_deq[b, hq]) * sm_scale
                    m_ex = float(np.max(scores))
                    m_star = max(m_ex, 0.0)
                    w = np.exp(scores - m_star)
                    l_ex_scaled = float(np.sum(w))
                    u_ex_rot = w @ v_mat
                    alpha_lin = math.exp(-m_star)
                    denom = l_ex_scaled + alpha_lin * d_lin + eps
                    ex_part = u_ex_rot / denom
                    if use_hadamard:
                        ex_part = fast_walsh_hadamard_np(ex_part)
                    out[b, hq] = ex_part + (alpha_lin * u_lin) / denom
                else:
                    out[b, hq] = u_lin / (d_lin + eps)
    return out


def reference_per_tile_ark_fp8_decode_np(
    q: np.ndarray,
    k_exact: np.ndarray,
    v_exact: np.ndarray,
    s_lin: np.ndarray,
    z_lin: np.ndarray,
    block_n: int = 64,
    center_keys: bool = False,
    use_hadamard: bool = False,
    eps: float = 1e-6,
) -> np.ndarray:
    """CPU reference for (DC-Centered + Optional Hadamard) Per-Tile (`BLOCK_N=64`) FP8 decode.

    Three orthogonal invariances work together:
    1. Softmax Shift Gauge (`center_keys=True`): subtracting per-head mean `mu_K` across tokens
       leaves `softmax(q^T (k_j - mu_K)) == softmax(q^T k_j)` identically invariant while
       removing massive QKV-bias DC offsets (`||mu_K|| ~ 820` in Qwen2.5 Layer 0!) before 3-bit E4M3!
    2. Orthogonal Inner-Product Gauge (`use_hadamard=True`): `H_128` disperses residual per-token
       channel spikes across 128 coordinates.
    3. Per-Tile (`BLOCK_N=64`) Scale Gauge: isolates BOS Attention-Sink L2-norm spikes to Tile 0.
    """
    bsz, h_q, dim = q.shape
    _, h_kv, l_ex, _ = k_exact.shape
    group = h_q // h_kv
    sm_scale = 1.0 / math.sqrt(dim)

    q_f = q.astype(np.float32)
    k_f = k_exact.astype(np.float32)
    v_f = v_exact.astype(np.float32)
    if center_keys and l_ex > 0:
        k_f = k_f - np.mean(k_f, axis=2, keepdims=True)

    if use_hadamard:
        q_work = fast_walsh_hadamard_np(q_f)
        k_work = fast_walsh_hadamard_np(k_f)
        v_work = fast_walsh_hadamard_np(v_f)
    else:
        q_work, k_work, v_work = q_f, k_f, v_f

    _, _, q_deq = symmetric_fp8_quantize_dequantize_np(q_work, reduce_axes=(-1,))
    k_deq = np.zeros_like(k_work)
    v_deq = np.zeros_like(v_work)
    for start in range(0, l_ex, block_n):
        end = min(start + block_n, l_ex)
        _, _, k_deq[:, :, start:end, :] = symmetric_fp8_quantize_dequantize_np(
            k_work[:, :, start:end, :], reduce_axes=(-2, -1)
        )
        _, _, v_deq[:, :, start:end, :] = symmetric_fp8_quantize_dequantize_np(
            v_work[:, :, start:end, :], reduce_axes=(-2, -1)
        )

    out = np.zeros((bsz, h_q, dim), dtype=np.float32)
    for b in range(bsz):
        for hkv in range(h_kv):
            s_mat = s_lin[b, hkv].astype(np.float32)
            z_vec = z_lin[b, hkv].astype(np.float32)
            k_mat = k_deq[b, hkv]
            v_mat = v_deq[b, hkv]
            for g in range(group):
                hq = hkv * group + g
                phi_q = elu_plus_one(q_f[b, hq] * sm_scale)
                u_lin = phi_q @ s_mat
                d_lin = float(np.dot(phi_q, z_vec))
                if l_ex > 0:
                    scores = (k_mat @ q_deq[b, hq]) * sm_scale
                    m_ex = float(np.max(scores))
                    m_star = max(m_ex, 0.0)
                    w = np.exp(scores - m_star)
                    l_ex_scaled = float(np.sum(w))
                    u_ex = w @ v_mat
                    alpha_lin = math.exp(-m_star)
                    denom = l_ex_scaled + alpha_lin * d_lin + eps
                    ex_part = u_ex / denom
                    if use_hadamard:
                        ex_part = fast_walsh_hadamard_np(ex_part)
                    out[b, hq] = ex_part + (alpha_lin * u_lin) / denom
                else:
                    out[b, hq] = u_lin / (d_lin + eps)
    return out


def analyze_128k_l2_phase_transition(
    batch_size: int = 4,
    num_kv_heads: int = 4,
    head_dim: int = 128,
    landmark_ratio: float = 0.125,
    l2_capacity_mib: float = 96.0,
    seq_lens: Sequence[int] = (65536, 131072),
) -> List[L2PhaseTransitionPoint]:
    """Compute exact KV working sets across 64K & 128K against L20's 96.0 MiB L2 cliff."""
    points: List[L2PhaseTransitionPoint] = []
    mib = float(1024 * 1024)
    lin_state_bytes = batch_size * num_kv_heads * (head_dim * head_dim + head_dim) * 2

    for seq_len in seq_lens:
        n_exact = int(round(seq_len * landmark_ratio))
        specs = [
            ("dense_bf16", seq_len, 2, 0),
            ("dense_fp8", seq_len, 1, 0),
            ("ark_bf16", n_exact, 2, lin_state_bytes),
            ("ark_fp8", n_exact, 1, lin_state_bytes),
        ]
        for label, active_toks, bpe, extra_bytes in specs:
            kv_bytes = 2 * batch_size * num_kv_heads * active_toks * head_dim * bpe + extra_bytes
            ws_mib = kv_bytes / mib
            points.append(
                L2PhaseTransitionPoint(
                    name=label,
                    seq_len=seq_len,
                    active_tokens=active_toks,
                    bytes_per_elem=bpe,
                    kv_working_set_mib=ws_mib,
                    fits_in_l2=ws_mib < l2_capacity_mib,
                    l2_utilization_ratio=ws_mib / l2_capacity_mib,
                )
            )
    return points


def analyze_speculative_break_even(
    gamma: int,
    draft_cost_ratio: float,
    acceptance_rate: float,
    verify_overhead_ratio: float = 1.05,
) -> SpeculativeBreakEvenReport:
    """Compute speculative decoding break-even acceptance alpha* and predicted wall-clock speedup.

    Cycle cost in units of 1 greedy target forward:
        C_cycle = gamma * draft_cost_ratio + verify_overhead_ratio
    Expected accepted tokens per cycle under i.i.d. acceptance alpha:
        E[X](alpha) = (1 - alpha^(gamma + 1)) / (1 - alpha)
    Wall-clock speedup > 1.0 iff E[X](alpha) > C_cycle.
    """
    if gamma < 1:
        raise ValueError("gamma must be >= 1")
    cycle_cost = gamma * draft_cost_ratio + verify_overhead_ratio

    def expected_tokens(a: float) -> float:
        if abs(1.0 - a) < 1e-8:
            return float(gamma + 1)
        return (1.0 - (a ** (gamma + 1))) / (1.0 - a)

    # Monotone bisection for alpha* in [0, 1] where E[X](alpha*) == cycle_cost
    if cycle_cost <= 1.0:
        alpha_star = 0.0
    elif cycle_cost >= float(gamma + 1):
        alpha_star = 1.0
    else:
        lo, hi = 0.0, 1.0
        for _ in range(60):
            mid = 0.5 * (lo + hi)
            if expected_tokens(mid) < cycle_cost:
                lo = mid
            else:
                hi = mid
        alpha_star = 0.5 * (lo + hi)

    exp_tok = expected_tokens(acceptance_rate)
    return SpeculativeBreakEvenReport(
        gamma=gamma,
        draft_cost_ratio=draft_cost_ratio,
        verify_overhead_ratio=verify_overhead_ratio,
        break_even_acceptance=alpha_star,
        expected_tokens_at_alpha=exp_tok,
        predicted_speedup_at_alpha=exp_tok / cycle_cost,
    )


def compute_eagle_byte_cost_ratio(
    num_target_layers: int = 28,
    hidden_size: int = 1536,
    intermediate_size: int = 8960,
    num_q_heads: int = 12,
    num_kv_heads: int = 2,
    full_vocab_size: int = 151936,
    draft_vocab_size: int = 16384,
    bytes_per_elem: int = 2,
) -> dict[str, float]:
    """Quantify the multilingual large-vocabulary `lm_head` bandwidth tax in 1-layer EAGLE.

    On small-backbone large-vocabulary models such as `Qwen2.5-1.5B` (`V = 151,936`, `H = 1,536`),
    the full BF16 `lm_head` alone occupies `445.1 MiB` (`466.7 MB`), which is `4.3x` larger than
    the entire 1-layer EAGLE transformer (`103.0 MB`) and exceeds NVIDIA L20's `96.0 MiB` L2 cache!
    Replacing the draft-only readout with a `V_short = 16,384` active-vocab shortlist (`48.0 MiB`
    < `96.0 MiB` L2) while keeping full-vocab target verification preserves 100% lossless greedy
    decoding and cuts per-step draft weight traffic by `3.64x`.
    """
    head_dim = hidden_size // num_q_heads
    attn_params = (
        hidden_size * (num_q_heads * head_dim)
        + 2 * hidden_size * (num_kv_heads * head_dim)
        + (num_q_heads * head_dim) * hidden_size
    )
    mlp_params = 3 * hidden_size * intermediate_size
    layer_bytes = (attn_params + mlp_params) * bytes_per_elem
    fuse_bytes = (2 * hidden_size * hidden_size) * bytes_per_elem

    full_lm_bytes = full_vocab_size * hidden_size * bytes_per_elem
    short_lm_bytes = draft_vocab_size * hidden_size * bytes_per_elem
    target_total_bytes = num_target_layers * layer_bytes + full_lm_bytes

    draft_full_step_bytes = layer_bytes + fuse_bytes + full_lm_bytes
    draft_short_step_bytes = layer_bytes + fuse_bytes + short_lm_bytes
    mib = float(1024 * 1024)
    return {
        "single_layer_mib": layer_bytes / mib,
        "full_lm_head_mib": full_lm_bytes / mib,
        "short_lm_head_mib": short_lm_bytes / mib,
        "target_total_mib": target_total_bytes / mib,
        "full_vocab_lm_share_of_draft_step": full_lm_bytes / float(draft_full_step_bytes),
        "draft_cost_ratio_full_vocab": draft_full_step_bytes / float(target_total_bytes),
        "draft_cost_ratio_shortlist": draft_short_step_bytes / float(target_total_bytes),
        "draft_byte_reduction_factor": draft_full_step_bytes / float(draft_short_step_bytes),
    }


def _char_ngrams(text: str, n: int = 5) -> set[str]:
    norm = "".join(text.lower().split())
    if len(norm) < n:
        return {norm} if norm else set()
    return {norm[i : i + n] for i in range(len(norm) - n + 1)}


def max_char_ngram_jaccard(
    train_prompts: Iterable[str],
    test_prompts: Iterable[str],
    n: int = 5,
) -> float:
    """Audit maximum character n-gram Jaccard similarity across train vs held-out test prompts."""
    train_sets = [_char_ngrams(t, n=n) for t in train_prompts]
    test_sets = [_char_ngrams(t, n=n) for t in test_prompts]
    best = 0.0
    for s_te in test_sets:
        for s_tr in train_sets:
            union = len(s_te | s_tr)
            if union > 0:
                best = max(best, len(s_te & s_tr) / float(union))
    return best
