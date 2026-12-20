"""Unit tests for v0.4 Hadamard-Gauge FP8 E4M3FN KV codecs, 128K L2 Phase Transition,
Speculative Break-Even Math, and Native Ada sm_89 Triton 3.6 FP8 Kernels.
"""

from __future__ import annotations

import numpy as np
import pytest

from polykern.fp8_and_eagle import (
    analyze_128k_l2_phase_transition,
    analyze_speculative_break_even,
    compute_crest_factor_report_np,
    compute_eagle_byte_cost_ratio,
    fast_walsh_hadamard_np,
    max_char_ngram_jaccard,
    quantize_fp8_e4m3fn_np,
    reference_hadamard_ark_fp8_decode_np,
    reference_per_tile_ark_fp8_decode_np,
    walsh_hadamard_matrix_np,
)
from polykern.math_ref import elu_plus_one, reference_dense_decode_np


def test_walsh_hadamard_involution_and_inner_product_invariance() -> None:
    rng = np.random.default_rng(2026)
    h128 = walsh_hadamard_matrix_np(128)
    assert np.allclose(h128, h128.T, atol=1e-6)
    assert np.allclose(h128 @ h128, np.eye(128, dtype=np.float32), atol=1e-5)

    x = rng.standard_normal((17, 128)).astype(np.float32)
    y = rng.standard_normal((17, 128)).astype(np.float32)
    hx_fast = fast_walsh_hadamard_np(x)
    hx_mat = x @ h128
    assert np.allclose(hx_fast, hx_mat, atol=1e-5)
    assert np.allclose(fast_walsh_hadamard_np(hx_fast), x, atol=1e-5)

    dots_raw = np.sum(x * y, axis=-1)
    dots_rot = np.sum(hx_fast * fast_walsh_hadamard_np(y), axis=-1)
    assert np.allclose(dots_raw, dots_rot, atol=1e-4)


def test_e4m3fn_hadamard_cancellation_duality_and_per_tile_rescue() -> None:
    """Proves the fundamental FP8 E4M3FN vs Hadamard Duality Theorem:
    1. Unlike INT4/INT8 (additive noise), E4M3FN has multiplicative noise |dq_i| <= 2^-4 |q_i|.
       When Tile 0 holds an extreme orthogonal Attention-Sink spike (k[0, 7] = 1800, q[7] = 0)
       while Tiles 1..3 hold subtle semantic keys (std = 0.002 -> 900,000x below 1800, deep inside
       per-head E4M3FN's zero/subnormal floor!):
       - Per-Head Naive FP8 flushes Tiles 1..3 to zero (subnormal underflow!).
       - Per-Head Hadamard FP8 mixes dense query coordinates into channel 7, causing catastrophic
         floating-point cancellation on Token 0 (`0 * 1800` perturbed by ~10+ logits!).
       - Per-Tile (`BLOCK_N=64`) Axis-Aligned FP8 isolates Token 0 to Tile 0 AND keeps `0 * 1800 = 0`,
         beating BOTH Per-Head Naive FP8 and Per-Head Hadamard FP8 by >100x in MSE!
    """
    rng = np.random.default_rng(42)
    bsz, h_q, h_kv, l_ex, dim = 1, 8, 1, 256, 128
    q_base = rng.standard_normal((bsz, 1, dim)).astype(np.float32)
    q = np.repeat(q_base * 600.0, h_q, axis=1)
    # Tiles 0..3 have subtle semantic keys (< half-step 0.00392 of E4M3 subnormal under amax=1800!)
    k = rng.standard_normal((bsz, h_kv, l_ex, dim)).astype(np.float32) * 0.0003
    v = rng.standard_normal((bsz, h_kv, l_ex, dim)).astype(np.float32) * 0.01
    k[:, :, 150, :] = q_base * 0.0008  # max ~0.0026 < 0.00392 -> 100% flushed to 0 by per-head FP8!
    v[:, :, 150, :] = 4.0

    # Token 0 (Tile 0) is an extreme Attention-Sink spike orthogonal to query (`q[..., 7] = 0`)
    k[:, :, 0, 7] = 1800.0
    v[:, :, 0, 19] = 1800.0
    q[:, :, 7] = 0.0
    k[:, :, 150, 7] = 0.0

    sink_crest = compute_crest_factor_report_np(k[:, :, 0:1, :])
    assert sink_crest.compression_ratio > 11.0

    s_lin = np.zeros((bsz, h_kv, dim, dim), dtype=np.float32)
    z_lin = np.zeros((bsz, h_kv, dim), dtype=np.float32)
    ref_fp32 = reference_dense_decode_np(q, k, v)

    out_naive_fp8 = reference_hadamard_ark_fp8_decode_np(
        q, k, v, s_lin, z_lin, use_hadamard=False
    )
    out_had_fp8 = reference_hadamard_ark_fp8_decode_np(
        q, k, v, s_lin, z_lin, use_hadamard=True
    )
    out_tile_fp8 = reference_per_tile_ark_fp8_decode_np(
        q, k, v, s_lin, z_lin, block_n=64
    )

    mse_naive = float(np.mean((out_naive_fp8 - ref_fp32) ** 2))
    mse_had = float(np.mean((out_had_fp8 - ref_fp32) ** 2))
    mse_tile = float(np.mean((out_tile_fp8 - ref_fp32) ** 2))

    # Both per-head naive (subnormal underflow on Tile 2) and Hadamard (sink cancellation) fail badly,
    # while Per-Tile Block-64 FP8 achieves >100x lower MSE than both!
    assert mse_tile < mse_naive * 0.01
    assert mse_tile < mse_had * 0.001


def test_key_mean_centering_softmax_shift_invariance_rescues_dc_bias_fp8() -> None:
    """Proves Qwen2.5-style constant QKV DC bias (`||mu_K|| >> ||k_std||`) destroys 3-bit
    E4M3FN resolution even AFTER Hadamard rotation (`||H mu_K|| == ||mu_K||`), whereas
    Softmax shift-invariant Key-Mean Centering (`k - mu_K`) restores >20x lower MSE!
    """
    rng = np.random.default_rng(123)
    bsz, h_q, h_kv, l_ex, dim = 1, 6, 1, 256, 128
    q = rng.standard_normal((bsz, h_q, dim)).astype(np.float32) * 1.2
    # Subtle token-distinguishing variation (std ~ 1.5) buried under a massive DC bias (~120 per channel -> ||mu_K|| ~ 800!)
    dc_bias = rng.uniform(-110.0, 110.0, size=(1, h_kv, 1, dim)).astype(np.float32)
    k = dc_bias + rng.standard_normal((bsz, h_kv, l_ex, dim)).astype(np.float32) * 1.5
    v = rng.standard_normal((bsz, h_kv, l_ex, dim)).astype(np.float32) * 1.0
    # Plant clear needle at token 140
    k[:, :, 140, :] = dc_bias[:, :, 0, :] + q[:, 0, :] * 2.2
    v[:, :, 140, :] = 6.0

    s_lin = np.zeros((bsz, h_kv, dim, dim), dtype=np.float32)
    z_lin = np.zeros((bsz, h_kv, dim), dtype=np.float32)
    ref = reference_dense_decode_np(q, k, v)

    out_uncentered_had = reference_per_tile_ark_fp8_decode_np(
        q, k, v, s_lin, z_lin, block_n=64, center_keys=False, use_hadamard=True
    )
    out_centered_had = reference_per_tile_ark_fp8_decode_np(
        q, k, v, s_lin, z_lin, block_n=64, center_keys=True, use_hadamard=True
    )
    mse_uncentered = float(np.mean((out_uncentered_had - ref) ** 2))
    mse_centered = float(np.mean((out_centered_had - ref) ** 2))
    assert mse_centered < mse_uncentered * 0.02


def test_128k_l2_phase_transition_recapture() -> None:
    pts = analyze_128k_l2_phase_transition(
        batch_size=4, num_kv_heads=4, head_dim=128, landmark_ratio=0.125, l2_capacity_mib=96.0
    )
    by_key = {(p.seq_len, p.name): p for p in pts}

    # At 64K, both Ark-BF16 (~64.1 MiB) and Ark-FP8 (~32.1 MiB) fit in L20's 96 MiB L2
    assert by_key[(65536, "ark_bf16")].fits_in_l2 is True
    assert by_key[(65536, "ark_fp8")].fits_in_l2 is True

    # At 128K, Ark-BF16 (~128.1 MiB > 96 MiB) falls out of L2, while Ark-FP8 (~64.1 MiB) recaptures L2!
    assert by_key[(131072, "ark_bf16")].fits_in_l2 is False
    assert by_key[(131072, "ark_bf16")].kv_working_set_mib > 128.0
    assert by_key[(131072, "ark_fp8")].fits_in_l2 is True
    assert by_key[(131072, "ark_fp8")].kv_working_set_mib < 65.0


def test_speculative_break_even_early_exit_vs_single_layer_eagle() -> None:
    # 24/28 serial early-exit (c_draft = 24/28 = 0.857) at 30.83% acceptance loses wall-clock (< 1.0x)
    early_exit = analyze_speculative_break_even(
        gamma=4, draft_cost_ratio=24.0 / 28.0, acceptance_rate=0.3083, verify_overhead_ratio=1.05
    )
    assert early_exit.break_even_acceptance > 0.80
    assert early_exit.predicted_speedup_at_alpha < 0.55

    # 1-layer Plato-EAGLE (c_draft ~ 0.065) lowers break-even below 25% and achieves >1.6x at alpha=0.68
    eagle = analyze_speculative_break_even(
        gamma=4, draft_cost_ratio=0.065, acceptance_rate=0.68, verify_overhead_ratio=1.08
    )
    assert eagle.break_even_acceptance < 0.26
    assert eagle.predicted_speedup_at_alpha > 1.60


def test_ocp_e4m3fn_grid_and_prompt_anti_leakage() -> None:
    vals = np.array([-600.0, -448.0, -2.0**-9, 0.0, 2.0**-9, 1.5, 448.0, 999.0], dtype=np.float32)
    q = quantize_fp8_e4m3fn_np(vals)
    assert q[0] == -448.0 and q[-1] == 448.0
    assert np.isclose(q[4], 2.0**-9)
    assert q[3] == 0.0

    j_disjoint = max_char_ngram_jaccard(
        ["Explain PagedAttention block tables in vLLM."],
        ["Derive the Euler-Lagrange equation for a relativistic particle."],
        n=5,
    )
    assert j_disjoint < 0.05


def test_triton_sm89_ark_fp8_kernel_matches_reference_if_cuda() -> None:
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available() or not hasattr(torch, "float8_e4m3fn"):
        pytest.skip("CUDA sm_89 FP8 not available on this host")

    from polykern.triton_kernels import (
        DecodeScratchBuffers,
        build_hadamard_matrix_torch,
        quantize_kv_hadamard_fp8_torch,
        quantize_kv_per_tile_fp8_torch,
        triton_ark_fp8_selective_fused_decode,
        triton_ark_per_tile_fp8_selective_fused_decode,
    )

    rng = np.random.default_rng(77)
    bsz, h_q, h_kv, l_ex, l_bg, dim = 2, 16, 2, 256, 512, 128
    q_np = rng.standard_normal((bsz, h_q, dim)).astype(np.float32) * 0.7
    k_ex_np = rng.standard_normal((bsz, h_kv, l_ex, dim)).astype(np.float32) * 0.7
    v_ex_np = rng.standard_normal((bsz, h_kv, l_ex, dim)).astype(np.float32) * 0.7
    k_ex_np[:, :, :, 3] += 25.0  # channel spike

    k_bg = rng.standard_normal((bsz, h_kv, l_bg, dim)).astype(np.float32) * 0.4
    v_bg = rng.standard_normal((bsz, h_kv, l_bg, dim)).astype(np.float32) * 0.4
    phi_k = elu_plus_one(k_bg / np.sqrt(dim))
    s_lin_np = np.einsum("bhld,bhle->bhde", phi_k, v_bg).astype(np.float32)
    z_lin_np = np.sum(phi_k, axis=2).astype(np.float32)

    ref_np = reference_hadamard_ark_fp8_decode_np(
        q_np, k_ex_np, v_ex_np, s_lin_np, z_lin_np, use_hadamard=True
    )

    q_t = torch.tensor(q_np, device="cuda", dtype=torch.bfloat16)
    k_t = torch.tensor(k_ex_np, device="cuda", dtype=torch.bfloat16)
    v_t = torch.tensor(v_ex_np, device="cuda", dtype=torch.bfloat16)
    s_t = torch.tensor(s_lin_np, device="cuda", dtype=torch.bfloat16)
    z_t = torch.tensor(z_lin_np, device="cuda", dtype=torch.bfloat16)
    h_mat = build_hadamard_matrix_torch(dim, device="cuda", dtype=torch.bfloat16)
    k_fp8, v_fp8, ks, vs = quantize_kv_hadamard_fp8_torch(k_t, v_t, h_mat=h_mat, use_hadamard=True)

    scratch = DecodeScratchBuffers(max_bh=bsz * h_q, max_split_k=8, head_dim=dim, device="cuda")
    out_t, hw = triton_ark_fp8_selective_fused_decode(
        q_t, k_fp8, v_fp8, ks, vs, s_t, z_t, h_mat, scratch, split_k=4, return_hw_stats=True
    )
    out_np = out_t.float().cpu().numpy()
    cos = float(
        np.sum(out_np * ref_np)
        / (np.linalg.norm(out_np) * np.linalg.norm(ref_np) + 1e-12)
    )
    assert cos > 0.999
    assert hw["n_spills"] == 0

    ref_tile_np = reference_per_tile_ark_fp8_decode_np(
        q_np, k_ex_np, v_ex_np, s_lin_np, z_lin_np, block_n=64
    )
    kt_fp8, vt_fp8, kts, vts = quantize_kv_per_tile_fp8_torch(k_t, v_t, block_n=64)
    out_tile_t, hw_tile = triton_ark_per_tile_fp8_selective_fused_decode(
        q_t, kt_fp8, vt_fp8, kts, vts, s_t, z_t, scratch, split_k=4, return_hw_stats=True
    )
    out_tile_np = out_tile_t.float().cpu().numpy()
    cos_tile = float(
        np.sum(out_tile_np * ref_tile_np)
        / (np.linalg.norm(out_tile_np) * np.linalg.norm(ref_tile_np) + 1e-12)
    )
    assert cos_tile > 0.9995
    assert hw_tile["n_spills"] == 0


def test_qwen25_large_vocab_eagle_lm_head_bandwidth_tax() -> None:
    """Verify Qwen2.5-1.5B (V=151,936) full-vocab vs 16K-shortlist EAGLE byte-cost ratio."""
    stats = compute_eagle_byte_cost_ratio()
    assert stats["full_lm_head_mib"] > 440.0
    assert stats["short_lm_head_mib"] == pytest.approx(48.0, rel=1e-3)
    assert stats["short_lm_head_mib"] < 96.0  # fits inside L20's 96.0 MiB L2 cache!
    assert stats["full_vocab_lm_share_of_draft_step"] > 0.80
    assert stats["draft_byte_reduction_factor"] > 3.5

    rep_full = analyze_speculative_break_even(
        gamma=4,
        draft_cost_ratio=stats["draft_cost_ratio_full_vocab"],
        acceptance_rate=0.35,
    )
    rep_short = analyze_speculative_break_even(
        gamma=2,
        draft_cost_ratio=stats["draft_cost_ratio_shortlist"],
        acceptance_rate=0.35,
    )
    assert rep_short.break_even_acceptance < 0.20
    assert rep_full.break_even_acceptance > 0.45
    assert rep_short.predicted_speedup_at_alpha > 1.20
    assert rep_full.predicted_speedup_at_alpha < 0.95

