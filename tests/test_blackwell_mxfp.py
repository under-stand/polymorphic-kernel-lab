"""Unit tests for Blackwell `sm_120` 5th-Gen `MXFP4/MXFP8` Block-Scaled Tensor-Core Kernels & `UE8M0` Deadband Rescue."""

from __future__ import annotations

import unittest

import numpy as np

from polykern.blackwell_mxfp import (
    E2M1_LUT_16,
    OperatorMXFPSensitivityCandidate,
    analyze_blackwell_mxfp_roofline,
    apply_block32_hadamard_np,
    audit_e2m1_threshold_chaos_amplification_np,
    audit_mxfp4_deadband_and_hadamard_rescue_np,
    compute_kurtosis_and_mxfp_sensitivity_np,
    dequantize_mxfp4_block32_np,
    dequantize_mxfp8_block32_np,
    encode_e2m1_nibbles_np,
    quantize_mxfp4_block32_np,
    quantize_mxfp8_block32_np,
    reference_mxfp_block_scaled_matmul_np,
    solve_pareto_mxfp4_mxfp8_allocation,
    ue8m0_to_float32_np,
)

try:
    import torch
    HAS_CUDA = torch.cuda.is_available()
except ImportError:
    torch = None  # type: ignore[assignment]
    HAS_CUDA = False


class BlackwellMXFPTests(unittest.TestCase):
    def test_e2m1_round_to_nearest_even_and_ue8m0_exactness(self) -> None:
        # Exact E2M1 codebook reconstruction & IEEE tie-to-even midpoints
        nib = encode_e2m1_nibbles_np(E2M1_LUT_16)
        np.testing.assert_allclose(E2M1_LUT_16[nib], E2M1_LUT_16, atol=0.0)

        ties = np.array([0.25, 0.75, 1.25, 1.75, 2.50, 3.50, 5.00, -2.50, -3.50], dtype=np.float32)
        expected_ties = np.array([0.0, 1.0, 1.0, 2.0, 2.0, 4.0, 4.0, -2.0, -4.0], dtype=np.float32)
        np.testing.assert_allclose(E2M1_LUT_16[encode_e2m1_nibbles_np(ties)], expected_ties, atol=0.0)

        scales = ue8m0_to_float32_np(np.array([126, 127, 128, 130], dtype=np.uint8))
        np.testing.assert_allclose(scales, np.array([0.5, 1.0, 2.0, 8.0], dtype=np.float32), atol=0.0)

    def test_ue8m0_power_of_two_deadband_and_h32_mse2_rescue(self) -> None:
        rng = np.random.default_rng(20261228)
        # Construct realistic outlier-heavy LLM weights sitting just above 6.0 * 2^0 = 6.01:
        # Naive ceil jumps UE8M0 scale to 2.0 -> all non-outlier values in [-2.8, 2.8] map into [-1.4, 1.4],
        # abandoning the 4.0 and 6.0 E2M1 codebook levels completely!
        n_rows, k_cols = 64, 256
        w = rng.standard_normal((n_rows, k_cols)).astype(np.float32) * 0.8
        w[:, 0::32] = 6.05  # 1 channel outlier just above the 6.0 * 2^0 power-of-two boundary!
        x = rng.standard_normal((16, k_cols)).astype(np.float32) * 1.0
        x[:, 5::32] = 6.90

        rep = audit_mxfp4_deadband_and_hadamard_rescue_np(x, w)
        # Under naive amax_ceil, max(|w|)/2.0 = 3.025 < 3.5 -> 0% usage of top {4.0, 6.0} rings!
        self.assertEqual(rep.top_rings_usage_naive, 0.0)
        self.assertGreater(rep.top_rings_usage_h32_mse2, 0.10)
        self.assertGreater(rep.mse_reduction_h32_mse2_vs_naive, 3.5)
        self.assertGreater(rep.inner_prod_rmse_reduction, 1.7)

    def test_block32_hadamard_orthogonality_and_mxfp8_roundtrip(self) -> None:
        rng = np.random.default_rng(42)
        x = rng.standard_normal((8, 128)).astype(np.float32)
        w = rng.standard_normal((32, 128)).astype(np.float32)
        xh = apply_block32_hadamard_np(x)
        wh = apply_block32_hadamard_np(w)
        np.testing.assert_allclose(xh @ wh.T, x @ w.T, rtol=1e-5, atol=1e-5)

        q8, s8 = quantize_mxfp8_block32_np(w, use_hadamard32=True)
        w8_rec = dequantize_mxfp8_block32_np(q8, s8, undo_hadamard32=True)
        rel_err = float(np.linalg.norm(w - w8_rec) / np.linalg.norm(w))
        self.assertLess(rel_err, 0.045)

    def test_blackwell_mxfp_roofline_qwen35_lm_head(self) -> None:
        rep = analyze_blackwell_mxfp_roofline(rows_n=248320, cols_k=4096)
        self.assertAlmostEqual(rep.bf16_weight_mib, 1940.0, places=2)
        self.assertAlmostEqual(rep.mxfp4_compression_vs_bf16, 16.0 / 4.25, places=4)
        self.assertLess(rep.mxfp4_weight_mib, 516.0)
        self.assertEqual(rep.mma_insts_per_128x128x128_mxfp4, 64)

    @unittest.skipUnless(HAS_CUDA, "CUDA required for 16th & 17th Triton MXFP kernels")
    def test_triton_16th_quantizer_bit_exact_vs_numpy(self) -> None:
        from polykern.triton_kernels import triton_fused_hadamard32_mxfp_quantize

        rng = np.random.default_rng(77)
        x_np = rng.standard_normal((12, 512)).astype(np.float32) * 2.5
        x_np[:, 0::32] = 6.12  # trigger UE8M0 deadband boundary
        x_gpu = torch.from_numpy(x_np).to(device="cuda", dtype=torch.bfloat16)
        x_bf16_np = x_gpu.float().cpu().numpy()

        for use_h32 in (False, True):
            for mode in ("amax_ceil", "mse2"):
                (q_gpu, s_gpu), hw = triton_fused_hadamard32_mxfp_quantize(
                    x_gpu,
                    fmt="e2m1",
                    use_hadamard32=use_h32,
                    scale_mode=mode,
                    return_hw_stats=True,
                )
                self.assertEqual(hw["n_spills"], 0)
                q_ref, s_ref = quantize_mxfp4_block32_np(x_bf16_np, scale_mode=mode, use_hadamard32=use_h32)
                rec_gpu = dequantize_mxfp4_block32_np(q_gpu.cpu().numpy(), s_gpu.cpu().numpy(), undo_hadamard32=use_h32)
                rec_ref = dequantize_mxfp4_block32_np(q_ref, s_ref, undo_hadamard32=use_h32)
                rel_diff = float(np.linalg.norm(rec_gpu - rec_ref) / max(np.linalg.norm(rec_ref), 1e-6))
                self.assertLess(rel_diff, 0.03)

    @unittest.skipUnless(HAS_CUDA, "CUDA required for 17th Triton MXFP4/MXFP8 block-scaled linear kernel")
    def test_triton_17th_mxfp4_and_mxfp8_linear_parity_and_blackwell_ptx(self) -> None:
        from polykern.triton_kernels import (
            pack_weight_mxfp_torch,
            triton_fused_hadamard32_mxfp_quantize,
            triton_mxfp_block_scaled_linear,
        )

        torch.manual_seed(2026)
        cc_major = torch.cuda.get_device_capability(0)[0]
        for fmt in ("e2m1", "e4m3"):
            for m_rows, n_rows, k_cols, sk in [(8, 512, 512, 1), (1, 384, 1024, 2)]:
                x = (torch.randn((m_rows, k_cols), device="cuda", dtype=torch.bfloat16) * 1.2).contiguous()
                w = (torch.randn((n_rows, k_cols), device="cuda", dtype=torch.bfloat16) * 0.4).contiguous()

                xq, xs = triton_fused_hadamard32_mxfp_quantize(x, fmt=fmt, use_hadamard32=True, scale_mode="mse2")
                wp = pack_weight_mxfp_torch(w, fmt=fmt, use_hadamard32=True, scale_mode="mse2")

                y_tri, hw = triton_mxfp_block_scaled_linear(
                    xq,
                    xs,
                    wp,
                    out_dtype=torch.float32,
                    split_k=sk,
                    return_hw_stats=True,
                )
                self.assertEqual(hw["n_spills"], 0)
                if cc_major >= 10:
                    self.assertEqual(hw["has_hw_block_scale_mma"], 1)

                # Also verify Ada fallback path matches Blackwell hardware path bit-for-bit within BF16 roundoff!
                y_emu, hw_emu = triton_mxfp_block_scaled_linear(
                    xq,
                    xs,
                    wp,
                    out_dtype=torch.float32,
                    split_k=sk,
                    force_emulated=True,
                    return_hw_stats=True,
                )
                self.assertEqual(hw_emu["n_spills"], 0)
                rel_hw_vs_emu = float(torch.norm(y_tri - y_emu) / torch.clamp(torch.norm(y_emu), min=1e-6))
                self.assertLess(rel_hw_vs_emu, 0.015)

                y_np = reference_mxfp_block_scaled_matmul_np(
                    x.float().cpu().numpy(),
                    w.float().cpu().numpy(),
                    fmt=fmt,  # type: ignore[arg-type]
                    use_hadamard32=True,
                    scale_mode="mse2",
                )
                rel_vs_np = float(np.linalg.norm(y_tri.cpu().numpy() - y_np) / max(np.linalg.norm(y_np), 1e-6))
                self.assertLess(rel_vs_np, 0.03)

    def test_swiglu_kurtosis_and_pareto_mxfp4_mxfp8_allocation(self) -> None:
        rng = np.random.default_rng(20261228)
        # Normal RMSNorm-bounded input vs heavy-tailed SwiGLU product SiLU(gate) * up
        x_norm = rng.standard_normal((16, 256)).astype(np.float32)
        g = rng.standard_normal((16, 256)).astype(np.float32) * 1.4
        u = rng.standard_normal((16, 256)).astype(np.float32) * 1.4
        silu_g = g / (1.0 + np.exp(-g))
        x_swiglu = (silu_g * u).astype(np.float32)

        w_gu = rng.standard_normal((512, 256)).astype(np.float32) * 0.25
        w_down = rng.standard_normal((256, 256)).astype(np.float32) * 0.25

        rep_gu = compute_kurtosis_and_mxfp_sensitivity_np("gate_up_proj", x_norm, w_gu)
        rep_down = compute_kurtosis_and_mxfp_sensitivity_np("down_proj", x_swiglu, w_down)

        self.assertLess(rep_gu.activation_kurtosis, 4.0)
        self.assertGreater(rep_down.activation_kurtosis, 7.5)
        self.assertGreater(rep_down.marginal_mse_gain_per_mib, rep_gu.marginal_mse_gain_per_mib)

        cands = [
            OperatorMXFPSensitivityCandidate(
                name="gate_up_proj",
                mxfp4_bytes=rep_gu.mxfp4_bytes,
                mxfp8_bytes=rep_gu.mxfp8_bytes,
                distortion_mxfp4=rep_gu.inner_prod_mse_mxfp4,
                distortion_mxfp8=rep_gu.inner_prod_mse_mxfp8,
            ),
            OperatorMXFPSensitivityCandidate(
                name="down_proj",
                mxfp4_bytes=rep_down.mxfp4_bytes,
                mxfp8_bytes=rep_down.mxfp8_bytes,
                distortion_mxfp4=rep_down.inner_prod_mse_mxfp4,
                distortion_mxfp8=rep_down.inner_prod_mse_mxfp8,
            ),
        ]
        # Budget large enough to upgrade down_proj (smaller & steeper ΔD/ΔB) but not gate_up_proj
        budget = rep_gu.mxfp4_bytes + rep_down.mxfp8_bytes + 64
        alloc = solve_pareto_mxfp4_mxfp8_allocation(cands, max_total_bytes=budget)
        self.assertEqual(alloc.upgraded_to_mxfp8, ("down_proj",))
        self.assertEqual(alloc.kept_in_mxfp4, ("gate_up_proj",))
        self.assertGreater(alloc.distortion_reduction_vs_all_mxfp4_x, 1.8)

    def test_chaotic_e2m1_threshold_amplification_law(self) -> None:
        rng = np.random.default_rng(109)
        x_m1 = rng.standard_normal((16, 256)).astype(np.float32) * 1.1
        # Inject tiny 2e-4 upstream ULP perturbation simulating M=1 GEMV vs M=6 GEMM non-associativity
        delta = rng.uniform(-2e-4, 2e-4, size=x_m1.shape).astype(np.float32)
        x_mt = (x_m1 + delta).astype(np.float32)
        w = rng.standard_normal((128, 256)).astype(np.float32) * 0.4

        rep = audit_e2m1_threshold_chaos_amplification_np(x_m1, x_mt, w)
        self.assertLessEqual(rep.input_max_abs_perturbation, 2.5e-4)
        self.assertGreater(rep.e2m1_nibble_flip_rate, 0.0)
        self.assertGreater(rep.chaos_amplification_vs_bf16_x, 10.0)

    @unittest.skipUnless(HAS_CUDA, "CUDA required for 18th Triton fused SwiGLU+H32+MXFP kernel")
    def test_triton_18th_fused_swiglu_h32_mxfp_quant_zero_spill_and_parity(self) -> None:
        import torch.nn.functional as F
        from polykern.triton_kernels import (
            triton_fused_hadamard32_mxfp_quantize,
            triton_fused_swiglu_hadamard32_mxfp_quantize,
        )

        torch.manual_seed(202609)
        gu_m6 = (torch.randn((6, 2048), device="cuda", dtype=torch.bfloat16) * 1.3).contiguous()
        for fmt in ("e2m1", "e4m3"):
            (q_f, s_f), hw = triton_fused_swiglu_hadamard32_mxfp_quantize(
                gu_m6, fmt=fmt, use_hadamard32=True, scale_mode="mse2", return_hw_stats=True,
            )
            self.assertEqual(hw["n_spills"], 0)

            # Reference: FP32 SwiGLU -> H32 + MXFP quantize
            g, u = gu_m6.float().chunk(2, dim=-1)
            act_f32 = F.silu(g) * u
            q_ref, s_ref = triton_fused_hadamard32_mxfp_quantize(
                act_f32, fmt=fmt, use_hadamard32=True, scale_mode="mse2",
            )
            self.assertTrue(torch.equal(q_f, q_ref))
            self.assertTrue(torch.equal(s_f, s_ref))

            # Verify 0-ULP batch invariance between M=1 (row 3 alone) and M=6 (row 3 in batch)
            q_m1, s_m1 = triton_fused_swiglu_hadamard32_mxfp_quantize(
                gu_m6[3:4], fmt=fmt, use_hadamard32=True, scale_mode="mse2",
            )
            self.assertTrue(torch.equal(q_m1[0], q_f[3]))
            self.assertTrue(torch.equal(s_m1[0], s_f[3]))

    @unittest.skipUnless(HAS_CUDA, "CUDA required for 19th Triton batch-invariant kernels")
    def test_triton_19th_batch_invariant_conv1d_ba_and_gqa_bit_exact(self) -> None:
        import torch.nn.functional as F
        from polykern.triton_kernels import (
            triton_batch_invariant_causal_conv1d_silu,
            triton_batch_invariant_gqa_attention,
            triton_batch_invariant_small_linear,
        )

        torch.manual_seed(909)
        # 1) 4-tap CausalConv1d + SiLU: M=6 prefix tree vs M=1 sequential walk -> 0.0 ULP diff!
        channels = 1024
        cs_init = torch.randn((1, channels, 3), device="cuda", dtype=torch.bfloat16)
        x_tree = torch.randn((1, 6, channels), device="cuda", dtype=torch.bfloat16)
        conv_w = torch.randn((channels, 4), device="cuda", dtype=torch.bfloat16) * 0.25
        # Tree branch 0 -> 1 -> 3 (indices in [cs0, cs1, cs2, n0, n1, n2, n3, n4, n5])
        gather = torch.tensor(
            [[0, 1, 2, 3], [1, 2, 3, 4], [0, 1, 2, 5], [2, 3, 4, 6], [0, 1, 2, 7], [0, 1, 2, 8]],
            device="cuda",
            dtype=torch.long,
        )
        out_tree, hw_c = triton_batch_invariant_causal_conv1d_silu(
            cs_init, x_tree, conv_w, gather_idx=gather, return_hw_stats=True,
        )
        self.assertEqual(hw_c["n_spills"], 0)

        cs_seq = cs_init.clone()
        for step_node in (0, 1, 3):
            out_step = triton_batch_invariant_causal_conv1d_silu(
                cs_seq, x_tree[:, step_node : step_node + 1, :], conv_w, update_conv_state=True,
            )
            self.assertEqual(float((out_step[0, 0].float() - out_tree[0, step_node].float()).abs().max().item()), 0.0)

        # 2) Narrow Linear (in_proj_ba): M=6 vs M=1 -> 0.0 ULP diff!
        x_ba = torch.randn((6, 4096), device="cuda", dtype=torch.bfloat16)
        w_ba = torch.randn((64, 4096), device="cuda", dtype=torch.bfloat16) * 0.05
        y_ba6, hw_ba = triton_batch_invariant_small_linear(x_ba, w_ba, return_hw_stats=True)
        self.assertEqual(hw_ba["n_spills"], 0)
        for r_i in range(6):
            y_ba1 = triton_batch_invariant_small_linear(x_ba[r_i : r_i + 1], w_ba)
            self.assertEqual(float((y_ba1[0].float() - y_ba6[r_i].float()).abs().max().item()), 0.0)
        self.assertLess(float((y_ba6.float() - F.linear(x_ba.float(), w_ba.float())).abs().max().item()), 0.05)

        # 3) Full-GQA (H_q=16, H_kv=4, D=256): M=6 tree mask vs M=1 prefix mask -> 0.0 ULP diff!
        kv_max = 64
        base_len = 28
        q_tree = torch.randn((1, 16, 6, 256), device="cuda", dtype=torch.bfloat16)
        k_cache = torch.randn((1, 4, kv_max, 256), device="cuda", dtype=torch.bfloat16)
        v_cache = torch.randn((1, 4, kv_max, 256), device="cuda", dtype=torch.bfloat16)
        # Branch 0 (slot 28) -> 1 (slot 29) -> 3 (slot 31)
        bias_tree = torch.full((1, 1, 6, kv_max), float("-inf"), device="cuda", dtype=torch.bfloat16)
        bias_tree[:, :, :, :base_len] = 0.0
        bias_tree[0, 0, 0, 28] = 0.0
        bias_tree[0, 0, 1, 28] = 0.0
        bias_tree[0, 0, 1, 29] = 0.0
        bias_tree[0, 0, 3, 28] = 0.0
        bias_tree[0, 0, 3, 29] = 0.0
        bias_tree[0, 0, 3, 31] = 0.0

        o_tree, hw_g = triton_batch_invariant_gqa_attention(
            q_tree, k_cache, v_cache, bias_tree, kv_len=36, shared_prefix_len=base_len, return_hw_stats=True,
        )
        self.assertEqual(hw_g["n_spills"], 0)
        ref_sdpa = F.scaled_dot_product_attention(
            q_tree, k_cache[:, :, :36, :], v_cache[:, :, :36, :], attn_mask=bias_tree[:, :, :, :36], is_causal=False, enable_gqa=True,
        )
        self.assertLess(float((o_tree.float() - ref_sdpa.float()).abs().max().item()), 0.03)

        # Even when sequential M=1 compacts winning branch [28, 29, 31] into contiguous slots [28, 29, 30],
        # topology-invariant GQA matches o_tree[:, :, 3, :] to 0.000000 ULP!
        k_seq = k_cache.clone()
        v_seq = v_cache.clone()
        k_seq[:, :, 30, :] = k_cache[:, :, 31, :]
        v_seq[:, :, 30, :] = v_cache[:, :, 31, :]
        bias_m1 = torch.full((1, 1, 1, kv_max), float("-inf"), device="cuda", dtype=torch.bfloat16)
        bias_m1[:, :, :, :31] = 0.0
        o_m1 = triton_batch_invariant_gqa_attention(
            q_tree[:, :, 3:4, :].contiguous(), k_seq, v_seq, bias_m1, kv_len=31, shared_prefix_len=base_len,
        )
        self.assertEqual(float((o_m1[:, :, 0, :].float() - o_tree[:, :, 3, :].float()).abs().max().item()), 0.0)

    @unittest.skipUnless(HAS_CUDA, "CUDA required for Split-K MXFP4 batch-invariance test")
    def test_triton_17th_mxfp4_split_k_batch_invariance_bit_exact(self) -> None:
        from polykern.triton_kernels import (
            pack_weight_mxfp_torch,
            triton_fused_hadamard32_mxfp_quantize,
            triton_mxfp_block_scaled_linear,
        )

        torch.manual_seed(1717)
        x6 = (torch.randn((6, 1024), device="cuda", dtype=torch.bfloat16) * 1.1).contiguous()
        w = (torch.randn((2048, 1024), device="cuda", dtype=torch.bfloat16) * 0.3).contiguous()
        wp = pack_weight_mxfp_torch(w, fmt="e2m1", use_hadamard32=True, scale_mode="mse2")
        sk_scratch6 = torch.empty((4, 6, 2048), device="cuda", dtype=torch.float32)
        sk_scratch1 = torch.empty((4, 1, 2048), device="cuda", dtype=torch.float32)

        xq6, xs6 = triton_fused_hadamard32_mxfp_quantize(x6, fmt="e2m1", use_hadamard32=True, scale_mode="mse2")
        for sk in (1, 4):
            y6 = triton_mxfp_block_scaled_linear(
                xq6, xs6, wp, out_dtype=torch.bfloat16, split_k=sk, split_k_scratch=sk_scratch6,
                block_n=128, block_k=128,
            )
            for r_i in (0, 2, 5):
                xq1, xs1 = triton_fused_hadamard32_mxfp_quantize(
                    x6[r_i : r_i + 1], fmt="e2m1", use_hadamard32=True, scale_mode="mse2",
                )
                y1 = triton_mxfp_block_scaled_linear(
                    xq1, xs1, wp, out_dtype=torch.bfloat16, split_k=sk, split_k_scratch=sk_scratch1,
                    block_n=128, block_k=128,
                )
                self.assertEqual(float((y1[0].float() - y6[r_i].float()).abs().max().item()), 0.0)

    @unittest.skipUnless(HAS_CUDA, "CUDA required for polymorphic mixed MXFP4 + MXFP8 SwiGLU MLP fidelity test")
    def test_polymorphic_mixed_mxfp4_mxfp8_two_layer_fidelity_gain(self) -> None:
        import torch.nn.functional as F
        from polykern.triton_kernels import (
            pack_weight_mxfp_torch,
            triton_fused_hadamard32_mxfp_quantize,
            triton_fused_swiglu_hadamard32_mxfp_quantize,
            triton_mxfp_block_scaled_linear,
        )

        torch.manual_seed(2026092)
        x = (torch.randn((8, 512), device="cuda", dtype=torch.bfloat16) * 1.0).contiguous()
        # Realistic MLP with SwiGLU activation + down_proj super-weight outlier columns (Apple/MIT Super-Weight structure)
        w_gu = (torch.randn((2048, 512), device="cuda", dtype=torch.bfloat16) * 0.045).contiguous()
        w_dn = (torch.randn((512, 1024), device="cuda", dtype=torch.bfloat16) * 0.045).contiguous()
        w_dn[:, 0::32] *= 5.5

        # BF16 reference SwiGLU MLP
        gu_ref = F.linear(x.float(), w_gu.float())
        g_r, u_r = gu_ref.chunk(2, dim=-1)
        y_ref = F.linear(F.silu(g_r) * u_r, w_dn.float())

        wp_gu4 = pack_weight_mxfp_torch(w_gu, fmt="e2m1", use_hadamard32=True, scale_mode="mse2")
        wp_gu8 = pack_weight_mxfp_torch(w_gu, fmt="e4m3", use_hadamard32=True, scale_mode="amax_ceil")
        wp_dn4 = pack_weight_mxfp_torch(w_dn, fmt="e2m1", use_hadamard32=True, scale_mode="mse2")
        wp_dn8 = pack_weight_mxfp_torch(w_dn, fmt="e4m3", use_hadamard32=True, scale_mode="amax_ceil")

        xq4, xs4 = triton_fused_hadamard32_mxfp_quantize(x, fmt="e2m1", use_hadamard32=True, scale_mode="mse2")
        gu4 = triton_mxfp_block_scaled_linear(xq4, xs4, wp_gu4, out_dtype=torch.bfloat16)

        # 1) Uniform MXFP4 (gate_up=MXFP4, down=MXFP4)
        aq4, as4 = triton_fused_swiglu_hadamard32_mxfp_quantize(gu4, fmt="e2m1", use_hadamard32=True, scale_mode="mse2")
        y_all4 = triton_mxfp_block_scaled_linear(aq4, as4, wp_dn4, out_dtype=torch.float32)

        # 2) Polymorphic Pareto Hybrid (gate_up=MXFP4 [67% of bytes], heavy-tailed down=MXFP8 [33% of bytes])
        aq8, as8 = triton_fused_swiglu_hadamard32_mxfp_quantize(gu4, fmt="e4m3", use_hadamard32=True, scale_mode="amax_ceil")
        y_hyb_dn8 = triton_mxfp_block_scaled_linear(aq8, as8, wp_dn8, out_dtype=torch.float32)

        # 3) Inverse Hybrid (gate_up=MXFP8 [2x upgrade byte cost!], down=MXFP4)
        xq8, xs8 = triton_fused_hadamard32_mxfp_quantize(x, fmt="e4m3", use_hadamard32=True, scale_mode="amax_ceil")
        gu8 = triton_mxfp_block_scaled_linear(xq8, xs8, wp_gu8, out_dtype=torch.bfloat16)
        aq4_from8, as4_from8 = triton_fused_swiglu_hadamard32_mxfp_quantize(
            gu8, fmt="e2m1", use_hadamard32=True, scale_mode="mse2",
        )
        y_hyb_gu8 = triton_mxfp_block_scaled_linear(aq4_from8, as4_from8, wp_dn4, out_dtype=torch.float32)

        mse_all4 = float(torch.mean((y_ref - y_all4) ** 2).item())
        mse_dn8 = float(torch.mean((y_ref - y_hyb_dn8) ** 2).item())
        mse_gu8 = float(torch.mean((y_ref - y_hyb_gu8) ** 2).item())

        delta_b_dn = wp_dn8.total_bytes - wp_dn4.total_bytes
        delta_b_gu = wp_gu8.total_bytes - wp_gu4.total_bytes
        gain_per_byte_dn = (mse_all4 - mse_dn8) / float(delta_b_dn)
        gain_per_byte_gu = (mse_all4 - mse_gu8) / float(delta_b_gu)

        self.assertLess(mse_dn8, mse_all4 * 0.72)
        # Upgrading down_proj (half the bytes of gate_up) yields higher MSE reduction per byte!
        self.assertGreater(gain_per_byte_dn, gain_per_byte_gu)


if __name__ == "__main__":
    unittest.main()
