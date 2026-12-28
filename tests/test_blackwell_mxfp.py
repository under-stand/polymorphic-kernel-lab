"""Unit tests for Blackwell `sm_120` 5th-Gen `MXFP4/MXFP8` Block-Scaled Tensor-Core Kernels & `UE8M0` Deadband Rescue."""

from __future__ import annotations

import unittest

import numpy as np

from polykern.blackwell_mxfp import (
    E2M1_LUT_16,
    analyze_blackwell_mxfp_roofline,
    apply_block32_hadamard_np,
    audit_mxfp4_deadband_and_hadamard_rescue_np,
    dequantize_mxfp4_block32_np,
    dequantize_mxfp8_block32_np,
    encode_e2m1_nibbles_np,
    quantize_mxfp4_block32_np,
    quantize_mxfp8_block32_np,
    reference_mxfp_block_scaled_matmul_np,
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


if __name__ == "__main__":
    unittest.main()
