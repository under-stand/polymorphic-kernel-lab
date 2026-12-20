import unittest

import numpy as np

from polykern.math_ref import (
    analyze_attention_memory_traffic,
    build_linear_summary_np,
    reference_ark_selective_decode_np,
    reference_dense_decode_np,
    tile_activation_rate,
)


class TestPolymorphicKernelMathAndGates(unittest.TestCase):
    def test_sparse_trap_tile_activation_exceeds_99_9_percent_at_12p5_keep(self) -> None:
        # 12.5% scattered token retention (87.5% token sparsity) still hits 99.98% of 64-token tiles!
        p_active = tile_activation_rate(keep_ratio=0.125, block_n=64)
        self.assertGreater(p_active, 0.9997)

        report = analyze_attention_memory_traffic(
            batch_size=4,
            num_q_heads=32,
            num_kv_heads=4,
            head_dim=128,
            seq_len=65536,
            keep_ratio=0.125,
            block_n=64,
            elem_bytes=2,
        )
        # 4 * 4 * 65536 * 128 * 2 * 2B = 512 MiB dense GQA KV cache
        self.assertEqual(report.dense_gqa_kv_bytes, 536_870_912)
        # Naive per-head reads 8x more = 4 GiB!
        self.assertEqual(report.naive_per_head_kv_bytes, 8 * 536_870_912)
        # Scattered sparse reads > 100% of dense bytes once mask array is included!
        self.assertGreater(report.scattered_sparse_effective_kv_bytes, report.dense_gqa_kv_bytes * 0.999)
        # Ark compacted + O(D^2) recurrent state gives ~7.94x byte reduction at 64K
        self.assertGreater(report.theoretical_ark_bandwidth_speedup_vs_dense, 7.8)

    def test_ark_shared_normalizer_overflow_immunity_and_boundary_limits(self) -> None:
        rng = np.random.default_rng(20261220)
        bsz, h_q, h_kv, dim = 2, 8, 2, 32

        q = rng.normal(size=(bsz, h_q, dim)).astype(np.float32)
        k_all = rng.normal(size=(bsz, h_kv, 64, dim)).astype(np.float32)
        v_all = rng.normal(size=(bsz, h_kv, 64, dim)).astype(np.float32)

        # Boundary 1: 100% exact landmarks + zero residual state -> matches exact dense Softmax!
        s_zero, z_zero = build_linear_summary_np(
            np.empty((bsz, h_kv, 0, dim), dtype=np.float32),
            np.empty((bsz, h_kv, 0, dim), dtype=np.float32),
        )
        out_dense = reference_dense_decode_np(q, k_all, v_all)
        out_ark_full = reference_ark_selective_decode_np(q, k_all, v_all, s_zero, z_zero, eps=0.0)
        np.testing.assert_allclose(out_dense, out_ark_full, rtol=1e-5, atol=1e-5)

        # Boundary 2: 0% exact landmarks (M=0) -> pure linear attention with zero NaN!
        s_lin, z_lin = build_linear_summary_np(k_all, v_all)
        out_pure_lin = reference_ark_selective_decode_np(
            q,
            np.empty((bsz, h_kv, 0, dim), dtype=np.float32),
            np.empty((bsz, h_kv, 0, dim), dtype=np.float32),
            s_lin,
            z_lin,
        )
        self.assertTrue(np.all(np.isfinite(out_pure_lin)))

        # Boundary 3: Extreme needle logits (+500 score scale) -> zero overflow thanks to m_* anchor!
        q_huge = q * 250.0
        out_huge = reference_ark_selective_decode_np(
            q_huge, k_all[:, :, :8, :], v_all[:, :, :8, :], s_lin, z_lin
        )
        self.assertTrue(np.all(np.isfinite(out_huge)))

    def test_gpu_triton_kernels_match_fp64_reference_when_cuda_available(self) -> None:
        try:
            import torch
            import triton  # noqa: F401
        except Exception:
            self.skipTest("PyTorch + Triton not installed in local interpreter")
        if not torch.cuda.is_available():
            self.skipTest("CUDA GPU not available on current host")

        from polykern.triton_kernels import (
            DecodeScratchBuffers,
            triton_ark_selective_fused_decode,
            triton_gqa_tensorcore_flash_decode,
        )

        torch.manual_seed(7)
        bsz, h_q, h_kv, seq_len, dim = 2, 16, 2, 1024, 128
        q = torch.randn((bsz, h_q, dim), device="cuda", dtype=torch.bfloat16)
        k = torch.randn((bsz, h_kv, seq_len, dim), device="cuda", dtype=torch.bfloat16)
        v = torch.randn((bsz, h_kv, seq_len, dim), device="cuda", dtype=torch.bfloat16)
        scratch = DecodeScratchBuffers(bsz * h_q, 16, dim, device="cuda")

        out_flash, hw = triton_gqa_tensorcore_flash_decode(
            q, k, v, scratch, block_n=64, split_k=8, return_hw_stats=True
        )
        ref_dense = reference_dense_decode_np(
            q.float().cpu().numpy(), k.float().cpu().numpy(), v.float().cpu().numpy()
        )
        self.assertEqual(hw["n_spills"], 0)
        self.assertLess(np.max(np.abs(out_flash.float().cpu().numpy() - ref_dense)), 5e-3)

        ke = k[:, :, :128, :].contiguous()
        ve = v[:, :, :128, :].contiguous()
        s_lin, z_lin = build_linear_summary_np(
            k[:, :, 128:, :].float().cpu().numpy(),
            v[:, :, 128:, :].float().cpu().numpy(),
        )
        s_t = torch.from_numpy(s_lin).to(device="cuda", dtype=torch.bfloat16)
        z_t = torch.from_numpy(z_lin).to(device="cuda", dtype=torch.float32)

        out_ark, hw_ark = triton_ark_selective_fused_decode(
            q, ke, ve, s_t, z_t, scratch, block_n=64, split_k=4, return_hw_stats=True
        )
        ref_ark = reference_ark_selective_decode_np(
            q.float().cpu().numpy(),
            ke.float().cpu().numpy(),
            ve.float().cpu().numpy(),
            s_t.float().cpu().numpy(),
            z_lin,
        )
        self.assertEqual(hw_ark["n_spills"], 0)
        self.assertLess(np.max(np.abs(out_ark.float().cpu().numpy() - ref_ark)), 8e-3)


if __name__ == "__main__":
    unittest.main()
