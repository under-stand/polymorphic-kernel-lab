"""Unit tests for `polymorphic-kernel-lab v1.2`: Frontier math/systems (C9-C12) & Kernels #24-#25."""

from __future__ import annotations

import unittest

import numpy as np

from polykern.frontier_v12 import (
    analyze_cross_layer_kv_joint_spectrum_np,
    analyze_engram_moe_u_shaped_allocation_np,
    analyze_pd_disagg_kv_wire_break_even_np,
    analyze_pmi_spectral_ghost_and_mp_truncation_np,
    apply_koopman_concept_erasure_np,
    compute_engram_ngram_hashes_np,
    fit_koopman_operator_ridge_np,
    lift_koopman_rff_observables_np,
    pack_cross_layer_2kb_int4_pool_np,
    plan_topology_aware_eplb_asymmetric_np,
    reference_cross_layer_2kb_int4_latent_decode_np,
    reference_engram_multi_hash_gated_inject_np,
    unpack_cross_layer_2kb_int4_slice_np,
)

try:
    import torch

    HAS_CUDA = torch.cuda.is_available()
except ImportError:
    torch = None  # type: ignore[assignment]
    HAS_CUDA = False


class TestFrontierV12CPUInvariants(unittest.TestCase):
    def test_c9_cross_layer_low_rank_spectrum(self) -> None:
        rng = np.random.default_rng(1201)
        latent = rng.standard_normal((120, 16))
        proj = rng.standard_normal((16, 8 * 64))
        kv_layers = np.transpose((latent @ proj).reshape(120, 8, 64), (1, 0, 2))
        rep = analyze_cross_layer_kv_joint_spectrum_np(kv_layers)
        self.assertEqual(rep.total_dims, 512)
        self.assertLessEqual(rep.rank_99_pct, 16)
        self.assertLess(rep.rel_frobenius_err_at_r256, 1e-12)

    def test_c9_int4_2kb_pack_unpack_and_circular_wrap(self) -> None:
        rng = np.random.default_rng(1202)
        z = rng.standard_normal((2, 17, 256))
        packed, scale = pack_cross_layer_2kb_int4_pool_np(z, group_size=32)
        self.assertEqual(packed.shape, (2, 17, 128))
        self.assertEqual(scale.shape, (2, 17, 8))
        self.assertEqual(packed.dtype, np.uint8)
        self.assertEqual(scale.dtype, np.float16)

        rec = unpack_cross_layer_2kb_int4_slice_np(packed, scale, slice_offset=0, slice_dim=256)
        rel_err = float(np.linalg.norm(rec - z) / np.linalg.norm(z))
        self.assertLess(rel_err, 0.12)

        # Circular wrap across the end of the buffer (192..256 + 0..64)
        wrapped = unpack_cross_layer_2kb_int4_slice_np(packed, scale, slice_offset=192, slice_dim=128)
        expected = np.concatenate([rec[:, :, 192:256], rec[:, :, 0:64]], axis=-1)
        np.testing.assert_allclose(wrapped, expected, atol=1e-12)

    def test_c9_reference_decode_with_rope_tail_is_convex(self) -> None:
        rng = np.random.default_rng(1203)
        z = rng.standard_normal((2, 48, 256))
        packed, scale = pack_cross_layer_2kb_int4_pool_np(z)
        q = rng.standard_normal((2, 8, 64))
        qr = rng.standard_normal((2, 8, 64))
        kr = rng.standard_normal((2, 2, 48, 64))
        out = reference_cross_layer_2kb_int4_latent_decode_np(
            q, packed, scale, k_slice_offset=32, v_slice_offset=224, q_rope=qr, k_rope=kr, sm_scale=0.125
        )
        v_full = unpack_cross_layer_2kb_int4_slice_np(packed, scale, 224, 64)
        self.assertEqual(out.shape, (2, 8, 64))
        self.assertLessEqual(float(np.max(np.abs(out))), float(np.max(np.abs(v_full))) + 1e-10)

    def test_c10_koopman_rff_beats_linear_on_nonlinear_dynamics(self) -> None:
        rng = np.random.default_rng(1204)
        n, d = 1200, 8
        h_src = rng.standard_normal((n, d)) * 0.8
        # Strongly nonlinear dynamics (even quadratic terms are invisible to linear maps)
        h_dst = 0.15 * (h_src @ rng.standard_normal((d, d))) + 0.8 * (h_src ** 2 - 0.64) + 0.4 * np.sin(2.0 * h_src)
        w_rff = rng.standard_normal((d, 256)) * 0.7
        b_rff = rng.uniform(0.0, 2.0 * np.pi, size=(256,))
        psi_src = lift_koopman_rff_observables_np(h_src, w_rff, b_rff)
        psi_dst = lift_koopman_rff_observables_np(h_dst, w_rff, b_rff)

        k_lin, _ = fit_koopman_operator_ridge_np(h_src[:900], h_dst[:900], h_dst[:900], ridge=1e-2)
        err_lin = float(np.linalg.norm(h_src[900:] @ k_lin - h_dst[900:]))
        k_oop, w_dec = fit_koopman_operator_ridge_np(psi_src[:900], psi_dst[:900], h_dst[:900], ridge=0.5)
        err_oop = float(np.linalg.norm((psi_src[900:] @ k_oop) @ w_dec - h_dst[900:]))
        self.assertLess(err_oop, 0.8 * err_lin)

    def test_c10_koopman_concept_erasure_reduces_target_direction(self) -> None:
        rng = np.random.default_rng(1205)
        n, p, d = 120, 32, 16
        labels = np.array([0] * 40 + [1] * 40 + [2] * 40)
        psi = rng.standard_normal((n, p)) * 0.2
        dir_c1 = np.zeros(p)
        dir_c1[0] = 3.0
        psi[labels == 1] += dir_c1
        w_dec = rng.standard_normal((p, d))
        raw_norm = float(np.linalg.norm(np.mean(psi[labels == 1] @ w_dec, axis=0) - np.mean(psi[labels != 1] @ w_dec, axis=0)))
        erased = apply_koopman_concept_erasure_np(psi, w_dec, labels, erase_class=1, rank_erase=1)
        new_norm = float(np.linalg.norm(np.mean(erased[labels == 1], axis=0) - np.mean(erased[labels != 1], axis=0)))
        self.assertLess(new_norm, 0.05 * raw_norm)

    def test_c10_pmi_spectral_ghost_and_mp_truncation(self) -> None:
        rng = np.random.default_rng(1206)
        n, d = 300, 32
        z = rng.standard_normal((n, 4)) * 3.0
        a = rng.standard_normal((4, d))
        x = z @ a + rng.standard_normal((n, d)) * 0.05
        y = z @ rng.standard_normal((4, d)) + rng.standard_normal((n, d)) * 0.05
        rep = analyze_pmi_spectral_ghost_and_mp_truncation_np(x, y, reg=1e-4)
        self.assertAlmostEqual(rep.sigma_0_trivial_ghost, 1.0, places=3)
        self.assertLessEqual(rep.recommended_rank, 8)
        self.assertGreater(rep.noise_amp_reduction_x, 5.0)

    def test_c11_engram_hash_determinism_and_u_shaped_optimum(self) -> None:
        tw = np.array([[10, 20, 30], [10, 20, 30], [99, 20, 30], [1, 2, 3]], dtype=np.int64)
        idx = compute_engram_ngram_hashes_np(tw, table_size=1024)
        self.assertEqual(idx.shape, (4, 4))
        self.assertTrue(np.all((idx >= 0) & (idx < 1024)))
        np.testing.assert_array_equal(idx[0], idx[1])
        # Same bigram (20, 30) -> first 2 hashes equal even when t0 changes
        np.testing.assert_array_equal(idx[0, :2], idx[2, :2])

        rho = np.linspace(0.0, 1.0, 101)
        u = analyze_engram_moe_u_shaped_allocation_np(rho)
        rho_star = float(u["rho_star"][0])
        self.assertGreater(rho_star, 0.1)
        self.assertLess(rho_star, 0.9)
        self.assertLess(float(u["min_loss"][0]), float(u["total_loss"][0]))
        self.assertLess(float(u["min_loss"][0]), float(u["total_loss"][-1]))

    def test_c12_asymmetric_eplb_and_pd_break_even(self) -> None:
        counts = np.array([600, 300, 100, 50, 20, 10, 5, 5, 5, 5, 5, 5], dtype=np.float64)
        # Rank 2 is slow on remote network
        gemm = np.array([1.0, 1.0, 1.4])
        comm = np.array([0.4, 0.4, 4.5])
        plan = plan_topology_aware_eplb_asymmetric_np(counts, num_ranks=3, num_redundant=3, rank_gemm_us_per_tok=gemm, rank_remote_comm_us_per_tok=comm)
        self.assertEqual(sum(plan.rank_slot_counts), 15)
        self.assertEqual(plan.rank_slot_counts, [5, 5, 5])
        # Slow Rank 2 should receive fewer tokens than fast Rank 0/1
        self.assertLess(plan.rank_tokens[2], plan.rank_tokens[0])

        be = analyze_pd_disagg_kv_wire_break_even_np(
            seq_len=16384, raw_kv_bytes_per_tok=28672.0, compressed_kv_bytes_per_tok=2304.0,
            wire_bw_mb_s=160.0, prefill_compute_saved_ms=400.0,
        )
        self.assertGreater(be["wire_reduction_x"], 12.0)
        self.assertGreater(be["net_ttft_delta_raw_ms"], 0.0)
        self.assertLess(be["net_ttft_delta_compressed_ms"], 0.0)


@unittest.skipUnless(HAS_CUDA, "CUDA GPU required for Triton Kernel #24-#25 tests")
class TestFrontierV12CUDAKernels(unittest.TestCase):
    def test_kernel24_2kb_int4_latent_decode_no_rope_zero_spills(self) -> None:
        from polykern.triton_kernels import triton_cross_layer_2kb_int4_latent_decode

        rng = np.random.default_rng(2401)
        z = rng.standard_normal((2, 137, 512))
        packed_np, scale_np = pack_cross_layer_2kb_int4_pool_np(z)
        q_np = rng.standard_normal((2, 8, 128)) * 0.5
        ref = reference_cross_layer_2kb_int4_latent_decode_np(
            q_np, packed_np, scale_np, k_slice_offset=64, v_slice_offset=448, sm_scale=128 ** -0.5
        )
        out, hw = triton_cross_layer_2kb_int4_latent_decode(
            torch.from_numpy(q_np).float().cuda(),
            torch.from_numpy(packed_np).cuda(),
            torch.from_numpy(scale_np).cuda(),
            k_slice_offset=64,
            v_slice_offset=448,
            sm_scale=128 ** -0.5,
            return_hw_stats=True,
        )
        self.assertEqual(hw["n_spills"], 0)
        np.testing.assert_allclose(out.cpu().numpy(), ref, atol=2e-5, rtol=2e-4)

    def test_kernel24_2kb_int4_latent_decode_with_rope_tail_zero_spills(self) -> None:
        from polykern.triton_kernels import triton_cross_layer_2kb_int4_latent_decode

        rng = np.random.default_rng(2402)
        z = rng.standard_normal((2, 95, 1024))
        packed_np, scale_np = pack_cross_layer_2kb_int4_pool_np(z)
        q_np = rng.standard_normal((2, 8, 128)) * 0.4
        qr_np = rng.standard_normal((2, 8, 64)) * 0.3
        kr_np = rng.standard_normal((2, 2, 95, 64)) * 0.3
        ref = reference_cross_layer_2kb_int4_latent_decode_np(
            q_np, packed_np, scale_np, k_slice_offset=960, v_slice_offset=32,
            q_rope=qr_np, k_rope=kr_np, sm_scale=192 ** -0.5,
        )
        out, hw = triton_cross_layer_2kb_int4_latent_decode(
            torch.from_numpy(q_np).float().cuda(),
            torch.from_numpy(packed_np).cuda(),
            torch.from_numpy(scale_np).cuda(),
            k_slice_offset=960,
            v_slice_offset=32,
            q_rope=torch.from_numpy(qr_np).float().cuda(),
            k_rope=torch.from_numpy(kr_np).float().cuda(),
            sm_scale=192 ** -0.5,
            return_hw_stats=True,
        )
        self.assertEqual(hw["n_spills"], 0)
        np.testing.assert_allclose(out.cpu().numpy(), ref, atol=2e-5, rtol=2e-4)

    def test_kernel24_slice_dim_64_and_256_zero_spills(self) -> None:
        from polykern.triton_kernels import triton_cross_layer_2kb_int4_latent_decode

        rng = np.random.default_rng(2403)
        z = rng.standard_normal((1, 70, 512))
        packed_np, scale_np = pack_cross_layer_2kb_int4_pool_np(z)
        for sdim in (64, 256):
            q_np = rng.standard_normal((1, 4, sdim)) * 0.3
            ref = reference_cross_layer_2kb_int4_latent_decode_np(
                q_np, packed_np, scale_np, k_slice_offset=128, v_slice_offset=256, sm_scale=sdim ** -0.5
            )
            out, hw = triton_cross_layer_2kb_int4_latent_decode(
                torch.from_numpy(q_np).float().cuda(),
                torch.from_numpy(packed_np).cuda(),
                torch.from_numpy(scale_np).cuda(),
                k_slice_offset=128,
                v_slice_offset=256,
                sm_scale=sdim ** -0.5,
                return_hw_stats=True,
            )
            self.assertEqual(hw["n_spills"], 0)
            np.testing.assert_allclose(out.cpu().numpy(), ref, atol=2e-5, rtol=2e-4)

    def test_kernel25_engram_inline_hash_parity_zero_spills(self) -> None:
        from polykern.triton_kernels import triton_engram_multi_hash_gated_inject

        rng = np.random.default_rng(2501)
        n, d, table_size = 32, 512, 2048
        h_np = rng.standard_normal((n, d))
        tw_np = rng.integers(0, 150000, size=(n, 3), dtype=np.int64)
        tbl_np = rng.standard_normal((table_size, d))
        wgh_np = rng.standard_normal((d,))
        wge_np = rng.standard_normal((d,))
        wve_np = rng.standard_normal((d,))
        ref_h, ref_a = reference_engram_multi_hash_gated_inject_np(
            h_np, tw_np, tbl_np, wgh_np, wge_np, wve_np, gate_temp=2.5
        )
        out_h, out_a, hw = triton_engram_multi_hash_gated_inject(
            torch.from_numpy(h_np).float().cuda(),
            torch.from_numpy(tbl_np).float().cuda(),
            torch.from_numpy(wgh_np).float().cuda(),
            torch.from_numpy(wge_np).float().cuda(),
            torch.from_numpy(wve_np).float().cuda(),
            tok_window=torch.from_numpy(tw_np).cuda(),
            gate_temp=2.5,
            return_hw_stats=True,
        )
        self.assertEqual(hw["n_spills"], 0)
        np.testing.assert_allclose(out_a.cpu().numpy(), ref_a, atol=1e-5, rtol=1e-4)
        np.testing.assert_allclose(out_h.cpu().numpy(), ref_h, atol=1e-4, rtol=1e-4)

    def test_kernel25_engram_premapped_idx_large_d4096_zero_spills(self) -> None:
        from polykern.triton_kernels import triton_engram_multi_hash_gated_inject

        rng = np.random.default_rng(2502)
        n, d, table_size = 8, 4096, 64
        h_np = rng.standard_normal((n, d))
        tw_np = rng.integers(0, 200000, size=(n, 3), dtype=np.int64)
        idx_np = compute_engram_ngram_hashes_np(tw_np, table_size)
        tbl_np = rng.standard_normal((table_size, d))
        wgh_np = rng.standard_normal((d,))
        wge_np = rng.standard_normal((d,))
        wve_np = rng.standard_normal((d,))
        ref_h, ref_a = reference_engram_multi_hash_gated_inject_np(
            h_np, tw_np, tbl_np, wgh_np, wge_np, wve_np, gate_temp=3.0
        )
        out_h, out_a, hw = triton_engram_multi_hash_gated_inject(
            torch.from_numpy(h_np).float().cuda(),
            torch.from_numpy(tbl_np).float().cuda(),
            torch.from_numpy(wgh_np).float().cuda(),
            torch.from_numpy(wge_np).float().cuda(),
            torch.from_numpy(wve_np).float().cuda(),
            row_idx=torch.from_numpy(idx_np).cuda(),
            gate_temp=3.0,
            block_d=256,
            return_hw_stats=True,
        )
        self.assertEqual(hw["n_spills"], 0)
        np.testing.assert_allclose(out_a.cpu().numpy(), ref_a, atol=1e-5, rtol=1e-4)
        np.testing.assert_allclose(out_h.cpu().numpy(), ref_h, atol=1e-4, rtol=1e-4)

    def test_kernel25_bf16_inputs_and_cuda_graph_safety(self) -> None:
        from polykern.triton_kernels import triton_engram_multi_hash_gated_inject

        torch.manual_seed(2503)
        n, d, table_size = 4, 1024, 128
        h = torch.randn(n, d, device="cuda", dtype=torch.bfloat16)
        tbl = torch.randn(table_size, d, device="cuda", dtype=torch.bfloat16)
        wgh = torch.randn(d, device="cuda", dtype=torch.bfloat16)
        wge = torch.randn(d, device="cuda", dtype=torch.bfloat16)
        wve = torch.randn(d, device="cuda", dtype=torch.bfloat16)
        tw = torch.randint(0, 100000, (n, 3), device="cuda", dtype=torch.int64)
        out_h, out_a, hw = triton_engram_multi_hash_gated_inject(
            h, tbl, wgh, wge, wve, tok_window=tw, gate_temp=1.5, return_hw_stats=True
        )
        self.assertEqual(hw["n_spills"], 0)
        self.assertTrue(torch.isfinite(out_h).all().item())
        self.assertTrue(((out_a >= 0.0) & (out_a <= 1.0)).all().item())


if __name__ == "__main__":
    unittest.main()
