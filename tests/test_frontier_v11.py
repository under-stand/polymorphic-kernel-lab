"""Unit tests for `polymorphic-kernel-lab v1.1`: Frontier math/theory (C1-C8, S6 EPLB) & Kernels #21-#23."""

from __future__ import annotations

import math
import unittest

import numpy as np

from polykern.frontier_v11 import (
    analyze_s5_householder_irrep_spectrum_np,
    apply_discrete_fors_logit_correction_np,
    compute_pullback_airm_distance_np,
    compute_scale_coupled_fisher_delta2_scores_np,
    compute_signed_doob_martingale_drop_np,
    plan_eplb_greedy_redundant_experts_np,
    reference_bipolar_householder_deltanet_np,
    reference_block_global_surrogate_rls_np,
    reference_naive_independent_block_rls_np,
    reference_ttt_titans_nested_fast_weight_np,
    run_twisted_smc_feynman_kac_np,
    solve_budgeted_mxfp_upgrade_np,
)

try:
    import torch
    import torch.nn.functional as F

    HAS_CUDA = torch.cuda.is_available()
except ImportError:
    torch = None  # type: ignore[assignment]
    F = None  # type: ignore[assignment]
    HAS_CUDA = False


class TestFrontierV11CPUInvariants(unittest.TestCase):
    def test_c1_householder_phase_transition_and_lyapunov_blowup(self) -> None:
        uni = analyze_s5_householder_irrep_spectrum_np(beta=0.95, key_norm=1.0, horizon_t=64)
        self.assertEqual(uni.regime, "contractive_tc0")
        self.assertLess(uni.norm_after_t, 1e-30)

        bip = analyze_s5_householder_irrep_spectrum_np(beta=2.0, key_norm=1.0, horizon_t=64)
        self.assertEqual(bip.regime, "orthogonal_reflection")
        self.assertAlmostEqual(bip.directional_eigenvalue, -1.0, places=12)
        self.assertAlmostEqual(bip.norm_after_t, 1.0, places=12)

        bad = analyze_s5_householder_irrep_spectrum_np(beta=1.8, key_norm=1.15, horizon_t=64)
        self.assertEqual(bad.regime, "unstable_blowup")
        self.assertGreater(bad.norm_after_t, 1e8)

    def test_c2_global_surrogate_rls_stability_vs_naive_blocks(self) -> None:
        rng = np.random.default_rng(2026)
        scales = np.arange(1, 33, dtype=np.float64) ** (-0.8)
        k = rng.standard_normal((24, 32)) * scales
        k /= np.linalg.norm(k, axis=-1, keepdims=True)
        v = rng.standard_normal((24, 16))
        s_glob, _ = reference_block_global_surrogate_rls_np(k, v, block_size=8, lam=0.02)
        _, naive_max_norm = reference_naive_independent_block_rls_np(k, v, block_size=8, lam=0.02)
        self.assertTrue(np.isfinite(s_glob).all())
        self.assertLess(float(np.linalg.norm(s_glob)), naive_max_norm + 1.0)
        self.assertGreater(naive_max_norm, float(np.linalg.norm(s_glob)))

    def test_c3_scale_coupled_rate_distortion_allocator(self) -> None:
        fisher = np.array([1.0, 1.0, 0.2, 5.0])
        d4 = np.array([1.0, 100.0, 10.0, 2.0])
        d8 = np.array([0.1, 1.0, 0.5, 0.1])
        dbytes = np.array([10, 10, 10, 10])
        scores = compute_scale_coupled_fisher_delta2_scores_np(fisher, d4, d8, dbytes)
        picked = solve_budgeted_mxfp_upgrade_np(scores, dbytes, budget_bytes=10)
        self.assertEqual(picked, [1])  # high-delta2 layer wins over low-delta2 high-Fisher layer

    def test_c4_signed_doob_martingale_drop_ignores_positive_breakthroughs(self) -> None:
        clean_trace = [0.0, 0.65, 0.99, 1.0]
        bad_trace = [0.0, 0.65, 0.0, 0.0]
        self.assertEqual(float(compute_signed_doob_martingale_drop_np(clean_trace).max()), 0.0)
        bad_drops = compute_signed_doob_martingale_drop_np(bad_trace)
        self.assertAlmostEqual(float(bad_drops[1]), 0.65, places=12)

    def test_c5_pullback_airm_orthogonal_invariance(self) -> None:
        rng = np.random.default_rng(7)
        x = rng.standard_normal((24, 12))
        q_rot, _ = np.linalg.qr(rng.standard_normal((12, 12)))
        y_rot = x @ q_rot
        y_null = x[rng.permutation(24)]
        d_iso = compute_pullback_airm_distance_np(x, y_rot, k_nn=6)
        d_null = compute_pullback_airm_distance_np(x, y_null, k_nn=6)
        self.assertLess(d_iso, 1e-6)
        self.assertGreater(d_null, 0.5)

    def test_c6_and_c7_fors_extrapolation_and_titans_reference(self) -> None:
        l0 = np.array([0.0, 1.0, 0.5])
        l1 = np.array([0.2, 1.4, 0.1])
        lf = apply_discrete_fors_logit_correction_np(l0, l1, step_scale=0.5)
        np.testing.assert_allclose(lf, np.array([0.3, 1.6, -0.1]), atol=1e-12)

        rng = np.random.default_rng(9)
        q = rng.standard_normal((16, 8))
        k = rng.standard_normal((16, 8))
        k /= np.linalg.norm(k, axis=-1, keepdims=True)
        v = rng.standard_normal((16, 8))
        out, w_mat, m_mat = reference_ttt_titans_nested_fast_weight_np(
            q, k, v, np.full(16, 0.1), np.zeros(16), np.ones(16)
        )
        # Zero momentum must make M_T == -eta * last outer product
        expected_last_m = -0.1 * np.outer(k[-1], (k[-1] @ (w_mat - m_mat)) - v[-1])
        np.testing.assert_allclose(m_mat, expected_last_m, atol=1e-12)
        self.assertTrue(np.isfinite(out).all())

    def test_c8_twisted_smc_exact_constraint_and_logz(self) -> None:
        # Uniform 10-way digits, length 3, target sum = 15 (73 ways out of 1000 -> Z=0.073)
        unif = np.full(10, 0.1, dtype=np.float64)
        p_table = {}
        for d1 in range(10):
            p_table[()] = unif
            p_table[(d1,)] = unif
            for d2 in range(10):
                p_table[(d1, d2)] = unif
        res = run_twisted_smc_feynman_kac_np(p_table, target_sum=15, seq_len=3, num_particles=64, seed=42)
        self.assertEqual(res.constraint_sat_rate, 1.0)
        self.assertAlmostEqual(res.log_z_estimate, math.log(0.073), delta=0.05)

    def test_s6_eplb_greedy_collapses_zipf_barrier_bubble(self) -> None:
        ranks = np.arange(1, 257, dtype=np.float64)
        counts = (ranks ** (-1.15)) * 10000.0
        # Naive contiguous 32-expert-per-rank placement
        naive_loads = np.array([counts[r * 32 : (r + 1) * 32].sum() for r in range(8)])
        naive_bubble = float(naive_loads.max() - naive_loads.mean())
        plan = plan_eplb_greedy_redundant_experts_np(counts, ep_size=8, num_redundant=16)
        self.assertLess(plan.barrier_bubble, naive_bubble * 0.10)
        self.assertGreaterEqual(int(plan.replicas.max()), 3)


@unittest.skipUnless(HAS_CUDA, "CUDA required for Blackwell Triton kernel parity tests")
class TestFrontierV11GPUKernels(unittest.TestCase):
    def test_k21_chunk_wy_bipolar_deltanet_parity_and_zero_spill(self) -> None:
        from polykern.triton_kernels import triton_chunk_wy_bipolar_deltanet

        torch.manual_seed(42)
        bh, t_len, dk, dv = 4, 64, 32, 32
        q = torch.randn((bh, t_len, dk), device="cuda") * 0.5
        k = F.normalize(torch.randn((bh, t_len, dk), device="cuda"), dim=-1)
        v = torch.randn((bh, t_len, dv), device="cuda")
        beta = torch.rand((bh, t_len), device="cuda") * 1.98 + 0.01

        o_tr, s_tr, hw = triton_chunk_wy_bipolar_deltanet(q, k, v, beta, chunk_size=16, bv=16, return_hw_stats=True)
        self.assertEqual(hw["n_spills"], 0)
        for b in range(bh):
            o_ref, s_ref = reference_bipolar_householder_deltanet_np(
                q[b].cpu().numpy(), k[b].cpu().numpy(), v[b].cpu().numpy(), beta[b].cpu().numpy()
            )
            np.testing.assert_allclose(o_tr[b].cpu().numpy(), o_ref, atol=1e-4, rtol=1e-4)
            np.testing.assert_allclose(s_tr[b].cpu().numpy(), s_ref, atol=1e-4, rtol=1e-4)

    def test_k22_oblique_rls_undecayed_parity_and_zero_spill(self) -> None:
        from polykern.triton_kernels import (
            compute_block_global_surrogate_rls_gains_torch,
            triton_oblique_rls_state_scan,
        )

        torch.manual_seed(123)
        bh, t_len, dk, dv = 2, 48, 128, 128
        k = F.normalize(torch.randn((bh, t_len, dk), device="cuda"), dim=-1)
        v = torch.randn((bh, t_len, dv), device="cuda")
        g = compute_block_global_surrogate_rls_gains_torch(k, block_size=16, lam=0.05)
        s_tr, hw = triton_oblique_rls_state_scan(k, v, g, bv=16, return_hw_stats=True)
        self.assertEqual(hw["n_spills"], 0)
        for b in range(bh):
            s_ref, _ = reference_block_global_surrogate_rls_np(k[b].cpu().numpy(), v[b].cpu().numpy(), block_size=16, lam=0.05)
            np.testing.assert_allclose(s_tr[b].cpu().numpy(), s_ref, atol=1e-3, rtol=1e-3)

    def test_k22_oblique_rls_decayed_parity_and_zero_spill(self) -> None:
        from polykern.triton_kernels import (
            compute_block_global_surrogate_rls_gains_torch,
            triton_oblique_rls_state_scan,
        )

        torch.manual_seed(124)
        bh, t_len, dk, dv = 2, 32, 128, 128
        k = F.normalize(torch.randn((bh, t_len, dk), device="cuda"), dim=-1)
        v = torch.randn((bh, t_len, dv), device="cuda")
        dec = torch.empty((bh, t_len), device="cuda").uniform_(0.85, 0.99)
        g = compute_block_global_surrogate_rls_gains_torch(k, block_size=16, lam=0.05, forget=dec)
        s_tr, hw = triton_oblique_rls_state_scan(k, v, g, decay=dec, bv=16, return_hw_stats=True)
        self.assertEqual(hw["n_spills"], 0)
        for b in range(bh):
            s_ref, _ = reference_block_global_surrogate_rls_np(
                k[b].cpu().numpy(), v[b].cpu().numpy(), block_size=16, lam=0.05, forget=dec[b].cpu().numpy()
            )
            np.testing.assert_allclose(s_tr[b].cpu().numpy(), s_ref, atol=1e-3, rtol=1e-3)

    def test_k23_ttt_titans_autograd_parity_and_zero_spill(self) -> None:
        from polykern.triton_kernels import triton_ttt_titans_nested_fast_weight

        torch.manual_seed(2026)
        bsz, h, t_len, d = 2, 4, 48, 64
        q = torch.randn((bsz, h, t_len, d), device="cuda") * 0.5
        k = F.normalize(torch.randn((bsz, h, t_len, d), device="cuda"), dim=-1)
        v = torch.randn((bsz, h, t_len, d), device="cuda")
        eta = torch.empty((bsz, h, t_len), device="cuda").uniform_(0.02, 0.15)
        mu = torch.empty((bsz, h, t_len), device="cuda").uniform_(0.50, 0.90)
        alpha = torch.empty((bsz, h, t_len), device="cuda").uniform_(0.95, 1.00)

        o_tr, w_tr, m_tr, hw = triton_ttt_titans_nested_fast_weight(q, k, v, eta, mu, alpha, bv=8, return_hw_stats=True)
        self.assertEqual(hw["n_spills"], 0)
        o_ref, w_ref, m_ref = reference_ttt_titans_nested_fast_weight_np(
            q[0, 0].cpu().numpy(),
            k[0, 0].cpu().numpy(),
            v[0, 0].cpu().numpy(),
            eta[0, 0].cpu().numpy(),
            mu[0, 0].cpu().numpy(),
            alpha[0, 0].cpu().numpy(),
        )
        np.testing.assert_allclose(o_tr[0, 0].cpu().numpy(), o_ref, atol=1e-5, rtol=1e-5)
        np.testing.assert_allclose(w_tr[0, 0].cpu().numpy(), w_ref, atol=1e-5, rtol=1e-5)
        np.testing.assert_allclose(m_tr[0, 0].cpu().numpy(), m_ref, atol=1e-5, rtol=1e-5)

    def test_k23_ttt_titans_zero_momentum_matches_online_gd(self) -> None:
        from polykern.triton_kernels import triton_ttt_titans_nested_fast_weight

        torch.manual_seed(303)
        q = torch.randn((1, 2, 32, 64), device="cuda")
        k = F.normalize(torch.randn((1, 2, 32, 64), device="cuda"), dim=-1)
        v = torch.randn((1, 2, 32, 64), device="cuda")
        o_tr, w_tr, m_tr = triton_ttt_titans_nested_fast_weight(
            q, k, v,
            torch.full((1, 2, 32), 0.1, device="cuda"),
            torch.zeros((1, 2, 32), device="cuda"),
            torch.ones((1, 2, 32), device="cuda"),
            bv=8,
        )
        o_ref, w_ref, m_ref = reference_ttt_titans_nested_fast_weight_np(
            q[0, 1].cpu().numpy(), k[0, 1].cpu().numpy(), v[0, 1].cpu().numpy(),
            np.full(32, 0.1), np.zeros(32), np.ones(32),
        )
        np.testing.assert_allclose(o_tr[0, 1].cpu().numpy(), o_ref, atol=1e-5, rtol=1e-5)
        np.testing.assert_allclose(w_tr[0, 1].cpu().numpy(), w_ref, atol=1e-5, rtol=1e-5)
        np.testing.assert_allclose(m_tr[0, 1].cpu().numpy(), m_ref, atol=1e-5, rtol=1e-5)

    def test_k23_ttt_titans_online_loss_decreases(self) -> None:
        from polykern.triton_kernels import triton_ttt_titans_nested_fast_weight

        torch.manual_seed(505)
        keys = F.normalize(torch.randn((8, 64), device="cuda"), dim=-1)
        vals = torch.randn((8, 64), device="cuda")
        idx = torch.arange(96, device="cuda") % 8
        k = keys[idx].view(1, 1, 96, 64)
        v = vals[idx].view(1, 1, 96, 64)
        o_tr, _, _ = triton_ttt_titans_nested_fast_weight(
            k, k, v,
            torch.full((1, 1, 96), 0.18, device="cuda"),
            torch.full((1, 1, 96), 0.75, device="cuda"),
            torch.full((1, 1, 96), 0.995, device="cuda"),
            bv=8,
        )
        early = float(((o_tr[0, 0, :16] - v[0, 0, :16]) ** 2).mean().item())
        late = float(((o_tr[0, 0, -16:] - v[0, 0, -16:]) ** 2).mean().item())
        self.assertLess(late, early * 0.2)


if __name__ == "__main__":
    unittest.main()
