#!/usr/bin/env python3
"""Unit tests for polymorphic-kernel-lab v1.6.0 (Kernels #29–#30 & C19–C21)."""

from __future__ import annotations

import unittest

import numpy as np

from polykern.frontier_v16 import (
    absorbed_mla_tree_verify_ref_np,
    analyze_absorbed_mla_tree_traffic_np,
    analyze_bitter_lesson_compute_crossover_np,
    audit_microprocessor_single_vs_coalition_ablation_np,
    audit_residual_trajectory_stiffness_np,
    benchmark_four_decompositions_conditioning_np,
    compile_iwsp_exact_parity_transformer_np,
    ebm_score_and_mala_vs_ula_np,
    estimate_rademacher_and_agentic_coding_overfit_np,
    make_branching_tree_anc_mask_np,
    solve_neural_ode_and_adjoint_np,
)

try:
    import torch
    from polykern.triton_kernels import (
        quantize_absorbed_mla_int4_fp8_cache,
        triton_absorbed_mla_int4_fp8_tree_verify,
        triton_ebm_mala_langevin_step,
    )

    HAS_CUDA_TRITON = torch.cuda.is_available()
except Exception:
    torch = None
    HAS_CUDA_TRITON = False


class TestFrontierV16CPUInvariants(unittest.TestCase):
    def test_v16_tree_mla_traffic_law_and_bitmask_savings(self):
        rep = analyze_absorbed_mla_tree_traffic_np(bsz=2, t_prefix=131072, m_tree=8)
        self.assertTrue(rep["k29_fits_l2_96mib"])
        self.assertEqual(rep["prefix_read_savings_vs_m_x_k28_x"], 8.0)
        self.assertGreater(rep["prefix_read_savings_vs_m_x_bf16_x"], 25.0)
        self.assertLess(rep["mask_bytes_int32_bitmask"], rep["mask_bytes_dense_bf16_2d"])

    def test_v16_tree_anc_mask_and_fp64_reference_exact_causality(self):
        # Depth-3 speculative tree: 0 -> (1, 2), 1 -> (3, 4), 2 -> 5, 3 -> (6, 7)
        parents = [-1, 0, 0, 1, 1, 2, 3, 3]
        masks = make_branching_tree_anc_mask_np(parents)
        self.assertEqual(int(masks[0]), 0b00000001)
        self.assertEqual(int(masks[6]), 0b01001011)
        self.assertEqual(int(masks[5]), 0b00100101)
        rng = np.random.default_rng(7)
        qn = rng.normal(scale=0.2, size=(1, 8, 4, 32))
        qr = rng.normal(scale=0.2, size=(1, 8, 4, 16))
        cp = rng.normal(scale=0.2, size=(1, 16, 32))
        krp = rng.normal(scale=0.2, size=(1, 16, 16))
        ct = rng.normal(scale=0.2, size=(1, 8, 32))
        krt = rng.normal(scale=0.2, size=(1, 8, 16))
        out1 = absorbed_mla_tree_verify_ref_np(qn, cp, qr, krp, ct, krt, masks[None, :], 0.25)
        ct_pert = ct.copy()
        ct_pert[0, 5] += 100.0  # node 5 is NOT an ancestor of node 6
        out2 = absorbed_mla_tree_verify_ref_np(qn, cp, qr, krp, ct_pert, krt, masks[None, :], 0.25)
        self.assertLess(float(np.max(np.abs(out1[0, 6] - out2[0, 6]))), 1e-12)
        self.assertGreater(float(np.max(np.abs(out1[0, 5] - out2[0, 5]))), 1.0)

    def test_c19a_neural_ode_adjoint_matches_fd_and_o1_memory(self):
        rep = solve_neural_ode_and_adjoint_np([1.0, -0.7, 0.4], [0.8, 0.3], t_end=1.0, n_steps=80)
        self.assertLess(rep["max_grad_abs_err"], 1e-6)
        self.assertLess(rep["z0_reverse_recon_err"], 1e-6)
        self.assertEqual(rep["saved_activation_tensors_adjoint"], 1)

    def test_c19a_residual_stiffness_separates_boundary_from_interior(self):
        rng = np.random.default_rng(1)
        hs = [rng.normal(size=32)]
        hs.append(hs[-1] + rng.normal(scale=1.2, size=32))
        for _ in range(10):
            hs.append(hs[-1] + rng.normal(scale=0.1, size=32))
        hs.append(hs[-1] + rng.normal(scale=1.5, size=32))
        rep = audit_residual_trajectory_stiffness_np(hs)
        self.assertGreater(rep["boundary_to_interior_stiffness_x"], 3.0)

    def test_c19b_ebm_score_exact_and_mala_beats_ula_bias(self):
        rep = ebm_score_and_mala_vs_ula_np(step_size=0.65, n_chains=4096, n_steps=100, seed=16)
        self.assertLess(rep["score_max_abs_err"], 1e-7)
        self.assertLess(rep["mala_var_rel_err"], rep["ula_var_rel_err"])
        self.assertGreater(rep["mala_mean_accept_rate"], 0.5)

    def test_c20a_cholesky_breaks_down_earlier_than_qr_and_svd(self):
        rows = {r["kappa"]: r for r in benchmark_four_decompositions_conditioning_np()}
        self.assertLess(rows[1e5]["qr_fp32_rel_err"], 1e-1)
        self.assertTrue(
            (not rows[1e5]["chol_fp32_ok"]) or (rows[1e5]["chol_fp32_rel_err"] > rows[1e5]["svd_fp32_rel_err"] * 100.0)
        )

    def test_c20b_microprocessor_single_lesion_paradox(self):
        rep = audit_microprocessor_single_vs_coalition_ablation_np()
        self.assertTrue(rep["paradox_confirmed"])
        self.assertEqual(rep["max_single_unit_drop"], 0.0)
        self.assertEqual(rep["cross_pathway_coalition_drop_02"], 0.5)
        self.assertGreaterEqual(rep["synergy_index_02"], 0.5)

    def test_c21a_b_rademacher_and_clever_hans_overfit(self):
        rep = estimate_rademacher_and_agentic_coding_overfit_np()
        self.assertLess(rep["rademacher_linear_norm1"], rep["rademacher_lookup_memorizer"])
        self.assertEqual(rep["clever_hans_memo_train_pass"], 1.0)
        self.assertLess(rep["clever_hans_memo_ood_pass"], 0.2)
        self.assertEqual(rep["mdl_property_synth_ood_pass"], 1.0)

    def test_c21c_iwsp_zero_backprop_100pct_ood_parity(self):
        rep = compile_iwsp_exact_parity_transformer_np(seq_lens=(8, 16, 32, 64), n_samples=64)
        self.assertEqual(rep["zero_backprop_steps"], 0)
        for L, acc in rep["ood_accuracy_by_length"].items():
            self.assertEqual(acc, 1.0, msg=f"L={L}")

    def test_c21d_bitter_lesson_compute_crossover_exists(self):
        rep = analyze_bitter_lesson_compute_crossover_np()
        self.assertGreater(rep["heuristic_score_at_1x"], rep["general_score_at_1x"])
        self.assertGreater(rep["general_score_at_1e6x"], rep["heuristic_score_at_1e6x"])
        self.assertTrue(np.isfinite(rep["crossover_compute_c_star"]))


@unittest.skipUnless(HAS_CUDA_TRITON, "Requires CUDA GPU + Triton")
class TestFrontierV16GPUKernels(unittest.TestCase):
    def test_kernel29_tree_mla_m8_zero_spills_and_exact_branch_parity(self):
        torch.manual_seed(29)
        bsz, m_tree, h_q, t_pref, d_c, d_r = 2, 8, 16, 2048, 512, 64
        parents = [-1, 0, 0, 1, 1, 2, 3, 3]
        anc_np = make_branching_tree_anc_mask_np(parents)
        anc = torch.tensor(np.tile(anc_np[None, :], (bsz, 1)), device="cuda", dtype=torch.int32)
        qn = torch.randn(bsz, m_tree, h_q, d_c, device="cuda", dtype=torch.bfloat16) * 0.15
        qr = torch.randn(bsz, m_tree, h_q, d_r, device="cuda", dtype=torch.bfloat16) * 0.15
        c_pref = torch.randn(bsz, t_pref, d_c, device="cuda", dtype=torch.bfloat16) * 0.35
        kr_pref = torch.randn(bsz, t_pref, d_r, device="cuda", dtype=torch.bfloat16) * 0.35
        c_tree = torch.randn(bsz, m_tree, d_c, device="cuda", dtype=torch.bfloat16) * 0.35
        kr_tree = torch.randn(bsz, m_tree, d_r, device="cuda", dtype=torch.bfloat16) * 0.35
        cp, cs, krq, krs = quantize_absorbed_mla_int4_fp8_cache(c_pref, kr_pref)

        out, hw = triton_absorbed_mla_int4_fp8_tree_verify(
            qn, cp, cs, qr, krq, krs, c_tree, kr_tree, anc, sm_scale=(d_c + d_r) ** -0.5, split_k=8, return_hw_stats=True
        )
        self.assertEqual(hw["n_spills"], 0)
        self.assertTrue(torch.isfinite(out).all())

        ref = absorbed_mla_tree_verify_ref_np(
            qn.float().cpu().numpy(),
            c_pref.float().cpu().numpy(),
            qr.float().cpu().numpy(),
            kr_pref.float().cpu().numpy(),
            c_tree.float().cpu().numpy(),
            kr_tree.float().cpu().numpy(),
            anc.cpu().numpy(),
            sm_scale=(d_c + d_r) ** -0.5,
        )
        out_f = out.float().cpu().numpy()
        cos = float(np.sum(out_f * ref) / (np.linalg.norm(out_f) * np.linalg.norm(ref) + 1e-12))
        self.assertGreater(cos, 0.992)

    def test_kernel29_tree_mla_mask_isolation_and_empty_prefix(self):
        torch.manual_seed(30)
        bsz, m_tree, h_q, d_c, d_r = 1, 4, 16, 256, 64
        anc = torch.tensor([[0b0001, 0b0011, 0b0101, 0b1011]], device="cuda", dtype=torch.int32)
        qn = torch.randn(bsz, m_tree, h_q, d_c, device="cuda", dtype=torch.bfloat16) * 0.2
        qr = torch.randn(bsz, m_tree, h_q, d_r, device="cuda", dtype=torch.bfloat16) * 0.2
        c_empty = torch.empty((bsz, 0, d_c // 2), device="cuda", dtype=torch.uint8)
        cs_empty = torch.empty((bsz, 0, d_c // 32), device="cuda", dtype=torch.float16)
        krq_empty = torch.empty((bsz, 0, d_r), device="cuda", dtype=torch.float8_e4m3fn)
        krs_empty = torch.empty((bsz, 0), device="cuda", dtype=torch.float16)
        c_tree = torch.randn(bsz, m_tree, d_c, device="cuda", dtype=torch.bfloat16) * 0.3
        kr_tree = torch.randn(bsz, m_tree, d_r, device="cuda", dtype=torch.bfloat16) * 0.3

        o1, hw = triton_absorbed_mla_int4_fp8_tree_verify(
            qn, c_empty, cs_empty, qr, krq_empty, krs_empty, c_tree, kr_tree, anc, sm_scale=0.1, return_hw_stats=True
        )
        self.assertEqual(hw["n_spills"], 0)
        c_tree2 = c_tree.clone()
        c_tree2[0, 2] += 50.0  # sibling node 2 is NOT ancestor of node 3
        o2 = triton_absorbed_mla_int4_fp8_tree_verify(
            qn, c_empty, cs_empty, qr, krq_empty, krs_empty, c_tree2, kr_tree, anc, sm_scale=0.1
        )
        self.assertLess(float((o1[0, 3] - o2[0, 3]).abs().max().item()), 1e-5)
        self.assertGreater(float((o1[0, 2] - o2[0, 2]).abs().max().item()), 1.0)

    def test_kernel30_ebm_mala_zero_spills_and_fp32_parity(self):
        torch.manual_seed(31)
        n_chains, k_modes, dim = 2048, 8, 32
        x = torch.randn(n_chains, dim, device="cuda", dtype=torch.float32)
        means = torch.randn(k_modes, dim, device="cuda", dtype=torch.float32) * 1.5
        log_w = torch.log_softmax(torch.randn(k_modes, device="cuda", dtype=torch.float32), dim=0)
        noise = torch.randn(n_chains, dim, device="cuda", dtype=torch.float32)
        u_rand = torch.rand(n_chains, device="cuda", dtype=torch.float32).clamp_min(1e-6)
        tau, inv_var = 0.25, 0.8

        (xn, acc, en), hw = triton_ebm_mala_langevin_step(
            x, means, log_w, noise, u_rand, step_size=tau, inv_var=inv_var, use_mh=True, return_hw_stats=True
        )
        self.assertEqual(hw["n_spills"], 0)

        # PyTorch exact reference
        def e_and_s(pts):
            diff = pts[:, None, :] - means[None, :, :]
            log_c = log_w[None, :] - 0.5 * (diff * diff).sum(-1) * inv_var
            lse = torch.logsumexp(log_c, dim=-1)
            gam = torch.softmax(log_c, dim=-1)
            return -lse, (gam @ means - pts) * inv_var

        ex, sx = e_and_s(x)
        y = x + 0.5 * tau * sx + (tau ** 0.5) * noise
        ey, sy = e_and_s(y)
        fwd = y - x - 0.5 * tau * sx
        bwd = x - y - 0.5 * tau * sy
        la = -ey + ex - (bwd * bwd).sum(-1) / (2 * tau) + (fwd * fwd).sum(-1) / (2 * tau)
        acc_ref = (torch.log(u_rand) < torch.clamp(la, max=0.0))
        xn_ref = torch.where(acc_ref[:, None], y, x)
        en_ref = torch.where(acc_ref, ey, ex)

        self.assertLess(float((acc.bool() != acc_ref).float().mean().item()), 1e-3)
        self.assertLess(float((en - en_ref).abs().max().item()), 1e-3)
        # Check coordinates on chains whose accept decision matched
        same = acc.bool() == acc_ref
        self.assertLess(float((xn[same] - xn_ref[same]).abs().max().item()), 1e-3)

    def test_kernel30_ebm_ula_mode_zero_spills(self):
        torch.manual_seed(32)
        n_chains, k_modes, dim = 1024, 4, 16
        x = torch.randn(n_chains, dim, device="cuda", dtype=torch.float32)
        means = torch.randn(k_modes, dim, device="cuda", dtype=torch.float32)
        lw = torch.zeros(k_modes, device="cuda", dtype=torch.float32) - np.log(k_modes)
        noise = torch.randn(n_chains, dim, device="cuda", dtype=torch.float32)
        u = torch.ones(n_chains, device="cuda", dtype=torch.float32)
        (xn, acc, en), hw = triton_ebm_mala_langevin_step(
            x, means, lw, noise, u, step_size=0.1, inv_var=1.0, use_mh=False, return_hw_stats=True
        )
        self.assertEqual(hw["n_spills"], 0)
        self.assertTrue(torch.all(acc == 1.0))
        self.assertTrue(torch.isfinite(xn).all() and torch.isfinite(en).all())


if __name__ == "__main__":
    unittest.main()
