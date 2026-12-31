"""Unit tests for `polymorphic-kernel-lab v1.3`: Kernel #26 (Tensor-Core 2KB-INT4) & C13-C15."""

from __future__ import annotations

import unittest

import numpy as np

from polykern.frontier_v12 import (
    pack_cross_layer_2kb_int4_pool_np,
    reference_cross_layer_2kb_int4_latent_decode_np,
)
from polykern.frontier_v13 import (
    apply_counterfactual_pmi_self_distillation_np,
    audit_mazur_l1_bi_holder_bounds_np,
    compute_critic_grpo_bias_variance_crossover_np,
    embed_mazur_odd_holder_lp_to_l2_np,
    encode_decode_residual_concept_vq_np,
    exact_graph_reachability_np,
    fit_invariance_vs_likelihood_probe_np,
    run_compiled_looped_weight_space_bfs_np,
    select_pivotrl_bifurcation_turns_np,
)

try:
    import torch

    HAS_CUDA = torch.cuda.is_available()
except ImportError:
    torch = None  # type: ignore[assignment]
    HAS_CUDA = False


class TestFrontierV13CPUInvariants(unittest.TestCase):
    def test_c13_counterfactual_pmi_suppresses_prior_and_gates_noise(self) -> None:
        # Token 0 is a strong fluent prior favored in both pos & neg;
        # Token 1 is the counterfactual context-supported answer;
        # Token 2 is an ultra-low-probability noise token where neg << pos.
        logits_pos = np.array([2.2, 2.0, -8.0])
        logits_neg = np.array([3.5, 0.0, -20.0])
        # Without plausibility beta, token 2's tiny neg probability hijacks argmax!
        unmasked = apply_counterfactual_pmi_self_distillation_np(logits_pos, logits_neg, alpha=1.2, plausibility_beta=0.0)
        self.assertEqual(int(np.argmax(unmasked)), 2)
        # With plausibility beta=0.05, token 2 is masked out and token 1 wins cleanly!
        gated = apply_counterfactual_pmi_self_distillation_np(logits_pos, logits_neg, alpha=1.2, plausibility_beta=0.05)
        self.assertEqual(int(np.argmax(gated)), 1)
        self.assertFalse(np.isfinite(gated[2]))

    def test_c13_pivotrl_selects_highest_variance_turns_and_saves_tokens(self) -> None:
        # Deterministic turns (0.98, 0.02) have tiny variance; ambiguous pivots (0.50, 0.45) dominate!
        rep = select_pivotrl_bifurcation_turns_np([0.98, 0.95, 0.50, 0.92, 0.45, 0.02, 0.90, 0.96], top_k_pivots=2, group_rollouts=8)
        self.assertEqual(rep.selected_pivot_indices, [2, 4])
        self.assertEqual(rep.token_savings_pct, 75.0)
        self.assertGreater(rep.apc_prefill_tokens_saved, 0)

    def test_c13_critic_grpo_bias_variance_crossover(self) -> None:
        res = compute_critic_grpo_bias_variance_crossover_np(mc_variance=0.25, critic_bias=0.125, critic_residual_var=0.0)
        # N* = 0.25 / 0.015625 = 16.0 exactly!
        self.assertAlmostEqual(res["n_star_exact"], 16.0, places=3)
        by_n = {row["group_size"]: row["winner"] for row in res["curve"]}
        self.assertEqual(by_n[4], "critic")
        self.assertEqual(by_n[32], "grpo_mc")

    def test_c14_mazur_bi_holder_bounds_zero_violations(self) -> None:
        rng = np.random.default_rng(1401)
        x = rng.standard_normal((80, 64))
        rep = audit_mazur_l1_bi_holder_bounds_np(x)
        self.assertEqual(rep.bound_violations, 0)
        self.assertLess(rep.max_unit_norm_err, 1e-12)
        self.assertGreaterEqual(rep.min_lower_ratio, 0.5 - 1e-9)
        self.assertLessEqual(rep.max_upper_ratio, np.sqrt(2.0) + 1e-9)

    def test_c14_mazur_beats_l2_cosine_under_sparse_rogue_outliers(self) -> None:
        rng = np.random.default_rng(1402)
        base = rng.standard_normal((64, 128))
        # Add sparse rogue outlier spikes on queries that dominate L2 norm squared
        q = base.copy()
        for i in range(q.shape[0]):
            q[i, rng.choice(128, size=2, replace=False)] += rng.choice([-1.0, 1.0], size=2) * 18.0
        rep = audit_mazur_l1_bi_holder_bounds_np(base, outlier_queries=q)
        self.assertEqual(rep.bound_violations, 0)
        self.assertGreater(rep.l1_recall_mazur_at1, rep.l1_recall_l2cos_at1)
        # Verify general p=1.5 norm mapping lands on Euclidean unit sphere
        phi15 = embed_mazur_odd_holder_lp_to_l2_np(base[:4], p=1.5)
        np.testing.assert_allclose(np.linalg.norm(phi15, axis=-1), np.ones(4), atol=1e-12)

    def test_c14_invariance_vrex_beats_mle_ood(self) -> None:
        rng = np.random.default_rng(1403)
        def _make_env(n: int, sp_corr: float, noise: float):
            y = rng.integers(0, 2, size=n).astype(np.float64)
            sign_y = 2.0 * y - 1.0
            x_inv = sign_y + rng.normal(0.0, noise, size=n)
            sp_flip = rng.random(n) < sp_corr
            x_sp = np.where(sp_flip, sign_y, -sign_y) + rng.normal(0.0, 0.15, size=n)
            return np.stack([x_inv, x_sp], axis=-1), y

        # Classic IRM/V-REx regime: spurious shortcut has lower ID noise than invariant causal feature
        x1, y1 = _make_env(400, 0.95, 0.80)
        x2, y2 = _make_env(400, 0.70, 0.80)
        x_ood, y_ood = _make_env(600, 0.10, 0.80)
        rep = fit_invariance_vs_likelihood_probe_np([x1, x2], [y1, y2], x_ood, y_ood, vrex_penalty=100.0, steps=1000, lr=0.3)
        self.assertGreater(rep.vrex_ood_acc, rep.mle_ood_acc)
        self.assertGreater(rep.ood_gain_pp, 5.0)

    def test_c15_compiled_looped_wsp_extrapolates_perfectly(self) -> None:
        rng = np.random.default_rng(1501)
        for n in (8, 16, 24, 32):
            adj = (rng.random((n, n)) < 0.15).astype(np.float64)
            np.fill_diagonal(adj, 0.0)
            pred = run_compiled_looped_weight_space_bfs_np(adj, source_node=0, num_loops=n)
            gt = exact_graph_reachability_np(adj, source_node=0)
            np.testing.assert_array_equal(pred, gt)

    def test_c15_ncm_residual_concept_vq_monotonic_decay(self) -> None:
        rng = np.random.default_rng(1502)
        h = rng.standard_normal((64, 32))
        rep = encode_decode_residual_concept_vq_np(h, num_levels=4, codebook_size=8, kmeans_iters=15)
        self.assertEqual(rep.parallel_step_reduction_x, 16.0)
        for i in range(1, len(rep.level_rel_errors)):
            self.assertLessEqual(rep.level_rel_errors[i], rep.level_rel_errors[i - 1] + 1e-12)
        self.assertGreater(rep.level_cosines[-1], rep.level_cosines[0])


@unittest.skipUnless(HAS_CUDA, "CUDA GPU required for Triton Kernel #26 tests")
class TestFrontierV13CUDAKernel26(unittest.TestCase):
    def _assert_parity_vs_ref(
        self,
        bsz: int,
        h_q: int,
        t_len: int,
        d_lat: int,
        slice_dim: int,
        split_k: int,
        with_rope: bool = False,
        seed: int = 2601,
    ) -> None:
        from polykern.triton_kernels import triton_cross_layer_2kb_int4_tensorcore_decode

        rng = np.random.default_rng(seed)
        z = rng.standard_normal((bsz, t_len, d_lat)) * 0.4
        packed_np, scale_np = pack_cross_layer_2kb_int4_pool_np(z)
        q_np = rng.standard_normal((bsz, h_q, slice_dim)) * 0.35
        k_off, v_off = 64, d_lat - 64

        if with_rope:
            h_kv = max(1, h_q // 8)
            qr_np = rng.standard_normal((bsz, h_q, 64)) * 0.25
            kr_np = rng.standard_normal((bsz, h_kv, t_len, 64)) * 0.25
            sm_scale = (slice_dim + 64) ** -0.5
            qr_t = torch.from_numpy(qr_np).float().cuda()
            kr_t = torch.from_numpy(kr_np).float().cuda()
        else:
            qr_np = kr_np = None
            qr_t = kr_t = None
            sm_scale = slice_dim ** -0.5

        ref = reference_cross_layer_2kb_int4_latent_decode_np(
            q_np, packed_np, scale_np, k_slice_offset=k_off, v_slice_offset=v_off,
            q_rope=qr_np, k_rope=kr_np, sm_scale=sm_scale,
        )
        out, hw = triton_cross_layer_2kb_int4_tensorcore_decode(
            torch.from_numpy(q_np).float().cuda(),
            torch.from_numpy(packed_np).cuda(),
            torch.from_numpy(scale_np).cuda(),
            k_slice_offset=k_off,
            v_slice_offset=v_off,
            q_rope=qr_t,
            k_rope=kr_t,
            sm_scale=sm_scale,
            split_k=split_k,
            return_hw_stats=True,
        )
        self.assertEqual(hw["n_spills"], 0)
        got = out.cpu().numpy()
        self.assertTrue(np.isfinite(got).all())
        cos = float(np.sum(got * ref) / (np.linalg.norm(got) * np.linalg.norm(ref) + 1e-12))
        max_abs = float(np.max(np.abs(got - ref)))
        # Tensor Core BF16 dot tolerance vs FP64 ref
        self.assertGreater(cos, 0.9999)
        self.assertLess(max_abs, 2e-2)

    def test_kernel26_splitk1_no_rope_zero_spills(self) -> None:
        self._assert_parity_vs_ref(2, 16, 137, 512, 128, split_k=1, with_rope=False, seed=2601)

    def test_kernel26_splitk16_tail_and_empty_splits_zero_spills(self) -> None:
        # T=300 with block_t=64 -> 5 tiles across 16 splits leaves 11 empty splits!
        self._assert_parity_vs_ref(2, 16, 300, 512, 128, split_k=16, with_rope=False, seed=2602)

    def test_kernel26_with_rope_tail_gqa8_zero_spills(self) -> None:
        self._assert_parity_vs_ref(2, 16, 540, 1024, 128, split_k=8, with_rope=True, seed=2603)

    def test_kernel26_slice_dim_64_and_256_zero_spills(self) -> None:
        self._assert_parity_vs_ref(1, 16, 290, 512, 64, split_k=4, with_rope=False, seed=2604)
        self._assert_parity_vs_ref(1, 16, 290, 512, 256, split_k=4, with_rope=False, seed=2605)

    def test_kernel26_cuda_graph_workspace_replay_parity(self) -> None:
        from polykern.triton_kernels import triton_cross_layer_2kb_int4_tensorcore_decode

        torch.manual_seed(2606)
        bsz, h_q, t_len, d_lat, sdim, sk = 2, 16, 1024, 512, 128, 8
        q = torch.randn(bsz, h_q, sdim, device="cuda", dtype=torch.float32) * 0.3
        cp = torch.randint(0, 256, (bsz, t_len, d_lat // 2), device="cuda", dtype=torch.uint8)
        cs = torch.rand(bsz, t_len, d_lat // 32, device="cuda", dtype=torch.float16) * 0.1 + 0.01
        ws = (
            torch.empty((bsz, h_q, sk, sdim), device="cuda", dtype=torch.float32),
            torch.empty((bsz, h_q, sk), device="cuda", dtype=torch.float32),
        )
        out_eager = triton_cross_layer_2kb_int4_tensorcore_decode(q, cp, cs, 0, 128, sm_scale=sdim ** -0.5, split_k=sk, workspace=ws)
        out_cg = torch.empty_like(out_eager)
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            triton_cross_layer_2kb_int4_tensorcore_decode(q, cp, cs, 0, 128, sm_scale=sdim ** -0.5, split_k=sk, workspace=ws, out=out_cg)
        g.replay()
        torch.cuda.synchronize()
        torch.testing.assert_close(out_cg, out_eager, atol=1e-6, rtol=1e-5)

    def test_kernel26_beats_scalar_kernel24_at_8k(self) -> None:
        from polykern.triton_kernels import (
            triton_cross_layer_2kb_int4_latent_decode,
            triton_cross_layer_2kb_int4_tensorcore_decode,
        )

        torch.manual_seed(2607)
        bsz, h_q, t_len, d_lat, sdim, sk = 4, 16, 8192, 4096, 128, 32
        q = torch.randn(bsz, h_q, sdim, device="cuda", dtype=torch.float32) * 0.2
        cp = torch.randint(0, 256, (bsz, t_len, d_lat // 2), device="cuda", dtype=torch.uint8)
        cs = torch.rand(bsz, t_len, d_lat // 32, device="cuda", dtype=torch.float16) * 0.1 + 0.01
        ws = (
            torch.empty((bsz, h_q, sk, sdim), device="cuda", dtype=torch.float32),
            torch.empty((bsz, h_q, sk), device="cuda", dtype=torch.float32),
        )
        o24 = triton_cross_layer_2kb_int4_latent_decode(q, cp, cs, 0, 128, sm_scale=sdim ** -0.5)
        o26 = triton_cross_layer_2kb_int4_tensorcore_decode(q, cp, cs, 0, 128, sm_scale=sdim ** -0.5, split_k=sk, workspace=ws)
        torch.cuda.synchronize()

        ev0, ev1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        for _ in range(5):
            triton_cross_layer_2kb_int4_latent_decode(q, cp, cs, 0, 128, sm_scale=sdim ** -0.5, out=o24)
            triton_cross_layer_2kb_int4_tensorcore_decode(q, cp, cs, 0, 128, sm_scale=sdim ** -0.5, split_k=sk, workspace=ws, out=o26)
        torch.cuda.synchronize()
        ev0.record()
        for _ in range(20):
            triton_cross_layer_2kb_int4_latent_decode(q, cp, cs, 0, 128, sm_scale=sdim ** -0.5, out=o24)
        ev1.record()
        torch.cuda.synchronize()
        t24 = ev0.elapsed_time(ev1) / 20.0
        ev0.record()
        for _ in range(20):
            triton_cross_layer_2kb_int4_tensorcore_decode(q, cp, cs, 0, 128, sm_scale=sdim ** -0.5, split_k=sk, workspace=ws, out=o26)
        ev1.record()
        torch.cuda.synchronize()
        t26 = ev0.elapsed_time(ev1) / 20.0
        self.assertGreater(t24 / max(t26, 1e-6), 5.0)


if __name__ == "__main__":
    unittest.main()
