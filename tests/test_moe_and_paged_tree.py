"""Unit tests for v0.6 Paged + 2D Ancestor-Bitmask FP8 Tree Verification (11th Triton 3.6 Kernel),
Token-Coalesced W4A16 Group-32 Sparse MoE SwiGLU (12th Triton 3.6 Kernel),
Cross-Generation QK-Norm Mega-Wavelength RoPE Beacon Analysis, and Lossless EC-PMST Coalition Pruning.
"""

from __future__ import annotations

import unittest

import numpy as np

from polykern.fp8_and_eagle import (
    FP8_E4M3FN_MAX,
    fast_walsh_hadamard_np,
    quantize_fp8_e4m3fn_np,
)
from polykern.moe_and_paged_tree import (
    absorb_qknorm_rope_isotropic_gauge_np,
    analyze_qknorm_rope_frequency_concentration_np,
    decode_ancestor_bitmask_int32_np,
    empirical_moe_expert_union_stats,
    encode_ancestor_bitmask_int32_np,
    equilibrate_post_rope_key_channels_np,
    expected_moe_unique_experts_iid,
    pack_int4_symmetric_group32_np,
    prune_tree_by_expert_coalition,
    reference_paged_tree_fp8_gqa_verify_np,
    reference_w4a16_grouped_moe_swiglu_np,
    unpack_dequant_int4_symmetric_group32_np,
)
from polykern.pmst_and_flashinfer import build_polymorphic_multiplexed_tree


class TestMoEAndPagedTreeV06(unittest.TestCase):
    def test_ancestor_bitmask_int32_roundtrip_and_topological_bound(self) -> None:
        tree = build_polymorphic_multiplexed_tree(
            root_token=7,
            pld_branch=[11, 22, 33, 44],
            neural_chains=[[11, 22, 99], [55, 66], [77]],
            max_draft_nodes=7,
        )
        bits = encode_ancestor_bitmask_int32_np(tree.ancestor_mask_bool)
        self.assertEqual(bits.shape, (8,))
        self.assertEqual(bits.dtype, np.int32)
        for i in range(tree.num_nodes):
            self.assertEqual(int(bits[i]) & 1, 1)
            self.assertNotEqual(int(bits[i]) & (1 << i), 0)
            self.assertLess(int(bits[i]), 1 << (i + 1))
        unpacked = decode_ancestor_bitmask_int32_np(bits, tree.num_nodes)
        self.assertTrue(np.array_equal(unpacked, tree.ancestor_mask_bool))

    def test_compressed_tensors_w4a16_offset_binary_pack_unpack_exactness(self) -> None:
        rng = np.random.default_rng(202606)
        w_orig = rng.standard_normal((3, 64, 128)).astype(np.float32) * 0.04
        wp, ws = pack_int4_symmetric_group32_np(w_orig, group_size=32)
        self.assertEqual(wp.shape, (3, 64, 16))
        self.assertEqual(wp.dtype, np.int32)
        self.assertEqual(ws.shape, (3, 64, 4))

        w_deq = unpack_dequant_int4_symmetric_group32_np(wp, ws, group_size=32)
        cos = float(np.sum(w_orig * w_deq) / (np.linalg.norm(w_orig) * np.linalg.norm(w_deq)))
        self.assertGreater(cos, 0.992)

        # Repacking an already grid-aligned W4A16 matrix must be bit-exact (zero error)
        wp2, ws2 = pack_int4_symmetric_group32_np(w_deq, group_size=32)
        w_deq2 = unpack_dequant_int4_symmetric_group32_np(wp2, ws2, group_size=32)
        self.assertLess(float(np.max(np.abs(w_deq - w_deq2))), 1e-6)

    def test_moe_coupon_collector_union_and_ec_pmst_lossless_coalition_pruning(self) -> None:
        # 1) Exact linearity-of-expectation check against Monte Carlo without-replacement Top-8 draws
        u_exact = expected_moe_unique_experts_iid(num_tokens=8, num_experts=128, top_k=8)
        self.assertAlmostEqual(u_exact, 128.0 * (1.0 - (120.0 / 128.0) ** 8), places=6)
        self.assertAlmostEqual(expected_moe_unique_experts_iid(1, 128, 8), 8.0, places=6)

        rng = np.random.default_rng(42)
        mc_draws = np.array([rng.choice(128, size=8, replace=False) for _ in range(8 * 400)]).reshape(400, 8, 8)
        stats = empirical_moe_expert_union_stats(mc_draws, num_experts=128)
        self.assertAlmostEqual(stats.empirical_unique_experts, u_exact, delta=0.8)

        # 2) EC-PMST prunes cold-expert-scattering branches while keeping high-overlap coalition branches
        cand_tree = build_polymorphic_multiplexed_tree(
            root_token=1,
            pld_branch=None,
            neural_chains=[[10, 11], [20, 21], [30, 31], [40]],
            max_draft_nodes=7,
        )
        # Node probs: branch [10, 11] has good prob & shares 7/8 experts with root;
        # branches [20..40] have weak prob (0.14) and scatter into 8 disjoint cold experts each!
        cond_probs = [1.0] * cand_tree.num_nodes
        root_exps = [[0, 1, 2, 3, 4, 5, 6, 7] for _ in range(12)]
        pred_exps = [root_exps for _ in range(cand_tree.num_nodes)]

        root_ch = dict(cand_tree.children_map[0])
        idx_10 = root_ch[10]
        idx_11 = dict(cand_tree.children_map[idx_10])[11]

        for u in range(1, cand_tree.num_nodes):
            if u in (idx_10, idx_11):
                cond_probs[u] = 0.82
                pred_exps[u] = [[0, 1, 2, 3, 4, 5, 6, 8] for _ in range(12)]
            else:
                cond_probs[u] = 0.14
                base = (u * 9) % 112 + 12
                pred_exps[u] = [list(range(base, base + 8)) for _ in range(12)]

        report = prune_tree_by_expert_coalition(
            candidate_tree=cand_tree,
            node_cond_accept_probs=cond_probs,
            predicted_experts_by_node=pred_exps,
            fixed_non_moe_ms=2.5,
            per_unique_expert_layer_ms=0.085,
            draft_overhead_ms=0.45,
        )
        self.assertEqual(set(report.selected_original_nodes), {0, idx_10, idx_11})
        self.assertGreater(report.speedup_vs_unpruned_tree, 1.35)
        self.assertGreater(report.speedup_vs_m1_greedy, 1.40)

    def test_qknorm_rope_frequency_beacon_detector(self) -> None:
        kn = np.ones(128, dtype=np.float32) * 1.6
        # Inject Qwen3-like 15.3x beacon spike at rotary pair j=51 (ultra-low frequency!)
        kn[51] = 15.3125
        rep = analyze_qknorm_rope_frequency_concentration_np(kn, rope_theta=5_000_000.0)
        self.assertEqual(rep.top_spike_rotary_pair_idx, 51)
        self.assertGreater(rep.overall_crest_factor, 6.0)
        self.assertGreater(rep.ultra_low_freq_rms, rep.high_freq_rms * 1.5)
        self.assertGreater(rep.top_spike_wavelength_tokens, 1_000_000.0)

    def test_post_rope_channel_equilibrated_four_gauge_rescues_qwen3_beacon_spike(self) -> None:
        rng = np.random.default_rng(202609)
        seq_len, dim = 128, 128
        half = dim // 2
        # Reproduce Qwen3-30B-A3B Layer-3 pathology: huge k_norm[53] = 34.50, k_norm[53+64] = 1.8, small q_norm[53] = 0.35!
        q_norm_w = rng.uniform(1.2, 2.2, size=(dim,)).astype(np.float32)
        k_norm_w = rng.uniform(1.2, 2.2, size=(dim,)).astype(np.float32)
        k_norm_w[53] = 34.50
        q_norm_w[53] = 0.35

        q_pre = rng.standard_normal((seq_len, dim)).astype(np.float32)
        k_pre = rng.standard_normal((seq_len, dim)).astype(np.float32) + 0.4
        # Inject realistic sparse token spike on one token so axis-aligned FP8 also suffers without H_128!
        k_pre[7, 12] = 14.0

        angles = np.outer(
            np.arange(seq_len, dtype=np.float32),
            5_000_000.0 ** (-2.0 * np.arange(half, dtype=np.float32) / dim),
        )
        cos = np.concatenate([np.cos(angles), np.cos(angles)], axis=-1)
        sin = np.concatenate([np.sin(angles), np.sin(angles)], axis=-1)

        def _rope(x: np.ndarray) -> np.ndarray:
            return x * cos + np.concatenate([-x[:, half:], x[:, :half]], axis=-1) * sin

        q_rope = _rope(q_pre * q_norm_w)
        k_rope = _rope(k_pre * k_norm_w)
        logits_exact = (q_rope @ k_rope.T) / np.sqrt(dim)

        # 1) Three-Gauge without channel equilibration: 34.50 channel spike leaks via H_128 into all 128 dims!
        mu_k = np.mean(k_rope, axis=0, keepdims=True)
        kc = k_rope - mu_k
        kr_3g = fast_walsh_hadamard_np(kc)
        sc_3g = max(float(np.max(np.abs(kr_3g))) / FP8_E4M3FN_MAX, 1e-6)
        kdeq_3g = fast_walsh_hadamard_np(quantize_fp8_e4m3fn_np(kr_3g / sc_3g) * sc_3g) + mu_k
        rmse_3g = float(np.sqrt(np.mean(((q_rope @ kdeq_3g.T) / np.sqrt(dim) - logits_exact) ** 2)))

        # 2) Four-Gauge Quartet: Cauchy-Schwarz Optimal s_d* = sqrt(sigma_{K,d} / sigma_{Q,d}) -> H_128 -> FP8
        kc_eq, s_k = equilibrate_post_rope_key_channels_np(kc, q_rope=q_rope)
        # Verify exact algebraic identity before quantization
        q_scaled = q_rope * s_k
        logits_id = (fast_walsh_hadamard_np(q_scaled) @ fast_walsh_hadamard_np(kc_eq).T + (q_rope @ mu_k.T)) / np.sqrt(dim)
        self.assertLess(float(np.max(np.abs(logits_id - logits_exact))), 1e-4)

        kr_4g = fast_walsh_hadamard_np(kc_eq)
        sc_4g = max(float(np.max(np.abs(kr_4g))) / FP8_E4M3FN_MAX, 1e-6)
        kdeq_4g = fast_walsh_hadamard_np(quantize_fp8_e4m3fn_np(kr_4g / sc_4g) * sc_4g) * s_k + mu_k
        rmse_4g = float(np.sqrt(np.mean(((q_rope @ kdeq_4g.T) / np.sqrt(dim) - logits_exact) ** 2)))

        # Compare against naive Key-only equilibration s_d = sigma_{K,d} (ignores Query sensitivity!)
        sig_k_only = np.sqrt(np.mean(kc * kc, axis=0, keepdims=True) + 1e-5)
        kr_ko = fast_walsh_hadamard_np(kc / sig_k_only)
        sc_ko = max(float(np.max(np.abs(kr_ko))) / FP8_E4M3FN_MAX, 1e-6)
        kdeq_ko = fast_walsh_hadamard_np(quantize_fp8_e4m3fn_np(kr_ko / sc_ko) * sc_ko) * sig_k_only + mu_k
        rmse_ko = float(np.sqrt(np.mean(((q_rope @ kdeq_ko.T) / np.sqrt(dim) - logits_exact) ** 2)))

        # Verify strict hierarchy: Cauchy-Schwarz Four-Gauge < Key-Only < Unweighted Three-Gauge
        self.assertLess(rmse_4g, rmse_ko)
        self.assertLess(rmse_ko, rmse_3g)
        self.assertGreater(rmse_3g / max(1e-9, rmse_4g), 1.85)

    def test_triton_paged_tree_fp8_gqa_verify_gpu_parity(self) -> None:
        try:
            import torch
        except ImportError:
            raise unittest.SkipTest("torch not installed on CPU host")
        if not torch.cuda.is_available():
            raise unittest.SkipTest("CUDA GPU required")

        from polykern.triton_kernels import (
            PagedTreeScratchBuffers,
            build_hadamard_matrix_torch,
            triton_paged_tree_fp8_gqa_verify,
        )

        rng = np.random.default_rng(202607)
        bsz, m_tree, h_q, h_kv, dim = 2, 8, 32, 4, 128
        page_size, num_active_pages, total_phys_pages = 64, 12, 30

        tree0 = build_polymorphic_multiplexed_tree(1, [2, 3, 4], [[2, 9], [5, 6], [7, 8]], max_draft_nodes=7)
        tree1 = build_polymorphic_multiplexed_tree(9, None, [[10, 11, 12], [13, 14], [15, 16]], max_draft_nodes=7)
        anc_bits_np = np.stack([
            encode_ancestor_bitmask_int32_np(tree0.ancestor_mask_bool),
            encode_ancestor_bitmask_int32_np(tree1.ancestor_mask_bool),
        ], axis=0)

        # Scrambled non-contiguous physical page table
        perm0 = rng.choice(total_phys_pages, size=num_active_pages, replace=False).astype(np.int32)
        perm1 = rng.choice(total_phys_pages, size=num_active_pages, replace=False).astype(np.int32)
        pt_np = np.stack([perm0, perm1], axis=0)

        q_np = rng.standard_normal((bsz, m_tree, h_q, dim)).astype(np.float32)
        k_mean_np = rng.standard_normal((bsz, h_kv, dim)).astype(np.float32) * 35.0
        kt_np = rng.standard_normal((bsz, m_tree, h_kv, dim)).astype(np.float32) + k_mean_np[:, None, :, :]
        vt_np = rng.standard_normal((bsz, m_tree, h_kv, dim)).astype(np.float32)

        # Build Hadamard-rotated FP8 physical pages
        kp_raw = rng.standard_normal((total_phys_pages, h_kv, page_size, dim)).astype(np.float32)
        vp_raw = rng.standard_normal((total_phys_pages, h_kv, page_size, dim)).astype(np.float32)
        kp_rot = fast_walsh_hadamard_np(kp_raw)
        vp_rot = fast_walsh_hadamard_np(vp_raw)
        ks_np = np.maximum(np.max(np.abs(kp_rot), axis=(-2, -1)) / FP8_E4M3FN_MAX, 1e-6).astype(np.float16).astype(np.float32)
        vs_np = np.maximum(np.max(np.abs(vp_rot), axis=(-2, -1)) / FP8_E4M3FN_MAX, 1e-6).astype(np.float16).astype(np.float32)
        kp_grid = quantize_fp8_e4m3fn_np(kp_rot / ks_np[:, :, None, None])
        vp_grid = quantize_fp8_e4m3fn_np(vp_rot / vs_np[:, :, None, None])

        ref_out = reference_paged_tree_fp8_gqa_verify_np(
            q_np, kp_grid, vp_grid, ks_np, vs_np, pt_np, num_active_pages,
            kt_np, vt_np, k_mean_np, anc_bits_np,
        )

        device = "cuda"
        h_mat = build_hadamard_matrix_torch(dim, device=device, dtype=torch.bfloat16)
        scratch = PagedTreeScratchBuffers(max_bkv_pad_gm=bsz * h_kv * 64, max_split_k=8, head_dim=dim, device=device)

        out_gpu, hw = triton_paged_tree_fp8_gqa_verify(
            torch.tensor(q_np, device=device, dtype=torch.bfloat16),
            torch.tensor(kp_grid, device=device, dtype=torch.float32).to(torch.float8_e4m3fn),
            torch.tensor(vp_grid, device=device, dtype=torch.float32).to(torch.float8_e4m3fn),
            torch.tensor(ks_np, device=device, dtype=torch.float16),
            torch.tensor(vs_np, device=device, dtype=torch.float16),
            torch.tensor(pt_np, device=device, dtype=torch.int32),
            num_active_pages,
            torch.tensor(kt_np, device=device, dtype=torch.bfloat16),
            torch.tensor(vt_np, device=device, dtype=torch.bfloat16),
            torch.tensor(k_mean_np, device=device, dtype=torch.bfloat16),
            torch.tensor(anc_bits_np, device=device, dtype=torch.int32),
            h_mat,
            scratch,
            split_k=4,
            return_hw_stats=True,
        )
        self.assertEqual(hw["n_spills"], 0)
        gpu_np = out_gpu.float().cpu().numpy()
        cos = float(np.sum(gpu_np * ref_out) / (np.linalg.norm(gpu_np) * np.linalg.norm(ref_out) + 1e-12))
        self.assertGreater(cos, 0.999)

    def test_triton_fused_w4a16_grouped_moe_swiglu_gpu_parity(self) -> None:
        try:
            import torch
        except ImportError:
            raise unittest.SkipTest("torch not installed on CPU host")
        if not torch.cuda.is_available():
            raise unittest.SkipTest("CUDA GPU required")

        from polykern.triton_kernels import (
            MoEDispatchScratchBuffers,
            align_moe_tokens_to_blocks_torch,
            triton_fused_w4a16_grouped_moe_swiglu,
            triton_fused_w4a16_grouped_moe_swiglu_zerosync,
        )

        rng = np.random.default_rng(202608)
        m_tok, hidden, inter, num_experts, top_k = 8, 256, 128, 16, 4
        x_np = rng.standard_normal((m_tok, hidden)).astype(np.float32) * 0.5
        gu_f32 = rng.standard_normal((num_experts, 2 * inter, hidden)).astype(np.float32) * 0.05
        dn_f32 = rng.standard_normal((num_experts, hidden, inter)).astype(np.float32) * 0.05

        gu_p, gu_s = pack_int4_symmetric_group32_np(gu_f32, group_size=32)
        dn_p, dn_s = pack_int4_symmetric_group32_np(dn_f32, group_size=32)
        gu_s_bf16 = torch.tensor(gu_s, dtype=torch.bfloat16).float().numpy()
        dn_s_bf16 = torch.tensor(dn_s, dtype=torch.bfloat16).float().numpy()

        topk_ids_np = np.stack([rng.choice(num_experts, size=top_k, replace=False) for _ in range(m_tok)]).astype(np.int32)
        raw_w = rng.uniform(0.1, 1.0, size=(m_tok, top_k)).astype(np.float32)
        topk_w_np = raw_w / np.sum(raw_w, axis=1, keepdims=True)

        ref_out = reference_w4a16_grouped_moe_swiglu_np(
            x_np, topk_ids_np, topk_w_np, gu_p, gu_s_bf16, dn_p, dn_s_bf16, group_size=32
        )

        device = "cuda"
        x_t = torch.tensor(x_np, device=device, dtype=torch.bfloat16)
        tk_ids_t = torch.tensor(topk_ids_np, device=device, dtype=torch.int32)
        tk_w_t = torch.tensor(topk_w_np, device=device, dtype=torch.float32)
        sp_ids, eb_ids, sw_t = align_moe_tokens_to_blocks_torch(tk_ids_t, tk_w_t, block_m=16)

        out_gpu, hw = triton_fused_w4a16_grouped_moe_swiglu(
            x_t,
            torch.tensor(gu_p, device=device, dtype=torch.int32),
            torch.tensor(gu_s, device=device, dtype=torch.bfloat16),
            torch.tensor(dn_p, device=device, dtype=torch.int32),
            torch.tensor(dn_s, device=device, dtype=torch.bfloat16),
            sp_ids,
            eb_ids,
            sw_t,
            top_k=top_k,
            return_hw_stats=True,
        )
        self.assertEqual(hw["n_spills"], 0)
        gpu_np = out_gpu.float().cpu().numpy()
        cos = float(np.sum(gpu_np * ref_out) / (np.linalg.norm(gpu_np) * np.linalg.norm(ref_out) + 1e-12))
        self.assertGreater(cos, 0.999)

        # Also verify 13th Triton Kernel: zero-CPU-sync single-CTA GPU MoE block packer!
        z_scratch = MoEDispatchScratchBuffers(
            max_tokens=m_tok, top_k=top_k, num_experts=16, block_m=16,
            moe_inter=inter, hidden_size=hidden, device=device,
        )
        out_zerosync = triton_fused_w4a16_grouped_moe_swiglu_zerosync(
            x_t, tk_ids_t, tk_w_t,
            torch.tensor(gu_p, device=device, dtype=torch.int32),
            torch.tensor(gu_s, device=device, dtype=torch.bfloat16),
            torch.tensor(dn_p, device=device, dtype=torch.int32),
            torch.tensor(dn_s, device=device, dtype=torch.bfloat16),
            z_scratch, top_k=top_k, num_experts=16,
        )
        zs_np = out_zerosync.float().cpu().numpy()
        cos_zs = float(np.sum(zs_np * ref_out) / (np.linalg.norm(zs_np) * np.linalg.norm(ref_out) + 1e-12))
        self.assertGreater(cos_zs, 0.999)


if __name__ == "__main__":
    unittest.main()
