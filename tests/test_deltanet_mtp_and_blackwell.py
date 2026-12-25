"""Unit tests for v0.7 Gated DeltaNet FP8 Recurrent State Kernel (14th Triton Kernel),
Zero-Clone Ancestor-Bitmask Speculative Tree Verify & Commit Kernel (15th Triton Kernel),
Three-Generation Output-Gated Partial-RoPE Attention-Sink Audit, and Cross-Silicon Roofline Law.
"""

from __future__ import annotations

import unittest

import numpy as np

from polykern.deltanet_mtp_and_blackwell import (
    analyze_cross_silicon_roofline_shift,
    analyze_hybrid_recurrent_l2_capacity,
    audit_output_gated_partial_rope_attention_np,
    dequantize_deltanet_state_fp8_np,
    quantize_deltanet_state_fp8_np,
    reference_causal_conv1d_tree_np,
    reference_gated_deltanet_recurrent_step_np,
    reference_gated_deltanet_tree_cloned_np,
    reference_gated_deltanet_tree_verify_np,
)
from polykern.fp8_and_eagle import FP8_E4M3FN_MAX, quantize_fp8_e4m3fn_np
from polykern.moe_and_paged_tree import encode_ancestor_bitmask_int32_np
from polykern.pmst_and_flashinfer import build_polymorphic_multiplexed_tree


class TestDeltaNetMTPAndBlackwellV07(unittest.TestCase):
    def test_zero_clone_ancestor_walk_matches_per_branch_state_cloning_exact(self) -> None:
        rng = np.random.default_rng(20260701)
        tree = build_polymorphic_multiplexed_tree(
            root_token=5,
            pld_branch=[12, 23, 34],
            neural_chains=[[12, 91], [56, 67], [88]],
            max_draft_nodes=7,
        )
        m_tree = tree.num_nodes
        self.assertEqual(m_tree, 8)
        anc_bits = encode_ancestor_bitmask_int32_np(tree.ancestor_mask_bool)
        anc_batch = np.stack([anc_bits, anc_bits], axis=0)  # B=2

        bsz, h_k, h_v, d_k, d_v = 2, 4, 8, 32, 32
        q_tree = rng.standard_normal((bsz, m_tree, h_k, d_k)).astype(np.float32)
        k_tree = rng.standard_normal((bsz, m_tree, h_k, d_k)).astype(np.float32)
        v_tree = rng.standard_normal((bsz, m_tree, h_v, d_v)).astype(np.float32)
        g_tree = -rng.uniform(0.01, 0.35, size=(bsz, m_tree, h_v)).astype(np.float32)
        beta_tree = rng.uniform(0.1, 0.9, size=(bsz, m_tree, h_v)).astype(np.float32)
        s_root = rng.standard_normal((bsz, h_v, d_k, d_v)).astype(np.float32) * 0.25
        s_root_orig = s_root.copy()

        # Pick two different winning leaves across B=2 sequences
        win_bits = np.array([int(anc_bits[3]), int(anc_bits[6])], dtype=np.int32)

        out_cloned, s_cloned = reference_gated_deltanet_tree_cloned_np(
            q_tree, k_tree, v_tree, g_tree, beta_tree, s_root, anc_batch, win_anc_bitmask=win_bits
        )
        out_zero, s_zero = reference_gated_deltanet_tree_verify_np(
            q_tree, k_tree, v_tree, g_tree, beta_tree, s_root, anc_batch, win_anc_bitmask=win_bits
        )

        # Root state passed in must never be mutated in place
        self.assertTrue(np.array_equal(s_root, s_root_orig))
        self.assertLess(float(np.max(np.abs(out_cloned - out_zero))), 1e-6)
        self.assertLess(float(np.max(np.abs(s_cloned - s_zero))), 1e-6)

    def test_causal_conv1d_tree_matches_sequential_branch_rollout(self) -> None:
        rng = np.random.default_rng(20260702)
        tree = build_polymorphic_multiplexed_tree(
            root_token=3,
            pld_branch=[10, 20, 30],
            neural_chains=[[10, 77], [40, 50]],
            max_draft_nodes=6,
        )
        m_tree = tree.num_nodes
        anc_bits = encode_ancestor_bitmask_int32_np(tree.ancestor_mask_bool)[None, :]  # [1, M]
        channels = 48
        x_tree = rng.standard_normal((1, m_tree, channels)).astype(np.float32)
        c_prev = rng.standard_normal((1, channels, 3)).astype(np.float32)
        w = rng.standard_normal((channels, 4)).astype(np.float32) * 0.25

        leaf_idx = m_tree - 1
        win_bits = np.array([int(anc_bits[0, leaf_idx])], dtype=np.int32)
        out_tree, new_c = reference_causal_conv1d_tree_np(x_tree, c_prev, w, anc_bits, win_anc_bitmask=win_bits)

        # Roll out the winning path sequentially token by token and verify 100% exact equality!
        path_nodes = [j for j in range(m_tree) if (int(win_bits[0]) >> j) & 1]
        seq_c = c_prev.copy()
        for node_id in path_nodes:
            tap4 = np.concatenate([seq_c[0].T, x_tree[0, node_id : node_id + 1]], axis=0)  # [4, C]
            conv_v = np.sum(tap4 * w.T, axis=0)
            silu_v = conv_v / (1.0 + np.exp(-conv_v))
            self.assertLess(float(np.max(np.abs(out_tree[0, node_id] - silu_v))), 1e-6)
            seq_c[0] = tap4[1:].T
        self.assertLess(float(np.max(np.abs(new_c - seq_c))), 1e-6)

    def test_per_column_fp8_deltanet_state_beats_per_head_fp8_and_l2_capacity_law(self) -> None:
        rng = np.random.default_rng(20260703)
        # Simulate multi-timescale Gated DeltaNet state: decayed quiet value channels (1e-5) + active hot channels (8.0)
        bsz, h_v, d_k, d_v = 2, 8, 128, 128
        v_channel_gain = np.full((d_v,), 1e-5, dtype=np.float32)
        v_channel_gain[5] = 8.0
        v_channel_gain[71] = 5.5
        k_vec = rng.standard_normal((bsz, h_v, d_k)).astype(np.float32)
        k_vec /= np.linalg.norm(k_vec, axis=-1, keepdims=True)
        v_vec = rng.standard_normal((bsz, h_v, d_v)).astype(np.float32) * v_channel_gain[None, None, :]
        state = k_vec[:, :, :, None] * v_vec[:, :, None, :]

        # Per-Column FP8 + FP32 scale preserves decayed 1e-5 channels, whereas Per-Head FP8 flushes them to 0!
        s_grid, col_sc = quantize_deltanet_state_fp8_np(state, eps=1e-30)
        s_col_deq = dequantize_deltanet_state_fp8_np(s_grid, col_sc)

        head_sc = np.maximum(np.max(np.abs(state), axis=(-2, -1), keepdims=True) / FP8_E4M3FN_MAX, 1e-30)
        s_head_deq = quantize_fp8_e4m3fn_np(state / head_sc) * head_sc

        quiet_mask = np.ones((d_v,), dtype=bool)
        quiet_mask[[5, 71]] = False
        rel_err_col = float(
            np.linalg.norm(s_col_deq[:, :, :, quiet_mask] - state[:, :, :, quiet_mask])
            / np.linalg.norm(state[:, :, :, quiet_mask])
        )
        rel_err_head = float(
            np.linalg.norm(s_head_deq[:, :, :, quiet_mask] - state[:, :, :, quiet_mask])
            / np.linalg.norm(state[:, :, :, quiet_mask])
        )
        self.assertLess(rel_err_col, 0.06)
        self.assertGreater(rel_err_head, 0.80)
        self.assertLess(rel_err_col * 12.0, rel_err_head)

        rep = analyze_hybrid_recurrent_l2_capacity(num_linear_layers=24, num_v_heads=32, d_k=128, d_v=128, m_tree=8)
        self.assertAlmostEqual(rep.fp32_state_mib_per_seq, 48.0, places=4)
        self.assertAlmostEqual(rep.fp8_col_state_mib_per_seq, 12.375, places=4)
        self.assertAlmostEqual(rep.fp8_compression_ratio, 48.0 / 12.375, places=4)
        self.assertEqual(rep.max_l2_resident_batch_fp32, 1)
        self.assertEqual(rep.max_l2_resident_batch_fp8, 7)
        self.assertAlmostEqual(rep.naive_clone_tree_traffic_mib, 384.0, places=4)
        self.assertGreater(rep.spec_traffic_reduction_fp8_vs_clone, 31.0)

    def test_output_gated_partial_rope_sink_suppression_and_d256_three_gauge(self) -> None:
        rng = np.random.default_rng(20260704)
        bsz, h_q, h_kv, seq_len, dim = 1, 8, 2, 128, 256
        q_raw = rng.standard_normal((bsz, h_q, seq_len, dim)).astype(np.float32) * 0.4
        k_raw = rng.standard_normal((bsz, h_kv, seq_len, dim)).astype(np.float32) * 0.4
        # Inject realistic NoPE stationary channel bias in unrotated [64:256] + BOS token spike
        k_raw[:, :, :, 96] += 4.5
        k_raw[:, :, 0, :] *= 2.5
        v_raw = rng.standard_normal((bsz, h_kv, seq_len, dim)).astype(np.float32) * 0.5
        # Sigmoid output gate shuts off ~65% of idle head channels (`gate_raw = -2.5 -> sigmoid = 0.076`)
        gate_raw = np.where(rng.uniform(size=(bsz, h_q, seq_len, dim)) < 0.65, -2.6, 1.2).astype(np.float32)
        q_norm_eff = np.ones((dim,), dtype=np.float32) * 1.3
        k_norm_eff = np.ones((dim,), dtype=np.float32) * 1.3

        rep = audit_output_gated_partial_rope_attention_np(
            q_raw, k_raw, v_raw, gate_raw, q_norm_eff, k_norm_eff, rotary_dim=64, rope_theta=10_000_000.0
        )
        self.assertAlmostEqual(rep.k_norm_crest_factor, 1.0, places=5)
        self.assertGreater(rep.nope_key_dc_fraction, 0.85)
        self.assertGreater(rep.gate_shutoff_fraction_lt_0p15, 0.55)
        self.assertLess(rep.fp8_three_gauge_rmse, rep.fp8_stock_rmse)

    def test_cross_silicon_constant_96mib_l2_roofline_scaling_law(self) -> None:
        cold_hbm = analyze_cross_silicon_roofline_shift(working_set_mib=512.0, arithmetic_intensity_flops_per_byte=2.0)
        self.assertFalse(cold_hbm.is_l2_resident)
        self.assertEqual(cold_hbm.limiting_regime, "GDDR_PIN_BANDWIDTH_BOUND")
        self.assertAlmostEqual(cold_hbm.expected_5880_vs_l20_speedup, 960.0 / 864.0, places=4)
        self.assertAlmostEqual(cold_hbm.expected_blackwell_vs_5880_speedup, 1344.0 / 960.0, places=4)

        warm_l2 = analyze_cross_silicon_roofline_shift(working_set_mib=64.5, arithmetic_intensity_flops_per_byte=4.0)
        self.assertTrue(warm_l2.is_l2_resident)
        self.assertEqual(warm_l2.limiting_regime, "L2_RESIDENT_SM_THROUGHPUT_BOUND")
        self.assertAlmostEqual(warm_l2.expected_5880_vs_l20_speedup, 110.0 / 92.0, places=4)

    def test_triton_gated_deltanet_recurrent_step_fp32_and_fp8_gpu_parity(self) -> None:
        try:
            import torch
        except ImportError:
            raise unittest.SkipTest("torch not installed on CPU host")
        if not torch.cuda.is_available():
            raise unittest.SkipTest("CUDA GPU required")

        from polykern.triton_kernels import (
            dequantize_deltanet_state_fp8_torch,
            quantize_deltanet_state_fp8_torch,
            triton_gated_deltanet_recurrent_step,
        )

        rng = np.random.default_rng(20260705)
        bsz, h_k, h_v, d_k, d_v = 2, 16, 32, 128, 128
        q_np = rng.standard_normal((bsz, h_k, d_k)).astype(np.float32)
        k_np = rng.standard_normal((bsz, h_k, d_k)).astype(np.float32)
        v_np = rng.standard_normal((bsz, h_v, d_v)).astype(np.float32)
        g_np = -rng.uniform(0.01, 0.25, size=(bsz, h_v)).astype(np.float32)
        beta_np = rng.uniform(0.1, 0.85, size=(bsz, h_v)).astype(np.float32)
        s0_np = rng.standard_normal((bsz, h_v, d_k, d_v)).astype(np.float32) * 0.2

        ref_out, ref_s1 = reference_gated_deltanet_recurrent_step_np(q_np, k_np, v_np, g_np, beta_np, s0_np)

        device = "cuda"
        q_t = torch.tensor(q_np, device=device, dtype=torch.bfloat16)
        k_t = torch.tensor(k_np, device=device, dtype=torch.bfloat16)
        v_t = torch.tensor(v_np, device=device, dtype=torch.bfloat16)
        g_t = torch.tensor(g_np, device=device, dtype=torch.float32)
        beta_t = torch.tensor(beta_np, device=device, dtype=torch.float32)

        # 1) FP32 state path
        s_fp32 = torch.tensor(s0_np, device=device, dtype=torch.float32)
        out_fp32, hw32 = triton_gated_deltanet_recurrent_step(
            q_t, k_t, v_t, g_t, beta_t, s_fp32, return_hw_stats=True
        )
        self.assertEqual(hw32["n_spills"], 0)
        o32_np = out_fp32.float().cpu().numpy()
        s32_np = s_fp32.cpu().numpy()
        cos32 = float(np.sum(o32_np * ref_out) / (np.linalg.norm(o32_np) * np.linalg.norm(ref_out) + 1e-12))
        self.assertGreater(cos32, 0.9999)
        cos_s32 = float(np.sum(s32_np * ref_s1) / (np.linalg.norm(s32_np) * np.linalg.norm(ref_s1) + 1e-12))
        self.assertGreater(cos_s32, 0.9999)

        # 2) Per-Column FP8 E4M3FN state path (3.94x compressed)
        s_fp8, s_sc = quantize_deltanet_state_fp8_torch(torch.tensor(s0_np, device=device, dtype=torch.float32))
        out_fp8, hw8 = triton_gated_deltanet_recurrent_step(
            q_t, k_t, v_t, g_t, beta_t, s_fp8, state_scale=s_sc, return_hw_stats=True
        )
        self.assertEqual(hw8["n_spills"], 0)
        o8_np = out_fp8.float().cpu().numpy()
        s8_deq_np = dequantize_deltanet_state_fp8_torch(s_fp8, s_sc).cpu().numpy()
        cos8 = float(np.sum(o8_np * ref_out) / (np.linalg.norm(o8_np) * np.linalg.norm(ref_out) + 1e-12))
        self.assertGreater(cos8, 0.9985)
        cos_s8 = float(np.sum(s8_deq_np * ref_s1) / (np.linalg.norm(s8_deq_np) * np.linalg.norm(ref_s1) + 1e-12))
        self.assertGreater(cos_s8, 0.9985)

    def test_triton_gated_deltanet_zero_clone_tree_verify_and_commit_gpu_parity(self) -> None:
        try:
            import torch
        except ImportError:
            raise unittest.SkipTest("torch not installed on CPU host")
        if not torch.cuda.is_available():
            raise unittest.SkipTest("CUDA GPU required")

        from polykern.triton_kernels import triton_gated_deltanet_tree_verify

        rng = np.random.default_rng(20260706)
        tree = build_polymorphic_multiplexed_tree(
            root_token=9,
            pld_branch=[14, 25, 36],
            neural_chains=[[14, 99], [47, 58], [71]],
            max_draft_nodes=7,
        )
        m_tree = tree.num_nodes
        anc_bits = encode_ancestor_bitmask_int32_np(tree.ancestor_mask_bool)
        anc_batch = np.stack([anc_bits, anc_bits], axis=0)
        win_bits = np.array([int(anc_bits[3]), int(anc_bits[6])], dtype=np.int32)

        bsz, h_k, h_v, d_k, d_v = 2, 16, 32, 128, 128
        q_np = rng.standard_normal((bsz, m_tree, h_k, d_k)).astype(np.float32)
        k_np = rng.standard_normal((bsz, m_tree, h_k, d_k)).astype(np.float32)
        v_np = rng.standard_normal((bsz, m_tree, h_v, d_v)).astype(np.float32)
        g_np = -rng.uniform(0.01, 0.30, size=(bsz, m_tree, h_v)).astype(np.float32)
        beta_np = rng.uniform(0.1, 0.85, size=(bsz, m_tree, h_v)).astype(np.float32)
        s0_np = rng.standard_normal((bsz, h_v, d_k, d_v)).astype(np.float32) * 0.25

        device = "cuda"
        q_t = torch.tensor(q_np, device=device, dtype=torch.bfloat16)
        k_t = torch.tensor(k_np, device=device, dtype=torch.bfloat16)
        v_t = torch.tensor(v_np, device=device, dtype=torch.bfloat16)
        g_t = torch.tensor(g_np, device=device, dtype=torch.float32)
        beta_t = torch.tensor(beta_np, device=device, dtype=torch.float32)

        # Reference on exact BF16-quantized q, k, v inputs
        ref_out, ref_s_commit = reference_gated_deltanet_tree_cloned_np(
            q_t.float().cpu().numpy(),
            k_t.float().cpu().numpy(),
            v_t.float().cpu().numpy(),
            g_np,
            beta_np,
            s0_np,
            anc_batch,
            win_anc_bitmask=win_bits,
        )

        s_gpu = torch.tensor(s0_np, device=device, dtype=torch.float32)
        anc_t = torch.tensor(anc_batch, device=device, dtype=torch.int32)
        win_t = torch.tensor(win_bits, device=device, dtype=torch.int32)

        # Step A: Read-only Zero-Clone tree verification (must NOT mutate s_gpu!)
        out_gpu, hw_v = triton_gated_deltanet_tree_verify(
            q_t, k_t, v_t, g_t, beta_t, s_gpu, anc_t, do_verify=True, return_hw_stats=True
        )
        self.assertEqual(hw_v["n_spills"], 0)
        self.assertLess(float(np.max(np.abs(s_gpu.cpu().numpy() - s0_np))), 1e-7)
        out_np = out_gpu.float().cpu().numpy()
        cos_v = float(np.sum(out_np * ref_out) / (np.linalg.norm(out_np) * np.linalg.norm(ref_out) + 1e-12))
        self.assertGreater(cos_v, 0.99999)

        # Step B: Zero-sync winning-branch commit into s_gpu
        _, hw_c = triton_gated_deltanet_tree_verify(
            q_t, k_t, v_t, g_t, beta_t, s_gpu, anc_t, win_anc_bitmask=win_t, do_verify=False, return_hw_stats=True
        )
        self.assertEqual(hw_c["n_spills"], 0)
        s_after = s_gpu.cpu().numpy()
        self.assertLess(float(np.max(np.abs(s_after - ref_s_commit))), 1e-5)


if __name__ == "__main__":
    unittest.main()
