"""Unit tests for v0.5 Polymorphic Multiplexed Speculative Tree (PMST),
Batch-Adaptive Roofline Tree Throttling, and the 10th Handwritten Triton 3.6 Kernel
(`triton_fused_rope_three_gauge_fp8_kv_append`).
"""

from __future__ import annotations

import unittest

import numpy as np

from polykern.pmst_and_flashinfer import (
    build_polymorphic_multiplexed_tree,
    greedy_tree_walk_verify,
    recommend_batch_adaptive_tree_budget,
    reference_fused_rope_three_gauge_fp8_append_np,
)


class TestPmstAndFlashInfer(unittest.TestCase):
    def test_pmst_prefix_trie_deduplication_and_ancestor_mask_invariants(self) -> None:
        tree = build_polymorphic_multiplexed_tree(
            root_token=42,
            pld_branch=[101, 202, 303, 404],
            neural_chains=[[101, 202, 999], [505, 606], [707]],
            max_draft_nodes=7,
        )
        self.assertEqual(tree.node_tokens[0], 42)
        self.assertEqual(tree.num_draft_nodes, 7)
        self.assertTrue(tree.has_pld_branch)

        root_children = dict(tree.children_map[0])
        self.assertEqual(set(root_children.keys()), {101, 505, 707})

        for idx in range(1, tree.num_nodes):
            p = tree.parent_indices[idx]
            self.assertTrue(0 <= p < idx)
            self.assertEqual(tree.node_depths[idx], tree.node_depths[p] + 1)

        mask = tree.ancestor_mask_bool
        self.assertEqual(mask.shape, (tree.num_nodes, tree.num_nodes))
        self.assertTrue(np.all(np.diag(mask)))
        self.assertTrue(np.all(mask[:, 0]))
        self.assertFalse(np.any(np.triu(mask, k=1)))

        idx_101 = root_children[101]
        idx_505 = root_children[505]
        self.assertFalse(bool(mask[idx_505, idx_101]))
        self.assertFalse(bool(mask[idx_101, idx_505]))

    def test_pmst_lossless_greedy_walk_eliminates_pld_false_positive_penalty(self) -> None:
        tree = build_polymorphic_multiplexed_tree(
            root_token=10,
            pld_branch=[88, 89, 90, 91],
            neural_chains=[[77, 78], [55, 56], [44]],
            max_draft_nodes=9,
        )
        root_ch = dict(tree.children_map[0])
        idx_55 = root_ch[55]
        ch_55 = dict(tree.children_map[idx_55])
        idx_56 = ch_55[56]

        target_preds = [9999] * tree.num_nodes
        target_preds[0] = 55
        target_preds[idx_55] = 56
        target_preds[idx_56] = 1234

        committed, path = greedy_tree_walk_verify(tree, target_preds)
        self.assertEqual(committed, [55, 56, 1234])
        self.assertEqual(path, [0, idx_55, idx_56])
        for step_i, node_i in enumerate(path):
            self.assertGreaterEqual(node_i, step_i)

    def test_batch_adaptive_tree_throttling_crossover(self) -> None:
        fwd_ms = {1: 15.0, 2: 15.1, 4: 15.3, 8: 15.6, 16: 16.4, 32: 19.5, 64: 28.0, 128: 49.0, 256: 92.0}
        draft_ms = {1: 0.55, 3: 0.95, 5: 1.15, 7: 1.25}
        exp_tok = {1: 1.32, 3: 1.62, 5: 1.82, 7: 1.98}

        best_b1, _ = recommend_batch_adaptive_tree_budget(1, fwd_ms, draft_ms, exp_tok)
        best_b8, _ = recommend_batch_adaptive_tree_budget(8, fwd_ms, draft_ms, exp_tok)
        best_b32, pts_b32 = recommend_batch_adaptive_tree_budget(32, fwd_ms, draft_ms, exp_tok)

        self.assertEqual(best_b1.draft_nodes, 7)
        self.assertGreater(best_b1.speedup_vs_standard_batch, 1.75)
        self.assertGreaterEqual(best_b8.speedup_vs_standard_batch, 1.0)

        fixed7_b32 = [p for p in pts_b32 if p.draft_nodes == 7][0]
        self.assertLess(fixed7_b32.speedup_vs_standard_batch, 0.85)
        self.assertLessEqual(best_b32.draft_nodes, 1)
        self.assertGreaterEqual(best_b32.speedup_vs_standard_batch, 1.0)

    def test_triton_fused_rope_three_gauge_fp8_append_gpu_parity(self) -> None:
        try:
            import torch
        except ImportError:
            raise unittest.SkipTest("torch not installed on CPU host")
        if not torch.cuda.is_available():
            raise unittest.SkipTest("CUDA GPU required")

        from polykern.triton_kernels import (
            build_hadamard_matrix_torch,
            triton_fused_rope_three_gauge_fp8_kv_append,
        )

        rng = np.random.default_rng(202605)
        bsz, h_kv, seq_len, dim = 2, 4, 192, 128
        k_np = rng.standard_normal((bsz, h_kv, seq_len, dim)).astype(np.float32) * 3.0
        v_np = rng.standard_normal((bsz, h_kv, seq_len, dim)).astype(np.float32) * 1.5
        dc_bias = rng.standard_normal((1, h_kv, 1, dim)).astype(np.float32) * 45.0
        k_np = k_np + dc_bias
        v_np[:, :, 0, 7] = 120.0

        angles = rng.uniform(-np.pi, np.pi, size=(1, 1, seq_len, dim // 2)).astype(np.float32)
        angles_full = np.concatenate([angles, angles], axis=-1)
        cos_np = np.cos(angles_full).astype(np.float32)
        sin_np = np.sin(angles_full).astype(np.float32)

        k_rope_ref = k_np * cos_np + np.concatenate([-k_np[..., 64:], k_np[..., :64]], axis=-1) * sin_np
        mu_np = np.mean(k_rope_ref, axis=2, keepdims=True)

        kq_ref, vq_ref, ks_ref, vs_ref = reference_fused_rope_three_gauge_fp8_append_np(
            k_np, v_np, cos_np, sin_np, mu_np, block_n=64
        )
        kdeq_ref = kq_ref * np.repeat(ks_ref, 64, axis=2)[:, :, :seq_len, None]
        vdeq_ref = vq_ref * np.repeat(vs_ref, 64, axis=2)[:, :, :seq_len, None]

        k_t = torch.tensor(k_np, device="cuda", dtype=torch.bfloat16)
        v_t = torch.tensor(v_np, device="cuda", dtype=torch.bfloat16)
        cos_t = torch.tensor(cos_np, device="cuda", dtype=torch.bfloat16)
        sin_t = torch.tensor(sin_np, device="cuda", dtype=torch.bfloat16)
        mu_t = torch.tensor(mu_np, device="cuda", dtype=torch.bfloat16)
        h_mat = build_hadamard_matrix_torch(dim, device="cuda", dtype=torch.bfloat16)

        (k_fp8, v_fp8, k_ts, v_ts), hw = triton_fused_rope_three_gauge_fp8_kv_append(
            k_t, v_t, cos_t, sin_t, mu_t, h_mat, block_n=64, return_hw_stats=True
        )
        self.assertEqual(hw["n_spills"], 0)

        ks_exp = k_ts.float().repeat_interleave(64, dim=2)[:, :, :seq_len].unsqueeze(-1)
        vs_exp = v_ts.float().repeat_interleave(64, dim=2)[:, :, :seq_len].unsqueeze(-1)
        kdeq_gpu = (k_fp8.float() * ks_exp).cpu().numpy()
        vdeq_gpu = (v_fp8.float() * vs_exp).cpu().numpy()

        cos_k = float(np.sum(kdeq_gpu * kdeq_ref) / (np.linalg.norm(kdeq_gpu) * np.linalg.norm(kdeq_ref) + 1e-12))
        cos_v = float(np.sum(vdeq_gpu * vdeq_ref) / (np.linalg.norm(vdeq_gpu) * np.linalg.norm(ref_v := vdeq_ref) + 1e-12))
        self.assertGreater(cos_k, 0.999)
        self.assertGreater(cos_v, 0.999)


if __name__ == "__main__":
    unittest.main()
