import unittest

import numpy as np

from polykern.plasd import (
    analyze_dual_stream_lookahead_timeline,
    average_row_cosine,
    chain_procrustes_keys,
    fit_orthogonal_procrustes_key,
    select_shared_kv_blocks_np,
)


class TestPlasdProcrustesAndLookahead(unittest.TestCase):
    def test_procrustes_recovers_rotated_scaled_subspace_and_chaining(self) -> None:
        rng = np.random.default_rng(20261220)
        n_cal, n_test, dim = 512, 128, 64

        # Latent "Platonic" representation Z, mapped into spaces A, B, C via random orthogonal maps
        z_cal = rng.normal(size=(n_cal, dim)).astype(np.float32)
        z_test = rng.normal(size=(n_test, dim)).astype(np.float32)

        q_a, _ = np.linalg.qr(rng.normal(size=(dim, dim)))
        q_b, _ = np.linalg.qr(rng.normal(size=(dim, dim)))
        q_c, _ = np.linalg.qr(rng.normal(size=(dim, dim)))

        a_cal = 1.7 * (z_cal @ q_a.astype(np.float32)) + 0.3
        b_cal = 0.8 * (z_cal @ q_b.astype(np.float32)) - 0.5 + rng.normal(scale=0.03, size=(n_cal, dim)).astype(np.float32)
        c_cal = 2.2 * (z_cal @ q_c.astype(np.float32)) + 0.1 + rng.normal(scale=0.03, size=(n_cal, dim)).astype(np.float32)

        a_test = 1.7 * (z_test @ q_a.astype(np.float32)) + 0.3
        b_test = 0.8 * (z_test @ q_b.astype(np.float32)) - 0.5
        c_test = 2.2 * (z_test @ q_c.astype(np.float32)) + 0.1

        # Raw unaligned cosine is ~0
        self.assertLess(abs(average_row_cosine(a_test, b_test)), 0.15)

        key_ab = fit_orthogonal_procrustes_key(a_cal, b_cal)
        b_hat = key_ab.transform(a_test)
        self.assertGreater(average_row_cosine(b_hat, b_test), 0.995)

        # Rank-32 compressed Plato's Key retains strong alignment
        key_ab_r32 = fit_orthogonal_procrustes_key(a_cal, b_cal, rank=32)
        self.assertGreater(average_row_cosine(key_ab_r32.transform(a_test), b_test), 0.70)

        # Chaining A -> B -> C retains > 99% of direct A -> C cosine alignment
        key_bc = fit_orthogonal_procrustes_key(b_cal, c_cal)
        key_ac = fit_orthogonal_procrustes_key(a_cal, c_cal)
        cos_direct = average_row_cosine(key_ac.transform(a_test), c_test)
        cos_chained = average_row_cosine(chain_procrustes_keys(key_ab, key_bc).transform(a_test), c_test)
        self.assertGreater(cos_chained / cos_direct, 0.99)

    def test_identity_gauge_ridge_procrustes_prevents_rank_deficient_nullspace_scrambling(self) -> None:
        rng = np.random.default_rng(99)
        # Rank-deficient signal (rank 12) + tiny 1e-3 thermal noise in dims 12..63 (Marchenko-Pastur regime N < d!)
        n_cal, dim = 16, 64
        x_cal = rng.normal(scale=1e-3, size=(n_cal, dim)).astype(np.float32)
        x_cal[:, :12] += rng.normal(scale=1.0, size=(n_cal, 12)).astype(np.float32)
        y_cal = 1.4 * x_cal + rng.normal(scale=2e-3, size=(n_cal, dim)).astype(np.float32)

        # Rare factual entity lives partly in uncalibrated subspace dims 32..63!
        entity_x = np.zeros((4, dim), dtype=np.float32)
        entity_x[:, 32:] = rng.normal(size=(4, 32)).astype(np.float32)
        entity_y_true = 1.4 * entity_x

        unreg_key = fit_orthogonal_procrustes_key(x_cal, y_cal, center=False, ridge_lambda=0.0)
        ridge_key = fit_orthogonal_procrustes_key(x_cal, y_cal, center=False, ridge_lambda=0.15)

        # Ridge key remains STRICTLY ORTHOGONAL (R^T R = I_d) while preserving rare entity subspace!
        np.testing.assert_allclose(
            ridge_key.rotation.T @ ridge_key.rotation, np.eye(dim), atol=1e-5
        )
        self.assertGreater(average_row_cosine(ridge_key.transform(entity_x), entity_y_true), 0.999)
        self.assertLess(average_row_cosine(unreg_key.transform(entity_x), entity_y_true), 0.50)

    def test_shared_kv_block_selection_finds_needle_under_gqa(self) -> None:
        rng = np.random.default_rng(7)
        bsz, h_kv, group, num_blocks, block_size, dim = 1, 2, 6, 32, 16, 32
        k_blocks = rng.normal(scale=0.3, size=(bsz, h_kv, num_blocks, block_size, dim)).astype(np.float32)
        q_grp = rng.normal(scale=0.3, size=(bsz, h_kv, group, dim)).astype(np.float32)

        # Plant a sharp needle at block 13, slot 7 aligned with query head g=4 of kv_head 0
        needle = q_grp[0, 0, 4] * 12.0
        k_blocks[0, 0, 13, 7] = needle

        sel = select_shared_kv_blocks_np(q_grp, k_blocks, top_blocks=6, sink_blocks=1, window_blocks=2)
        self.assertEqual(sel.shape, (1, 2, 6))
        # Must keep sink block 0, trailing window blocks 30, 31, AND planted needle block 13!
        kept_h0 = set(sel[0, 0].tolist())
        self.assertTrue({0, 13, 30, 31}.issubset(kept_h0))

    def test_dual_stream_lookahead_hides_pcie_dma_behind_compute(self) -> None:
        # 28-layer model where per-layer compute (140 us) >= per-layer PCIe H2D DMA (110 us)
        rep_sync = analyze_dual_stream_lookahead_timeline(28, 0, 140.0, 110.0)
        rep_la2 = analyze_dual_stream_lookahead_timeline(28, 2, 140.0, 110.0)

        self.assertEqual(rep_sync.dma_stall_hidden_fraction, 0.0)
        # Only the initial 2 bootstrap layers expose DMA; 26/28 = 92.86% of DMA latency is hidden!
        self.assertGreater(rep_la2.dma_stall_hidden_fraction, 0.92)
        self.assertGreater(rep_la2.end_to_end_speedup, 1.65)


if __name__ == "__main__":
    unittest.main()
