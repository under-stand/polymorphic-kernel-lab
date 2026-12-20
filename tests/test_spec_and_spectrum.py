import unittest

import numpy as np

from polykern.spec_and_spectrum import (
    analyze_self_speculative_speedup,
    apply_isotropic_whitening,
    cramer_wold_epps_pulley_sigreg,
    participation_ratio_effective_dim,
    ptgs_entropy_adaptive_temperature,
    unbiased_pass_at_k,
)


class TestSpecAndSpectrumInvariants(unittest.TestCase):
    def test_sigreg_distinguishes_isotropic_gaussian_and_exposes_fullspace_whitening_trap(self) -> None:
        rng = np.random.default_rng(20261220)
        n_samples, dim, true_k = 512, 128, 8

        # True semantic clusters live in an 8-D subspace; remaining 120 dims are nuisance noise!
        latents_8d = rng.normal(scale=2.5, size=(n_samples, true_k))
        anchors = np.zeros((n_samples, dim), dtype=np.float64)
        anchors[:, :true_k] = latents_8d

        view1 = anchors + rng.normal(scale=0.04, size=(n_samples, dim))
        view2 = anchors + rng.normal(scale=0.04, size=(n_samples, dim))

        d_eff, _ = participation_ratio_effective_dim(view1)
        self.assertLess(d_eff, 12.0)

        # Raw anisotropic embeddings strongly violate N(0, I_d) under SIGReg Epps-Pulley test
        sig_raw = cramer_wold_epps_pulley_sigreg(view1, num_slices=64)
        self.assertGreater(sig_raw, 0.05)

        # Full-space ZCA whitening achieves SIGReg ~ 0 on R^128, BUT blows up the 120 noise dims,
        # collapsing positive-pair top-1 nearest-neighbor retrieval!
        w_full_1 = apply_isotropic_whitening(view1, view1, bottleneck_k=None, eps=1e-7)
        w_full_2 = apply_isotropic_whitening(view1, view2, bottleneck_k=None, eps=1e-7)
        sig_full = cramer_wold_epps_pulley_sigreg(w_full_1, num_slices=64)
        self.assertLess(sig_full, 0.01)

        def top1_retrieval_acc(q_emb: np.ndarray, k_emb: np.ndarray) -> float:
            qn = q_emb / (np.linalg.norm(q_emb, axis=1, keepdims=True) + 1e-12)
            kn = k_emb / (np.linalg.norm(k_emb, axis=1, keepdims=True) + 1e-12)
            sim = qn @ kn.T
            preds = np.argmax(sim, axis=1)
            return float(np.mean(preds == np.arange(q_emb.shape[0])))

        acc_raw = top1_retrieval_acc(view1, view2)
        acc_full_iso = top1_retrieval_acc(w_full_1, w_full_2)

        # Bottlenecked k=8 subspace isotropy BOTH satisfies SIGReg on R^8 AND preserves 100% retrieval!
        w_sub_1 = apply_isotropic_whitening(view1, view1, bottleneck_k=true_k, eps=1e-7)
        w_sub_2 = apply_isotropic_whitening(view1, view2, bottleneck_k=true_k, eps=1e-7)
        sig_sub = cramer_wold_epps_pulley_sigreg(w_sub_1, num_slices=64)
        acc_sub_iso = top1_retrieval_acc(w_sub_1, w_sub_2)

        self.assertGreater(acc_raw, 0.99)
        self.assertLess(acc_full_iso, 0.25)  # Collapsed by isotropic noise amplification!
        self.assertLess(sig_sub, 0.01)
        self.assertGreater(acc_sub_iso, 0.99)

    def test_self_speculative_speedup_crossover(self) -> None:
        # Naive early exit at L=14/28 with alpha=0.10 and gamma=4 is a net slowdown (< 0.45x)!
        slow = analyze_self_speculative_speedup(14, 28, gamma=4, accept_rate=0.10, suffix_only_verify=True)
        self.assertLess(slow.theoretical_speedup, 0.45)

        # Ridge Plato-Spec at L=14/28 with alpha=0.88 and gamma=4 + suffix-only verify beats full-recompute!
        fast_suffix = analyze_self_speculative_speedup(14, 28, gamma=4, accept_rate=0.88, suffix_only_verify=True)
        full_recomp = analyze_self_speculative_speedup(14, 28, gamma=4, accept_rate=0.88, suffix_only_verify=False)
        self.assertGreater(fast_suffix.theoretical_speedup, 1.25)
        self.assertGreater(fast_suffix.theoretical_speedup, full_recomp.theoretical_speedup)

    def test_pass_at_k_and_ptgs_entropy_tempering(self) -> None:
        self.assertAlmostEqual(unbiased_pass_at_k(16, 4, 1), 0.25)
        self.assertGreater(unbiased_pass_at_k(16, 4, 8), 0.90)

        # Sharp peak logit -> low entropy -> low temperature (~tau_min)
        sharp_logits = np.array([12.0, 0.0, -1.0, -2.0])
        tau_low, h_low = ptgs_entropy_adaptive_temperature(sharp_logits)
        # Multi-modal ambiguous branch -> high entropy -> opens exploration temperature (~tau_max)
        branch_logits = np.array([2.0, 1.95, 1.90, 1.85, 1.80, -5.0])
        tau_high, h_high = ptgs_entropy_adaptive_temperature(branch_logits)

        self.assertLess(h_low, 0.05)
        self.assertGreater(h_high, 1.50)
        self.assertLess(tau_low, 0.45)
        self.assertGreater(tau_high, 0.85)


if __name__ == "__main__":
    unittest.main()
