#!/usr/bin/env python3
"""Unit tests for polymorphic-kernel-lab v1.7.0 (Kernels #31-#32 & C22-C25)."""

from __future__ import annotations

import unittest

import numpy as np

from polykern.frontier_v17 import (
    audit_arithmetic_tensor_preorder_equivalence_np,
    audit_causal_do_asymmetry_and_landauer_np,
    audit_cortex_frozen_organ_red_flags_np,
    audit_layered_svg_and_synthid_robustness_np,
    audit_tcsexam_premise_soundness_verifier_np,
    build_mdct_basis_np,
    make_synthid_midband_key_np,
    reconcile_inference_unit_economics_np,
    run_bttf_sqlite_rtl_waveform_debug_np,
    run_evoforest_clustering_pareto_np,
    simulate_hamo_mirl_agent_triad_np,
    smeans_spherical_energy_step_ref_np,
)

try:
    import torch
    from polykern.triton_kernels import (
        build_mdct_princen_bradley_basis_torch,
        overlap_add_50pct_torch,
        triton_mdct_codeaudio_synthid,
        triton_smeans_spherical_energy_step,
    )

    HAS_CUDA_TRITON = torch.cuda.is_available()
except Exception:
    torch = None
    HAS_CUDA_TRITON = False


class TestFrontierV17CPUInvariants(unittest.TestCase):
    def test_v17_smeans_ref_reduces_to_exact_euclidean_kmeans_at_zero_reg(self):
        rng = np.random.default_rng(1)
        x = rng.normal(size=(128, 16))
        c = rng.normal(size=(8, 16))
        labels, scores, _ = smeans_spherical_energy_step_ref_np(x, c, lambda_e=0.0, gamma_s=0.0, lr=1.0)
        d2 = np.sum((x[:, None, :] - c[None, :, :]) ** 2, axis=-1)
        self.assertTrue(np.array_equal(labels, np.argmin(d2, axis=1)))
        # ||x-c||^2 = ||x||^2 - (2<x,c> - ||c||^2)
        recon_d2 = np.sum(x ** 2, axis=1) - scores
        self.assertLess(float(np.max(np.abs(recon_d2 - np.min(d2, axis=1)))), 1e-11)

    def test_v17_evoforest_smeans_beats_lloyd_8ep_on_anisotropic_hubs(self):
        rep = run_evoforest_clustering_pareto_np(n_points=1024, n_clusters=16, dim=64, seed=17)
        self.assertTrue(rep["smeans_evoforest_beats_lloyd_8ep_cosine"])
        self.assertTrue(rep["smeans_evoforest_beats_lloyd_8ep_entropy"])
        self.assertTrue(rep["smeans_2ep_fewer_dead_clusters"])
        self.assertGreaterEqual(len(rep["evoforest_pareto_front"]), 1)

    def test_v17_ritonchain_unit_economics_shows_large_cost_reduction(self):
        rep = reconcile_inference_unit_economics_np()
        self.assertGreater(rep["max_cost_reduction_x"], 30.0)
        by_name = {r["regime"]: r for r in rep["rows"]}
        self.assertGreater(
            by_name["RTX_PRO_5000_MLA_K28_128K"]["max_kv_concurrency"],
            by_name["RTX_PRO_5000_BF16_M1"]["max_kv_concurrency"],
        )

    def test_c22_mdct_tdac_exact_svg_isolation_and_synthid_auroc(self):
        rep = audit_layered_svg_and_synthid_robustness_np(n_clips=30, seed=22)
        self.assertLess(rep["tdac_lossless_max_err"], 1e-12)
        self.assertGreater(rep["tdac_lossless_snr_db"], 130.0)
        self.assertFalse(rep["svg_bg_layer_drift"])
        self.assertFalse(rep["svg_alpha_subject_drift"])
        self.assertTrue(rep["svg_live_text_editable"])
        self.assertEqual(rep["synthid_auroc_clean"], 1.0)
        self.assertGreaterEqual(rep["synthid_auroc_quant8_plus_noise"], 0.99)

    def test_c23_cortex_random_organ_control_exposes_adapter_confound(self):
        rep = audit_cortex_frozen_organ_red_flags_np(seed=23)
        self.assertGreater(rep["cortex_sup_adapter_donor_organ_acc"], 0.70)
        # Supervised adapters let even a RANDOM frozen orthogonal organ score nearly as high!
        self.assertLess(rep["adapter_confound_gap"], 0.25)
        # Only zero-label alignment (no host task labels) isolates the true donor organ value
        self.assertTrue(rep["organ_attribution_confirmed_only_without_sup_head"])

    def test_c24_arithmetic_tensor_preorder_equivalence_and_gl2z_invariance(self):
        rep = audit_arithmetic_tensor_preorder_equivalence_np(n_tensors=18, seed=24)
        self.assertEqual(rep["max_gl2z_det_drift"], 0)
        self.assertEqual(rep["max_gl2z_padic_gcd_val_drift"], 0)
        self.assertEqual(rep["kendall_tau_alpoge_vs_openai_inf"], 1.0)
        self.assertLess(rep["max_abs_height_diff_alpoge_vs_openai"], 1e-11)

    def test_c24_tcsexam_shepherd_gate_blocks_witness_and_vacuous_premise_spoofs(self):
        rep = audit_tcsexam_premise_soundness_verifier_np()
        self.assertGreater(rep["soft_heuristic_judge"]["false_pass_rate"], 0.5)
        self.assertGreater(rep["syntax_only_formal_gate"]["false_pass_rate"], 0.3)
        self.assertEqual(rep["tcsexam_plus_premise_shepherd_gate"]["valid_recall"], 1.0)
        self.assertEqual(rep["tcsexam_plus_premise_shepherd_gate"]["false_pass_rate"], 0.0)

    def test_c25_causal_do_asymmetry_landauer_and_causalwam_ood(self):
        rep = audit_causal_do_asymmetry_and_landauer_np(seed=25)
        self.assertLess(rep["mi_symmetry_gap"], 1e-12)
        self.assertGreater(rep["do_causal_x_to_y"], 0.2)
        self.assertEqual(rep["do_causal_y_to_x"], 0.0)
        self.assertGreater(rep["landauer_min_work_kbt"], 0.2)
        self.assertGreater(rep["causalwam_interventional_ood_acc"], 0.90)
        self.assertLess(rep["causalwam_erm_ood_acc"], 0.40)

    def test_c25_bttf_sqlite_rtl_debugger_beats_truncated_vcd(self):
        rep = run_bttf_sqlite_rtl_waveform_debug_np(n_cycles=4096)
        self.assertEqual(rep["sqlite_exact_accuracy"], 1.0)
        self.assertEqual(rep["raw_vcd_truncated_accuracy"], 0.0)
        self.assertGreater(rep["payload_compression_x"], 40.0)

    def test_c25_hamo_mirl_agent_triad_gains(self):
        rep = simulate_hamo_mirl_agent_triad_np()
        self.assertGreaterEqual(rep["mirl_rollout_savings_x"], 4.0)
        self.assertGreater(rep["hamo_context_savings_x"], 2.0)
        self.assertGreater(rep["hamo_dual_speed_retention"], rep["naive_online_ft_retention"])


@unittest.skipUnless(HAS_CUDA_TRITON, "Requires CUDA GPU + Triton")
class TestFrontierV17GPUKernels(unittest.TestCase):
    def test_kernel31_smeans_zero_spills_and_fp64_label_parity(self):
        torch.manual_seed(31)
        x = torch.randn(2048, 128, device="cuda", dtype=torch.float32)
        c = torch.randn(64, 128, device="cuda", dtype=torch.float32)
        (lbl, scores, _), hw = triton_smeans_spherical_energy_step(
            x, c, lambda_e=0.35, gamma_s=0.8, lr=0.9, accumulate=True, return_hw_stats=True
        )
        self.assertEqual(hw["n_spills"], 0)
        ref_lbl, ref_scores, _ = smeans_spherical_energy_step_ref_np(
            x.cpu().numpy(), c.cpu().numpy(), lambda_e=0.35, gamma_s=0.8, lr=0.9
        )
        agree = float(np.mean(lbl.cpu().numpy() == ref_lbl))
        self.assertGreater(agree, 0.995)
        self.assertLess(float(np.max(np.abs(scores.cpu().numpy() - ref_scores))), 1e-2)

    def test_kernel31_smeans_centroid_accumulation_monotone(self):
        torch.manual_seed(32)
        true_c = torch.randn(16, 64, device="cuda", dtype=torch.float32) * 2.0
        ids = torch.randint(0, 16, (1024,), device="cuda")
        x = true_c[ids] + 0.25 * torch.randn(1024, 64, device="cuda", dtype=torch.float32)
        c = x[:16].clone()
        _, s0, c1 = triton_smeans_spherical_energy_step(x, c, lambda_e=0.0, gamma_s=0.0, lr=1.0, accumulate=True)
        _, s1, _ = triton_smeans_spherical_energy_step(x, c1, lambda_e=0.0, gamma_s=0.0, lr=1.0, accumulate=False)
        self.assertGreater(float(s1.mean().item()), float(s0.mean().item()))

    def test_kernel32_mdct_tdac_zero_spills_and_high_snr_reconstruction(self):
        m_bins = 64
        n_frames = 256
        sig_len = (n_frames + 1) * m_bins
        t = torch.arange(sig_len, device="cuda", dtype=torch.float64) / 44100.0
        sig = (
            0.6 * torch.sin(2.0 * np.pi * 440.0 * t)
            + 0.3 * torch.cos(2.0 * np.pi * 1320.0 * t)
        ).float()
        frames = torch.stack([sig[i * m_bins : i * m_bins + 2 * m_bins] for i in range(n_frames)], dim=0)
        basis = build_mdct_princen_bradley_basis_torch(m_bins=m_bins, device="cuda")
        wm_key = torch.tensor(make_synthid_midband_key_np(m_bins), device="cuda", dtype=torch.float32)

        (_, recon_frames, _), hw = triton_mdct_codeaudio_synthid(
            frames, basis, wm_key, wm_strength=0.0, quant_max=0.0, return_hw_stats=True
        )
        self.assertEqual(hw["n_spills"], 0)
        recon_sig = overlap_add_50pct_torch(recon_frames)
        ref_int = sig[m_bins : n_frames * m_bins]
        rec_int = recon_sig[m_bins : n_frames * m_bins]
        err = ref_int - rec_int
        snr_db = float(10.0 * torch.log10((ref_int.pow(2).sum() + 1e-30) / (err.pow(2).sum() + 1e-30)).item())
        self.assertGreater(snr_db, 80.0)

    def test_kernel32_codeaudio_quant_and_synthid_watermark_detection(self):
        torch.manual_seed(33)
        m_bins = 64
        n_frames = 256
        frames = torch.randn(n_frames, 2 * m_bins, device="cuda", dtype=torch.float32) * 0.4
        basis = build_mdct_princen_bradley_basis_torch(m_bins=m_bins, device="cuda")
        wm_key = torch.tensor(make_synthid_midband_key_np(m_bins), device="cuda", dtype=torch.float32)

        (_, _, z_neg), hw_n = triton_mdct_codeaudio_synthid(
            frames, basis, wm_key, wm_strength=0.0, quant_max=127.0, return_hw_stats=True
        )
        (_, _, z_pos), hw_p = triton_mdct_codeaudio_synthid(
            frames, basis, wm_key, wm_strength=0.35, quant_max=127.0, return_hw_stats=True
        )
        self.assertEqual(hw_n["n_spills"], 0)
        self.assertEqual(hw_p["n_spills"], 0)
        z_clip_neg = float(z_neg.mean().item() * (n_frames ** 0.5))
        z_clip_pos = float(z_pos.mean().item() * (n_frames ** 0.5))
        self.assertLess(abs(z_clip_neg), 3.0)
        self.assertGreater(z_clip_pos, 10.0)


if __name__ == "__main__":
    unittest.main()
