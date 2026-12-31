#!/usr/bin/env python3
"""Unit tests for polymorphic-kernel-lab v1.4.0 (C16-C18 CPU invariants + Kernel #27 CUDA parity)."""

from __future__ import annotations

import math
import unittest

import numpy as np

from polykern.frontier_v14 import (
    absorbed_mla_int4_fp8_reference_np,
    analyze_thin_matmul_roofline_vs_fmm_np,
    audit_fisher_rao_reparameterization_invariance_np,
    compare_1m_hybrid_kv_architectures_np,
    decompose_vat_tacit_preference_gap_np,
    evaluate_segmented_think_kl_dissociation_np,
    evaluate_so3_jepa_vs_pixel_equirectangular_np,
    fisher_rao_distance_np,
)

try:
    import torch
    from polykern.triton_kernels import (
        quantize_absorbed_mla_int4_fp8_cache,
        triton_absorbed_mla_int4_fp8_decode,
    )

    HAS_CUDA_TRITON = torch.cuda.is_available()
except Exception:
    torch = None
    HAS_CUDA_TRITON = False


class TestFrontierV14CPUInvariants(unittest.TestCase):
    def test_c16_segmented_think_kl_eliminates_dissociation(self):
        # High uniform KL (beta_think=beta_ans=3.0) lets shortcut prior override derived CoT
        hi_kl = evaluate_segmented_think_kl_dissociation_np(beta_think=3.0, beta_ans=3.0)
        # Segmented KL (gentle beta_think=1.2 keeps CoT exploration, tight answer anchor beta_ans=0.35 kills contradiction)
        seg = evaluate_segmented_think_kl_dissociation_np(beta_think=1.2, beta_ans=0.35)
        self.assertLess(seg["dissociation_given_correct_cot"], hi_kl["dissociation_given_correct_cot"])
        self.assertGreater(seg["answer_acc"], hi_kl["answer_acc"] + 0.15)
        self.assertLess(seg["dissociation_rate"], 0.05)

    def test_c16_vat_orthogonal_decomposition_and_goodhart_drop(self):
        rng = np.random.default_rng(7)
        n, d = 64, 16
        H = rng.normal(size=(n, d))
        w_v, w_a, w_t = rng.normal(size=d), rng.normal(size=d), rng.normal(size=d)
        res = decompose_vat_tacit_preference_gap_np(H, w_v, w_a, w_t, kl_betas=(0.0, 0.25, 0.5, 1.0, 2.0, 4.0, 8.0))
        self.assertLess(res["orthogonality_max_err"], 1e-12)
        va_scores = [r["va_score"] for r in res["curve"]]
        for i in range(len(va_scores) - 1):
            self.assertLessEqual(va_scores[i], va_scores[i + 1] + 1e-12)
        self.assertGreater(res["tacit_drop_at_max_beta"], 0.05)

    def test_c17_absorbed_mla_reference_finite_and_normalized(self):
        rng = np.random.default_rng(11)
        q_n = rng.normal(size=(2, 8, 256)) * 0.1
        c_kv = rng.normal(size=(2, 64, 256)) * 0.3
        q_r = rng.normal(size=(2, 8, 64)) * 0.1
        k_r = rng.normal(size=(2, 64, 64)) * 0.3
        out, meta = absorbed_mla_int4_fp8_reference_np(q_n, c_kv, q_r, k_r, sm_scale=(256 + 64) ** -0.5)
        self.assertEqual(out.shape, (2, 8, 256))
        self.assertTrue(np.all(np.isfinite(out)))
        self.assertEqual(meta["c_q_uint"].dtype, np.uint8)

    def test_c17_thin_matmul_fmm_loses_in_memory_bound_regime(self):
        res = analyze_thin_matmul_roofline_vs_fmm_np(n_dim=4096, k_list=(1, 4, 16, 64))
        for r in res["rows"]:
            self.assertTrue(r["is_memory_bound"])
            self.assertLess(r["fmm_vs_bf16_speedup_x"], 0.6)
            self.assertGreater(r["lowbit_vs_bf16_speedup_x"], 2.4)

    def test_c17_1m_hybrid_kv_qwen4_k27_smallest_footprint(self):
        res = compare_1m_hybrid_kv_architectures_np(seq_len=1_048_576)
        by_name = {a["name"]: a for a in res["architectures"]}
        self.assertEqual(res["bytes_per_tok_mla_k27"], 354)
        self.assertLess(
            by_name["Qwen4_30GDN_FP8_10MLA_K27_INT4FP8"]["total_gib"],
            by_name["NemotronCascade_23Mamba2_6GQA8_BF16"]["total_gib"],
        )
        self.assertGreater(by_name["Qwen4_30GDN_FP8_10MLA_K27_INT4FP8"]["vs_dense_compression_x"], 40.0)

    def test_c18_fisher_rao_metric_exact_identity_and_symmetry(self):
        p = np.array([0.2, 0.5, 0.3], dtype=np.float64)
        q = np.array([0.6, 0.1, 0.3], dtype=np.float64)
        self.assertAlmostEqual(fisher_rao_distance_np(p, p), 0.0, places=7)
        self.assertAlmostEqual(fisher_rao_distance_np(p, q), fisher_rao_distance_np(q, p), places=12)
        e0 = np.array([1.0, 0.0, 0.0])
        e1 = np.array([0.0, 1.0, 0.0])
        self.assertAlmostEqual(fisher_rao_distance_np(e0, e1), math.pi, places=12)

    def test_c18_fisher_rao_reparameterization_invariance_vs_euclidean(self):
        rng = np.random.default_rng(23)
        logits = rng.normal(scale=1.8, size=(24, 10))
        res = audit_fisher_rao_reparameterization_invariance_np(logits, cubic_warp_alpha=0.35)
        self.assertLess(res["max_coord_inversion_err"], 1e-12)
        self.assertLess(res["max_fisher_rao_invariance_err"], 1e-11)
        self.assertEqual(res["fisher_rao_nn1_preservation"], 1.0)
        self.assertLess(res["euclidean_nn1_preservation"], 0.95)

    def test_c18_so3_jepa_beats_polar_stretched_pixel_matching(self):
        res = evaluate_so3_jepa_vs_pixel_equirectangular_np(num_views=48, dim=32, seed=42)
        self.assertGreater(res["so3_jepa_top1"], res["erp_pixel_top1"] + 0.20)


@unittest.skipUnless(HAS_CUDA_TRITON, "CUDA + Triton required for Kernel #27 tests")
class TestFrontierV14CUDAKernel27(unittest.TestCase):
    def _run_parity(self, bsz=2, h_q=16, t_len=256, d_c=512, d_r=64, split_k=4, rope_dtype=None):
        torch.manual_seed(1234)
        q_nope = torch.randn((bsz, h_q, d_c), device="cuda", dtype=torch.bfloat16) * 0.2
        c_kv = torch.randn((bsz, t_len, d_c), device="cuda", dtype=torch.bfloat16) * 0.3
        q_rope = torch.randn((bsz, h_q, d_r), device="cuda", dtype=torch.bfloat16) * 0.2
        k_rope = torch.randn((bsz, t_len, d_r), device="cuda", dtype=torch.bfloat16) * 0.3
        sm_scale = (d_c + d_r) ** -0.5

        c_packed, c_scale, k_rope_q, k_rope_scale = quantize_absorbed_mla_int4_fp8_cache(
            c_kv, k_rope, rope_dtype=rope_dtype
        )
        out, hw = triton_absorbed_mla_int4_fp8_decode(
            q_nope,
            c_packed,
            c_scale,
            q_rope,
            k_rope_q,
            k_rope_scale,
            sm_scale=sm_scale,
            split_k=split_k,
            return_hw_stats=True,
        )
        self.assertEqual(hw["n_spills"], 0, f"Unexpected spills: {hw}")
        self.assertTrue(torch.isfinite(out).all())

        # Reference via exact FP64 NumPy on small lengths or PyTorch dequantized FP32
        c_deq = (
            torch.stack(
                [
                    ((c_packed.to(torch.int32) & 15) - 8),
                    (((c_packed.to(torch.int32) >> 4) & 15) - 8),
                ],
                dim=-1,
            )
            .reshape(bsz, t_len, d_c // 32, 32)
            .float()
            * c_scale.float().unsqueeze(-1)
        ).reshape(bsz, t_len, d_c)
        kr_deq = k_rope_q.float() * k_rope_scale.float().unsqueeze(-1)
        scores = (
            torch.einsum("bhc,btc->bht", q_nope.float(), c_deq)
            + torch.einsum("bhr,btr->bht", q_rope.float(), kr_deq)
        ) * sm_scale
        probs = torch.softmax(scores, dim=-1)
        ref = torch.einsum("bht,btc->bhc", probs, c_deq)
        cos = float(torch.nn.functional.cosine_similarity(out.float().reshape(1, -1), ref.reshape(1, -1)).item())
        self.assertGreater(cos, 0.9999, f"cos={cos}")
        return out, hw

    def test_kernel27_dc512_splitk4_zero_spills(self):
        self._run_parity(bsz=2, h_q=16, t_len=512, d_c=512, d_r=64, split_k=4)

    def test_kernel27_dc512_splitk1_no_reduce_zero_spills(self):
        self._run_parity(bsz=1, h_q=16, t_len=192, d_c=512, d_r=64, split_k=1)

    def test_kernel27_dc256_tail_and_empty_splits_zero_spills(self):
        self._run_parity(bsz=2, h_q=12, t_len=173, d_c=256, d_r=64, split_k=16)

    def test_kernel27_fp8_rope_vs_int8_rope_parity(self):
        if hasattr(torch, "float8_e4m3fn"):
            self._run_parity(bsz=2, h_q=16, t_len=256, d_c=512, d_r=64, split_k=8, rope_dtype=torch.float8_e4m3fn)
        self._run_parity(bsz=2, h_q=16, t_len=256, d_c=512, d_r=64, split_k=8, rope_dtype=torch.int8)

    def test_kernel27_cuda_graph_workspace_replay_exact(self):
        torch.manual_seed(99)
        bsz, h_q, t_len, d_c, d_r, sk = 2, 16, 1024, 512, 64, 8
        q_nope = torch.randn((bsz, h_q, d_c), device="cuda", dtype=torch.bfloat16) * 0.2
        c_kv = torch.randn((bsz, t_len, d_c), device="cuda", dtype=torch.bfloat16) * 0.3
        q_rope = torch.randn((bsz, h_q, d_r), device="cuda", dtype=torch.bfloat16) * 0.2
        k_rope = torch.randn((bsz, t_len, d_r), device="cuda", dtype=torch.bfloat16) * 0.3
        cp, cs, krq, krs = quantize_absorbed_mla_int4_fp8_cache(c_kv, k_rope)
        ws = (
            torch.empty((bsz, h_q, sk, d_c), device="cuda", dtype=torch.float32),
            torch.empty((bsz, h_q, sk), device="cuda", dtype=torch.float32),
        )
        out_eager = torch.empty((bsz, h_q, d_c), device="cuda", dtype=torch.float32)
        out_cg = torch.empty_like(out_eager)
        sm = (d_c + d_r) ** -0.5
        triton_absorbed_mla_int4_fp8_decode(q_nope, cp, cs, q_rope, krq, krs, sm_scale=sm, split_k=sk, workspace=ws, out=out_eager)
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            triton_absorbed_mla_int4_fp8_decode(q_nope, cp, cs, q_rope, krq, krs, sm_scale=sm, split_k=sk, workspace=ws, out=out_cg)
        g.replay()
        torch.cuda.synchronize()
        self.assertEqual(float((out_eager - out_cg).abs().max().item()), 0.0)

    def test_kernel27_8k_long_context_zero_spills(self):
        self._run_parity(bsz=2, h_q=16, t_len=8192, d_c=512, d_r=64, split_k=16)


if __name__ == "__main__":
    unittest.main()
