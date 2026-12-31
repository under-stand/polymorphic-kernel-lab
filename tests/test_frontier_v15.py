#!/usr/bin/env python3
"""Unit tests for polymorphic-kernel-lab v1.5.0 (Kernel #28 Single-Pass MLA, FlashMLA-BF16 & traffic laws)."""

from __future__ import annotations

import unittest

import numpy as np

from polykern.frontier_v15 import (
    analyze_absorbed_mla_traffic_and_l2_regime_np,
    svd_absorb_gqa_layer_to_mla_np,
    verify_int32_nibble_packing_equivalence_np,
)

try:
    import torch
    from polykern.triton_kernels import (
        quantize_absorbed_mla_int4_fp8_cache,
        triton_absorbed_mla_bf16_flash_decode,
        triton_absorbed_mla_int4_fp8_decode,
        triton_absorbed_mla_int4_fp8_fused_decode,
    )

    HAS_CUDA_TRITON = torch.cuda.is_available()
except Exception:
    torch = None
    HAS_CUDA_TRITON = False


class TestFrontierV15CPUInvariants(unittest.TestCase):
    def test_v15_traffic_law_k27_vs_k28_and_l2_cutoff(self):
        rep = analyze_absorbed_mla_traffic_and_l2_regime_np(bsz=2, seq_len=131072, h_q=16, h_kv_gqa=4, d_c=512, d_r=64)
        by_name = {s["name"]: s for s in rep["schemes"]}
        self.assertEqual(by_name["Kernel28_SinglePass_INT4_FP8"]["physical_bytes_per_tok"], 354)
        self.assertEqual(by_name["Kernel28_SinglePass_INT4_FP8"]["read_amplification_x"], 1.0)
        self.assertTrue(by_name["Kernel28_SinglePass_INT4_FP8"]["fits_l2_96mib"])
        self.assertFalse(by_name["FlashMLA_SinglePass_BF16"]["fits_l2_96mib"])
        self.assertFalse(by_name["GQA4_BF16_SDPA"]["fits_l2_96mib"])
        self.assertGreater(rep["k27_vs_k28_logical_traffic_x"], 4.8)
        self.assertLess(rep["k27_vs_k28_logical_traffic_x"], 4.85)
        self.assertGreater(rep["k28_l2_cutoff_tokens"], 131072)

    def test_v15_h_q64_amplifies_arithmetic_intensity_4x(self):
        r16 = analyze_absorbed_mla_traffic_and_l2_regime_np(h_q=16)
        r64 = analyze_absorbed_mla_traffic_and_l2_regime_np(h_q=64)
        ai16 = r16["schemes"][0]["arithmetic_intensity_flop_per_byte"]
        ai64 = r64["schemes"][0]["arithmetic_intensity_flop_per_byte"]
        self.assertAlmostEqual(ai64 / ai16, 4.0, places=2)

    def test_v15_int32_nibble_packing_bit_exact(self):
        rng = np.random.default_rng(15)
        c_kv = rng.normal(scale=0.35, size=(2, 128, 512)).astype(np.float32)
        res = verify_int32_nibble_packing_equivalence_np(c_kv)
        self.assertTrue(res["bit_exact"])
        self.assertEqual(res["max_abs_diff_u8_vs_i32"], 0.0)
        self.assertEqual(res["int32_shape"], (2, 128, 64))
        self.assertGreater(res["cosine_vs_fp32"], 0.994)

    def test_v15_svd_absorption_exact_at_full_rank(self):
        rng = np.random.default_rng(19)
        bsz, t_len, h_q, h_kv, d_h = 2, 32, 8, 2, 16
        q = rng.normal(size=(bsz, h_q, d_h)) * 0.3
        k = rng.normal(size=(bsz, t_len, h_kv * d_h)) * 0.3
        v = rng.normal(size=(bsz, t_len, h_kv * d_h)) * 0.3
        _, meta = svd_absorb_gqa_layer_to_mla_np(q, k, v, rank_c=2 * h_kv * d_h)
        self.assertAlmostEqual(meta["explained_energy"], 1.0, places=10)
        self.assertLess(meta["max_abs_err_vs_dense_gqa"], 1e-11)

    def test_v15_svd_absorption_low_rank_energy_monotonic(self):
        rng = np.random.default_rng(29)
        # Low-rank KV spectrum (rank 12 signal + tiny noise)
        a = rng.normal(size=(64, 12))
        b = rng.normal(size=(12, 128))
        base = (a @ b) + 0.01 * rng.normal(size=(64, 128))
        k = base[:, :64].reshape(1, 64, 64)
        v = base[:, 64:].reshape(1, 64, 64)
        q = rng.normal(size=(1, 8, 16)) * 0.2
        _, m12 = svd_absorb_gqa_layer_to_mla_np(q, k, v, rank_c=12)
        _, m4 = svd_absorb_gqa_layer_to_mla_np(q, k, v, rank_c=4)
        self.assertGreater(m12["explained_energy"], 0.999)
        self.assertGreater(m12["cosine_vs_dense_gqa"], m4["cosine_vs_dense_gqa"])


@unittest.skipUnless(HAS_CUDA_TRITON, "CUDA + Triton required for Kernel #28 tests")
class TestFrontierV15CUDAKernel28(unittest.TestCase):
    def _ref_deq(self, q_nope, cp, cs, q_rope, krq, krs, sm_scale):
        bsz, t_len, half_dc = cp.shape
        d_c = half_dc * 2
        c_deq = (
            torch.stack([((cp.to(torch.int32) & 15) - 8), (((cp.to(torch.int32) >> 4) & 15) - 8)], dim=-1)
            .reshape(bsz, t_len, d_c // 32, 32)
            .float()
            * cs.float().unsqueeze(-1)
        ).reshape(bsz, t_len, d_c)
        kr_deq = krq.float() * krs.float().unsqueeze(-1)
        scores = (
            torch.einsum("bhc,btc->bht", q_nope.float(), c_deq)
            + torch.einsum("bhr,btr->bht", q_rope.float(), kr_deq)
        ) * sm_scale
        probs = torch.softmax(scores, dim=-1)
        return torch.einsum("bht,btc->bhc", probs, c_deq)

    def _check_k28(self, bsz=2, h_q=16, t_len=512, d_c=512, d_r=64, block_h=16, block_t=None, split_k=8, rope_dtype=None, compare_k27=False):
        torch.manual_seed(20261231)
        q_nope = torch.randn((bsz, h_q, d_c), device="cuda", dtype=torch.bfloat16) * 0.2
        c_kv = torch.randn((bsz, t_len, d_c), device="cuda", dtype=torch.bfloat16) * 0.3
        q_rope = torch.randn((bsz, h_q, d_r), device="cuda", dtype=torch.bfloat16) * 0.2
        k_rope = torch.randn((bsz, t_len, d_r), device="cuda", dtype=torch.bfloat16) * 0.3
        sm_scale = (d_c + d_r) ** -0.5

        cp, cs, krq, krs = quantize_absorbed_mla_int4_fp8_cache(c_kv, k_rope, rope_dtype=rope_dtype)
        out28, hw28 = triton_absorbed_mla_int4_fp8_fused_decode(
            q_nope, cp, cs, q_rope, krq, krs,
            sm_scale=sm_scale, block_h=block_h, block_t=block_t, split_k=split_k, return_hw_stats=True,
        )
        self.assertEqual(hw28["n_spills"], 0, f"Kernel #28 spilled registers: {hw28}")
        self.assertTrue(torch.isfinite(out28).all())

        ref = self._ref_deq(q_nope, cp, cs, q_rope, krq, krs, sm_scale)
        cos = float(torch.nn.functional.cosine_similarity(out28.reshape(1, -1), ref.reshape(1, -1)).item())
        self.assertGreater(cos, 0.9999, f"cos_vs_deq_fp32={cos}")

        if compare_k27:
            out27, hw27 = triton_absorbed_mla_int4_fp8_decode(
                q_nope, cp, cs, q_rope, krq, krs,
                sm_scale=sm_scale, split_k=split_k, return_hw_stats=True,
            )
            cos_27_28 = float(torch.nn.functional.cosine_similarity(out28.reshape(1, -1), out27.reshape(1, -1)).item())
            max_diff = float((out28 - out27).abs().max().item())
            self.assertGreater(cos_27_28, 0.99999, f"cos_27_28={cos_27_28}")
            self.assertLess(max_diff, 1e-2, f"max_diff_27_28={max_diff}")
        return out28, hw28

    def test_kernel28_dc512_splitk8_matches_k27_zero_spills(self):
        self._check_k28(bsz=2, h_q=16, t_len=512, d_c=512, d_r=64, split_k=8, compare_k27=True)

    def test_kernel28_dc512_splitk1_zero_spills(self):
        self._check_k28(bsz=1, h_q=16, t_len=192, d_c=512, d_r=64, split_k=1)

    def test_kernel28_dc256_tail_and_empty_splits_zero_spills(self):
        self._check_k28(bsz=2, h_q=12, t_len=173, d_c=256, d_r=64, split_k=16)

    def test_kernel28_hq64_blockh32_mqa_sharing_zero_spills(self):
        self._check_k28(bsz=2, h_q=64, t_len=512, d_c=512, d_r=64, block_h=32, block_t=16, split_k=8)

    def test_kernel28_fp8_and_int8_rope_parity(self):
        if hasattr(torch, "float8_e4m3fn"):
            self._check_k28(bsz=2, h_q=16, t_len=256, d_c=512, d_r=64, split_k=8, rope_dtype=torch.float8_e4m3fn)
        self._check_k28(bsz=2, h_q=16, t_len=256, d_c=512, d_r=64, split_k=8, rope_dtype=torch.int8)

    def test_kernel28_cuda_graph_workspace_replay_exact(self):
        torch.manual_seed(77)
        bsz, h_q, t_len, d_c, d_r, sk = 2, 16, 1024, 512, 64, 16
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
        triton_absorbed_mla_int4_fp8_fused_decode(q_nope, cp, cs, q_rope, krq, krs, sm_scale=sm, split_k=sk, workspace=ws, out=out_eager)
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            triton_absorbed_mla_int4_fp8_fused_decode(q_nope, cp, cs, q_rope, krq, krs, sm_scale=sm, split_k=sk, workspace=ws, out=out_cg)
        g.replay()
        torch.cuda.synchronize()
        self.assertEqual(float((out_eager - out_cg).abs().max().item()), 0.0)

    def test_flashmla_bf16_baseline_zero_spills_8k(self):
        torch.manual_seed(55)
        bsz, h_q, t_len, d_c, d_r, sk = 2, 16, 8192, 512, 64, 16
        q_nope = torch.randn((bsz, h_q, d_c), device="cuda", dtype=torch.bfloat16) * 0.2
        c_kv = torch.randn((bsz, t_len, d_c), device="cuda", dtype=torch.bfloat16) * 0.3
        q_rope = torch.randn((bsz, h_q, d_r), device="cuda", dtype=torch.bfloat16) * 0.2
        k_rope = torch.randn((bsz, t_len, d_r), device="cuda", dtype=torch.bfloat16) * 0.3
        sm = (d_c + d_r) ** -0.5
        out_fm, hw_fm = triton_absorbed_mla_bf16_flash_decode(
            q_nope, c_kv, q_rope, k_rope, sm_scale=sm, split_k=sk, return_hw_stats=True
        )
        self.assertEqual(hw_fm["n_spills"], 0, f"FlashMLA-BF16 spilled registers: {hw_fm}")
        scores = (
            torch.bmm(q_nope.float(), c_kv.float().transpose(1, 2))
            + torch.bmm(q_rope.float(), k_rope.float().transpose(1, 2))
        ) * sm
        ref = torch.bmm(torch.softmax(scores, dim=-1), c_kv.float())
        cos = float(torch.nn.functional.cosine_similarity(out_fm.reshape(1, -1), ref.reshape(1, -1)).item())
        self.assertGreater(cos, 0.9999, f"cos_flashmla={cos}")


if __name__ == "__main__":
    unittest.main()
