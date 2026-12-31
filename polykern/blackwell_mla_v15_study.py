#!/usr/bin/env python3
"""
Dual-Silicon Wave-6 Benchmark Suite (v1.5.0):
  - Suite 1: H_q=16 Apples-to-Apples 5-Way Absorbed-MLA Benchmark (8K / 32K / 128K)
             Kernel #28 (Single-Pass INT4+FP8, 1.00x = 88.50 MiB < 96 MiB L2)
             vs Kernel #27 (v1.4 pid_vd=4, 4.81x logical traffic)
             vs FlashMLA-BF16 (zero-strawman fused Triton baseline, 288 MiB)
             vs Eager BF16-MLA
             vs GQA-4 BF16 SDPA (512 MiB)
             with Split-K sweep (16, 32, 64) and exact chunked 128K cosine parity!
  - Suite 2: H_q=64 Production DeepSeek-V3 / Qwen4 MQA Head-Sharing Scaling (8K / 32K / 128K)
             Kernel #28 (BLOCK_H=32) vs FlashMLA-BF16 (BLOCK_H=32) vs GQA-8 BF16 SDPA (1,024 MiB)
  - Suite 3: Real Qwen2.5-1.5B-Instruct & Qwen3.5-9B SVD-Absorbed MLA Fidelity Audit
             (gracefully skipped on hosts without local weights)
  - Suite 4: Clean Cross-Silicon Thin-MatMul Roofline Closure (N=4096, K=1..64)
             cuBLAS BF16 vs FMM-2pass vs real Triton 4-bit (MXFP4 #17 on sm_120, W4A16 on sm_89)
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F
import triton
import triton.language as tl

from polykern.frontier_v14 import analyze_thin_matmul_roofline_vs_fmm_np
from polykern.frontier_v15 import (
    analyze_absorbed_mla_traffic_and_l2_regime_np,
    svd_absorb_gqa_layer_to_mla_np,
)
from polykern.triton_kernels import (
    quantize_absorbed_mla_int4_fp8_cache,
    triton_absorbed_mla_bf16_flash_decode,
    triton_absorbed_mla_int4_fp8_decode,
    triton_absorbed_mla_int4_fp8_fused_decode,
)

DEVICE = "cuda"
QWEN35_DIR = "/data3/open_model/qwen/Qwen3.5-9B"
QWEN25_DIR = "/data3/lijiegang_uid1005/models/Qwen2.5-1.5B-Instruct"


def _median(xs: List[float]) -> float:
    ys = sorted(xs)
    return float(ys[len(ys) // 2])


def _cold_us(fn, scrub: torch.Tensor, reps: int = 16) -> float:
    ev0, ev1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    times = []
    for _ in range(reps):
        scrub.zero_()
        ev0.record()
        fn()
        ev1.record()
        torch.cuda.synchronize()
        times.append(ev0.elapsed_time(ev1) * 1000.0)
    return _median(times)


def _warm_cg_us(fn, reps: int = 40) -> float:
    for _ in range(5):
        fn()
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        fn()
    torch.cuda.synchronize()
    ev0, ev1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    times = []
    for _ in range(reps):
        ev0.record()
        g.replay()
        ev1.record()
        torch.cuda.synchronize()
        times.append(ev0.elapsed_time(ev1) * 1000.0)
    return _median(times)


def _exact_bf16_mla_chunked(
    q_nope: torch.Tensor,
    c_kv: torch.Tensor,
    q_rope: torch.Tensor,
    k_rope: torch.Tensor,
    sm_scale: float,
    chunk: int = 8192,
) -> torch.Tensor:
    """Memory-safe exact online-softmax FP32 Absorbed-MLA reference (works at 128K)."""
    bsz, h_q, d_c = q_nope.shape
    t_len = c_kv.shape[1]
    qn = q_nope.float()
    qr = q_rope.float()
    m = torch.full((bsz, h_q), -1e30, device=q_nope.device, dtype=torch.float32)
    l = torch.zeros((bsz, h_q), device=q_nope.device, dtype=torch.float32)
    acc = torch.zeros((bsz, h_q, d_c), device=q_nope.device, dtype=torch.float32)
    for t0 in range(0, t_len, chunk):
        t1 = min(t0 + chunk, t_len)
        ck = c_kv[:, t0:t1].float()
        kr = k_rope[:, t0:t1].float()
        sc = (torch.bmm(qn, ck.transpose(1, 2)) + torch.bmm(qr, kr.transpose(1, 2))) * sm_scale
        m_ij = sc.amax(dim=-1)
        m_new = torch.maximum(m, m_ij)
        alpha = torch.exp(m - m_new)
        p = torch.exp(sc - m_new.unsqueeze(-1))
        l = l * alpha + p.sum(dim=-1)
        acc = acc * alpha.unsqueeze(-1) + torch.bmm(p, ck)
        m = m_new
    return acc / l.unsqueeze(-1)


def _pick_best_config(fn_builder, scrub: torch.Tensor, candidates: List[Tuple[int, int]]) -> Tuple[Tuple[int, int], float, float, Dict[str, int], List[Dict[str, object]]]:
    sweep = []
    best = None
    for bt, sk in candidates:
        fn, hw = fn_builder(bt, sk)
        for _ in range(4):
            fn()
        torch.cuda.synchronize()
        c_us = _cold_us(fn, scrub, reps=12)
        w_us = _warm_cg_us(fn, reps=30)
        entry = {
            "block_t": bt,
            "split_k": sk,
            "cold_us": round(c_us, 2),
            "warm_cg_us": round(w_us, 2),
            "n_regs": hw["n_regs"],
            "n_spills": hw["n_spills"],
            "shared_mem_bytes": hw["shared_mem_bytes"],
            "stage2_n_regs": hw.get("stage2_n_regs"),
            "stage2_n_spills": hw.get("stage2_n_spills"),
        }
        sweep.append(entry)
        if hw["n_spills"] == 0 and (best is None or c_us < best[1]):
            best = ((bt, sk), c_us, w_us, hw, sweep)
    if best is None:
        raise RuntimeError(f"All configs spilled registers: {sweep}")
    return best


def run_suite1_hq16_5way() -> Dict[str, object]:
    print("\n[Suite 1] H_q=16 5-Way Absorbed-MLA Comparison (8K / 32K / 128K) ...")
    scrub = torch.empty((160 * 1024 * 1024,), dtype=torch.uint8, device=DEVICE)
    bsz, h_q, h_kv, d_c, d_r, head_d = 2, 16, 4, 512, 64, 128
    sm_mla = (d_c + d_r) ** -0.5
    rows = []
    hw_summary: Dict[str, Dict[str, int]] = {}

    torch.manual_seed(20261231)
    for seq_len in (8192, 32768, 131072):
        q_nope = torch.randn((bsz, h_q, d_c), device=DEVICE, dtype=torch.bfloat16) * 0.15
        c_kv = torch.randn((bsz, seq_len, d_c), device=DEVICE, dtype=torch.bfloat16) * 0.3
        q_rope = torch.randn((bsz, h_q, d_r), device=DEVICE, dtype=torch.bfloat16) * 0.15
        k_rope = torch.randn((bsz, seq_len, d_r), device=DEVICE, dtype=torch.bfloat16) * 0.3
        cp, cs, krq, krs = quantize_absorbed_mla_int4_fp8_cache(c_kv, k_rope)

        q_gqa = torch.randn((bsz, h_kv, h_q // h_kv, head_d), device=DEVICE, dtype=torch.bfloat16)
        k_gqa = torch.randn((bsz, h_kv, seq_len, head_d), device=DEVICE, dtype=torch.bfloat16)
        v_gqa = torch.randn((bsz, h_kv, seq_len, head_d), device=DEVICE, dtype=torch.bfloat16)

        # Workspace pool large enough for max Split-K=64
        ws64 = (
            torch.empty((bsz, h_q, 64, d_c), device=DEVICE, dtype=torch.float32),
            torch.empty((bsz, h_q, 64), device=DEVICE, dtype=torch.float32),
        )
        out28 = torch.empty((bsz, h_q, d_c), device=DEVICE, dtype=torch.float32)
        out27 = torch.empty((bsz, h_q, d_c), device=DEVICE, dtype=torch.float32)
        out_fm = torch.empty((bsz, h_q, d_c), device=DEVICE, dtype=torch.float32)

        def _build_k28(bt: int, sk: int):
            ws = (ws64[0][:, :, :sk, :], ws64[1][:, :, :sk])
            _, hw = triton_absorbed_mla_int4_fp8_fused_decode(
                q_nope, cp, cs, q_rope, krq, krs,
                sm_scale=sm_mla, block_h=16, block_t=bt, split_k=sk,
                workspace=ws, out=out28, return_hw_stats=True,
            )
            def _fn():
                triton_absorbed_mla_int4_fp8_fused_decode(
                    q_nope, cp, cs, q_rope, krq, krs,
                    sm_scale=sm_mla, block_h=16, block_t=bt, split_k=sk,
                    workspace=ws, out=out28,
                )
            return _fn, hw

        def _build_fm(bt: int, sk: int):
            ws = (ws64[0][:, :, :sk, :], ws64[1][:, :, :sk])
            _, hw = triton_absorbed_mla_bf16_flash_decode(
                q_nope, c_kv, q_rope, k_rope,
                sm_scale=sm_mla, block_h=16, block_t=bt, split_k=sk,
                workspace=ws, out=out_fm, return_hw_stats=True,
            )
            def _fn():
                triton_absorbed_mla_bf16_flash_decode(
                    q_nope, c_kv, q_rope, k_rope,
                    sm_scale=sm_mla, block_h=16, block_t=bt, split_k=sk,
                    workspace=ws, out=out_fm,
                )
            return _fn, hw

        k28_cands = [(32, 16), (32, 32), (32, 64), (64, 16), (64, 32), (64, 64)]
        fm_cands = [(32, 16), (32, 32), (32, 64)]

        best28_cfg, k28_c, k28_w, hw28, k28_sweep = _pick_best_config(_build_k28, scrub, k28_cands)
        best_fm_cfg, fm_c, fm_w, hw_fm, fm_sweep = _pick_best_config(_build_fm, scrub, fm_cands)

        # Kernel #27 (v1.4 teaching baseline at Split-K=16)
        ws16 = (ws64[0][:, :, :16, :], ws64[1][:, :, :16])
        _, hw27 = triton_absorbed_mla_int4_fp8_decode(
            q_nope, cp, cs, q_rope, krq, krs, sm_scale=sm_mla, split_k=16, workspace=ws16, out=out27, return_hw_stats=True
        )
        def _r27():
            triton_absorbed_mla_int4_fp8_decode(
                q_nope, cp, cs, q_rope, krq, krs, sm_scale=sm_mla, split_k=16, workspace=ws16, out=out27
            )
        def _r_eager_mla():
            sc = torch.bmm(q_nope, c_kv.transpose(1, 2))
            sc = torch.baddbmm(sc, q_rope, k_rope.transpose(1, 2)) * sm_mla
            pr = torch.softmax(sc, dim=-1)
            return torch.bmm(pr, c_kv)
        def _r_gqa4():
            return F.scaled_dot_product_attention(q_gqa, k_gqa, v_gqa)

        for _ in range(5):
            _r27(); _r_eager_mla(); _r_gqa4()
        torch.cuda.synchronize()
        k27_c, k27_w = _cold_us(_r27, scrub, reps=12), _warm_cg_us(_r27, reps=30)
        em_c, em_w = _cold_us(_r_eager_mla, scrub, reps=12), _warm_cg_us(_r_eager_mla, reps=30)
        gq_c, gq_w = _cold_us(_r_gqa4, scrub, reps=12), _warm_cg_us(_r_gqa4, reps=30)

        # Re-run best #28 and FlashMLA outputs for exact cosine check (including 128K!)
        _build_k28(*best28_cfg)[0]()
        _build_fm(*best_fm_cfg)[0]()
        _r27()
        torch.cuda.synchronize()
        ref_fp32 = _exact_bf16_mla_chunked(q_nope, c_kv, q_rope, k_rope, sm_mla)
        cos_28_vs_ref = float(F.cosine_similarity(out28.reshape(1, -1), ref_fp32.reshape(1, -1)).item())
        cos_28_vs_27 = float(F.cosine_similarity(out28.reshape(1, -1), out27.reshape(1, -1)).item())
        cos_fm_vs_ref = float(F.cosine_similarity(out_fm.reshape(1, -1), ref_fp32.reshape(1, -1)).item())
        del ref_fp32

        hw_summary = {"k28_best": hw28, "k27": hw27, "flashmla_bf16_best": hw_fm}
        k28_mib = round(bsz * seq_len * 354.0 / (1024 ** 2), 2)
        bf16_mla_mib = round(bsz * seq_len * 1152.0 / (1024 ** 2), 2)
        gqa4_mib = round(bsz * seq_len * 2048.0 / (1024 ** 2), 2)

        row = {
            "seq_len": seq_len,
            "k28_pool_mib": k28_mib,
            "bf16_mla_mib": bf16_mla_mib,
            "gqa4_bf16_mib": gqa4_mib,
            "k28_best_cfg": {"block_t": best28_cfg[0], "split_k": best28_cfg[1]},
            "flashmla_bf16_best_cfg": {"block_t": best_fm_cfg[0], "split_k": best_fm_cfg[1]},
            "k28_cold_us": round(k28_c, 2),
            "k28_warm_cg_us": round(k28_w, 2),
            "k27_cold_us": round(k27_c, 2),
            "k27_warm_cg_us": round(k27_w, 2),
            "flashmla_bf16_cold_us": round(fm_c, 2),
            "flashmla_bf16_warm_cg_us": round(fm_w, 2),
            "eager_mla_bf16_cold_us": round(em_c, 2),
            "eager_mla_bf16_warm_cg_us": round(em_w, 2),
            "gqa4_bf16_cold_us": round(gq_c, 2),
            "gqa4_bf16_warm_cg_us": round(gq_w, 2),
            "k28_vs_k27_cold_speedup_x": round(k27_c / k28_c, 2),
            "k28_vs_k27_warm_speedup_x": round(k27_w / k28_w, 2),
            "k28_vs_flashmla_cold_speedup_x": round(fm_c / k28_c, 2),
            "k28_vs_flashmla_warm_speedup_x": round(fm_w / k28_w, 2),
            "k28_vs_eager_mla_cold_speedup_x": round(em_c / k28_c, 2),
            "k28_vs_eager_mla_warm_speedup_x": round(em_w / k28_w, 2),
            "k28_vs_gqa4_cold_speedup_x": round(gq_c / k28_c, 2),
            "k28_vs_gqa4_warm_speedup_x": round(gq_w / k28_w, 2),
            "k28_eff_cold_bw_gbs": round((bsz * seq_len * 354.0) / (k28_c * 1e-6) / 1e9, 1),
            "k28_eff_warm_bw_gbs": round((bsz * seq_len * 354.0) / (k28_w * 1e-6) / 1e9, 1),
            "cos_k28_vs_bf16_ref": round(cos_28_vs_ref, 6),
            "cos_k28_vs_k27": round(cos_28_vs_27, 6),
            "cos_flashmla_vs_bf16_ref": round(cos_fm_vs_ref, 6),
            "k28_sweep": k28_sweep,
            "flashmla_sweep": fm_sweep,
        }
        rows.append(row)
        print(
            f"  L={seq_len}: #28(bt={best28_cfg[0]},sk={best28_cfg[1]})={k28_c:.1f}/{k28_w:.1f} us ({row['k28_eff_cold_bw_gbs']} GB/s) | "
            f"#27={k27_c:.1f}/{k27_w:.1f} ({row['k28_vs_k27_cold_speedup_x']}x) | "
            f"FlashMLA-BF16={fm_c:.1f}/{fm_w:.1f} ({row['k28_vs_flashmla_cold_speedup_x']}x) | "
            f"GQA4={gq_c:.1f}/{gq_w:.1f} ({row['k28_vs_gqa4_cold_speedup_x']}x) | cos={cos_28_vs_ref:.5f}"
        )
        del q_nope, c_kv, q_rope, k_rope, cp, cs, krq, krs, ws64, out28, out27, out_fm, q_gqa, k_gqa, v_gqa
        torch.cuda.empty_cache()

    return {
        "hw_stats": hw_summary,
        "traffic_analysis_128k": analyze_absorbed_mla_traffic_and_l2_regime_np(bsz=2, seq_len=131072, h_q=16, h_kv_gqa=4),
        "benchmarks": rows,
    }


def run_suite2_hq64_mqa_scaling() -> Dict[str, object]:
    print("\n[Suite 2] H_q=64 Production MQA Head-Sharing Scaling (8K / 32K / 128K) ...")
    scrub = torch.empty((160 * 1024 * 1024,), dtype=torch.uint8, device=DEVICE)
    bsz, h_q, h_kv, d_c, d_r, head_d = 2, 64, 8, 512, 64, 128
    sm_mla = (d_c + d_r) ** -0.5
    rows = []

    torch.manual_seed(20261232)
    for seq_len in (8192, 32768, 131072):
        q_nope = torch.randn((bsz, h_q, d_c), device=DEVICE, dtype=torch.bfloat16) * 0.15
        c_kv = torch.randn((bsz, seq_len, d_c), device=DEVICE, dtype=torch.bfloat16) * 0.3
        q_rope = torch.randn((bsz, h_q, d_r), device=DEVICE, dtype=torch.bfloat16) * 0.15
        k_rope = torch.randn((bsz, seq_len, d_r), device=DEVICE, dtype=torch.bfloat16) * 0.3
        cp, cs, krq, krs = quantize_absorbed_mla_int4_fp8_cache(c_kv, k_rope)
        q_gqa = torch.randn((bsz, h_kv, h_q // h_kv, head_d), device=DEVICE, dtype=torch.bfloat16)
        k_gqa = torch.randn((bsz, h_kv, seq_len, head_d), device=DEVICE, dtype=torch.bfloat16)
        v_gqa = torch.randn((bsz, h_kv, seq_len, head_d), device=DEVICE, dtype=torch.bfloat16)

        ws64 = (
            torch.empty((bsz, h_q, 64, d_c), device=DEVICE, dtype=torch.float32),
            torch.empty((bsz, h_q, 64), device=DEVICE, dtype=torch.float32),
        )
        out28 = torch.empty((bsz, h_q, d_c), device=DEVICE, dtype=torch.float32)
        out_fm = torch.empty((bsz, h_q, d_c), device=DEVICE, dtype=torch.float32)

        def _b28(bt: int, sk: int):
            ws = (ws64[0][:, :, :sk, :], ws64[1][:, :, :sk])
            _, hw = triton_absorbed_mla_int4_fp8_fused_decode(
                q_nope, cp, cs, q_rope, krq, krs,
                sm_scale=sm_mla, block_h=16, block_t=bt, split_k=sk, workspace=ws, out=out28, return_hw_stats=True,
            )
            return lambda: triton_absorbed_mla_int4_fp8_fused_decode(
                q_nope, cp, cs, q_rope, krq, krs,
                sm_scale=sm_mla, block_h=16, block_t=bt, split_k=sk, workspace=ws, out=out28,
            ), hw

        def _bfm(bt: int, sk: int):
            ws = (ws64[0][:, :, :sk, :], ws64[1][:, :, :sk])
            _, hw = triton_absorbed_mla_bf16_flash_decode(
                q_nope, c_kv, q_rope, k_rope,
                sm_scale=sm_mla, block_h=16, block_t=bt, split_k=sk, workspace=ws, out=out_fm, return_hw_stats=True,
            )
            return lambda: triton_absorbed_mla_bf16_flash_decode(
                q_nope, c_kv, q_rope, k_rope,
                sm_scale=sm_mla, block_h=16, block_t=bt, split_k=sk, workspace=ws, out=out_fm,
            ), hw

        c28_cfg, k28_c, k28_w, hw28, _ = _pick_best_config(_b28, scrub, [(32, 32), (64, 16), (64, 32), (64, 64)])
        cfm_cfg, fm_c, fm_w, hw_fm, _ = _pick_best_config(_bfm, scrub, [(32, 16), (32, 32), (32, 64)])
        gq_c = _cold_us(lambda: F.scaled_dot_product_attention(q_gqa, k_gqa, v_gqa), scrub, reps=12)
        gq_w = _warm_cg_us(lambda: F.scaled_dot_product_attention(q_gqa, k_gqa, v_gqa), reps=30)

        rows.append(
            {
                "seq_len": seq_len,
                "k28_pool_mib": round(bsz * seq_len * 354.0 / (1024 ** 2), 2),
                "bf16_mla_mib": round(bsz * seq_len * 1152.0 / (1024 ** 2), 2),
                "gqa8_bf16_mib": round(bsz * seq_len * 4096.0 / (1024 ** 2), 2),
                "k28_best_cfg": {"block_t": c28_cfg[0], "split_k": c28_cfg[1], "n_regs": hw28["n_regs"], "n_spills": hw28["n_spills"]},
                "flashmla_best_cfg": {"block_t": cfm_cfg[0], "split_k": cfm_cfg[1], "n_regs": hw_fm["n_regs"], "n_spills": hw_fm["n_spills"]},
                "k28_cold_us": round(k28_c, 2),
                "k28_warm_cg_us": round(k28_w, 2),
                "flashmla_bf16_cold_us": round(fm_c, 2),
                "flashmla_bf16_warm_cg_us": round(fm_w, 2),
                "gqa8_bf16_cold_us": round(gq_c, 2),
                "gqa8_bf16_warm_cg_us": round(gq_w, 2),
                "k28_vs_flashmla_cold_x": round(fm_c / k28_c, 2),
                "k28_vs_flashmla_warm_x": round(fm_w / k28_w, 2),
                "k28_vs_gqa8_cold_x": round(gq_c / k28_c, 2),
                "k28_vs_gqa8_warm_x": round(gq_w / k28_w, 2),
            }
        )
        print(
            f"  H_q=64 L={seq_len}: #28(sk={c28_cfg[1]})={k28_c:.1f}/{k28_w:.1f} us ({rows[-1]['k28_pool_mib']} MiB) | "
            f"FlashMLA-BF16={fm_c:.1f}/{fm_w:.1f} ({rows[-1]['k28_vs_flashmla_cold_x']}x/{rows[-1]['k28_vs_flashmla_warm_x']}x) | "
            f"GQA8={gq_c:.1f}/{gq_w:.1f} ({rows[-1]['k28_vs_gqa8_cold_x']}x/{rows[-1]['k28_vs_gqa8_warm_x']}x)"
        )
        del q_nope, c_kv, q_rope, k_rope, cp, cs, krq, krs, ws64, out28, out_fm, q_gqa, k_gqa, v_gqa
        torch.cuda.empty_cache()

    return {"benchmarks": rows}


def run_suite3_real_weights_mla(skip: bool = False) -> Dict[str, object]:
    if skip:
        print("\n[Suite 3] Skipping real-weight SVD-MLA audit (--skip-real-weights).")
        return {"skipped": True, "reason": "skipped by flag"}
    if not (os.path.isdir(QWEN25_DIR) and os.path.isdir(QWEN35_DIR)):
        print("\n[Suite 3] Skipping real-weight SVD-MLA audit (model weights not present on this host).")
        return {"skipped": True, "reason": "local model weights absent"}

    print("\n[Suite 3] Real-Weight SVD-Absorbed MLA Fidelity Audit (Qwen2.5-1.5B & Qwen3.5-9B) ...")
    from transformers import AutoModelForCausalLM, AutoTokenizer

    prompt = (
        "In a modern transformer inference engine, multi-head latent attention compresses the key-value cache "
        "into a shared low-rank latent vector that fits inside the 96 MiB L2 cache during long-context decode. "
        "When we apply Group-32 INT4 quantization to the absorbed latent and FP8 E4M3FN to the decoupled RoPE "
        "key tail, we must verify both cosine similarity against BF16 FlashMLA and register-spill-free execution "
        "across Ada Lovelace and Blackwell GPU microarchitectures. "
    ) * 4

    results = {}
    for key, path, layer_idx, rank_c in (
        ("qwen25_1p5b_L14", QWEN25_DIR, 14, 256),
        ("qwen35_9b_L15_fullattn", QWEN35_DIR, 15, 512),
    ):
        tok = AutoTokenizer.from_pretrained(path, trust_remote_code=True)
        try:
            model = AutoModelForCausalLM.from_pretrained(path, dtype=torch.bfloat16, trust_remote_code=True).to(DEVICE).eval()
        except TypeError:
            model = AutoModelForCausalLM.from_pretrained(path, torch_dtype=torch.bfloat16, trust_remote_code=True).to(DEVICE).eval()
        ids = tok(prompt, return_tensors="pt", truncation=True, max_length=512).input_ids.to(DEVICE)

        captured: Dict[str, torch.Tensor] = {}
        # Locate transformer layers list (Qwen2.5 vs Qwen3.5 multimodal wrapper)
        layers = None
        if hasattr(model, "model") and hasattr(model.model, "layers"):
            layers = model.model.layers
        elif hasattr(model, "model") and hasattr(model.model, "language_model"):
            layers = model.model.language_model.layers
        layer = layers[layer_idx]
        attn = layer.self_attn

        def _hook(_mod, args, kwargs, _out):
            h_in = args[0] if len(args) > 0 else kwargs.get("hidden_states")
            captured["h"] = h_in.detach()

        handle = attn.register_forward_hook(_hook, with_kwargs=True)
        with torch.no_grad():
            model(ids)
        handle.remove()

        h = captured["h"][0]  # [T, D_model]
        with torch.no_grad():
            q_proj = attn.q_proj(h)
            k_proj = attn.k_proj(h)
            v_proj = attn.v_proj(h)

        # Handle Qwen3.5 output-gated Q projection (2x dim)
        t_len = h.shape[0]
        h_kv = k_proj.shape[-1] // getattr(attn, "head_dim", 128)
        d_h = getattr(attn, "head_dim", k_proj.shape[-1] // h_kv)
        if q_proj.shape[-1] == 2 * h_kv * d_h * (q_proj.shape[-1] // (2 * h_kv * d_h)):
            # Detect gated Q in Qwen3.5 (q_proj outputs 2 * num_heads * head_dim)
            n_q_expected = getattr(model.config, "num_attention_heads", None) or model.config.text_config.num_attention_heads
            if q_proj.shape[-1] == 2 * n_q_expected * d_h:
                q_proj = q_proj.view(t_len, n_q_expected, 2 * d_h)[..., :d_h].reshape(t_len, n_q_expected * d_h)
        h_q = q_proj.shape[-1] // d_h

        # Take last token query against full prefix K, V
        q_last = q_proj[-1:].view(1, h_q, d_h).float().cpu().numpy()
        k_np = k_proj.unsqueeze(0).float().cpu().numpy()
        v_np = v_proj.unsqueeze(0).float().cpu().numpy()

        # Check SVD absorption with rank_c
        _, svd_meta = svd_absorb_gqa_layer_to_mla_np(q_last, k_np, v_np, rank_c=rank_c)

        # Build torch absorbed latent C_kv [1, T, rank_c] and run Kernel #28 vs #27 vs FlashMLA-BF16
        kv_j = torch.cat([k_proj.float(), v_proj.float()], dim=-1)
        u, s, vt = torch.linalg.svd(kv_j, full_matrices=False)
        r = min(rank_c, s.shape[0])
        c_kv_t = (u[:, :r] * s[:r]).unsqueeze(0).to(torch.bfloat16).contiguous()
        # Pad rank dim if < rank_c
        if r < rank_c:
            c_kv_t = F.pad(c_kv_t, (0, rank_c - r))
        w_uk = vt[:r, : k_proj.shape[-1]]
        kv_group = h_q // h_kv
        q_abs = torch.zeros((1, h_q, rank_c), device=DEVICE, dtype=torch.float32)
        q_last_t = q_proj[-1:].view(1, h_q, d_h).float()
        for g in range(h_kv):
            wg = w_uk[:, g * d_h : (g + 1) * d_h]
            q_abs[:, g * kv_group : (g + 1) * kv_group, :r] = torch.einsum("bgd,rd->bgr", q_last_t[:, g * kv_group : (g + 1) * kv_group], wg)
        q_abs = q_abs.to(torch.bfloat16).contiguous()
        # Dummy zero decoupled RoPE tail (pure latent test)
        q_r = torch.zeros((1, h_q, 64), device=DEVICE, dtype=torch.bfloat16)
        k_r = torch.zeros((1, t_len, 64), device=DEVICE, dtype=torch.bfloat16)
        sm_r = d_h ** -0.5

        cp, cs, krq, krs = quantize_absorbed_mla_int4_fp8_cache(c_kv_t, k_r)
        o28 = triton_absorbed_mla_int4_fp8_fused_decode(q_abs, cp, cs, q_r, krq, krs, sm_scale=sm_r, split_k=4)
        o27 = triton_absorbed_mla_int4_fp8_decode(q_abs, cp, cs, q_r, krq, krs, sm_scale=sm_r, split_k=4)
        ofm = triton_absorbed_mla_bf16_flash_decode(q_abs, c_kv_t, q_r, k_r, sm_scale=sm_r, split_k=4)

        results[key] = {
            "seq_len": t_len,
            "h_q": h_q,
            "h_kv": h_kv,
            "d_h": d_h,
            "rank_c": rank_c,
            "svd_explained_energy": round(svd_meta["explained_energy"], 6),
            "svd_cos_vs_dense_gqa": round(svd_meta["cosine_vs_dense_gqa"], 6),
            "cos_k28_vs_flashmla_bf16": round(float(F.cosine_similarity(o28.reshape(1, -1), ofm.reshape(1, -1)).item()), 6),
            "cos_k28_vs_k27": round(float(F.cosine_similarity(o28.reshape(1, -1), o27.reshape(1, -1)).item()), 6),
        }
        print(f"  {key}: energy={results[key]['svd_explained_energy']}, k28_vs_fm={results[key]['cos_k28_vs_flashmla_bf16']}, k28_vs_k27={results[key]['cos_k28_vs_k27']}")
        del model, tok, ids, h, q_proj, k_proj, v_proj, c_kv_t, q_abs
        gc.collect()
        torch.cuda.empty_cache()

    return {"skipped": False, "models": results}


@triton.jit
def _ada_w4a16_thin_gemm_kernel(
    X_ptr, W_ptr, S_ptr, Y_ptr, M,
    N: tl.constexpr, K: tl.constexpr,
    BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
):
    pid_n = tl.program_id(0)
    on = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    om = tl.arange(0, 16)
    m_mask = om < M
    ow = tl.arange(0, BLOCK_K // 8)
    sh = (tl.arange(0, 8) * 4)[None, None, :]
    acc = tl.zeros((16, BLOCK_N), dtype=tl.float32)
    for k0 in range(0, K, BLOCK_K):
        ok = k0 + tl.arange(0, BLOCK_K)
        x = tl.load(X_ptr + om[:, None] * K + ok[None, :], mask=m_mask[:, None], other=0.0).to(tl.bfloat16)
        w = tl.load(W_ptr + on[:, None] * (K // 8) + (k0 // 8 + ow)[None, :])
        sc = tl.load(S_ptr + on[:, None] * (K // 32) + (k0 // 32 + tl.arange(0, BLOCK_K // 32))[None, :])
        q = (((w[:, :, None] >> sh) & 15) - 8).to(tl.bfloat16)
        wf = tl.reshape(q, (BLOCK_N, BLOCK_K // 32, 32)) * sc.to(tl.bfloat16)[:, :, None]
        wb = tl.reshape(wf, (BLOCK_N, BLOCK_K))
        acc = tl.dot(x, tl.trans(wb), acc)
    tl.store(Y_ptr + om[:, None] * N + on[None, :], acc.to(tl.bfloat16), mask=m_mask[:, None])


def run_suite4_thin_matmul_clean_closure() -> Dict[str, object]:
    print("\n[Suite 4] Clean Cross-Silicon Thin-MatMul Roofline Closure (N=4096, K=1..64) ...")
    n_dim = 4096
    scrub = torch.empty((160 * 1024 * 1024,), dtype=torch.uint8, device=DEVICE)
    w_bf16 = torch.randn((n_dim, n_dim), device=DEVICE, dtype=torch.bfloat16)
    w_a = torch.randn((n_dim, n_dim), device=DEVICE, dtype=torch.bfloat16)
    w_b = torch.randn((n_dim, n_dim), device=DEVICE, dtype=torch.bfloat16)
    props = torch.cuda.get_device_properties(0)
    is_blackwell = props.major >= 12

    lowbit_label = "Kernel17_MXFP4" if is_blackwell else "Triton_W4A16_Linear"
    if is_blackwell:
        from polykern.triton_kernels import PackedMXFPWeight, triton_fused_hadamard32_mxfp_quantize, triton_mxfp_block_scaled_linear
        wq, ws = triton_fused_hadamard32_mxfp_quantize(w_bf16, fmt="e2m1", use_hadamard32=True, scale_mode="mse2")
        mxfp_w = PackedMXFPWeight(
            w_q_t=wq.t().contiguous(), w_scale_t=ws.t().contiguous(),
            rows_n=n_dim, cols_k=n_dim, fmt="e2m1", use_hadamard32=True, scale_mode="mse2",
        )
    else:
        # Clean zero-spill packed INT4 W4A16 Triton thin-GEMM kernel for Ada sm_89 comparison
        w_g = w_bf16.reshape(n_dim, n_dim // 32, 32).float()
        w_sc = torch.clamp(w_g.abs().amax(dim=-1) / 7.0, min=1e-6).to(torch.float16).contiguous()
        w_qi = torch.clamp(torch.round(w_g / w_sc.float().unsqueeze(-1)), -8.0, 7.0).to(torch.int32) + 8
        w_flat = w_qi.reshape(n_dim, n_dim)
        w_p = (w_flat[:, 0::2] | (w_flat[:, 1::2] << 4)).to(torch.uint8).contiguous()
        w_i32 = w_p.view(torch.int32).contiguous()

    rows = []
    for k in (1, 4, 8, 16, 32, 64):
        x = torch.randn((k, n_dim), device=DEVICE, dtype=torch.bfloat16)
        x_lo, x_hi = x[:, : n_dim // 2], x[:, n_dim // 2 :]
        if is_blackwell:
            m_pad = max(16, ((k + 15) // 16) * 16)
            x_pad = F.pad(x, (0, 0, 0, m_pad - k))
            xq, xs = triton_fused_hadamard32_mxfp_quantize(x_pad, fmt="e2m1", use_hadamard32=True, scale_mode="mse2")
            def _lb():
                return triton_mxfp_block_scaled_linear(xq, xs, mxfp_w)
        else:
            # Handle K > 16 cleanly by slicing 16-row batches (or padding K<=16)
            y_out = torch.empty((k, n_dim), device=DEVICE, dtype=torch.bfloat16)
            def _lb():
                for m0 in range(0, k, 16):
                    m1 = min(m0 + 16, k)
                    _ada_w4a16_thin_gemm_kernel[(n_dim // 32,)](
                        x[m0:m1], w_i32, w_sc, y_out[m0:m1], m1 - m0,
                        N=n_dim, K=n_dim, BLOCK_N=32, BLOCK_K=128, num_warps=4, num_stages=1,
                    )
                return y_out

        def _cub():
            return F.linear(x, w_bf16)

        def _fmm():
            return F.linear(x, w_a + w_b) - F.linear(torch.cat([x_hi, x_lo], dim=1), w_a)

        for _ in range(5):
            _cub(); _fmm(); _lb()
        torch.cuda.synchronize()
        tc, tf, tl_ = _cold_us(_cub, scrub, reps=15), _cold_us(_fmm, scrub, reps=15), _cold_us(_lb, scrub, reps=15)
        rows.append(
            {
                "k": k,
                "cublas_bf16_cold_us": round(tc, 2),
                "fmm_2pass_cold_us": round(tf, 2),
                "lowbit_triton_cold_us": round(tl_, 2),
                "lowbit_label": lowbit_label,
                "fmm_vs_cublas_x": round(tc / tf, 3),
                "lowbit_vs_cublas_x": round(tc / tl_, 3),
            }
        )
        print(f"  K={k:2d}: cuBLAS={tc:.2f} | FMM={tf:.2f} ({tc/tf:.3f}x) | {lowbit_label}={tl_:.2f} ({tc/tl_:.3f}x)")

    return {
        "lowbit_label": lowbit_label,
        "analytical": analyze_thin_matmul_roofline_vs_fmm_np(
            n_dim=n_dim, k_list=(1, 4, 8, 16, 32, 64),
            peak_tflops=209.0 if is_blackwell else 179.0,
            bw_gbs=1344.0 if is_blackwell else 960.0,
        ),
        "gpu_benchmarks": rows,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", required=True)
    parser.add_argument("--skip-real-weights", action="store_true")
    args = parser.parse_args()

    t0 = time.time()
    props = torch.cuda.get_device_properties(0)
    import triton
    data = {
        "meta": {
            "gpu_name": props.name,
            "compute_capability": f"{props.major}.{props.minor}",
            "pytorch_version": torch.__version__,
            "triton_version": triton.__version__,
        },
        "Suite1_Hq16_5Way_MLA": run_suite1_hq16_5way(),
        "Suite2_Hq64_MQA_Scaling": run_suite2_hq64_mqa_scaling(),
        "Suite3_RealWeights_SVD_MLA": run_suite3_real_weights_mla(skip=args.skip_real_weights),
        "Suite4_ThinMatMul_Clean_Closure": run_suite4_thin_matmul_clean_closure(),
    }
    data["meta"]["elapsed_sec"] = round(time.time() - t0, 2)
    data["meta"]["peak_vram_mib"] = round(torch.cuda.max_memory_allocated() / (1024 ** 2), 1)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(data, indent=2))
    print(f"\nSAVED={out_path} elapsed={data['meta']['elapsed_sec']}s peak_vram={data['meta']['peak_vram_mib']} MiB")


if __name__ == "__main__":
    main()
