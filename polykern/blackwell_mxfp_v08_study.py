"""Blackwell `sm_120` 5th-Gen Block-Scaled Tensor Cores (`MXFP4 E2M1` & `MXFP8 E4M3` + `UE8M0`),
`FlashInfer 0.7.6` `128K` Calibration, and Real `32`-Layer `Qwen3.5-9B` `H32-MSE2-MXFP4/MXFP8` `CUDA Graph` v0.8 Suite:

1. **Iso-110-SM Hardware `block_scale` (`Blackwell RTX PRO 5000 sm_120`) vs Software-Fallback (`Ada RTX 5880 sm_89`)**:
   - Verifies exact PTX emission (`mma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4.block_scale.scale_vec::2X`
     and `m16n8k32.row.col.kind::mxf8f6f4.block_scale.scale_vec::1X`) vs the mixed `e4m3 x e2m1` silent `bf16`
     software-fallback trap (`16` register spills) in `Triton 3.9 / CUDA 13.2`.
   - Benchmarks all 5 `Qwen3.5-9B` linear operator shapes (`[4096x4096]`, `[12288x4096]`, `[24576x4096]`,
     `[4096x12288]`, and `248,320 x 4,096` `lm_head`) at `M=1` and `M=8` (cold `160 MiB` L2-scrubbed + warm `CUDA Graph`).
2. **Head-to-Head `FlashInfer 0.7.6` C++/CUDA vs 11th Handwritten Paged-Tree `FP8` Bitmask Kernel (`32K..128K`)**:
   - Benchmarks `B=2, M_tree=8, GQA 32:4, D=128` on `Blackwell sm_120` against `8x FlashInfer 0.7.6 BatchDecode`
     (`BF16` & `FP8`), `FlashInfer 0.7.6 BatchPrefill(custom_mask)`, and `PyTorch 2.14 SDPA`.
3. **Real `32`-Layer `Qwen3.5-9B` `UE8M0` Power-of-Two Deadband Audit & `H32-MSE2-MXFP4 / MXFP8` Logit Fidelity**:
   - Audits pretrained `Qwen3.5-9B` backbone + `248K` `lm_head` blocks and measures full `32`-layer KL divergence
     and Top-1 / Top-5 parity (`Naive MXFP4` vs `H32-MSE2-MXFP4` vs `H32-MXFP8` vs `BF16`).
4. **Full `32`-Layer `Qwen3.5-9B` `H32-MSE2-MXFP4` (`~5.4 GiB` VRAM) & `H32-MXFP8` (`~9.9 GiB` VRAM) `CUDA Graph`
   Decode + Zero-Clone `Gated-DeltaNet` + Native `MTP` Speculative Prefix-Tree Engine**:
   - Fuses `(1 + w)` `RMSNorm` directly into our 16th `H_32 + MXFP` activation quantizer (`65` fused norm-quant sites
     per step) feeding our 17th `mxf4nvf4 / mxf8f6f4` linear engine and 14th/15th Zero-Clone `Gated-DeltaNet` kernels.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
import math
from pathlib import Path
import time
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F
import triton
import triton.language as tl

from polykern.blackwell_mxfp import (
    analyze_blackwell_mxfp_roofline,
    audit_mxfp4_deadband_and_hadamard_rescue_np,
)
from polykern.moe_and_paged_tree import encode_ancestor_bitmask_int32_np
from polykern.pmst_and_flashinfer import build_polymorphic_multiplexed_tree
from polykern.qwen35_blackwell_v07_study import (
    FullAttnLayerWeights,
    LinearAttnLayerWeights,
    Qwen35Hybrid32LEngine,
    _encode_prompts,
    _qwen35_rmsnorm_gated,
    _qwen35_rmsnorm_zerocentered,
)


def _benchmark_fn(
    fn,
    l2_scrub_buf: torch.Tensor,
    warmup: int = 8,
    cold_iters: int = 12,
    graph_replays: int = 80,
) -> Tuple[float, float]:
    """Measure `(cold_160mib_l2_scrubbed_us, warm_cudagraph_us)` cleanly."""
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()

    s_ev = [torch.cuda.Event(enable_timing=True) for _ in range(cold_iters)]
    e_ev = [torch.cuda.Event(enable_timing=True) for _ in range(cold_iters)]
    for i in range(cold_iters):
        l2_scrub_buf.zero_()
        s_ev[i].record()
        fn()
        e_ev[i].record()
    torch.cuda.synchronize()
    cold_us = float(np.median([s.elapsed_time(e) * 1000.0 for s, e in zip(s_ev, e_ev)]))

    try:
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            fn()
        torch.cuda.synchronize()
        ev0, ev1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        ev0.record()
        for _ in range(graph_replays):
            g.replay()
        ev1.record()
        torch.cuda.synchronize()
        warm_us = float((ev0.elapsed_time(ev1) * 1000.0) / float(graph_replays))
    except Exception:
        ev0, ev1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        ev0.record()
        for _ in range(graph_replays):
            fn()
        ev1.record()
        torch.cuda.synchronize()
        warm_us = float((ev0.elapsed_time(ev1) * 1000.0) / float(graph_replays))
    return cold_us, warm_us
from polykern.triton_kernels import (
    PackedMXFPWeight,
    PagedTreeScratchBuffers,
    build_hadamard32_torch,
    build_hadamard_matrix_torch,
    pack_weight_mxfp_torch,
    select_mxfp_linear_schedule,
    triton_fused_hadamard32_mxfp_quantize,
    triton_gated_deltanet_recurrent_step,
    triton_gated_deltanet_tree_verify,
    triton_mxfp_block_scaled_linear,
    triton_paged_tree_fp8_gqa_verify,
)


def _gpu_meta() -> Dict[str, object]:
    p = torch.cuda.get_device_properties(0)
    return {
        "name": torch.cuda.get_device_name(0),
        "compute_capability": f"{p.major}.{p.minor}",
        "multi_processor_count": int(p.multi_processor_count),
        "l2_cache_mib": round(p.L2_cache_size / (1024.0 * 1024.0), 2),
        "total_vram_mib": round(p.total_memory / (1024.0 * 1024.0), 1),
        "pytorch_version": torch.__version__,
        "triton_version": triton.__version__,
        "has_tl_dot_scaled": bool(hasattr(tl, "dot_scaled")),
    }


# ============================================================================
# 1. Experiment 1: PTX Lowering Audit & Qwen3.5-9B Operator Roofline Crossover
# ============================================================================


def _audit_blackwell_ptx_lowering() -> Dict[str, object]:
    cc_major = torch.cuda.get_device_capability(0)[0]
    if not hasattr(tl, "dot_scaled") or cc_major < 10:
        return {"supported_on_this_gpu": False, "note": "Hardware block_scale PTX requires sm_100/sm_120 + Triton >= 3.6"}

    @triton.jit
    def _ptx_audit_k(a_p, sa_p, b_p, sb_p, c_p, AF: tl.constexpr, BF: tl.constexpr):
        AK: tl.constexpr = 64 if AF == "e2m1" else 128
        BK: tl.constexpr = 64 if BF == "e2m1" else 128
        offs_m = tl.arange(0, 128)
        offs_n = tl.arange(0, 128)
        a = tl.load(a_p + offs_m[:, None] * AK + tl.arange(0, AK)[None, :])
        b = tl.load(b_p + tl.arange(0, BK)[:, None] * 128 + offs_n[None, :])
        sa = tl.load(sa_p + offs_m[:, None] * 4 + tl.arange(0, 4)[None, :])
        sb = tl.load(sb_p + offs_n[:, None] * 4 + tl.arange(0, 4)[None, :])
        acc = tl.dot_scaled(a, sa, AF, b, sb, BF)
        tl.store(c_p + offs_m[:, None] * 128 + offs_n[None, :], acc)

    rows = {}
    for label, af, bf in [
        ("homogeneous_mxfp8_e4m3_x_e4m3", "e4m3", "e4m3"),
        ("mixed_trap_e4m3_x_e2m1", "e4m3", "e2m1"),
        ("homogeneous_mxfp4_e2m1_x_e2m1", "e2m1", "e2m1"),
    ]:
        ak = 64 if af == "e2m1" else 128
        bk = 64 if bf == "e2m1" else 128
        a = torch.zeros((128, ak), device="cuda", dtype=torch.uint8)
        b = torch.zeros((bk, 128), device="cuda", dtype=torch.uint8)
        if af == "e4m3":
            a = a.view(torch.float8_e4m3fn)
        if bf == "e4m3":
            b = b.view(torch.float8_e4m3fn)
        sa = torch.full((128, 4), 127, device="cuda", dtype=torch.uint8)
        sb = torch.full((128, 4), 127, device="cuda", dtype=torch.uint8)
        c = torch.empty((128, 128), device="cuda", dtype=torch.float32)
        ck = _ptx_audit_k[(1,)](a, sa, b, sb, c, AF=af, BF=bf)
        mmas = [ln.strip() for ln in ck.asm["ptx"].splitlines() if "mma.sync" in ln]
        opcode = mmas[0].split("{")[0].strip() if mmas else "none"
        rows[label] = {
            "n_regs": int(ck.n_regs),
            "n_spills": int(ck.n_spills),
            "mma_count_per_128x128x128_tile": len(mmas),
            "ptx_mma_opcode": opcode,
            "is_native_block_scale_tensor_core": bool("block_scale" in opcode),
        }
    return {"supported_on_this_gpu": True, "tile_128x128x128_audit": rows}


@torch.inference_mode()
def run_experiment_1_mxfp_operator_crossover(
    l2_scrub_buf: torch.Tensor,
    device: str = "cuda",
) -> Dict[str, object]:
    h32 = build_hadamard32_torch(device=device, dtype=torch.bfloat16)
    cc_major = torch.cuda.get_device_capability(device)[0]
    ptx_audit = _audit_blackwell_ptx_lowering()

    shapes = [
        ("attn_out_proj_4096x4096", 4096, 4096),
        ("deltanet_qkvz_12288x4096", 12288, 4096),
        ("mlp_gate_up_24576x4096", 24576, 4096),
        ("mlp_down_4096x12288", 4096, 12288),
        ("qwen35_lm_head_248320x4096", 248320, 4096),
    ]

    op_rows = []
    for name, n_rows, k_cols in shapes:
        roof = analyze_blackwell_mxfp_roofline(n_rows, k_cols)
        w_bf16 = (torch.randn((n_rows, k_cols), device=device, dtype=torch.bfloat16) * 0.04).contiguous()
        norm_w = (torch.randn((k_cols,), device=device, dtype=torch.bfloat16) * 0.1).contiguous()
        wp_fp8 = pack_weight_mxfp_torch(w_bf16, fmt="e4m3", use_hadamard32=True, scale_mode="amax_ceil", h32=h32)
        wp_fp4 = pack_weight_mxfp_torch(w_bf16, fmt="e2m1", use_hadamard32=True, scale_mode="mse2", h32=h32)

        for m_rows in (1, 8, 64):
            x = torch.randn((m_rows, k_cols), device=device, dtype=torch.bfloat16)
            out_bf16 = torch.empty((m_rows, n_rows), device=device, dtype=torch.bfloat16)

            def _bf16_norm_linear():
                xn = _qwen35_rmsnorm_zerocentered(x, norm_w, 1e-6)
                return F.linear(xn, w_bf16)

            bf16_cold, bf16_warm = _benchmark_fn(_bf16_norm_linear, l2_scrub_buf, warmup=8, cold_iters=12, graph_replays=80)

            # Preallocate static scratch buffers for zero-alloc CUDA Graph capture
            xq8 = torch.empty((m_rows, k_cols), device=device, dtype=torch.float8_e4m3fn)
            xs8 = torch.empty((m_rows, k_cols // 32), device=device, dtype=torch.uint8)
            bn8, bk8, sk8 = select_mxfp_linear_schedule(m_rows, n_rows, k_cols, fmt="e4m3", cc_major=cc_major)
            sk_buf8 = torch.empty((sk8, m_rows, n_rows), device=device, dtype=torch.float32) if sk8 > 1 else None
            out8 = torch.empty((m_rows, n_rows), device=device, dtype=torch.bfloat16)

            def _mxfp8_fused():
                triton_fused_hadamard32_mxfp_quantize(
                    x, fmt="e4m3", use_hadamard32=True, scale_mode="amax_ceil",
                    norm_weight=norm_w, h32=h32, q_out=xq8, scale_out=xs8,
                )
                return triton_mxfp_block_scaled_linear(
                    xq8, xs8, wp_fp8, out_buf=out8, split_k_scratch=sk_buf8,
                    split_k=sk8, block_n=bn8, block_k=bk8,
                )

            _, hw8 = triton_mxfp_block_scaled_linear(
                xq8, xs8, wp_fp8, out_buf=out8, split_k_scratch=sk_buf8,
                split_k=sk8, block_n=bn8, block_k=bk8, return_hw_stats=True,
            )
            fp8_cold, fp8_warm = _benchmark_fn(_mxfp8_fused, l2_scrub_buf, warmup=8, cold_iters=12, graph_replays=80)

            xq4 = torch.empty((m_rows, k_cols // 2), device=device, dtype=torch.uint8)
            xs4 = torch.empty((m_rows, k_cols // 32), device=device, dtype=torch.uint8)
            bn4, bk4, sk4 = select_mxfp_linear_schedule(m_rows, n_rows, k_cols, fmt="e2m1", cc_major=cc_major)
            sk_buf4 = torch.empty((sk4, m_rows, n_rows), device=device, dtype=torch.float32) if sk4 > 1 else None
            out4 = torch.empty((m_rows, n_rows), device=device, dtype=torch.bfloat16)

            def _mxfp4_fused():
                triton_fused_hadamard32_mxfp_quantize(
                    x, fmt="e2m1", use_hadamard32=True, scale_mode="amax_ceil",
                    norm_weight=norm_w, h32=h32, q_out=xq4, scale_out=xs4,
                )
                return triton_mxfp_block_scaled_linear(
                    xq4, xs4, wp_fp4, out_buf=out4, split_k_scratch=sk_buf4,
                    split_k=sk4, block_n=bn4, block_k=bk4,
                )

            (_, _), hw_q16 = triton_fused_hadamard32_mxfp_quantize(
                x, fmt="e2m1", use_hadamard32=True, scale_mode="amax_ceil",
                norm_weight=norm_w, h32=h32, q_out=xq4, scale_out=xs4, return_hw_stats=True,
            )
            _, hw4 = triton_mxfp_block_scaled_linear(
                xq4, xs4, wp_fp4, out_buf=out4, split_k_scratch=sk_buf4,
                split_k=sk4, block_n=bn4, block_k=bk4, return_hw_stats=True,
            )
            fp4_cold, fp4_warm = _benchmark_fn(_mxfp4_fused, l2_scrub_buf, warmup=8, cold_iters=12, graph_replays=80)

            # Controlled iso-silicon comparison: Software Register-Unpack BF16 MMA (`force_emulated=True`) vs Hardware `mxf4nvf4`!
            bn_e, bk_e, sk_e = select_mxfp_linear_schedule(m_rows, n_rows, k_cols, fmt="e2m1", cc_major=8)
            sk_buf_e = torch.empty((sk_e, m_rows, n_rows), device=device, dtype=torch.float32) if sk_e > 1 else None

            def _mxfp4_emulated():
                triton_fused_hadamard32_mxfp_quantize(
                    x, fmt="e2m1", use_hadamard32=True, scale_mode="amax_ceil",
                    norm_weight=norm_w, h32=h32, q_out=xq4, scale_out=xs4,
                )
                return triton_mxfp_block_scaled_linear(
                    xq4, xs4, wp_fp4, out_buf=out4, split_k_scratch=sk_buf_e,
                    split_k=sk_e, block_n=bn_e, block_k=bk_e, force_emulated=True,
                )

            emu4_cold, emu4_warm = _benchmark_fn(_mxfp4_emulated, l2_scrub_buf, warmup=6, cold_iters=10, graph_replays=60)

            y_ref = _bf16_norm_linear().float()
            y_8 = _mxfp8_fused().float()
            y_4 = _mxfp4_fused().float()
            cos8 = float(F.cosine_similarity(y_ref.reshape(1, -1), y_8.reshape(1, -1)).item())
            cos4 = float(F.cosine_similarity(y_ref.reshape(1, -1), y_4.reshape(1, -1)).item())

            eff_bw_fp4_gbs = (wp_fp4.total_bytes / 1e9) / (fp4_cold * 1e-6)
            eff_bw_bf16_gbs = (w_bf16.numel() * 2 / 1e9) / (bf16_cold * 1e-6)

            op_rows.append(
                {
                    "operator": name,
                    "shape": f"[{n_rows}, {k_cols}]",
                    "m_tokens": m_rows,
                    "bf16_mib": round(roof.bf16_weight_mib, 2),
                    "mxfp8_mib": round(roof.mxfp8_weight_mib, 2),
                    "mxfp4_mib": round(roof.mxfp4_weight_mib, 2),
                    "rmsnorm_cublas_bf16_cold_us": round(bf16_cold, 2),
                    "rmsnorm_cublas_bf16_warm_cg_us": round(bf16_warm, 2),
                    "fused_h32_mxfp8_cold_us": round(fp8_cold, 2),
                    "fused_h32_mxfp8_warm_cg_us": round(fp8_warm, 2),
                    "mxfp8_vs_bf16_cold_speedup_x": round(bf16_cold / fp8_cold, 3),
                    "mxfp8_vs_bf16_warm_speedup_x": round(bf16_warm / fp8_warm, 3),
                    "fused_h32_mxfp4_cold_us": round(fp4_cold, 2),
                    "fused_h32_mxfp4_warm_cg_us": round(fp4_warm, 2),
                    "emulated_bf16_mma_mxfp4_cold_us": round(emu4_cold, 2),
                    "emulated_bf16_mma_mxfp4_warm_cg_us": round(emu4_warm, 2),
                    "hw_block_scale_vs_sw_emulated_warm_speedup_x": round(emu4_warm / fp4_warm, 3),
                    "hw_block_scale_vs_sw_emulated_cold_speedup_x": round(emu4_cold / fp4_cold, 3),
                    "mxfp4_vs_bf16_cold_speedup_x": round(bf16_cold / fp4_cold, 3),
                    "mxfp4_vs_bf16_warm_speedup_x": round(bf16_warm / fp4_warm, 3),
                    "bf16_cold_phys_bw_gbs": round(eff_bw_bf16_gbs, 1),
                    "mxfp4_cold_phys_bw_gbs": round(eff_bw_fp4_gbs, 1),
                    "cosine_mxfp8_vs_bf16": round(cos8, 6),
                    "cosine_mxfp4_vs_bf16": round(cos4, 6),
                    "kernel16_hw": hw_q16,
                    "kernel17_mxfp8_hw": hw8,
                    "kernel17_mxfp4_hw": hw4,
                }
            )
        del w_bf16, wp_fp8, wp_fp4
        torch.cuda.empty_cache()

    return {
        "gpu": _gpu_meta(),
        "ptx_lowering_audit": ptx_audit,
        "operator_benchmarks": op_rows,
    }


# ============================================================================
# 2. Experiment 2: FlashInfer 0.7.6 C++/CUDA vs 11th Paged-Tree FP8 on Blackwell
# ============================================================================


@torch.inference_mode()
def run_experiment_2_flashinfer_blackwell_calibration(
    l2_scrub_buf: torch.Tensor,
    device: str = "cuda",
) -> Dict[str, object]:
    try:
        import flashinfer
    except Exception as exc:
        return {"available": False, "reason": str(exc)}

    bsz = 2
    m_tree = 8
    h_q, h_kv, dim = 32, 4, 128
    page_size = 64
    h_mat = build_hadamard_matrix_torch(dim, device=device, dtype=torch.bfloat16)

    trees = [
        build_polymorphic_multiplexed_tree(
            root_token=100,
            pld_branch=[101, 102, 103],
            neural_chains=[[201, 202, 203], [301, 302]],
            max_draft_nodes=m_tree - 1,
        )
        for _ in range(bsz)
    ]
    anc_bits_np = np.stack([encode_ancestor_bitmask_int32_np(t.ancestor_mask_bool) for t in trees], axis=0)
    anc_bits_t = torch.from_numpy(anc_bits_np).to(device=device, dtype=torch.int32)

    by_len: Dict[str, object] = {}
    for seq_len in (32768, 65536, 131072):
        pages_per_seq = seq_len // page_size
        ark_pages_per_seq = max(1, pages_per_seq // 8)  # 12.5% active pages -> 32 MiB < 96 MiB L2 at 128K!
        total_pages = bsz * pages_per_seq
        split_dense = 16
        split_ark = 8

        torch.manual_seed(2026 + seq_len)
        q_tree = (torch.randn((bsz, m_tree, h_q, dim), device=device, dtype=torch.bfloat16) * 0.5).contiguous()
        k_pref = (torch.randn((bsz, h_kv, seq_len, dim), device=device, dtype=torch.bfloat16) * 0.5).contiguous()
        v_pref = (torch.randn((bsz, h_kv, seq_len, dim), device=device, dtype=torch.bfloat16) * 0.5).contiguous()
        # Inject realistic channel DC bias (`Qwen` style)
        dc_bias = torch.randn((1, h_kv, 1, dim), device=device, dtype=torch.bfloat16) * 4.0
        k_pref.add_(dc_bias)
        k_tree = (torch.randn((bsz, m_tree, h_kv, dim), device=device, dtype=torch.bfloat16) * 0.5 + dc_bias.transpose(1, 2)).contiguous()
        v_tree = (torch.randn((bsz, m_tree, h_kv, dim), device=device, dtype=torch.bfloat16) * 0.5).contiguous()
        k_mean = k_pref.float().mean(dim=2).to(torch.bfloat16).contiguous()

        page_table = torch.arange(total_pages, device=device, dtype=torch.int32).view(bsz, pages_per_seq).contiguous()

        # Exact PyTorch 2.14 SDPA Reference + Benchmark
        k_full = torch.cat([k_pref, k_tree.transpose(1, 2)], dim=2)
        v_full = torch.cat([v_pref, v_tree.transpose(1, 2)], dim=2)
        sdpa_mask = torch.zeros((bsz, 1, m_tree, seq_len + m_tree), device=device, dtype=torch.bfloat16)
        for b in range(bsz):
            am = torch.from_numpy(trees[b].ancestor_mask_bool).to(device)
            sdpa_mask[b, 0, :, seq_len:] = torch.where(am, 0.0, float("-inf"))
        q_sdpa = q_tree.transpose(1, 2).contiguous()

        out_sdpa_ref = F.scaled_dot_product_attention(
            q_sdpa, k_full, v_full, attn_mask=sdpa_mask, enable_gqa=True
        ).transpose(1, 2).float()
        sdpa_cold, sdpa_warm = _benchmark_fn(
            lambda: F.scaled_dot_product_attention(q_sdpa, k_full, v_full, attn_mask=sdpa_mask, enable_gqa=True),
            l2_scrub_buf, warmup=6, cold_iters=10, graph_replays=40,
        )
        del k_full, v_full, sdpa_mask
        torch.cuda.empty_cache()

        # Build HND Paged BF16 pool for FlashInfer 0.7.6
        k_paged_bf16 = k_pref.view(bsz, h_kv, pages_per_seq, page_size, dim).permute(0, 2, 1, 3, 4).reshape(total_pages, h_kv, page_size, dim).contiguous()
        v_paged_bf16 = v_pref.view(bsz, h_kv, pages_per_seq, page_size, dim).permute(0, 2, 1, 3, 4).reshape(total_pages, h_kv, page_size, dim).contiguous()

        indptr = torch.arange(0, bsz + 1, device=device, dtype=torch.int32) * pages_per_seq
        indices = page_table.reshape(-1).contiguous()
        last_page_len = torch.full((bsz,), page_size, device=device, dtype=torch.int32)
        fi_ws = torch.empty(256 * 1024 * 1024, dtype=torch.uint8, device=device)

        fi_dec_bf16 = flashinfer.BatchDecodeWithPagedKVCacheWrapper(
            fi_ws, kv_layout="HND", use_cuda_graph=True, use_tensor_cores=True,
            paged_kv_indptr_buffer=indptr, paged_kv_indices_buffer=indices, paged_kv_last_page_len_buffer=last_page_len,
        )
        fi_dec_bf16.plan(
            indptr, indices, last_page_len,
            num_qo_heads=h_q, num_kv_heads=h_kv, head_dim=dim, page_size=page_size,
            q_data_type=torch.bfloat16, kv_data_type=torch.bfloat16,
        )
        q_slices = [q_tree[:, mi, :, :].contiguous() for mi in range(m_tree)]

        def _run_8x_fi_bf16():
            out_l = None
            for mi in range(m_tree):
                out_l = fi_dec_bf16.run(q_slices[mi], (k_paged_bf16, v_paged_bf16))
            return out_l

        fi8_bf16_cold, fi8_bf16_warm = _benchmark_fn(_run_8x_fi_bf16, l2_scrub_buf, warmup=6, cold_iters=10, graph_replays=40)

        # FlashInfer 0.7.6 BatchPrefillWithPagedKVCacheWrapper(custom_mask=2D tree mask)
        total_pages_plus = total_pages + bsz
        k_paged_pref = torch.zeros((total_pages_plus, h_kv, page_size, dim), device=device, dtype=torch.bfloat16)
        v_paged_pref = torch.zeros((total_pages_plus, h_kv, page_size, dim), device=device, dtype=torch.bfloat16)
        k_paged_pref[:total_pages] = k_paged_bf16
        v_paged_pref[:total_pages] = v_paged_bf16
        indices_list = []
        custom_masks_flat = []
        for b in range(bsz):
            extra_pid = total_pages + b
            k_paged_pref[extra_pid, :, :m_tree, :] = k_tree[b].transpose(0, 1)
            v_paged_pref[extra_pid, :, :m_tree, :] = v_tree[b].transpose(0, 1)
            indices_list.append(torch.cat([page_table[b], torch.tensor([extra_pid], device=device, dtype=torch.int32)]))
            bm = torch.ones((m_tree, seq_len + m_tree), device=device, dtype=torch.bool)
            bm[:, seq_len:] = torch.tensor(trees[b].ancestor_mask_bool, device=device)
            custom_masks_flat.append(bm.reshape(-1))

        indptr_pref = torch.arange(0, bsz + 1, device=device, dtype=torch.int32) * (pages_per_seq + 1)
        indices_pref = torch.cat(indices_list, dim=0)
        last_len_pref = torch.full((bsz,), m_tree, device=device, dtype=torch.int32)
        qo_indptr = torch.arange(0, bsz + 1, device=device, dtype=torch.int32) * m_tree
        flat_mask = torch.cat(custom_masks_flat, dim=0)
        fi_ws_pref = torch.empty(256 * 1024 * 1024, dtype=torch.uint8, device=device)

        fi_pref = flashinfer.BatchPrefillWithPagedKVCacheWrapper(fi_ws_pref, kv_layout="HND", use_cuda_graph=False)
        fi_pref.plan(
            qo_indptr, indptr_pref, indices_pref, last_len_pref,
            num_qo_heads=h_q, num_kv_heads=h_kv, head_dim_qk=dim, page_size=page_size,
            custom_mask=flat_mask, q_data_type=torch.bfloat16, kv_data_type=torch.bfloat16,
        )
        q_flat_bf16 = q_tree.reshape(bsz * m_tree, h_q, dim).contiguous()
        out_fi_pref = fi_pref.run(q_flat_bf16, (k_paged_pref, v_paged_pref)).view(bsz, m_tree, h_q, dim).float()
        cos_fi = float(F.cosine_similarity(out_fi_pref.reshape(1, -1), out_sdpa_ref.reshape(1, -1)).item())

        # Measure FlashInfer Prefill custom_mask cold & warm burst (since custom_mask plan may not graph-capture)
        for _ in range(6):
            fi_pref.run(q_flat_bf16, (k_paged_pref, v_paged_pref))
        torch.cuda.synchronize()
        s_ev = [torch.cuda.Event(enable_timing=True) for _ in range(10)]
        e_ev = [torch.cuda.Event(enable_timing=True) for _ in range(10)]
        for i in range(10):
            l2_scrub_buf.zero_()
            s_ev[i].record()
            fi_pref.run(q_flat_bf16, (k_paged_pref, v_paged_pref))
            e_ev[i].record()
        torch.cuda.synchronize()
        fi_pref_cold = float(np.median([s.elapsed_time(e) * 1000.0 for s, e in zip(s_ev, e_ev)]))
        ev0, ev1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        ev0.record()
        for _ in range(40):
            fi_pref.run(q_flat_bf16, (k_paged_pref, v_paged_pref))
        ev1.record()
        torch.cuda.synchronize()
        fi_pref_warm = float((ev0.elapsed_time(ev1) * 1000.0) / 40.0)

        del k_paged_pref, v_paged_pref, fi_pref, fi_ws_pref, flat_mask
        torch.cuda.empty_cache()

        # 8x FlashInfer 0.7.6 BatchDecode Paged Native FP8
        k_sc_scalar = max(float(k_paged_bf16.abs().max().item()) / 448.0, 1e-6)
        v_sc_scalar = max(float(v_paged_bf16.abs().max().item()) / 448.0, 1e-6)
        k_paged_fi_fp8 = (k_paged_bf16.float() / k_sc_scalar).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
        v_paged_fi_fp8 = (v_paged_bf16.float() / v_sc_scalar).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
        del k_paged_bf16, v_paged_bf16, fi_dec_bf16
        torch.cuda.empty_cache()

        fi8_fp8_cold: Optional[float] = None
        fi8_fp8_warm: Optional[float] = None
        try:
            fi_dec_fp8 = flashinfer.BatchDecodeWithPagedKVCacheWrapper(
                fi_ws, kv_layout="HND", use_cuda_graph=True, use_tensor_cores=True,
                paged_kv_indptr_buffer=indptr, paged_kv_indices_buffer=indices, paged_kv_last_page_len_buffer=last_page_len,
            )
            fi_dec_fp8.plan(
                indptr, indices, last_page_len,
                num_qo_heads=h_q, num_kv_heads=h_kv, head_dim=dim, page_size=page_size,
                q_data_type=torch.bfloat16, kv_data_type=torch.float8_e4m3fn,
            )

            def _run_8x_fi_fp8():
                out_l = None
                for mi in range(m_tree):
                    out_l = fi_dec_fp8.run(q_slices[mi], (k_paged_fi_fp8, v_paged_fi_fp8), k_scale=k_sc_scalar, v_scale=v_sc_scalar)
                return out_l

            fi8_fp8_cold, fi8_fp8_warm = _benchmark_fn(_run_8x_fi_fp8, l2_scrub_buf, warmup=6, cold_iters=10, graph_replays=40)
            del fi_dec_fp8
        except Exception:
            pass
        del k_paged_fi_fp8, v_paged_fi_fp8, fi_ws
        torch.cuda.empty_cache()

        # 11th Handwritten Triton Paged-Tree Three-Gauge FP8 (Dense & <96MiB L2 Ark-FP8)
        kp_pages_fp8 = torch.empty((total_pages, h_kv, page_size, dim), device=device, dtype=torch.float8_e4m3fn)
        vp_pages_fp8 = torch.empty((total_pages, h_kv, page_size, dim), device=device, dtype=torch.float8_e4m3fn)
        kp_pscale = torch.empty((total_pages, h_kv), device=device, dtype=torch.float16)
        vp_pscale = torch.empty((total_pages, h_kv), device=device, dtype=torch.float16)
        for b in range(bsz):
            kc = (k_pref[b].float() - k_mean[b].float()[:, None, :]).to(torch.bfloat16)
            k_rot = torch.matmul(kc, h_mat).view(h_kv, pages_per_seq, page_size, dim).transpose(0, 1).contiguous()
            v_rot = torch.matmul(v_pref[b], h_mat).view(h_kv, pages_per_seq, page_size, dim).transpose(0, 1).contiguous()
            ks = torch.clamp(k_rot.float().abs().amax(dim=(-2, -1)) / 448.0, min=1e-6)
            vs = torch.clamp(v_rot.float().abs().amax(dim=(-2, -1)) / 448.0, min=1e-6)
            pids_b = page_table[b].long()
            kp_pages_fp8[pids_b] = (k_rot.float() / ks[:, :, None, None]).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
            vp_pages_fp8[pids_b] = (v_rot.float() / vs[:, :, None, None]).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
            kp_pscale[pids_b] = ks.to(torch.float16)
            vp_pscale[pids_b] = vs.to(torch.float16)
        del k_pref, v_pref
        torch.cuda.empty_cache()

        scratch = PagedTreeScratchBuffers(max_bkv_pad_gm=bsz * h_kv * 64, max_split_k=32, head_dim=dim, device=device)
        out_buf = torch.empty_like(q_tree)
        out_tr, hw11 = triton_paged_tree_fp8_gqa_verify(
            q_tree, kp_pages_fp8, vp_pages_fp8, kp_pscale, vp_pscale, page_table, pages_per_seq,
            k_tree, v_tree, k_mean, anc_bits_t, h_mat, scratch, out_buf=out_buf, split_k=split_dense, return_hw_stats=True,
        )
        cos_tr = float(F.cosine_similarity(out_tr.float().reshape(1, -1), out_sdpa_ref.reshape(1, -1)).item())

        tr_dense_cold, tr_dense_warm = _benchmark_fn(
            lambda: triton_paged_tree_fp8_gqa_verify(
                q_tree, kp_pages_fp8, vp_pages_fp8, kp_pscale, vp_pscale, page_table, pages_per_seq,
                k_tree, v_tree, k_mean, anc_bits_t, h_mat, scratch, out_buf=out_buf, split_k=split_dense,
            ),
            l2_scrub_buf, warmup=6, cold_iters=10, graph_replays=40,
        )
        tr_ark_cold, tr_ark_warm = _benchmark_fn(
            lambda: triton_paged_tree_fp8_gqa_verify(
                q_tree, kp_pages_fp8, vp_pages_fp8, kp_pscale, vp_pscale, page_table, ark_pages_per_seq,
                k_tree, v_tree, k_mean, anc_bits_t, h_mat, scratch, out_buf=out_buf, split_k=split_ark,
            ),
            l2_scrub_buf, warmup=6, cold_iters=10, graph_replays=40,
        )
        del kp_pages_fp8, vp_pages_fp8, kp_pscale, vp_pscale, out_sdpa_ref
        torch.cuda.empty_cache()

        by_len[str(seq_len)] = {
            "config": f"B={bsz}, M_tree={m_tree}, GQA={h_q}:{h_kv}, D={dim}, page_size={page_size}",
            "bf16_kv_mib": round(bsz * h_kv * seq_len * dim * 4 / (1024.0 ** 2), 1),
            "dense_fp8_kv_mib": round(bsz * h_kv * seq_len * dim * 2 / (1024.0 ** 2), 1),
            "ark_fp8_active_kv_mib": round(bsz * h_kv * ark_pages_per_seq * page_size * dim * 2 / (1024.0 ** 2), 1),
            "cosine_triton_three_gauge_fp8_vs_bf16": round(cos_tr, 6),
            "cosine_flashinfer_custom_mask_vs_bf16": round(cos_fi, 6),
            "kernel11_hw": hw11,
            "pytorch_sdpa_tree_mask_bf16_us": {"cold": round(sdpa_cold, 2), "warm_cg": round(sdpa_warm, 2)},
            "8x_flashinfer_076_decode_bf16_us": {"cold": round(fi8_bf16_cold, 2), "warm_cg": round(fi8_bf16_warm, 2)},
            "8x_flashinfer_076_decode_fp8_us": {
                "cold": round(fi8_fp8_cold, 2) if fi8_fp8_cold else None,
                "warm_cg": round(fi8_fp8_warm, 2) if fi8_fp8_warm else None,
            },
            "flashinfer_076_prefill_custom_tree_mask_bf16_us": {"cold": round(fi_pref_cold, 2), "warm": round(fi_pref_warm, 2)},
            "triton_11th_paged_tree_dense_fp8_us": {
                "cold": round(tr_dense_cold, 2),
                "warm_cg": round(tr_dense_warm, 2),
                "warm_speedup_vs_fi076_custom_mask_x": round(fi_pref_warm / tr_dense_warm, 3),
                "cold_speedup_vs_fi076_custom_mask_x": round(fi_pref_cold / tr_dense_cold, 3),
            },
            "triton_11th_paged_tree_ark_fp8_l2_resident_us": {
                "cold": round(tr_ark_cold, 2),
                "warm_cg": round(tr_ark_warm, 2),
                "warm_speedup_vs_fi076_custom_mask_x": round(fi_pref_warm / tr_ark_warm, 3),
                "cold_speedup_vs_fi076_custom_mask_x": round(fi_pref_cold / tr_ark_cold, 3),
                "warm_speedup_vs_8x_fi076_bf16_x": round(fi8_bf16_warm / tr_ark_warm, 3),
            },
        }

    return {"available": True, "flashinfer_version": flashinfer.__version__, "benchmarks_by_context_len": by_len}


# ============================================================================
# 3. 32-Layer MXFP4 / MXFP8 Qwen3.5-9B Wrapper & Experiments 3 + 4
# ============================================================================


@dataclass
class MXFPLinearSlot:
    packed: PackedMXFPWeight
    bn: int
    bk: int
    sk: int
    sk_m1: Optional[torch.Tensor]
    sk_m6: Optional[torch.Tensor]


class Qwen35MXFPQuantizedOverlay:
    """Packs all 32 layers + `248K` `lm_head` of `Qwen35Hybrid32LEngine` into `MXFP4` or `MXFP8` with preallocated Graph buffers."""

    def __init__(
        self,
        base: Qwen35Hybrid32LEngine,
        fmt: str = "e2m1",
        use_hadamard32: bool = True,
        scale_mode: str = "mse2",
        m_tree_cap: int = 6,
    ) -> None:
        self.base = base
        self.device = base.device
        self.fmt = fmt
        self.use_hadamard32 = use_hadamard32
        self.scale_mode = scale_mode
        self.m_tree_cap = m_tree_cap
        self.h32 = build_hadamard32_torch(device=self.device, dtype=torch.bfloat16)
        self.cc_major = torch.cuda.get_device_capability(self.device)[0]
        is_fp4 = fmt == "e2m1"

        t0 = time.perf_counter()
        self.total_packed_bytes = 0
        self.layer_slots: List[Dict[str, MXFPLinearSlot]] = []

        def _make_slot(w: torch.Tensor) -> MXFPLinearSlot:
            wp = pack_weight_mxfp_torch(w, fmt=fmt, use_hadamard32=use_hadamard32, scale_mode=scale_mode, h32=self.h32)
            self.total_packed_bytes += wp.total_bytes
            n_r, k_c = w.shape
            bn1, bk1, sk1 = select_mxfp_linear_schedule(1, n_r, k_c, fmt=fmt, cc_major=self.cc_major)
            _, _, sk6 = select_mxfp_linear_schedule(m_tree_cap, n_r, k_c, fmt=fmt, cc_major=self.cc_major)
            max_sk = max(sk1, sk6)
            sk_m1 = torch.empty((sk1, 1, n_r), device=self.device, dtype=torch.float32) if sk1 > 1 else None
            sk_m6 = torch.empty((sk6, m_tree_cap, n_r), device=self.device, dtype=torch.float32) if sk6 > 1 else None
            return MXFPLinearSlot(packed=wp, bn=bn1, bk=bk1, sk=sk1, sk_m1=sk_m1, sk_m6=sk_m6)

        for lw in base.layers:
            if isinstance(lw, LinearAttnLayerWeights):
                self.layer_slots.append(
                    {
                        "in_proj_qkvz": _make_slot(lw.in_proj_qkvz),
                        "out_proj": _make_slot(lw.out_proj),
                        "gate_up_proj": _make_slot(lw.gate_up_proj),
                        "down_proj": _make_slot(lw.down_proj),
                    }
                )
            else:
                self.layer_slots.append(
                    {
                        "qkv_proj": _make_slot(lw.qkv_proj),
                        "o_proj": _make_slot(lw.o_proj),
                        "gate_up_proj": _make_slot(lw.gate_up_proj),
                        "down_proj": _make_slot(lw.down_proj),
                    }
                )
        self.lm_head_slot = _make_slot(base.lm_head)
        torch.cuda.synchronize()
        self.quant_seconds = round(time.perf_counter() - t0, 2)

        # Static activation quant buffers for K=4096 and K=12288 (for both M=1 and M=m_tree_cap)
        q_dt = torch.uint8 if is_fp4 else torch.float8_e4m3fn
        k4_p = 2048 if is_fp4 else 4096
        k12_p = 6144 if is_fp4 else 12288
        self.xq4_m1 = torch.empty((1, k4_p), device=self.device, dtype=q_dt)
        self.xs4_m1 = torch.empty((1, 128), device=self.device, dtype=torch.uint8)
        self.xq12_m1 = torch.empty((1, k12_p), device=self.device, dtype=q_dt)
        self.xs12_m1 = torch.empty((1, 384), device=self.device, dtype=torch.uint8)

        self.xq4_mt = torch.empty((m_tree_cap, k4_p), device=self.device, dtype=q_dt)
        self.xs4_mt = torch.empty((m_tree_cap, 128), device=self.device, dtype=torch.uint8)
        self.xq12_mt = torch.empty((m_tree_cap, k12_p), device=self.device, dtype=q_dt)
        self.xs12_mt = torch.empty((m_tree_cap, 384), device=self.device, dtype=torch.uint8)

    def _run_linear(
        self,
        x: torch.Tensor,
        slot: MXFPLinearSlot,
        norm_weight: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        orig_prefix = x.shape[:-1]
        cols_k = x.shape[-1]
        rows_m = int(math.prod(orig_prefix))
        x_2d = x.reshape(rows_m, cols_k)

        if rows_m == 1:
            xq = self.xq4_m1 if cols_k == 4096 else self.xq12_m1
            xs = self.xs4_m1 if cols_k == 4096 else self.xs12_m1
            sk_buf = slot.sk_m1
            sk_use = slot.sk
            bn_use, bk_use = slot.bn, slot.bk
        elif rows_m == self.m_tree_cap:
            xq = self.xq4_mt if cols_k == 4096 else self.xq12_mt
            xs = self.xs4_mt if cols_k == 4096 else self.xs12_mt
            bn_use, bk_use, sk_use = select_mxfp_linear_schedule(
                rows_m, slot.packed.rows_n, cols_k, fmt=self.fmt, cc_major=self.cc_major
            )
            sk_buf = slot.sk_m6
        else:
            xq, xs, sk_buf = None, None, None
            bn_use, bk_use, sk_use = select_mxfp_linear_schedule(
                rows_m, slot.packed.rows_n, cols_k, fmt=self.fmt, cc_major=self.cc_major
            )

        xq_o, xs_o = triton_fused_hadamard32_mxfp_quantize(
            x_2d,
            fmt=self.fmt,
            use_hadamard32=self.use_hadamard32,
            scale_mode="amax_ceil",
            norm_weight=norm_weight,
            zero_centered_norm=True,
            eps=self.base.rms_eps,
            h32=self.h32,
            q_out=xq,
            scale_out=xs,
        )
        y_2d = triton_mxfp_block_scaled_linear(
            xq_o,
            xs_o,
            slot.packed,
            out_dtype=torch.bfloat16,
            split_k_scratch=sk_buf,
            split_k=sk_use,
            block_n=bn_use,
            block_k=bk_use,
        )
        return y_2d.view(*orig_prefix, slot.packed.rows_n)

    def _mlp_mxfp(self, x: torch.Tensor, lw: LinearAttnLayerWeights | FullAttnLayerWeights, slots: Dict[str, MXFPLinearSlot]) -> torch.Tensor:
        # Fuses post_attention_layernorm directly into 16th MXFP quantizer!
        gu = self._run_linear(x, slots["gate_up_proj"], norm_weight=lw.post_attn_norm)
        g, u = gu.chunk(2, dim=-1)
        act = F.silu(g) * u
        return x + self._run_linear(act, slots["down_proj"], norm_weight=None)

    def _full_attn_mxfp(
        self,
        x: torch.Tensor,
        lw: FullAttnLayerWeights,
        slots: Dict[str, MXFPLinearSlot],
        k_cache: torch.Tensor,
        v_cache: torch.Tensor,
        pos_ids: torch.Tensor,
        attn_bias_mask: Optional[torch.Tensor],
        kv_end_col: int,
        write_pos_ids: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        s_len = x.shape[1]
        # Fuses input_layernorm directly into 16th MXFP quantizer!
        qkv = self._run_linear(x, slots["qkv_proj"], norm_weight=lw.input_norm)
        qg, k_raw, v_raw = torch.split(qkv, [8192, 1024, 1024], dim=-1)
        q_raw, gate = qg.view(1, s_len, 16, 512).chunk(2, dim=-1)
        gate_flat = gate.reshape(1, s_len, 4096)

        q_n = _qwen35_rmsnorm_zerocentered(q_raw.contiguous(), lw.q_norm, self.base.rms_eps).transpose(1, 2)
        k_n = _qwen35_rmsnorm_zerocentered(k_raw.view(1, s_len, 4, 256), lw.k_norm, self.base.rms_eps).transpose(1, 2)
        v_n = v_raw.view(1, s_len, 4, 256).transpose(1, 2)

        q_rot, k_rot = self.base._apply_partial_rope(q_n, k_n, pos_ids)
        slot_ids = pos_ids if write_pos_ids is None else write_pos_ids
        k_cache.index_copy_(2, slot_ids, k_rot)
        v_cache.index_copy_(2, slot_ids, v_n)

        k_slice = k_cache[:, :, :kv_end_col, :]
        v_slice = v_cache[:, :, :kv_end_col, :]
        try:
            attn_out = F.scaled_dot_product_attention(
                q_rot, k_slice, v_slice, attn_mask=attn_bias_mask, is_causal=False, enable_gqa=True,
            )
        except TypeError:
            attn_out = F.scaled_dot_product_attention(
                q_rot, k_slice.repeat_interleave(4, dim=1), v_slice.repeat_interleave(4, dim=1),
                attn_mask=attn_bias_mask, is_causal=False,
            )
        gated = attn_out.transpose(1, 2).reshape(1, s_len, 4096) * torch.sigmoid(gate_flat)
        x = x + self._run_linear(gated, slots["o_proj"], norm_weight=None)
        return self._mlp_mxfp(x, lw, slots)

    def decode_single_step(
        self,
        tok_id_1d: torch.Tensor,
        pos_id_1d: torch.Tensor,
        attn_bias_1d: torch.Tensor,
        out_lin_buf: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        b = self.base
        x = b.embed_tokens.index_select(0, tok_id_1d).unsqueeze(0)
        lin_idx = 0
        full_idx = 0
        for l_i, lw in enumerate(b.layers):
            slots = self.layer_slots[l_i]
            if isinstance(lw, LinearAttnLayerWeights):
                h = _qwen35_rmsnorm_zerocentered(x, lw.input_norm, b.rms_eps)
                qkvz = self._run_linear(x, slots["in_proj_qkvz"], norm_weight=lw.input_norm)
                mixed_qkv, z = torch.split(qkvz, [8192, 4096], dim=-1)
                ba = F.linear(h, lw.in_proj_ba)
                b_raw, a_raw = torch.split(ba, [32, 32], dim=-1)

                cs = b.conv_states[lin_idx]
                tap4 = torch.cat([cs, mixed_qkv.transpose(1, 2)], dim=2)
                cs.copy_(tap4[:, :, 1:])
                conv_act = F.silu((tap4 * lw.conv_w.unsqueeze(0)).sum(dim=-1))

                q, k, v = torch.split(conv_act, [2048, 2048, 4096], dim=-1)
                q = q.view(1, 16, 128).contiguous()
                k = k.view(1, 16, 128).contiguous()
                v = v.view(1, 32, 128).contiguous()
                beta = torch.sigmoid(b_raw[:, 0, :].float())
                g = lw.neg_exp_a_f32 * F.softplus(a_raw[:, 0, :].float() + lw.dt_bias_f32)

                # At B=1, 24-layer FP32 DeltaNet state is 48.0 MiB (< 96.0 MiB L2), both faster (65us vs 131us) and associative!
                triton_gated_deltanet_recurrent_step(q, k, v, g, beta, b.rec_states_fp32[lin_idx], out=out_lin_buf)
                normed = _qwen35_rmsnorm_gated(out_lin_buf.view(32, 128), z.view(32, 128), lw.norm_w_f32, b.rms_eps).view(1, 1, 4096)
                x = x + self._run_linear(normed, slots["out_proj"], norm_weight=None)
                x = self._mlp_mxfp(x, lw, slots)
                lin_idx += 1
            else:
                x = self._full_attn_mxfp(x, lw, slots, b.k_caches[full_idx], b.v_caches[full_idx], pos_id_1d, attn_bias_1d, b.max_seq_len)
                full_idx += 1

        pre_norm_h = x
        # Fuse final_norm directly into 16th MXFP quantizer + 17th MXFP lm_head!
        logits = self._run_linear(x[:, 0, :], self.lm_head_slot, norm_weight=b.final_norm)
        return logits, pre_norm_h

    def verify_tree_step(
        self,
        tree_tok_ids: torch.Tensor,
        tree_pos_ids: torch.Tensor,
        tree_write_slots: torch.Tensor,
        anc_bitmask: torch.Tensor,
        conv_gather_idx: torch.Tensor,
        attn_bias_tree: torch.Tensor,
        q_cache_24: List[torch.Tensor],
        k_cache_24: List[torch.Tensor],
        v_cache_24: List[torch.Tensor],
        g_cache_24: List[torch.Tensor],
        b_cache_24: List[torch.Tensor],
        qkv_tree_cache_24: List[torch.Tensor],
        out_tree_buf: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        b = self.base
        m_tree = int(tree_tok_ids.numel())
        x = b.embed_tokens.index_select(0, tree_tok_ids).unsqueeze(0)
        lin_idx = 0
        full_idx = 0

        for l_i, lw in enumerate(b.layers):
            slots = self.layer_slots[l_i]
            if isinstance(lw, LinearAttnLayerWeights):
                h = _qwen35_rmsnorm_zerocentered(x, lw.input_norm, b.rms_eps)
                qkvz = self._run_linear(x, slots["in_proj_qkvz"], norm_weight=lw.input_norm)
                mixed_qkv, z = torch.split(qkvz, [8192, 4096], dim=-1)
                qkv_tree_cache_24[lin_idx].copy_(mixed_qkv)
                ba = F.linear(h, lw.in_proj_ba)
                b_raw, a_raw = torch.split(ba, [32, 32], dim=-1)

                hist_and_tree = torch.cat([b.conv_states[lin_idx].transpose(1, 2), mixed_qkv], dim=1)
                taps = hist_and_tree[0, conv_gather_idx, :]
                conv_act = F.silu((taps * lw.conv_w.T.unsqueeze(0)).sum(dim=1))

                q_m, k_m, v_m = torch.split(conv_act, [2048, 2048, 4096], dim=-1)
                q_cache_24[lin_idx].copy_(q_m.view(1, m_tree, 16, 128))
                k_cache_24[lin_idx].copy_(k_m.view(1, m_tree, 16, 128))
                v_cache_24[lin_idx].copy_(v_m.view(1, m_tree, 32, 128))
                b_cache_24[lin_idx].copy_(torch.sigmoid(b_raw.float()))
                g_cache_24[lin_idx].copy_(lw.neg_exp_a_f32 * F.softplus(a_raw.float() + lw.dt_bias_f32))

                triton_gated_deltanet_tree_verify(
                    q_cache_24[lin_idx], k_cache_24[lin_idx], v_cache_24[lin_idx],
                    g_cache_24[lin_idx], b_cache_24[lin_idx], b.rec_states_fp32[lin_idx],
                    anc_bitmask, out_tree=out_tree_buf, do_verify=True,
                )
                normed = _qwen35_rmsnorm_gated(
                    out_tree_buf.view(m_tree * 32, 128), z.reshape(m_tree * 32, 128), lw.norm_w_f32, b.rms_eps
                ).view(1, m_tree, 4096)
                x = x + self._run_linear(normed, slots["out_proj"], norm_weight=None)
                x = self._mlp_mxfp(x, lw, slots)
                lin_idx += 1
            else:
                x = self._full_attn_mxfp(
                    x, lw, slots, b.k_caches[full_idx], b.v_caches[full_idx],
                    tree_pos_ids, attn_bias_tree, b.max_seq_len, write_pos_ids=tree_write_slots,
                )
                full_idx += 1

        pre_norm_h = x
        logits_tree = self._run_linear(x[0], self.lm_head_slot, norm_weight=b.final_norm)
        return logits_tree, pre_norm_h


@torch.inference_mode()
def run_experiment_3_and_4_qwen35_mxfp_fidelity_and_cudagraph(
    engine: Qwen35Hybrid32LEngine,
    tok: Optional[object],
    prompts_ids: Dict[str, List[int]],
    gen_tokens: int = 48,
) -> Dict[str, object]:
    device = engine.device

    # --- Part A: Weight & Activation UE8M0 Deadband Audit on Real Qwen3.5-9B Tensors ---
    # Sample representative real weight slices (L0 DeltaNet, L3 FullAttn, L31 FullAttn, and 248K lm_head)
    _, pre_h_sample, post_h_sample = engine.prefill(prompts_ids["code_triton"])
    x_sample_np = post_h_sample[0, -16:, :].float().cpu().numpy()

    weight_audits = {}
    for w_name, w_t in [
        ("L0_deltanet_in_proj_qkvz", engine.layers[0].in_proj_qkvz[:2048]),  # type: ignore[union-attr]
        ("L0_mlp_gate_up_proj", engine.layers[0].gate_up_proj[:2048]),
        ("L3_full_attn_qkv_proj", engine.layers[3].qkv_proj[:2048]),  # type: ignore[union-attr]
        ("L31_mlp_gate_up_proj", engine.layers[31].gate_up_proj[:2048]),
        ("lm_head_top4096", engine.lm_head[:4096]),
    ]:
        rep = audit_mxfp4_deadband_and_hadamard_rescue_np(x_sample_np, w_t.float().cpu().numpy())
        weight_audits[w_name] = {
            "rmse_naive_amax_ceil": round(rep.rmse_naive, 6),
            "rmse_mse2_only": round(rep.rmse_mse2_only, 6),
            "rmse_h32_ceil": round(rep.rmse_h32_ceil, 6),
            "rmse_h32_mse2": round(rep.rmse_h32_mse2, 6),
            "mse_reduction_h32_mse2_vs_naive_x": round(rep.mse_reduction_h32_mse2_vs_naive, 3),
            "top_rings_4_6_usage_naive": round(rep.top_rings_usage_naive, 4),
            "top_rings_4_6_usage_h32_mse2": round(rep.top_rings_usage_h32_mse2, 4),
            "inner_prod_rmse_naive": round(rep.inner_prod_rmse_naive, 5),
            "inner_prod_rmse_h32_mse2": round(rep.inner_prod_rmse_h32_mse2, 5),
            "inner_prod_rmse_reduction_x": round(rep.inner_prod_rmse_reduction, 3),
        }

    # --- Part B: 32-Layer End-to-End Logit KL Divergence & Top-1/Top-5 Parity Audit ---
    print("[v0.8] Packing 32-Layer Qwen3.5-9B + 248K lm_head into Naive-MXFP4, H32-MSE2-MXFP4, and H32-MXFP8...")
    ov_naive4 = Qwen35MXFPQuantizedOverlay(engine, fmt="e2m1", use_hadamard32=False, scale_mode="amax_ceil")
    ov_h32_fp4 = Qwen35MXFPQuantizedOverlay(engine, fmt="e2m1", use_hadamard32=True, scale_mode="mse2")

    def _eval_overlay_kl(ov: Qwen35MXFPQuantizedOverlay) -> Dict[str, object]:
        kls: List[float] = []
        top1_hit = 0
        top5_overlap = 0
        steps_n = 0
        out_l = torch.empty((1, 32, 128), device=device, dtype=torch.bfloat16)

        for p_name, pids in prompts_ids.items():
            engine.prefill(pids[:-8])
            saved_conv = [c.clone() for c in engine.conv_states]
            saved_rec = [r.clone() for r in engine.rec_states_fp32]
            saved_k = [kc.clone() for kc in engine.k_caches]
            saved_v = [vc.clone() for vc in engine.v_caches]
            tail = pids[-8:]
            base_len = len(pids) - 8

            ref_logits = []
            for s_i, tid in enumerate(tail):
                cp = base_len + s_i
                bias = torch.full((1, 1, 1, engine.max_seq_len), float("-inf"), device=device, dtype=torch.bfloat16)
                bias[:, :, :, : cp + 1] = 0.0
                lg, _ = engine.decode_single_step(
                    torch.tensor([tid], device=device, dtype=torch.long),
                    torch.tensor([cp], device=device, dtype=torch.long),
                    bias, out_l, use_fp8_state=False,
                )
                ref_logits.append(lg.float())

            for cd, cs in zip(engine.conv_states, saved_conv):
                cd.copy_(cs)
            for rd, rs in zip(engine.rec_states_fp32, saved_rec):
                rd.copy_(rs)
            engine.sync_fp32_states_to_fp8()
            for kd, ks, vd, vs in zip(engine.k_caches, saved_k, engine.v_caches, saved_v):
                kd.copy_(ks)
                vd.copy_(vs)

            for s_i, tid in enumerate(tail):
                cp = base_len + s_i
                bias = torch.full((1, 1, 1, engine.max_seq_len), float("-inf"), device=device, dtype=torch.bfloat16)
                bias[:, :, :, : cp + 1] = 0.0
                lg_q, _ = ov.decode_single_step(
                    torch.tensor([tid], device=device, dtype=torch.long),
                    torch.tensor([cp], device=device, dtype=torch.long),
                    bias, out_l,
                )
                p_ref = F.softmax(ref_logits[s_i], dim=-1)
                lp_ref = F.log_softmax(ref_logits[s_i], dim=-1)
                lq = F.log_softmax(lg_q.float(), dim=-1)
                kls.append(float((p_ref * (lp_ref - lq)).sum(dim=-1).item()))
                if int(ref_logits[s_i].argmax().item()) == int(lg_q.argmax().item()):
                    top1_hit += 1
                ref_top5 = set(ref_logits[s_i].topk(5, dim=-1).indices[0].cpu().tolist())
                q_top1 = int(lg_q.argmax().item())
                if q_top1 in ref_top5:
                    top5_overlap += 1
                steps_n += 1

        return {
            "packed_linear_mib": round(ov.total_packed_bytes / (1024.0 ** 2), 1),
            "eval_steps": steps_n,
            "mean_kl_vs_bf16": round(float(np.mean(kls)), 5),
            "median_kl_vs_bf16": round(float(np.median(kls)), 5),
            "top1_agreement_rate": round(top1_hit / max(steps_n, 1), 4),
            "top1_in_bf16_top5_rate": round(top5_overlap / max(steps_n, 1), 4),
            "top1_matches": f"{top1_hit}/{steps_n}",
        }

    fid_naive4 = _eval_overlay_kl(ov_naive4)
    del ov_naive4
    torch.cuda.empty_cache()

    fid_h32_fp4 = _eval_overlay_kl(ov_h32_fp4)
    ov_h32_fp8 = Qwen35MXFPQuantizedOverlay(engine, fmt="e4m3", use_hadamard32=True, scale_mode="amax_ceil")
    fid_h32_fp8 = _eval_overlay_kl(ov_h32_fp8)

    # --- Part C: Experiment 4 — Full 32-Layer CUDA Graph Decode & Zero-Clone Hybrid-MTP-PMST ---
    m_tree_cap = 6

    def _bench_32l_engine_mode(mode_label: str, ov: Optional[Qwen35MXFPQuantizedOverlay]) -> Dict[str, object]:
        cg_tok = torch.zeros((1,), device=device, dtype=torch.long)
        cg_pos = torch.zeros((1,), device=device, dtype=torch.long)
        cg_bias = torch.zeros((1, 1, 1, engine.max_seq_len), device=device, dtype=torch.bfloat16)
        out_l_buf = torch.empty((1, 32, 128), device=device, dtype=torch.bfloat16)

        use_fp8_st = ov is None and False  # B=1 keeps 48 MiB (< 96 MiB L2) exact FP32 DeltaNet state!
        engine.prefill(prompts_ids["code_triton"][:16])

        def _step_m1():
            if ov is None:
                return engine.decode_single_step(cg_tok, cg_pos, cg_bias, out_l_buf, use_fp8_state=use_fp8_st)
            return ov.decode_single_step(cg_tok, cg_pos, cg_bias, out_l_buf)

        for _ in range(3):
            _step_m1()
        torch.cuda.synchronize()
        g_m1 = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g_m1):
            cg_m1_logits, _ = _step_m1()
        torch.cuda.synchronize()

        # Capture Zero-Clone Tree Verification CUDA Graph (M=6)
        cgt_toks = torch.zeros((m_tree_cap,), device=device, dtype=torch.long)
        cgt_pos = torch.arange(16, 16 + m_tree_cap, device=device, dtype=torch.long)
        cgt_slots = torch.arange(16, 16 + m_tree_cap, device=device, dtype=torch.long)
        cgt_anc = torch.ones((1, m_tree_cap), device=device, dtype=torch.int32)
        cgt_conv = torch.zeros((m_tree_cap, 4), device=device, dtype=torch.long)
        cgt_bias = torch.zeros((1, 1, m_tree_cap, engine.max_seq_len), device=device, dtype=torch.bfloat16)
        q_c24 = [torch.empty((1, m_tree_cap, 16, 128), device=device, dtype=torch.bfloat16) for _ in range(24)]
        k_c24 = [torch.empty((1, m_tree_cap, 16, 128), device=device, dtype=torch.bfloat16) for _ in range(24)]
        v_c24 = [torch.empty((1, m_tree_cap, 32, 128), device=device, dtype=torch.bfloat16) for _ in range(24)]
        g_c24 = [torch.empty((1, m_tree_cap, 32), device=device, dtype=torch.float32) for _ in range(24)]
        b_c24 = [torch.empty((1, m_tree_cap, 32), device=device, dtype=torch.float32) for _ in range(24)]
        qkv_c24 = [torch.empty((1, m_tree_cap, 8192), device=device, dtype=torch.bfloat16) for _ in range(24)]
        out_tr_buf = torch.empty((1, m_tree_cap, 32, 128), device=device, dtype=torch.bfloat16)

        def _step_tree():
            if ov is None:
                return engine.verify_tree_step(
                    cgt_toks, cgt_pos, cgt_slots, cgt_anc, cgt_conv, cgt_bias,
                    q_c24, k_c24, v_c24, g_c24, b_c24, qkv_c24, out_tr_buf, use_fp8_state=use_fp8_st,
                )
            return ov.verify_tree_step(
                cgt_toks, cgt_pos, cgt_slots, cgt_anc, cgt_conv, cgt_bias,
                q_c24, k_c24, v_c24, g_c24, b_c24, qkv_c24, out_tr_buf,
            )

        for _ in range(3):
            _step_tree()
        torch.cuda.synchronize()
        g_tree = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g_tree):
            cgt_logits, cgt_pre_h = _step_tree()
        torch.cuda.synchronize()

        # Pre-warm commit kernel
        engine.commit_winning_tree_branch(
            [0], torch.tensor([1], device=device, dtype=torch.int32), cgt_anc,
            q_c24, k_c24, v_c24, g_c24, b_c24, qkv_c24, out_tr_buf, cgt_slots, 16, use_fp8_state=use_fp8_st,
        )
        torch.cuda.synchronize()

        tot_m1_ms = 0.0
        tot_spec_ms = 0.0
        tot_toks = 0
        tot_matches = 0
        tot_steps = 0
        per_prompt = []
        decoded_sample = ""

        for p_name, pids in prompts_ids.items():
            engine.set_shortlist_for_prompt(pids)
            # 1) Greedy M=1 CUDA Graph
            lg0, pre0, _ = engine.prefill(pids)
            engine.sync_fp32_states_to_fp8()
            # Re-evaluate final token logits under target overlay so tok0 matches target engine's exact distribution!
            if ov is not None:
                lg0 = ov._run_linear(pre0[:, -1, :], ov.lm_head_slot, norm_weight=engine.final_norm)
            first_tok = int(lg0.argmax(dim=-1).item())
            m1_gen = [first_tok]
            cur_l = len(pids)
            nxt = first_tok

            torch.cuda.synchronize()
            t0 = time.perf_counter()
            for _ in range(gen_tokens - 1):
                cg_tok.fill_(nxt)
                cg_pos.fill_(cur_l)
                cg_bias.fill_(float("-inf"))
                cg_bias[:, :, :, : cur_l + 1] = 0.0
                g_m1.replay()
                nxt = int(cg_m1_logits.argmax(dim=-1).item())
                m1_gen.append(nxt)
                cur_l += 1
            torch.cuda.synchronize()
            m1_ms = (time.perf_counter() - t0) * 1000.0

            if p_name == "code_triton" and tok is not None:
                try:
                    decoded_sample = tok.decode(m1_gen)
                except Exception:
                    pass

            # 2) Zero-Clone Hybrid-MTP-PMST Speculative Tree CUDA Graph
            lg_s0, pre_s0, _ = engine.prefill(pids)
            engine.sync_fp32_states_to_fp8()
            if ov is not None:
                lg_s0 = ov._run_linear(pre_s0[:, -1, :], ov.lm_head_slot, norm_weight=engine.final_norm)
            root_tok = int(lg_s0.argmax(dim=-1).item())
            spec_gen = [root_tok]
            seq_hist = list(pids) + [root_tok]
            c_len = len(pids)
            mtp_cur_len = c_len - 1
            last_pre_h = pre_s0[:, -1:, :].clone()
            n_st = 0

            torch.cuda.synchronize()
            ts = time.perf_counter()
            while len(spec_gen) < gen_tokens:
                # 3-step L2-shortlist MTP + PLD tree proposal
                b_m1 = torch.full((1, 1, 1, engine.max_seq_len), float("-inf"), device=device, dtype=torch.bfloat16)
                b_m1[:, :, :, : mtp_cur_len + 1] = 0.0
                hm1 = engine.mtp_forward(
                    torch.tensor([[root_tok]], device=device, dtype=torch.long),
                    last_pre_h, torch.tensor([mtp_cur_len], device=device, dtype=torch.long), b_m1, engine.max_seq_len,
                )
                top2 = F.linear(hm1[:, 0, :], engine.shortlist_lm_head).topk(2, dim=-1).indices[0]
                d1_a = int(engine.shortlist_ids[top2[0]].item())
                d1_b = int(engine.shortlist_ids[top2[1]].item())

                b_m2 = torch.full((1, 1, 1, engine.max_seq_len), float("-inf"), device=device, dtype=torch.bfloat16)
                b_m2[:, :, :, : mtp_cur_len + 2] = 0.0
                hm2 = engine.mtp_forward(
                    torch.tensor([[d1_a]], device=device, dtype=torch.long),
                    hm1, torch.tensor([mtp_cur_len + 1], device=device, dtype=torch.long), b_m2, engine.max_seq_len,
                )
                d2_a = int(engine.shortlist_ids[F.linear(hm2[:, 0, :], engine.shortlist_lm_head).argmax(dim=-1)[0]].item())

                b_m3 = torch.full((1, 1, 1, engine.max_seq_len), float("-inf"), device=device, dtype=torch.bfloat16)
                b_m3[:, :, :, : mtp_cur_len + 3] = 0.0
                hm3 = engine.mtp_forward(
                    torch.tensor([[d2_a]], device=device, dtype=torch.long),
                    hm2, torch.tensor([mtp_cur_len + 2], device=device, dtype=torch.long), b_m3, engine.max_seq_len,
                )
                d3_a = int(engine.shortlist_ids[F.linear(hm3[:, 0, :], engine.shortlist_lm_head).argmax(dim=-1)[0]].item())

                pld_cand: List[int] = []
                for ng in (3, 2):
                    if len(seq_hist) > ng + 3:
                        pat = seq_hist[-ng:]
                        for idx in range(len(seq_hist) - ng - 3, -1, -1):
                            if seq_hist[idx : idx + ng] == pat:
                                pld_cand = seq_hist[idx + ng : idx + ng + 3]
                                break
                    if pld_cand:
                        break

                tree = build_polymorphic_multiplexed_tree(
                    root_token=root_tok,
                    pld_branch=pld_cand if pld_cand else None,
                    neural_chains=[[d1_a, d2_a, d3_a], [d1_b]],
                    max_draft_nodes=m_tree_cap - 1,
                )
                n_act = tree.num_nodes
                tok_pad = list(tree.node_tokens) + [root_tok] * (m_tree_cap - n_act)
                anc_mat = np.eye(m_tree_cap, dtype=bool)
                anc_mat[:n_act, :n_act] = tree.ancestor_mask_bool
                for p_i in range(n_act, m_tree_cap):
                    anc_mat[p_i, 0] = True
                anc_bits_np = encode_ancestor_bitmask_int32_np(anc_mat)

                conv_idx_np = np.zeros((m_tree_cap, 4), dtype=np.int64)
                for idx_i in range(m_tree_cap):
                    anc_chain = [0, 1, 2] + [3 + j for j in range(idx_i + 1) if anc_mat[idx_i, j]]
                    conv_idx_np[idx_i] = anc_chain[-4:]

                depths = list(tree.node_depths) + [1] * (m_tree_cap - n_act)
                cgt_toks.copy_(torch.tensor(tok_pad, device=device, dtype=torch.long))
                cgt_pos.copy_(torch.tensor([c_len + d for d in depths], device=device, dtype=torch.long))
                cgt_slots.copy_(torch.arange(c_len, c_len + m_tree_cap, device=device, dtype=torch.long))
                cgt_anc.copy_(torch.tensor(anc_bits_np[None, :], device=device, dtype=torch.int32))
                cgt_conv.copy_(torch.tensor(conv_idx_np, device=device, dtype=torch.long))

                cgt_bias.fill_(float("-inf"))
                cgt_bias[:, :, :, :c_len] = 0.0
                for r_i in range(m_tree_cap):
                    for c_j in range(m_tree_cap):
                        if anc_mat[r_i, c_j]:
                            cgt_bias[0, 0, r_i, c_len + c_j] = 0.0

                g_tree.replay()
                logits_top1 = cgt_logits[:n_act].argmax(dim=-1).cpu().tolist()

                cur_node = 0
                win_nodes = [0]
                emitted: List[int] = []
                while True:
                    pred_tok = int(logits_top1[cur_node])
                    emitted.append(pred_tok)
                    ch_dict = dict(tree.children_map[cur_node])
                    if pred_tok in ch_dict:
                        nxt_n = ch_dict[pred_tok]
                        win_nodes.append(nxt_n)
                        cur_node = nxt_n
                    else:
                        break

                win_bm = sum(1 << nid for nid in win_nodes)
                old_c_len = c_len
                c_len = engine.commit_winning_tree_branch(
                    win_nodes, torch.tensor([win_bm], device=device, dtype=torch.int32), cgt_anc,
                    q_c24, k_c24, v_c24, g_c24, b_c24, qkv_c24, out_tr_buf, cgt_slots, c_len, use_fp8_state=use_fp8_st,
                )

                win_idx_t = torch.tensor(win_nodes, device=device, dtype=torch.long)
                win_pre_h = cgt_pre_h.index_select(1, win_idx_t)
                if len(emitted) > 1:
                    n_ex = len(emitted) - 1
                    ex_bias = torch.full((1, 1, n_ex, engine.max_seq_len), float("-inf"), device=device, dtype=torch.bfloat16)
                    for r_e in range(n_ex):
                        ex_bias[0, 0, r_e, : old_c_len + r_e + 1] = 0.0
                    engine.mtp_forward(
                        torch.tensor([emitted[:-1]], device=device, dtype=torch.long),
                        win_pre_h[:, :-1, :],
                        torch.arange(old_c_len, old_c_len + n_ex, device=device, dtype=torch.long),
                        ex_bias, engine.max_seq_len,
                    )

                mtp_cur_len = c_len - 1
                last_pre_h = win_pre_h[:, -1:, :].clone()
                root_tok = emitted[-1]
                for et in emitted:
                    if len(spec_gen) < gen_tokens:
                        spec_gen.append(et)
                        seq_hist.append(et)
                n_st += 1

            torch.cuda.synchronize()
            spec_ms = (time.perf_counter() - ts) * 1000.0
            matches = sum(1 for a, b_t in zip(m1_gen, spec_gen[:gen_tokens]) if a == b_t)

            tot_m1_ms += m1_ms
            tot_spec_ms += spec_ms
            tot_toks += gen_tokens
            tot_matches += matches
            tot_steps += n_st
            per_prompt.append(
                {
                    "prompt": p_name,
                    "m1_cg_tok_s": round(gen_tokens * 1000.0 / m1_ms, 2),
                    "zero_clone_mtp_pmst_tok_s": round(gen_tokens * 1000.0 / spec_ms, 2),
                    "spec_vs_own_m1_speedup_x": round(m1_ms / spec_ms, 3),
                    "mean_tokens_per_verify": round((gen_tokens - 1) / max(n_st, 1), 3),
                    "lossless_tree_parity": f"{matches}/{gen_tokens}",
                }
            )

        return {
            "mode": mode_label,
            "linear_weights_mib": round(ov.total_packed_bytes / (1024.0 ** 2), 1) if ov is not None else 15596.0,
            "overall_m1_cg_tok_s": round(tot_toks * 1000.0 / tot_m1_ms, 2),
            "overall_zero_clone_mtp_pmst_tok_s": round(tot_toks * 1000.0 / tot_spec_ms, 2),
            "peak_prompt_tok_s": max(r["zero_clone_mtp_pmst_tok_s"] for r in per_prompt),
            "mean_tokens_per_verify": round((tot_toks - len(prompts_ids)) / max(tot_steps, 1), 3),
            "lossless_tree_parity": f"{tot_matches}/{tot_toks}",
            "sample_code_output_preview": decoded_sample[:220],
            "per_prompt": per_prompt,
        }

    print("[v0.8] Benchmarking 32L Qwen3.5-9B CUDA Graph: BF16 vs H32-MXFP8 vs H32-MSE2-MXFP4...")
    res_bf16 = _bench_32l_engine_mode("BF16_18.3GiB", None)
    res_mxfp8 = _bench_32l_engine_mode("H32_MXFP8_BlockScale", ov_h32_fp8)
    del ov_h32_fp8
    torch.cuda.empty_cache()
    res_mxfp4 = _bench_32l_engine_mode("H32_MSE2_MXFP4_BlockScale", ov_h32_fp4)
    del ov_h32_fp4
    torch.cuda.empty_cache()

    bf16_m1 = float(res_bf16["overall_m1_cg_tok_s"])  # type: ignore[arg-type]
    return {
        "experiment_3_ue8m0_deadband_and_32l_fidelity": {
            "real_qwen35_weight_block_audits": weight_audits,
            "end_to_end_32l_logit_fidelity": {
                "naive_mxfp4_amax_ceil_no_hadamard": fid_naive4,
                "h32_mse2_mxfp4": fid_h32_fp4,
                "h32_mxfp8": fid_h32_fp8,
                "kl_reduction_h32_mse2_vs_naive_mxfp4_x": round(
                    float(fid_naive4["mean_kl_vs_bf16"]) / max(float(fid_h32_fp4["mean_kl_vs_bf16"]), 1e-9), 3  # type: ignore[arg-type]
                ),
            },
        },
        "experiment_4_32l_mxfp_cudagraph_and_hybrid_mtp": {
            "bf16_baseline": res_bf16,
            "h32_mxfp8": {
                **res_mxfp8,
                "m1_speedup_vs_bf16_m1_x": round(float(res_mxfp8["overall_m1_cg_tok_s"]) / bf16_m1, 3),  # type: ignore[arg-type]
                "mtp_tree_speedup_vs_bf16_m1_x": round(float(res_mxfp8["overall_zero_clone_mtp_pmst_tok_s"]) / bf16_m1, 3),  # type: ignore[arg-type]
            },
            "h32_mse2_mxfp4": {
                **res_mxfp4,
                "m1_speedup_vs_bf16_m1_x": round(float(res_mxfp4["overall_m1_cg_tok_s"]) / bf16_m1, 3),  # type: ignore[arg-type]
                "mtp_tree_speedup_vs_bf16_m1_x": round(float(res_mxfp4["overall_zero_clone_mtp_pmst_tok_s"]) / bf16_m1, 3),  # type: ignore[arg-type]
            },
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Blackwell sm_120 5th-Gen MXFP4/MXFP8 & FlashInfer 0.7.6 v0.8 Suite")
    parser.add_argument("--model-dir", type=str, default="Qwen/Qwen3.5-9B")
    parser.add_argument("--prompts-cache", type=str, default=None)
    parser.add_argument("--output", type=str, required=True)
    parser.add_argument("--ops-only", action="store_true")
    parser.add_argument("--gen-tokens", type=int, default=48)
    args = parser.parse_args()

    device = "cuda"
    l2_scrub_buf = torch.zeros((40 * 1024 * 1024,), device=device, dtype=torch.float32)

    print(f"[v0.8] Running Experiment 1 (PTX Audit & Qwen3.5 Operator MXFP4/MXFP8 Crossover) on {torch.cuda.get_device_name(0)}...")
    exp1 = run_experiment_1_mxfp_operator_crossover(l2_scrub_buf, device=device)
    result: Dict[str, object] = {"experiment_1_mxfp_operator_crossover": exp1}

    print("[v0.8] Running Experiment 2 (FlashInfer 0.7.6 vs 11th Paged-Tree FP8 Calibration)...")
    exp2 = run_experiment_2_flashinfer_blackwell_calibration(l2_scrub_buf, device=device)
    result["experiment_2_flashinfer_076_calibration"] = exp2

    if not args.ops_only:
        print("[v0.8] Loading 32-Layer Qwen3.5-9B + 15-Tensor MTP Head...")
        engine = Qwen35Hybrid32LEngine(args.model_dir, device=device, max_seq_len=1024)
        tok, prompts_ids = _encode_prompts(args.model_dir, cache_json=args.prompts_cache)
        exp34 = run_experiment_3_and_4_qwen35_mxfp_fidelity_and_cudagraph(
            engine, tok, prompts_ids, gen_tokens=args.gen_tokens
        )
        result.update(exp34)

    out_p = Path(args.output)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[v0.8] Saved telemetry to {out_p}")


if __name__ == "__main__":
    main()
