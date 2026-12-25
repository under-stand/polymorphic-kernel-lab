"""Real `Qwen3.5-9B` (`24` Gated-DeltaNet + `8` `D=256` Sigmoid-Gated Partial-RoPE Attn + Native `15`-Tensor `MTP`)
& Multi-Silicon (`Ada L20 sm_89`, `Ada RTX 5880 sm_89`, `Blackwell RTX PRO 5000 sm_120`) v0.7 Benchmark Suite:

1. **Controlled Cross-Silicon Roofline Triad (`L20 92SM` -> `RTX 5880 110SM` -> `RTX PRO 5000 Blackwell 110SM`)**:
   - Isolates intra-generation SM scaling (`92 -> 110` SMs on `Ada sm_89` GDDR6) from pure architecture
     leap at fixed `110` SMs & fixed `96.0 MiB` L2 (`Ada sm_89` GDDR6 `960 GB/s` -> `Blackwell sm_120` GDDR7 `1,344 GB/s`).
   - Benchmarks `128K` Paged-Tree `FP8` (`11th` kernel), `128`-Expert `W4A16` MoE (`12th/13th` kernels),
     `24`-Layer `Gated DeltaNet` `FP32` (`48.0 MiB/seq`) vs Per-Column `FP8` (`12.38 MiB/seq`) across `B = 1..8`
     (`14th` kernel), and Zero-Clone Ancestor-Walk Prefix-Tree Verification vs Branch State-Cloning (`15th` kernel).
2. **Three-Generation Attention-Sink Elimination & Sigmoid Output-Gate Law on Real `Qwen3.5-9B`**:
   - Audits all `8` Full-Attention layers (`L3..L31`) + `MTP` Attention layer (`mtp.layers.0`), proving why
     `attn_output * sigmoid(gate)` + `25%` Partial-RoPE (`64` rotary + `192` NoPE) eliminates `Qwen3`'s
     `34.50` mega-wavelength `k_norm` Attention-Sink spike, and evaluates `32`-layer `FP8` DeltaNet + KV fidelity.
3. **Full `32`-Layer `Qwen3.5-9B` + Official Pretrained `15`-Tensor `MTP` Speculative Engine in `CUDA Graph`**:
   - Exposes `Qwen3.5-9B`'s `248,320`-vocab `1.90 GiB` `lm_head` wall (`83.7%` of `MTP` draft weight bytes),
     unlocks L2-resident `Top-8K` (`64.0 MiB < 96 MiB` L2) shortlist multi-step `MTP` + `PLD` tree drafting,
     and benchmarks `CUDA Graph` lossless decoding (`M=1` vs `State-Clone MTP` vs `Zero-Clone Hybrid-MTP-PMST`).
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
import math
import mmap
from pathlib import Path
import struct
import time
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from polykern.deltanet_mtp_and_blackwell import (
    analyze_cross_silicon_roofline_shift,
    analyze_hybrid_recurrent_l2_capacity,
    audit_output_gated_partial_rope_attention_np,
)
from polykern.moe_and_paged_tree import (
    encode_ancestor_bitmask_int32_np,
    pack_int4_symmetric_group32_np,
)
from polykern.pmst_and_flashinfer import (
    SpeculativeDraftTree,
    build_polymorphic_multiplexed_tree,
    greedy_tree_walk_verify,
)
from polykern.triton_kernels import (
    MoEDispatchScratchBuffers,
    PagedTreeScratchBuffers,
    build_hadamard_matrix_torch,
    quantize_deltanet_state_fp8_torch,
    triton_fused_w4a16_grouped_moe_swiglu_zerosync,
    triton_gated_deltanet_recurrent_step,
    triton_gated_deltanet_tree_verify,
    triton_paged_tree_fp8_gqa_verify,
)


# ============================================================================
# 0. Zero-Dependency Safetensors & Tokenizer Loader + Timing Utilities
# ============================================================================

_DTYPE_MAP = {
    "BF16": (torch.bfloat16, 2),
    "F16": (torch.float16, 2),
    "F32": (torch.float32, 4),
    "I32": (torch.int32, 4),
    "I64": (torch.int64, 8),
}


class FastSafetensorsDirectory:
    """Zero-dependency `mmap` `.safetensors` directory reader (works even without `safetensors` pkg)."""

    def __init__(self, model_dir: str) -> None:
        self.base = Path(model_dir)
        idx_path = self.base / "model.safetensors.index.json"
        if idx_path.exists():
            idx = json.loads(idx_path.read_text(encoding="utf-8"))
            self.weight_map: Dict[str, str] = idx["weight_map"]
        else:
            self.weight_map = {}
        self._files: Dict[str, Tuple[object, mmap.mmap, int, Dict[str, dict]]] = {}
        if not self.weight_map:
            for sf in sorted(self.base.glob("*.safetensors")):
                _, _, _, hdr = self._open_shard(sf.name)
                for k in hdr:
                    if k != "__metadata__":
                        self.weight_map[k] = sf.name

    def _open_shard(self, fname: str) -> Tuple[object, mmap.mmap, int, Dict[str, dict]]:
        if fname not in self._files:
            fp = open(self.base / fname, "rb")
            mm = mmap.mmap(fp.fileno(), 0, access=mmap.ACCESS_READ)
            hdr_len = struct.unpack("<Q", mm[:8])[0]
            hdr = json.loads(mm[8 : 8 + hdr_len].decode("utf-8"))
            self._files[fname] = (fp, mm, 8 + hdr_len, hdr)
        return self._files[fname]

    def get_tensor(self, name: str, device: str = "cuda", dtype: Optional[torch.dtype] = None) -> torch.Tensor:
        fname = self.weight_map[name]
        _, mm, data_base, hdr = self._open_shard(fname)
        info = hdr[name]
        tdtype, _ = _DTYPE_MAP[info["dtype"]]
        s0, s1 = info["data_offsets"]
        mv = memoryview(mm)[data_base + s0 : data_base + s1]
        t_cpu = torch.frombuffer(mv, dtype=tdtype).reshape(info["shape"])
        if dtype is not None and t_cpu.dtype != dtype:
            return t_cpu.to(device=device, dtype=dtype).contiguous()
        return t_cpu.to(device=device).contiguous()

    def close(self) -> None:
        for fp, mm, _, _ in self._files.values():
            mm.close()
            fp.close()
        self._files.clear()


def _benchmark_gpu_fn(
    fn,
    l2_scrub_buf: torch.Tensor,
    warmup: int = 10,
    cold_iters: int = 18,
    graph_replays: int = 120,
    use_cudagraph: bool = True,
) -> Tuple[float, float]:
    """Return `(cold_160mib_scrubbed_median_us, warm_cudagraph_mean_us)`."""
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

    if use_cudagraph:
        try:
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g):
                fn()
            for _ in range(8):
                g.replay()
            torch.cuda.synchronize()
            ev0 = torch.cuda.Event(enable_timing=True)
            ev1 = torch.cuda.Event(enable_timing=True)
            ev0.record()
            for _ in range(graph_replays):
                g.replay()
            ev1.record()
            torch.cuda.synchronize()
            warm_us = (ev0.elapsed_time(ev1) * 1000.0) / float(graph_replays)
            return cold_us, float(warm_us)
        except Exception:
            pass

    ev0 = torch.cuda.Event(enable_timing=True)
    ev1 = torch.cuda.Event(enable_timing=True)
    ev0.record()
    for _ in range(graph_replays):
        fn()
    ev1.record()
    torch.cuda.synchronize()
    warm_us = (ev0.elapsed_time(ev1) * 1000.0) / float(graph_replays)
    return cold_us, float(warm_us)


def _prompt_lookup_suffix_draft(seq_ids: List[int], max_draft: int = 4) -> List[int]:
    """O(1)-amortized suffix n-gram (`n = 3 -> 2`) prompt-lookup draft branch."""
    n_tok = len(seq_ids)
    for ngram in (3, 2):
        if n_tok <= ngram + 1:
            continue
        pat = seq_ids[-ngram:]
        for pos in range(n_tok - ngram - 1, max(-1, n_tok - 320), -1):
            if seq_ids[pos : pos + ngram] == pat:
                end = min(n_tok, pos + ngram + max_draft)
                cand = seq_ids[pos + ngram : end]
                if cand:
                    return list(cand)
    return []


# ============================================================================
# 1. Experiment 1: Cross-Silicon Roofline Triad (Paged-Tree FP8, W4A16 MoE, DeltaNet 14th & 15th)
# ============================================================================


def run_experiment_1_cross_silicon_triad(l2_scrub_buf: torch.Tensor, device: str = "cuda") -> Dict[str, object]:
    """Benchmark identical kernel configs across `L20 (92SM)`, `RTX 5880 (110SM)`, and `RTX PRO 5000 (110SM)`."""
    props = torch.cuda.get_device_properties(0)
    gpu_info = {
        "name": torch.cuda.get_device_name(0),
        "compute_capability": f"{props.major}.{props.minor}",
        "multi_processor_count": int(props.multi_processor_count),
        "l2_cache_mib": round(float(props.L2_cache_size) / (1024.0 * 1024.0), 2),
        "total_vram_mib": round(float(props.total_memory) / (1024.0 * 1024.0), 1),
        "pytorch_version": torch.__version__,
    }
    try:
        import triton

        gpu_info["triton_version"] = triton.__version__
    except Exception:
        gpu_info["triton_version"] = "unknown"

    # --- 1A. 128K Paged-Tree FP8 Speculative GQA Verify (11th Triton Kernel: Dense 128 MiB vs Ark-12.5% 16 MiB) ---
    bsz_p, m_tree_p, h_q_p, h_kv_p, dim_p = 1, 8, 32, 4, 128
    page_size = 64
    num_pages_dense = 131072 // page_size  # 2048 pages => 128.0 MiB KV (> 96 MiB L2)
    num_pages_ark = num_pages_dense // 8   # 256 pages  => 16.0 MiB KV  (< 96 MiB L2)

    q_pt = torch.randn((bsz_p, m_tree_p, h_q_p, dim_p), device=device, dtype=torch.bfloat16)
    kp_fp8 = torch.zeros((num_pages_dense, h_kv_p, page_size, dim_p), device=device, dtype=torch.float8_e4m3fn)
    vp_fp8 = torch.zeros((num_pages_dense, h_kv_p, page_size, dim_p), device=device, dtype=torch.float8_e4m3fn)
    ks_p = torch.ones((num_pages_dense, h_kv_p), device=device, dtype=torch.float16) * 0.02
    vs_p = torch.ones((num_pages_dense, h_kv_p), device=device, dtype=torch.float16) * 0.02
    rng_np = np.random.default_rng(202607)
    perm_pages = torch.tensor(rng_np.permutation(num_pages_dense), device=device, dtype=torch.int32).unsqueeze(0)
    kt_p = torch.randn((bsz_p, m_tree_p, h_kv_p, dim_p), device=device, dtype=torch.bfloat16)
    vt_p = torch.randn((bsz_p, m_tree_p, h_kv_p, dim_p), device=device, dtype=torch.bfloat16)
    km_p = torch.zeros((bsz_p, h_kv_p, dim_p), device=device, dtype=torch.bfloat16)
    tree_demo = build_polymorphic_multiplexed_tree(1, [2, 3, 4], [[2, 9], [5, 6], [7]], max_draft_nodes=7)
    anc_p = torch.tensor(
        encode_ancestor_bitmask_int32_np(tree_demo.ancestor_mask_bool)[None, :], device=device, dtype=torch.int32
    )
    h_mat_128 = build_hadamard_matrix_torch(128, device=device, dtype=torch.bfloat16)
    pt_scratch = PagedTreeScratchBuffers(max_bkv_pad_gm=bsz_p * h_kv_p * 64, max_split_k=32, head_dim=128, device=device)

    _, hw_pt = triton_paged_tree_fp8_gqa_verify(
        q_pt, kp_fp8, vp_fp8, ks_p, vs_p, perm_pages, num_pages_dense,
        kt_p, vt_p, km_p, anc_p, h_mat_128, pt_scratch, split_k=16, return_hw_stats=True,
    )
    pt_dense_cold, pt_dense_warm = _benchmark_gpu_fn(
        lambda: triton_paged_tree_fp8_gqa_verify(
            q_pt, kp_fp8, vp_fp8, ks_p, vs_p, perm_pages, num_pages_dense,
            kt_p, vt_p, km_p, anc_p, h_mat_128, pt_scratch, split_k=16,
        ),
        l2_scrub_buf,
    )
    pt_ark_cold, pt_ark_warm = _benchmark_gpu_fn(
        lambda: triton_paged_tree_fp8_gqa_verify(
            q_pt, kp_fp8, vp_fp8, ks_p, vs_p, perm_pages, num_pages_ark,
            kt_p, vt_p, km_p, anc_p, h_mat_128, pt_scratch, split_k=8,
        ),
        l2_scrub_buf,
    )
    del kp_fp8, vp_fp8, ks_p, vs_p, pt_scratch
    torch.cuda.empty_cache()

    # --- 1B. 128-Expert Top-8 W4A16 Group-32 Sparse MoE (12th & 13th Triton Kernels) ---
    num_e, hidden_m, inter_m, top_k_m = 128, 2048, 768, 8
    gu_p_t = torch.randint(-2**30, 2**30, (num_e, 2 * inter_m, hidden_m // 8), device=device, dtype=torch.int32)
    gu_s_t = torch.full((num_e, 2 * inter_m, hidden_m // 32), 0.01, device=device, dtype=torch.bfloat16)
    dn_p_t = torch.randint(-2**30, 2**30, (num_e, hidden_m, inter_m // 8), device=device, dtype=torch.int32)
    dn_s_t = torch.full((num_e, hidden_m, inter_m // 32), 0.01, device=device, dtype=torch.bfloat16)
    moe_sc = MoEDispatchScratchBuffers(
        max_tokens=16, top_k=top_k_m, num_experts=num_e, block_m=16,
        moe_inter=inter_m, hidden_size=hidden_m, device=device,
    )
    moe_res = {}
    for m_tok in (1, 8):
        xm = torch.randn((m_tok, hidden_m), device=device, dtype=torch.bfloat16)
        tk_ids = torch.stack([torch.randperm(num_e, device=device)[:top_k_m] for _ in range(m_tok)]).to(torch.int32)
        tk_w = torch.full((m_tok, top_k_m), 1.0 / top_k_m, device=device, dtype=torch.float32)
        c_us, w_us = _benchmark_gpu_fn(
            lambda: triton_fused_w4a16_grouped_moe_swiglu_zerosync(
                xm, tk_ids, tk_w, gu_p_t, gu_s_t, dn_p_t, dn_s_t, moe_sc, top_k=top_k_m, num_experts=num_e
            ),
            l2_scrub_buf,
        )
        moe_res[f"M{m_tok}"] = {"cold_us": round(c_us, 2), "warm_cudagraph_us": round(w_us, 2)}
    del gu_p_t, gu_s_t, dn_p_t, dn_s_t, moe_sc
    torch.cuda.empty_cache()

    # --- 1C. 14th Triton Kernel: 24-Layer Gated DeltaNet Bank FP32 (48 MiB/seq) vs FP8 (12.38 MiB/seq) across B=1..8 ---
    n_lin, h_k_d, h_v_d, d_k_d, d_v_d = 24, 16, 32, 128, 128
    deltanet_batch_sweep = []
    hw_dn_fp32 = {}
    hw_dn_fp8 = {}

    for b_cur in (1, 2, 4, 6, 8):
        q_b = torch.randn((b_cur, h_k_d, d_k_d), device=device, dtype=torch.bfloat16)
        k_b = torch.randn((b_cur, h_k_d, d_k_d), device=device, dtype=torch.bfloat16)
        v_b = torch.randn((b_cur, h_v_d, d_v_d), device=device, dtype=torch.bfloat16)
        g_b = -torch.rand((b_cur, h_v_d), device=device, dtype=torch.float32) * 0.15 - 0.01
        beta_b = torch.rand((b_cur, h_v_d), device=device, dtype=torch.float32) * 0.7 + 0.1
        out_b = torch.empty((b_cur, h_v_d, d_v_d), device=device, dtype=torch.bfloat16)

        # Genuine 24-layer state bank so working-set size truly crosses 96.0 MiB L2!
        s_bank_32 = [torch.randn((b_cur, h_v_d, d_k_d, d_v_d), device=device, dtype=torch.float32) * 0.1 for _ in range(n_lin)]
        if b_cur == 1:
            _, hw_dn_fp32 = triton_gated_deltanet_recurrent_step(
                q_b, k_b, v_b, g_b, beta_b, s_bank_32[0], out=out_b, return_hw_stats=True
            )

        def _run_24l_fp32():
            for l_i in range(n_lin):
                triton_gated_deltanet_recurrent_step(q_b, k_b, v_b, g_b, beta_b, s_bank_32[l_i], out=out_b)

        c32, w32 = _benchmark_gpu_fn(_run_24l_fp32, l2_scrub_buf, warmup=6, cold_iters=12, graph_replays=80)

        # PyTorch eager reference timing at B=1 and B=4 for baseline calibration
        pt_warm_us = None
        if b_cur in (1, 4):
            def _run_24l_pytorch():
                qr = F.normalize(q_b.repeat_interleave(2, dim=1).float(), dim=-1) * (128.0 ** -0.5)
                kr = F.normalize(k_b.repeat_interleave(2, dim=1).float(), dim=-1)
                vf = v_b.float()
                dec = g_b.exp()[:, :, None, None]
                bt = beta_b[:, :, None]
                for l_i in range(n_lin):
                    st = s_bank_32[l_i] * dec
                    kvm = (st * kr.unsqueeze(-1)).sum(dim=-2)
                    st = st + kr.unsqueeze(-1) * ((vf - kvm) * bt).unsqueeze(-2)
                    s_bank_32[l_i].copy_(st)
                    _ = (st * qr.unsqueeze(-1)).sum(dim=-2)

            _, pt_warm_us = _benchmark_gpu_fn(
                _run_24l_pytorch, l2_scrub_buf, warmup=4, cold_iters=6, graph_replays=30
            )

        s_bank_8 = []
        sc_bank_8 = []
        for l_i in range(n_lin):
            sf8, sc8 = quantize_deltanet_state_fp8_torch(s_bank_32[l_i])
            s_bank_8.append(sf8)
            sc_bank_8.append(sc8)
        del s_bank_32
        torch.cuda.empty_cache()

        if b_cur == 1:
            _, hw_dn_fp8 = triton_gated_deltanet_recurrent_step(
                q_b, k_b, v_b, g_b, beta_b, s_bank_8[0], state_scale=sc_bank_8[0], out=out_b, return_hw_stats=True
            )

        def _run_24l_fp8():
            for l_i in range(n_lin):
                triton_gated_deltanet_recurrent_step(
                    q_b, k_b, v_b, g_b, beta_b, s_bank_8[l_i], state_scale=sc_bank_8[l_i], out=out_b
                )

        c8, w8 = _benchmark_gpu_fn(_run_24l_fp8, l2_scrub_buf, warmup=6, cold_iters=12, graph_replays=80)
        del s_bank_8, sc_bank_8
        torch.cuda.empty_cache()

        fp32_mib = round(48.0 * b_cur, 2)
        fp8_mib = round(12.375 * b_cur, 3)
        # Effective logical FP32-equiv state read+write (2x) bandwidth achieved in warm L2 / GDDR
        deltanet_batch_sweep.append(
            {
                "batch_size": b_cur,
                "fp32_state_mib": fp32_mib,
                "fp8_state_mib": fp8_mib,
                "pytorch_eager_24l_warm_us": round(pt_warm_us, 2) if pt_warm_us is not None else None,
                "triton_fp32_24l_cold_us": round(c32, 2),
                "triton_fp32_24l_warm_cg_us": round(w32, 2),
                "triton_fp8_24l_cold_us": round(c8, 2),
                "triton_fp8_24l_warm_cg_us": round(w8, 2),
                "fp8_vs_fp32_warm_speedup": round(w32 / max(w8, 1e-6), 3),
                "fp8_vs_fp32_cold_speedup": round(c32 / max(c8, 1e-6), 3),
                "fp32_phys_rw_bw_gbs_warm": round((2.0 * fp32_mib * 1024 * 1024) / (w32 * 1e3), 1),
                "fp8_fp32equiv_rw_bw_gbs_warm": round((2.0 * fp32_mib * 1024 * 1024) / (w8 * 1e3), 1),
            }
        )

    # --- 1D. 15th Triton Kernel: 24-Layer Zero-Clone Ancestor-Walk Tree Verify (M_tree=8) vs Naive State Cloning ---
    m_tr = 8
    qt_b = torch.randn((1, m_tr, h_k_d, d_k_d), device=device, dtype=torch.bfloat16)
    kt_b = torch.randn((1, m_tr, h_k_d, d_k_d), device=device, dtype=torch.bfloat16)
    vt_b = torch.randn((1, m_tr, h_v_d, d_v_d), device=device, dtype=torch.bfloat16)
    gt_b = -torch.rand((1, m_tr, h_v_d), device=device, dtype=torch.float32) * 0.15 - 0.01
    bt_b = torch.rand((1, m_tr, h_v_d), device=device, dtype=torch.float32) * 0.7 + 0.1
    out_tr = torch.empty((1, m_tr, h_v_d, d_v_d), device=device, dtype=torch.bfloat16)
    win_b = torch.tensor([int(anc_p[0, 3].item())], device=device, dtype=torch.int32)
    parent_list = [-1, 0, 1, 2, 0, 4, 0, 6]  # exact parents of tree_demo

    s_root_32 = [torch.randn((1, h_v_d, d_k_d, d_v_d), device=device, dtype=torch.float32) * 0.1 for _ in range(n_lin)]
    # Pre-allocated branch state clone pool [24, M_tree=8, 32, 128, 128] = 384.0 MiB (> 96 MiB L2!)
    s_clone_pool = [torch.empty((m_tr, h_v_d, d_k_d, d_v_d), device=device, dtype=torch.float32) for _ in range(n_lin)]

    def _run_24l_naive_state_clone():
        for l_i in range(n_lin):
            pool_l = s_clone_pool[l_i]
            root_l = s_root_32[l_i]
            for idx_n in range(m_tr):
                p_idx = parent_list[idx_n]
                src = root_l[0] if p_idx < 0 else pool_l[p_idx]
                pool_l[idx_n].copy_(src)
                triton_gated_deltanet_recurrent_step(
                    qt_b[:, idx_n], kt_b[:, idx_n], vt_b[:, idx_n], gt_b[:, idx_n], bt_b[:, idx_n],
                    pool_l[idx_n : idx_n + 1], out=out_tr[:, idx_n],
                )
            root_l[0].copy_(pool_l[3])

    clone_cold, clone_warm = _benchmark_gpu_fn(
        _run_24l_naive_state_clone, l2_scrub_buf, warmup=4, cold_iters=10, graph_replays=40
    )
    del s_clone_pool
    torch.cuda.empty_cache()

    _, hw_tree_32 = triton_gated_deltanet_tree_verify(
        qt_b, kt_b, vt_b, gt_b, bt_b, s_root_32[0], anc_p, out_tree=out_tr, do_verify=True, return_hw_stats=True
    )

    def _run_24l_zero_clone_fp32():
        for l_i in range(n_lin):
            triton_gated_deltanet_tree_verify(
                qt_b, kt_b, vt_b, gt_b, bt_b, s_root_32[l_i], anc_p, win_anc_bitmask=win_b,
                out_tree=out_tr, do_verify=True,
            )

    zc32_cold, zc32_warm = _benchmark_gpu_fn(
        _run_24l_zero_clone_fp32, l2_scrub_buf, warmup=6, cold_iters=12, graph_replays=80
    )

    s_root_8 = []
    sc_root_8 = []
    for l_i in range(n_lin):
        sf8, sc8 = quantize_deltanet_state_fp8_torch(s_root_32[l_i])
        s_root_8.append(sf8)
        sc_root_8.append(sc8)
    del s_root_32
    torch.cuda.empty_cache()

    _, hw_tree_8 = triton_gated_deltanet_tree_verify(
        qt_b, kt_b, vt_b, gt_b, bt_b, s_root_8[0], anc_p, state_scale=sc_root_8[0],
        out_tree=out_tr, do_verify=True, return_hw_stats=True,
    )

    def _run_24l_zero_clone_fp8():
        for l_i in range(n_lin):
            triton_gated_deltanet_tree_verify(
                qt_b, kt_b, vt_b, gt_b, bt_b, s_root_8[l_i], anc_p, state_scale=sc_root_8[l_i],
                win_anc_bitmask=win_b, out_tree=out_tr, do_verify=True,
            )

    zc8_cold, zc8_warm = _benchmark_gpu_fn(
        _run_24l_zero_clone_fp8, l2_scrub_buf, warmup=6, cold_iters=12, graph_replays=80
    )
    del s_root_8, sc_root_8
    torch.cuda.empty_cache()

    l2_cap = analyze_hybrid_recurrent_l2_capacity()
    roof_cold = analyze_cross_silicon_roofline_shift(128.0, 2.0)
    roof_warm = analyze_cross_silicon_roofline_shift(16.0, 4.0)

    return {
        "gpu": gpu_info,
        "paged_tree_fp8_128k": {
            "hw_stats": hw_pt,
            "dense_128mib_cold_us": round(pt_dense_cold, 2),
            "dense_128mib_warm_cg_us": round(pt_dense_warm, 2),
            "ark_16mib_cold_us": round(pt_ark_cold, 2),
            "ark_16mib_warm_cg_us": round(pt_ark_warm, 2),
            "ark_vs_dense_warm_speedup": round(pt_dense_warm / max(pt_ark_warm, 1e-6), 2),
        },
        "w4a16_grouped_moe_128e_top8": moe_res,
        "deltanet_14th_kernel_24l_batch_sweep": {
            "hw_stats_fp32": hw_dn_fp32,
            "hw_stats_fp8": hw_dn_fp8,
            "analytical_l2_capacity": l2_cap.__dict__,
            "sweep": deltanet_batch_sweep,
        },
        "deltanet_15th_kernel_24l_tree_verify_m8": {
            "hw_stats_fp32": hw_tree_32,
            "hw_stats_fp8": hw_tree_8,
            "naive_branch_state_clone_384mib_cold_us": round(clone_cold, 2),
            "naive_branch_state_clone_384mib_warm_cg_us": round(clone_warm, 2),
            "zero_clone_fp32_48mib_cold_us": round(zc32_cold, 2),
            "zero_clone_fp32_48mib_warm_cg_us": round(zc32_warm, 2),
            "zero_clone_fp8_12p4mib_cold_us": round(zc8_cold, 2),
            "zero_clone_fp8_12p4mib_warm_cg_us": round(zc8_warm, 2),
            "zero_clone_fp32_vs_state_clone_warm_speedup": round(clone_warm / max(zc32_warm, 1e-6), 3),
            "zero_clone_fp8_vs_state_clone_warm_speedup": round(clone_warm / max(zc8_warm, 1e-6), 3),
        },
        "analytical_roofline_predictions": {
            "cold_128mib": roof_cold.__dict__,
            "warm_16mib": roof_warm.__dict__,
        },
    }


# ============================================================================
# 2. Full 32-Layer Qwen3.5-9B + Official 15-Tensor MTP Hybrid CUDA-Graph Engine
# ============================================================================


def _qwen35_rmsnorm_zerocentered(x: torch.Tensor, weight: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """`Qwen3_5RMSNorm`: `rmsnorm(x.float()) * (1.0 + weight.float())`."""
    xf = x.float()
    out = xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)
    return (out * (1.0 + weight.float())).to(x.dtype)


def _qwen35_rmsnorm_gated(x: torch.Tensor, gate: torch.Tensor, weight_f32: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """`Qwen3_5RMSNormGated`: `weight * rmsnorm(x).to(dtype) * silu(gate.float())`."""
    orig_dtype = x.dtype
    xf = x.float()
    normed = (xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)).to(orig_dtype)
    out = weight_f32 * normed.float() * F.silu(gate.float())
    return out.to(orig_dtype)


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    half = x.shape[-1] // 2
    return torch.cat((-x[..., half:], x[..., :half]), dim=-1)


@dataclass
class LinearAttnLayerWeights:
    input_norm: torch.Tensor
    post_attn_norm: torch.Tensor
    in_proj_qkvz: torch.Tensor  # Fused [8192 + 4096 = 12288, 4096]
    in_proj_ba: torch.Tensor    # Fused [32 + 32 = 64, 4096]
    conv_w: torch.Tensor        # [8192, 4]
    dt_bias_f32: torch.Tensor   # [32] float32
    neg_exp_a_f32: torch.Tensor # [32] float32 = -exp(A_log)
    norm_w_f32: torch.Tensor    # [128] float32
    out_proj: torch.Tensor      # [4096, 4096]
    gate_up_proj: torch.Tensor  # Fused [24576, 4096]
    down_proj: torch.Tensor     # [4096, 12288]


@dataclass
class FullAttnLayerWeights:
    input_norm: torch.Tensor
    post_attn_norm: torch.Tensor
    qkv_proj: torch.Tensor      # Fused [8192 + 1024 + 1024 = 10240, 4096]
    q_norm: torch.Tensor        # [256]
    k_norm: torch.Tensor        # [256]
    o_proj: torch.Tensor        # [4096, 4096]
    gate_up_proj: torch.Tensor  # Fused [24576, 4096]
    down_proj: torch.Tensor     # [4096, 12288]


class Qwen35Hybrid32LEngine:
    """Real `32`-Layer `Qwen3.5-9B` (`24` Gated-DeltaNet + `8` `D=256` Gated-Attn) + `15`-Tensor `MTP` Engine."""

    def __init__(self, model_dir: str, device: str = "cuda", max_seq_len: int = 1024) -> None:
        self.device = device
        self.model_dir = model_dir
        self.max_seq_len = max_seq_len
        cfg_raw = json.loads((Path(model_dir) / "config.json").read_text(encoding="utf-8"))
        tcfg = cfg_raw.get("text_config", cfg_raw)

        self.num_layers = int(tcfg["num_hidden_layers"])  # 32
        self.hidden_size = int(tcfg["hidden_size"])       # 4096
        self.inter_size = int(tcfg["intermediate_size"])  # 12288
        self.vocab_size = int(tcfg["vocab_size"])         # 248320
        self.rms_eps = float(tcfg["rms_norm_eps"])        # 1e-6
        self.layer_types: List[str] = list(tcfg["layer_types"])

        self.h_q = int(tcfg["num_attention_heads"])       # 16
        self.h_kv = int(tcfg["num_key_value_heads"])      # 4
        self.head_dim = int(tcfg["head_dim"])             # 256
        rope_params = tcfg.get("rope_parameters", {})
        self.rope_theta = float(rope_params.get("rope_theta", 10_000_000.0))
        self.partial_rotary_factor = float(rope_params.get("partial_rotary_factor", 0.25))
        self.rotary_dim = int(self.head_dim * self.partial_rotary_factor)  # 64

        self.h_k_lin = int(tcfg["linear_num_key_heads"])    # 16
        self.h_v_lin = int(tcfg["linear_num_value_heads"])  # 32
        self.d_k_lin = int(tcfg["linear_key_head_dim"])     # 128
        self.d_v_lin = int(tcfg["linear_value_head_dim"])   # 128
        self.conv_k = int(tcfg["linear_conv_kernel_dim"])   # 4

        t0 = time.perf_counter()
        sf = FastSafetensorsDirectory(model_dir)
        pfx = "model.language_model."

        self.embed_tokens = sf.get_tensor(f"{pfx}embed_tokens.weight", device=device, dtype=torch.bfloat16)
        self.final_norm = sf.get_tensor(f"{pfx}norm.weight", device=device, dtype=torch.bfloat16)
        self.lm_head = sf.get_tensor("lm_head.weight", device=device, dtype=torch.bfloat16)

        self.layers: List[LinearAttnLayerWeights | FullAttnLayerWeights] = []
        self.lin_layer_indices: List[int] = []
        self.full_layer_indices: List[int] = []

        for l_idx in range(self.num_layers):
            lp = f"{pfx}layers.{l_idx}."
            in_n = sf.get_tensor(f"{lp}input_layernorm.weight", device=device, dtype=torch.bfloat16)
            pa_n = sf.get_tensor(f"{lp}post_attention_layernorm.weight", device=device, dtype=torch.bfloat16)
            gw = sf.get_tensor(f"{lp}mlp.gate_proj.weight", device=device, dtype=torch.bfloat16)
            uw = sf.get_tensor(f"{lp}mlp.up_proj.weight", device=device, dtype=torch.bfloat16)
            gu_fused = torch.cat([gw, uw], dim=0).contiguous()
            del gw, uw
            dw = sf.get_tensor(f"{lp}mlp.down_proj.weight", device=device, dtype=torch.bfloat16)

            if self.layer_types[l_idx] == "linear_attention":
                qkv_w = sf.get_tensor(f"{lp}linear_attn.in_proj_qkv.weight", device=device, dtype=torch.bfloat16)
                z_w = sf.get_tensor(f"{lp}linear_attn.in_proj_z.weight", device=device, dtype=torch.bfloat16)
                qkvz = torch.cat([qkv_w, z_w], dim=0).contiguous()
                del qkv_w, z_w
                bw = sf.get_tensor(f"{lp}linear_attn.in_proj_b.weight", device=device, dtype=torch.bfloat16)
                aw = sf.get_tensor(f"{lp}linear_attn.in_proj_a.weight", device=device, dtype=torch.bfloat16)
                ba = torch.cat([bw, aw], dim=0).contiguous()
                del bw, aw
                cw = sf.get_tensor(f"{lp}linear_attn.conv1d.weight", device=device, dtype=torch.bfloat16).squeeze(1)
                dtb = sf.get_tensor(f"{lp}linear_attn.dt_bias", device=device, dtype=torch.float32)
                alog = sf.get_tensor(f"{lp}linear_attn.A_log", device=device, dtype=torch.float32)
                nw = sf.get_tensor(f"{lp}linear_attn.norm.weight", device=device, dtype=torch.float32)
                op = sf.get_tensor(f"{lp}linear_attn.out_proj.weight", device=device, dtype=torch.bfloat16)
                self.layers.append(
                    LinearAttnLayerWeights(
                        input_norm=in_n, post_attn_norm=pa_n, in_proj_qkvz=qkvz, in_proj_ba=ba,
                        conv_w=cw, dt_bias_f32=dtb, neg_exp_a_f32=-alog.exp(), norm_w_f32=nw,
                        out_proj=op, gate_up_proj=gu_fused, down_proj=dw,
                    )
                )
                self.lin_layer_indices.append(l_idx)
            else:
                qw = sf.get_tensor(f"{lp}self_attn.q_proj.weight", device=device, dtype=torch.bfloat16)
                kw = sf.get_tensor(f"{lp}self_attn.k_proj.weight", device=device, dtype=torch.bfloat16)
                vw = sf.get_tensor(f"{lp}self_attn.v_proj.weight", device=device, dtype=torch.bfloat16)
                qkv = torch.cat([qw, kw, vw], dim=0).contiguous()
                del qw, kw, vw
                qn = sf.get_tensor(f"{lp}self_attn.q_norm.weight", device=device, dtype=torch.bfloat16)
                kn = sf.get_tensor(f"{lp}self_attn.k_norm.weight", device=device, dtype=torch.bfloat16)
                op = sf.get_tensor(f"{lp}self_attn.o_proj.weight", device=device, dtype=torch.bfloat16)
                self.layers.append(
                    FullAttnLayerWeights(
                        input_norm=in_n, post_attn_norm=pa_n, qkv_proj=qkv, q_norm=qn, k_norm=kn,
                        o_proj=op, gate_up_proj=gu_fused, down_proj=dw,
                    )
                )
                self.full_layer_indices.append(l_idx)

        # Load Official 15-Tensor Native MTP Head (`mtp.*`)
        self.mtp_pre_norm_emb = sf.get_tensor("mtp.pre_fc_norm_embedding.weight", device=device, dtype=torch.bfloat16)
        self.mtp_pre_norm_hid = sf.get_tensor("mtp.pre_fc_norm_hidden.weight", device=device, dtype=torch.bfloat16)
        self.mtp_fc = sf.get_tensor("mtp.fc.weight", device=device, dtype=torch.bfloat16)
        self.mtp_final_norm = sf.get_tensor("mtp.norm.weight", device=device, dtype=torch.bfloat16)
        mlp_p = "mtp.layers.0."
        m_qw = sf.get_tensor(f"{mlp_p}self_attn.q_proj.weight", device=device, dtype=torch.bfloat16)
        m_kw = sf.get_tensor(f"{mlp_p}self_attn.k_proj.weight", device=device, dtype=torch.bfloat16)
        m_vw = sf.get_tensor(f"{mlp_p}self_attn.v_proj.weight", device=device, dtype=torch.bfloat16)
        m_gw = sf.get_tensor(f"{mlp_p}mlp.gate_proj.weight", device=device, dtype=torch.bfloat16)
        m_uw = sf.get_tensor(f"{mlp_p}mlp.up_proj.weight", device=device, dtype=torch.bfloat16)
        self.mtp_layer = FullAttnLayerWeights(
            input_norm=sf.get_tensor(f"{mlp_p}input_layernorm.weight", device=device, dtype=torch.bfloat16),
            post_attn_norm=sf.get_tensor(f"{mlp_p}post_attention_layernorm.weight", device=device, dtype=torch.bfloat16),
            qkv_proj=torch.cat([m_qw, m_kw, m_vw], dim=0).contiguous(),
            q_norm=sf.get_tensor(f"{mlp_p}self_attn.q_norm.weight", device=device, dtype=torch.bfloat16),
            k_norm=sf.get_tensor(f"{mlp_p}self_attn.k_norm.weight", device=device, dtype=torch.bfloat16),
            o_proj=sf.get_tensor(f"{mlp_p}self_attn.o_proj.weight", device=device, dtype=torch.bfloat16),
            gate_up_proj=torch.cat([m_gw, m_uw], dim=0).contiguous(),
            down_proj=sf.get_tensor(f"{mlp_p}mlp.down_proj.weight", device=device, dtype=torch.bfloat16),
        )
        del m_qw, m_kw, m_vw, m_gw, m_uw
        sf.close()
        torch.cuda.synchronize()
        self.load_seconds = round(time.perf_counter() - t0, 2)

        # Precompute 25% Partial-RoPE cos/sin table [max_seq_len, 64]
        inv_freq = 1.0 / (
            self.rope_theta ** (torch.arange(0, self.rotary_dim, 2, device=device, dtype=torch.float32) / float(self.rotary_dim))
        )
        t_pos = torch.arange(max_seq_len, device=device, dtype=torch.float32)
        freqs = torch.outer(t_pos, inv_freq)
        emb = torch.cat([freqs, freqs], dim=-1)
        self.cos_table = emb.cos().to(torch.bfloat16).contiguous()  # [max_seq_len, 64]
        self.sin_table = emb.sin().to(torch.bfloat16).contiguous()

        # Allocate static caches for 24 Linear-Attn layers, 8 Full-Attn layers, and 1 MTP layer
        self.conv_states = [
            torch.zeros((1, 8192, 3), device=device, dtype=torch.bfloat16) for _ in range(24)
        ]
        self.rec_states_fp32 = [
            torch.zeros((1, 32, 128, 128), device=device, dtype=torch.float32) for _ in range(24)
        ]
        self.rec_states_fp8 = [
            torch.zeros((1, 32, 128, 128), device=device, dtype=torch.float8_e4m3fn) for _ in range(24)
        ]
        self.rec_scales_fp8 = [
            torch.ones((1, 32, 128), device=device, dtype=torch.float32) * 1e-6 for _ in range(24)
        ]
        self.k_caches = [
            torch.zeros((1, 4, max_seq_len, 256), device=device, dtype=torch.bfloat16) for _ in range(8)
        ]
        self.v_caches = [
            torch.zeros((1, 4, max_seq_len, 256), device=device, dtype=torch.bfloat16) for _ in range(8)
        ]
        self.mtp_k_cache = torch.zeros((1, 4, max_seq_len, 256), device=device, dtype=torch.bfloat16)
        self.mtp_v_cache = torch.zeros((1, 4, max_seq_len, 256), device=device, dtype=torch.bfloat16)

        # Build L2-Resident Top-8192 Shortlist (`[8192, 4096]` BF16 = `64.0 MiB < 96.0 MiB` L2!)
        # Ranks tokens by lowest token ID (BPE merge order: ASCII/code/common words sit in 0..8000!) + special tokens
        self.shortlist_size = 8192
        self.shortlist_ids = torch.arange(self.shortlist_size, device=device, dtype=torch.long)
        self.shortlist_lm_head = self.lm_head[self.shortlist_ids].contiguous()

    def set_shortlist_for_prompt(self, prompt_ids: Sequence[int]) -> None:
        """Populate `64.0 MiB < 96 MiB` L2 shortlist with prompt tokens + top-7900 core BPE tokens."""
        uniq_p = sorted(set(int(x) for x in prompt_ids))
        chosen = list(uniq_p)
        seen = set(chosen)
        # Include high-norm / core BPE tokens 0..shortlist_size
        for tid in range(self.vocab_size):
            if len(chosen) >= self.shortlist_size:
                break
            if tid not in seen:
                chosen.append(tid)
                seen.add(tid)
        self.shortlist_ids = torch.tensor(chosen[: self.shortlist_size], device=self.device, dtype=torch.long)
        self.shortlist_lm_head.copy_(self.lm_head[self.shortlist_ids])

    def reset_caches(self) -> None:
        for cs, rs, r8, sc8 in zip(self.conv_states, self.rec_states_fp32, self.rec_states_fp8, self.rec_scales_fp8):
            cs.zero_()
            rs.zero_()
            r8.zero_()
            sc8.fill_(1e-6)
        for kc, vc in zip(self.k_caches, self.v_caches):
            kc.zero_()
            vc.zero_()
        self.mtp_k_cache.zero_()
        self.mtp_v_cache.zero_()

    def sync_fp32_states_to_fp8(self) -> None:
        for i in range(24):
            sf8, sc8 = quantize_deltanet_state_fp8_torch(self.rec_states_fp32[i])
            self.rec_states_fp8[i].copy_(sf8)
            self.rec_scales_fp8[i].copy_(sc8)

    def _apply_partial_rope(self, q: torch.Tensor, k: torch.Tensor, pos_ids: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """`q`: `[1, H_q, S, 256]`, `k`: `[1, H_kv, S, 256]`, `pos_ids`: `[S]`."""
        cos = self.cos_table.index_select(0, pos_ids).unsqueeze(0).unsqueeze(0)  # [1, 1, S, 64]
        sin = self.sin_table.index_select(0, pos_ids).unsqueeze(0).unsqueeze(0)
        qr, qp = q[..., :64], q[..., 64:]
        kr, kp = k[..., :64], k[..., 64:]
        q_out = torch.cat([(qr * cos) + (_rotate_half(qr) * sin), qp], dim=-1)
        k_out = torch.cat([(kr * cos) + (_rotate_half(kr) * sin), kp], dim=-1)
        return q_out, k_out

    def _mlp_swiglu(self, x: torch.Tensor, lw: LinearAttnLayerWeights | FullAttnLayerWeights) -> torch.Tensor:
        h = _qwen35_rmsnorm_zerocentered(x, lw.post_attn_norm, self.rms_eps)
        gu = F.linear(h, lw.gate_up_proj)
        g, u = gu.chunk(2, dim=-1)
        return x + F.linear(F.silu(g) * u, lw.down_proj)

    def _full_attn_block(
        self,
        x: torch.Tensor,
        lw: FullAttnLayerWeights,
        k_cache: torch.Tensor,
        v_cache: torch.Tensor,
        pos_ids: torch.Tensor,
        attn_bias_mask: Optional[torch.Tensor],
        kv_end_col: int,
        write_pos_ids: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """`x`: `[1, S, 4096]` -> gated `D=256` `25%` Partial-RoPE GQA + SwiGLU MLP."""
        s_len = x.shape[1]
        h = _qwen35_rmsnorm_zerocentered(x, lw.input_norm, self.rms_eps)
        qkv = F.linear(h, lw.qkv_proj)
        qg, k_raw, v_raw = torch.split(qkv, [8192, 1024, 1024], dim=-1)
        q_raw, gate = qg.view(1, s_len, 16, 512).chunk(2, dim=-1)
        gate_flat = gate.reshape(1, s_len, 4096)

        q_n = _qwen35_rmsnorm_zerocentered(q_raw.contiguous(), lw.q_norm, self.rms_eps).transpose(1, 2)
        k_n = _qwen35_rmsnorm_zerocentered(k_raw.view(1, s_len, 4, 256), lw.k_norm, self.rms_eps).transpose(1, 2)
        v_n = v_raw.view(1, s_len, 4, 256).transpose(1, 2)

        q_rot, k_rot = self._apply_partial_rope(q_n, k_n, pos_ids)
        # Scatter into static KV cache at `write_pos_ids` (distinct per tree node so sibling depths never collide!)
        slot_ids = pos_ids if write_pos_ids is None else write_pos_ids
        k_cache.index_copy_(2, slot_ids, k_rot)
        v_cache.index_copy_(2, slot_ids, v_n)

        k_slice = k_cache[:, :, :kv_end_col, :]
        v_slice = v_cache[:, :, :kv_end_col, :]
        is_c = attn_bias_mask is None and s_len > 1
        try:
            attn_out = F.scaled_dot_product_attention(
                q_rot, k_slice, v_slice, attn_mask=attn_bias_mask, is_causal=is_c, enable_gqa=True,
            )
        except TypeError:
            attn_out = F.scaled_dot_product_attention(
                q_rot, k_slice.repeat_interleave(4, dim=1), v_slice.repeat_interleave(4, dim=1),
                attn_mask=attn_bias_mask, is_causal=is_c,
            )
        attn_flat = attn_out.transpose(1, 2).reshape(1, s_len, 4096)
        gated = attn_flat * torch.sigmoid(gate_flat)
        x = x + F.linear(gated, lw.o_proj)
        return self._mlp_swiglu(x, lw)

    @torch.inference_mode()
    def prefill(self, node_tokens: Sequence[int]) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Exact `32`-layer prefill populating all `24` DeltaNet states, `8` KV caches, and `MTP` KV cache.

        Returns `(next_token_logits [1, V], pre_final_norm_hidden [1, S, 4096], post_final_norm_hidden [1, S, 4096])`.
        """
        self.reset_caches()
        ids_t = torch.tensor(list(node_tokens), device=self.device, dtype=torch.long)
        s_len = int(ids_t.numel())
        pos_ids = torch.arange(s_len, device=self.device, dtype=torch.long)
        x = self.embed_tokens.index_select(0, ids_t).unsqueeze(0)  # [1, S, 4096]

        lin_idx = 0
        full_idx = 0
        out_buf = torch.empty((1, 32, 128), device=self.device, dtype=torch.bfloat16)

        for l_idx, lw in enumerate(self.layers):
            if isinstance(lw, LinearAttnLayerWeights):
                h = _qwen35_rmsnorm_zerocentered(x, lw.input_norm, self.rms_eps)
                qkvz = F.linear(h, lw.in_proj_qkvz)
                mixed_qkv, z = torch.split(qkvz, [8192, 4096], dim=-1)
                ba = F.linear(h, lw.in_proj_ba)
                b_raw, a_raw = torch.split(ba, [32, 32], dim=-1)

                # Save last 3 pre-conv mixed_qkv taps into conv_states[lin_idx]
                qkv_t = mixed_qkv.transpose(1, 2).contiguous()  # [1, 8192, S]
                if s_len >= 3:
                    self.conv_states[lin_idx].copy_(qkv_t[:, :, -3:])
                else:
                    self.conv_states[lin_idx][:, :, -s_len:].copy_(qkv_t)

                conv_pad = F.pad(qkv_t, (3, 0))
                conv_out = F.silu(F.conv1d(conv_pad, lw.conv_w.unsqueeze(1), groups=8192)).transpose(1, 2)
                q_all, k_all, v_all = torch.split(conv_out, [2048, 2048, 4096], dim=-1)
                q_all = q_all.view(1, s_len, 16, 128).contiguous()
                k_all = k_all.view(1, s_len, 16, 128).contiguous()
                v_all = v_all.view(1, s_len, 32, 128).contiguous()
                beta_all = torch.sigmoid(b_raw.float())
                g_all = lw.neg_exp_a_f32 * F.softplus(a_raw.float() + lw.dt_bias_f32)

                core_outs = []
                s_mat = self.rec_states_fp32[lin_idx]
                for t in range(s_len):
                    triton_gated_deltanet_recurrent_step(
                        q_all[:, t], k_all[:, t], v_all[:, t], g_all[:, t], beta_all[:, t], s_mat, out=out_buf
                    )
                    core_outs.append(out_buf.clone())
                core_cat = torch.stack(core_outs, dim=1)  # [1, S, 32, 128]
                normed = _qwen35_rmsnorm_gated(
                    core_cat.reshape(-1, 128), z.reshape(-1, 128), lw.norm_w_f32, self.rms_eps
                ).view(1, s_len, 4096)
                x = x + F.linear(normed, lw.out_proj)
                x = self._mlp_swiglu(x, lw)
                lin_idx += 1
            else:
                x = self._full_attn_block(
                    x, lw, self.k_caches[full_idx], self.v_caches[full_idx], pos_ids, None, s_len
                )
                full_idx += 1

        pre_norm_h = x
        post_norm_h = _qwen35_rmsnorm_zerocentered(x, self.final_norm, self.rms_eps)
        logits_last = F.linear(post_norm_h[:, -1, :], self.lm_head)

        # Warm MTP KV cache over prompt positions `0 .. S-2` (predicting `node_tokens[1 .. S-1]`)
        if s_len > 1:
            next_ids = ids_t[1:]
            mtp_pos = pos_ids[:-1]
            self.mtp_forward(next_ids.unsqueeze(0), pre_norm_h[:, :-1, :], mtp_pos, None, s_len - 1)

        return logits_last, pre_norm_h, post_norm_h

    def mtp_forward(
        self,
        next_node_tokens: torch.Tensor,
        target_pre_norm_hidden: torch.Tensor,
        pos_ids: torch.Tensor,
        attn_bias_mask: Optional[torch.Tensor],
        kv_end_col: int,
    ) -> torch.Tensor:
        """Official `15`-Tensor `Qwen3.5` `MTP` forward returning post-`mtp.norm` hidden `[1, S, 4096]`."""
        emb = self.embed_tokens.index_select(0, next_node_tokens.reshape(-1)).view(*next_node_tokens.shape, 4096)
        emb_n = _qwen35_rmsnorm_zerocentered(emb, self.mtp_pre_norm_emb, self.rms_eps)
        hid_n = _qwen35_rmsnorm_zerocentered(target_pre_norm_hidden, self.mtp_pre_norm_hid, self.rms_eps)
        h = F.linear(torch.cat([emb_n, hid_n], dim=-1), self.mtp_fc)
        h = self._full_attn_block(h, self.mtp_layer, self.mtp_k_cache, self.mtp_v_cache, pos_ids, attn_bias_mask, kv_end_col)
        return _qwen35_rmsnorm_zerocentered(h, self.mtp_final_norm, self.rms_eps)

    def decode_single_step(
        self,
        tok_id_1d: torch.Tensor,
        pos_id_1d: torch.Tensor,
        attn_bias_1d: torch.Tensor,
        out_lin_buf: torch.Tensor,
        use_fp8_state: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """`CUDA Graph`-safe single-token (`M = 1`) `32`-layer step (`0` `.item()` syncs!)."""
        x = self.embed_tokens.index_select(0, tok_id_1d).unsqueeze(0)  # [1, 1, 4096]
        lin_idx = 0
        full_idx = 0
        for lw in self.layers:
            if isinstance(lw, LinearAttnLayerWeights):
                h = _qwen35_rmsnorm_zerocentered(x, lw.input_norm, self.rms_eps)
                qkvz = F.linear(h, lw.in_proj_qkvz)
                mixed_qkv, z = torch.split(qkvz, [8192, 4096], dim=-1)
                ba = F.linear(h, lw.in_proj_ba)
                b_raw, a_raw = torch.split(ba, [32, 32], dim=-1)

                cs = self.conv_states[lin_idx]  # [1, 8192, 3]
                new_col = mixed_qkv.transpose(1, 2)  # [1, 8192, 1]
                tap4 = torch.cat([cs, new_col], dim=2)  # [1, 8192, 4]
                cs.copy_(tap4[:, :, 1:])
                conv_act = F.silu((tap4 * lw.conv_w.unsqueeze(0)).sum(dim=-1))  # [1, 8192]

                q, k, v = torch.split(conv_act, [2048, 2048, 4096], dim=-1)
                q = q.view(1, 16, 128).contiguous()
                k = k.view(1, 16, 128).contiguous()
                v = v.view(1, 32, 128).contiguous()
                beta = torch.sigmoid(b_raw[:, 0, :].float())
                g = lw.neg_exp_a_f32 * F.softplus(a_raw[:, 0, :].float() + lw.dt_bias_f32)

                if use_fp8_state:
                    triton_gated_deltanet_recurrent_step(
                        q, k, v, g, beta, self.rec_states_fp8[lin_idx],
                        state_scale=self.rec_scales_fp8[lin_idx], out=out_lin_buf,
                    )
                else:
                    triton_gated_deltanet_recurrent_step(
                        q, k, v, g, beta, self.rec_states_fp32[lin_idx], out=out_lin_buf
                    )
                normed = _qwen35_rmsnorm_gated(
                    out_lin_buf.view(32, 128), z.view(32, 128), lw.norm_w_f32, self.rms_eps
                ).view(1, 1, 4096)
                x = x + F.linear(normed, lw.out_proj)
                x = self._mlp_swiglu(x, lw)
                lin_idx += 1
            else:
                x = self._full_attn_block(
                    x, lw, self.k_caches[full_idx], self.v_caches[full_idx],
                    pos_id_1d, attn_bias_1d, self.max_seq_len,
                )
                full_idx += 1

        pre_norm_h = x
        post_norm_h = _qwen35_rmsnorm_zerocentered(x, self.final_norm, self.rms_eps)
        logits = F.linear(post_norm_h[:, 0, :], self.lm_head)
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
        use_fp8_state: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """`CUDA Graph`-safe `32`-layer Zero-Clone Speculative Prefix-Tree Verification (`M_tree` nodes!).

        - `conv_gather_idx`: `[M_tree, 4]` indices into `cat([conv_state_3, mixed_qkv_tree], dim=1)` (`3 + M_tree` rows)
          precomputed from `anc_bitmask` so `4`-tap causal tree Conv1d executes in 1 vectorized GPU gather (`0` syncs!).
        - Calls our `15th` Triton Kernel (`triton_gated_deltanet_tree_verify`, `do_verify=True`) with `0` branch clones!
        """
        m_tree = int(tree_tok_ids.numel())
        x = self.embed_tokens.index_select(0, tree_tok_ids).unsqueeze(0)  # [1, M, 4096]
        lin_idx = 0
        full_idx = 0

        for lw in self.layers:
            if isinstance(lw, LinearAttnLayerWeights):
                h = _qwen35_rmsnorm_zerocentered(x, lw.input_norm, self.rms_eps)
                qkvz = F.linear(h, lw.in_proj_qkvz)
                mixed_qkv, z = torch.split(qkvz, [8192, 4096], dim=-1)  # [1, M, 8192]
                qkv_tree_cache_24[lin_idx].copy_(mixed_qkv)
                ba = F.linear(h, lw.in_proj_ba)
                b_raw, a_raw = torch.split(ba, [32, 32], dim=-1)

                # Vectorized 4-tap causal tree Conv1d via `conv_gather_idx [M, 4]`!
                hist_and_tree = torch.cat([self.conv_states[lin_idx].transpose(1, 2), mixed_qkv], dim=1)  # [1, 3+M, 8192]
                taps = hist_and_tree[0, conv_gather_idx, :]  # [M, 4, 8192]
                conv_act = F.silu((taps * lw.conv_w.T.unsqueeze(0)).sum(dim=1))  # [M, 8192]

                q_m, k_m, v_m = torch.split(conv_act, [2048, 2048, 4096], dim=-1)
                q_cache_24[lin_idx].copy_(q_m.view(1, m_tree, 16, 128))
                k_cache_24[lin_idx].copy_(k_m.view(1, m_tree, 16, 128))
                v_cache_24[lin_idx].copy_(v_m.view(1, m_tree, 32, 128))
                b_cache_24[lin_idx].copy_(torch.sigmoid(b_raw.float()))
                g_cache_24[lin_idx].copy_(lw.neg_exp_a_f32 * F.softplus(a_raw.float() + lw.dt_bias_f32))

                if use_fp8_state:
                    triton_gated_deltanet_tree_verify(
                        q_cache_24[lin_idx], k_cache_24[lin_idx], v_cache_24[lin_idx],
                        g_cache_24[lin_idx], b_cache_24[lin_idx], self.rec_states_fp8[lin_idx],
                        anc_bitmask, state_scale=self.rec_scales_fp8[lin_idx],
                        out_tree=out_tree_buf, do_verify=True,
                    )
                else:
                    triton_gated_deltanet_tree_verify(
                        q_cache_24[lin_idx], k_cache_24[lin_idx], v_cache_24[lin_idx],
                        g_cache_24[lin_idx], b_cache_24[lin_idx], self.rec_states_fp32[lin_idx],
                        anc_bitmask, out_tree=out_tree_buf, do_verify=True,
                    )

                normed = _qwen35_rmsnorm_gated(
                    out_tree_buf.view(m_tree * 32, 128), z.reshape(m_tree * 32, 128), lw.norm_w_f32, self.rms_eps
                ).view(1, m_tree, 4096)
                x = x + F.linear(normed, lw.out_proj)
                x = self._mlp_swiglu(x, lw)
                lin_idx += 1
            else:
                x = self._full_attn_block(
                    x, lw, self.k_caches[full_idx], self.v_caches[full_idx],
                    tree_pos_ids, attn_bias_tree, self.max_seq_len, write_pos_ids=tree_write_slots,
                )
                full_idx += 1

        pre_norm_h = x
        post_norm_h = _qwen35_rmsnorm_zerocentered(x, self.final_norm, self.rms_eps)
        logits_tree = F.linear(post_norm_h[0], self.lm_head)  # [M_tree, 248320]
        return logits_tree, pre_norm_h

    def commit_winning_tree_branch(
        self,
        win_nodes: Sequence[int],
        win_bitmask_1d: torch.Tensor,
        anc_bitmask: torch.Tensor,
        q_cache_24: List[torch.Tensor],
        k_cache_24: List[torch.Tensor],
        v_cache_24: List[torch.Tensor],
        g_cache_24: List[torch.Tensor],
        b_cache_24: List[torch.Tensor],
        qkv_tree_cache_24: List[torch.Tensor],
        out_tree_buf: torch.Tensor,
        tree_write_slots: torch.Tensor,
        cur_seq_len: int,
        use_fp8_state: bool = False,
    ) -> int:
        """Commit accepted path `win_nodes` into all `24` DeltaNet + Conv1d states and compact `8` KV caches."""
        win_idx_t = torch.tensor(list(win_nodes), device=self.device, dtype=torch.long)
        n_acc = len(win_nodes)
        dst_pos = torch.arange(cur_seq_len, cur_seq_len + n_acc, device=self.device, dtype=torch.long)
        src_slots = tree_write_slots.index_select(0, win_idx_t)

        # 1) Commit 24 DeltaNet recurrent states via 15th Triton Kernel (`do_verify=False, win_anc_bitmask=...`)
        for lin_idx in range(24):
            if use_fp8_state:
                triton_gated_deltanet_tree_verify(
                    q_cache_24[lin_idx], k_cache_24[lin_idx], v_cache_24[lin_idx],
                    g_cache_24[lin_idx], b_cache_24[lin_idx], self.rec_states_fp8[lin_idx],
                    anc_bitmask, state_scale=self.rec_scales_fp8[lin_idx],
                    win_anc_bitmask=win_bitmask_1d, out_tree=out_tree_buf, do_verify=False,
                )
            else:
                triton_gated_deltanet_tree_verify(
                    q_cache_24[lin_idx], k_cache_24[lin_idx], v_cache_24[lin_idx],
                    g_cache_24[lin_idx], b_cache_24[lin_idx], self.rec_states_fp32[lin_idx],
                    anc_bitmask, win_anc_bitmask=win_bitmask_1d, out_tree=out_tree_buf, do_verify=False,
                )
            # Update 3-tap conv_state
            hist_and_win = torch.cat(
                [self.conv_states[lin_idx].transpose(1, 2), qkv_tree_cache_24[lin_idx].index_select(1, win_idx_t)],
                dim=1,
            )
            self.conv_states[lin_idx].copy_(hist_and_win[:, -3:, :].transpose(1, 2))

        # 2) Compact accepted KV columns from temporary tree slots into `[cur_seq_len : cur_seq_len + n_acc]`
        # NOTE: Full-Attention K was rotated at `node_depths` (`cur_seq_len + depth[node]`), which for EVERY node
        # along the winning path `[0 -> i_1 -> ... -> i_{n_acc-1}]` has `depth == 0, 1, ..., n_acc - 1` =>
        # `pos == cur_seq_len + 0, cur_seq_len + 1, ..., cur_seq_len + n_acc - 1` — ALREADY AT THE EXACT TRUE RoPE POSITIONS!!
        for full_idx in range(8):
            k_acc = self.k_caches[full_idx].index_select(2, src_slots).clone()
            v_acc = self.v_caches[full_idx].index_select(2, src_slots).clone()
            self.k_caches[full_idx].index_copy_(2, dst_pos, k_acc)
            self.v_caches[full_idx].index_copy_(2, dst_pos, v_acc)

        return cur_seq_len + n_acc


# ============================================================================
# 3. Experiment 2 & 3 Runners (3-Gen Sink Elimination Audit + 32L Hybrid-MTP-PMST)
# ============================================================================

# Fallback deterministic token IDs for Qwen3.5-9B tokenizer if `transformers` is absent on a host
_PROMPTS_TEXT = {
    "code_triton": (
        "Write a concise Python function `triton_gated_deltanet_step(q, k, v, g, beta, state)` that computes "
        "one recurrent Gated DeltaNet associative update step `state = exp(g) * state + k * (beta * (v - state^T k))` "
        "and returns `(state^T q, state)`:\n```python\ndef triton_gated_deltanet_step("
    ),
    "sql_analytics": (
        "Given table `gpu_telemetry(host TEXT, arch TEXT, batch_size INT, latency_us FLOAT, l2_mib FLOAT)`, "
        "write an ANSI SQL query returning per `arch` and `batch_size` the median `latency_us` where `l2_mib < 96.0` "
        "ordered by `arch, batch_size`:\n```sql\nSELECT "
    ),
    "math_proof": (
        "Prove step by step why Softmax is shift-invariant to subtracting the per-head Key mean `mu_K` (`k'_j = k_j - mu_K`), "
        "i.e. `softmax(q^T (k_j - mu_K) / sqrt(d)) == softmax(q^T k_j / sqrt(d))`:\nProof:\nLet `c = (q^T mu_K) / sqrt(d)`. Then "
    ),
    "systems_prose": (
        "Explain from GPU hardware first principles why naive speculative tree decoding on a 24-layer Gated DeltaNet "
        "hybrid model suffers a 384 MiB L2 cache thrashing wall when cloning 8 branch states, and how Zero-Clone "
        "ancestor bitmask walking eliminates it:\n1. Each sequence carries 24 layers * 32 heads * 128 * 128 * 4B = 48.0 MiB "
    ),
}


def _encode_prompts(model_dir: str, cache_json: Optional[str] = None) -> Tuple[Optional[object], Dict[str, List[int]]]:
    if cache_json and Path(cache_json).exists():
        cached = json.loads(Path(cache_json).read_text(encoding="utf-8"))
        tok = None
        try:
            from transformers import AutoTokenizer

            tok = AutoTokenizer.from_pretrained(model_dir, trust_remote_code=True)
        except Exception:
            pass
        return tok, {k: [int(x) for x in v] for k, v in cached.items()}
    try:
        from transformers import AutoTokenizer

        tok = AutoTokenizer.from_pretrained(model_dir, trust_remote_code=True)
        encoded = {k: tok.encode(v, add_special_tokens=True) for k, v in _PROMPTS_TEXT.items()}
        if cache_json:
            Path(cache_json).write_text(json.dumps(encoded), encoding="utf-8")
        return tok, encoded
    except Exception:
        # Pure-JSON byte-level fallback reading `tokenizer.json` vocab so script works anywhere!
        tjson = json.loads((Path(model_dir) / "tokenizer.json").read_text(encoding="utf-8"))
        vocab: Dict[str, int] = tjson["model"]["vocab"]
        encoded = {}
        for k, txt in _PROMPTS_TEXT.items():
            ids = []
            i = 0
            while i < len(txt):
                matched = None
                for l_sub in range(min(12, len(txt) - i), 0, -1):
                    cand = txt[i : i + l_sub].replace(" ", "Ġ").replace("\n", "Ċ")
                    if cand in vocab:
                        matched = (vocab[cand], l_sub)
                        break
                if matched is not None:
                    ids.append(matched[0])
                    i += matched[1]
                else:
                    i += 1
            encoded[k] = ids
        return None, encoded


@torch.inference_mode()
def run_experiment_2_three_gen_sink_and_fp8_audit(
    engine: Qwen35Hybrid32LEngine,
    prompts_ids: Dict[str, List[int]],
) -> Dict[str, object]:
    """Audit all `8` Full-Attention layers + `MTP` layer of `Qwen3.5-9B` & `32`-layer `FP8` hybrid fidelity."""
    # 1) Weight-level `1.0 + k_norm.weight` & `1.0 + q_norm.weight` audit across all 8 layers + MTP
    layer_norm_rows = []
    all_ids = prompts_ids["systems_prose"] + prompts_ids["code_triton"]
    ids_t = torch.tensor(all_ids[:128], device=engine.device, dtype=torch.long)
    s_len = int(ids_t.numel())
    pos_ids = torch.arange(s_len, device=engine.device, dtype=torch.long)

    # Run a clean 32-layer forward trace capturing real pre-norm Q, K, V, Gate on all 8 full-attention layers!
    x = engine.embed_tokens.index_select(0, ids_t).unsqueeze(0)
    out_buf = torch.empty((1, 32, 128), device=engine.device, dtype=torch.bfloat16)

    for l_idx, lw in enumerate(engine.layers):
        if isinstance(lw, LinearAttnLayerWeights):
            h = _qwen35_rmsnorm_zerocentered(x, lw.input_norm, engine.rms_eps)
            qkvz = F.linear(h, lw.in_proj_qkvz)
            mixed_qkv, z = torch.split(qkvz, [8192, 4096], dim=-1)
            ba = F.linear(h, lw.in_proj_ba)
            b_raw, a_raw = torch.split(ba, [32, 32], dim=-1)
            qkv_t = mixed_qkv.transpose(1, 2).contiguous()
            conv_out = F.silu(F.conv1d(F.pad(qkv_t, (3, 0)), lw.conv_w.unsqueeze(1), groups=8192)).transpose(1, 2)
            q_all, k_all, v_all = torch.split(conv_out, [2048, 2048, 4096], dim=-1)
            q_all = q_all.view(1, s_len, 16, 128).contiguous()
            k_all = k_all.view(1, s_len, 16, 128).contiguous()
            v_all = v_all.view(1, s_len, 32, 128).contiguous()
            beta_all = torch.sigmoid(b_raw.float())
            g_all = lw.neg_exp_a_f32 * F.softplus(a_raw.float() + lw.dt_bias_f32)
            s_tmp = torch.zeros((1, 32, 128, 128), device=engine.device, dtype=torch.float32)
            outs = []
            for t in range(s_len):
                triton_gated_deltanet_recurrent_step(
                    q_all[:, t], k_all[:, t], v_all[:, t], g_all[:, t], beta_all[:, t], s_tmp, out=out_buf
                )
                outs.append(out_buf.clone())
            core_cat = torch.stack(outs, dim=1)
            normed = _qwen35_rmsnorm_gated(
                core_cat.reshape(-1, 128), z.reshape(-1, 128), lw.norm_w_f32, engine.rms_eps
            ).view(1, s_len, 4096)
            x = x + F.linear(normed, lw.out_proj)
            x = engine._mlp_swiglu(x, lw)
        else:
            h = _qwen35_rmsnorm_zerocentered(x, lw.input_norm, engine.rms_eps)
            qkv = F.linear(h, lw.qkv_proj)
            qg, k_raw, v_raw = torch.split(qkv, [8192, 1024, 1024], dim=-1)
            q_raw, gate = qg.view(1, s_len, 16, 512).chunk(2, dim=-1)

            qn_eff = (1.0 + lw.q_norm.float()).cpu().numpy()
            kn_eff = (1.0 + lw.k_norm.float()).cpu().numpy()
            rep = audit_output_gated_partial_rope_attention_np(
                q_raw.transpose(1, 2).float().cpu().numpy(),
                k_raw.view(1, s_len, 4, 256).transpose(1, 2).float().cpu().numpy(),
                v_raw.view(1, s_len, 4, 256).transpose(1, 2).float().cpu().numpy(),
                gate.transpose(1, 2).float().cpu().numpy(),
                qn_eff,
                kn_eff,
                rotary_dim=engine.rotary_dim,
                rope_theta=engine.rope_theta,
                eps=engine.rms_eps,
            )
            layer_norm_rows.append(
                {
                    "layer": f"L{l_idx}",
                    "k_norm_eff_max": round(rep.k_norm_max, 4),
                    "k_norm_eff_min": round(float(np.min(kn_eff)), 4),
                    "k_norm_crest_factor": round(rep.k_norm_crest_factor, 4),
                    "rotary_64d_key_dc_frac": round(rep.rotary_key_dc_fraction, 4),
                    "nope_192d_key_dc_frac": round(rep.nope_key_dc_fraction, 4),
                    "mean_bos_mass_ungated": round(rep.mean_bos_mass_ungated, 4),
                    "mean_sigmoid_gate": round(rep.mean_sigmoid_gate_value, 4),
                    "gate_shutoff_frac_lt_0p15": round(rep.gate_shutoff_fraction_lt_0p15, 4),
                    "effective_gated_bos_norm_ratio": round(rep.effective_gated_bos_norm_ratio, 4),
                    "d256_fp8_stock_rmse": round(rep.fp8_stock_rmse, 6),
                    "d256_fp8_three_gauge_rmse": round(rep.fp8_three_gauge_rmse, 6),
                    "three_gauge_rmse_reduction_x": round(rep.fp8_stock_rmse / max(rep.fp8_three_gauge_rmse, 1e-9), 3),
                }
            )
            # Advance x through exact full-attention layer
            q_n = _qwen35_rmsnorm_zerocentered(q_raw.contiguous(), lw.q_norm, engine.rms_eps).transpose(1, 2)
            k_n = _qwen35_rmsnorm_zerocentered(k_raw.view(1, s_len, 4, 256), lw.k_norm, engine.rms_eps).transpose(1, 2)
            v_n = v_raw.view(1, s_len, 4, 256).transpose(1, 2)
            q_rot, k_rot = engine._apply_partial_rope(q_n, k_n, pos_ids)
            ao = F.scaled_dot_product_attention(q_rot, k_rot, v_n, is_causal=True, enable_gqa=True)
            af = ao.transpose(1, 2).reshape(1, s_len, 4096) * torch.sigmoid(gate.reshape(1, s_len, 4096))
            x = x + F.linear(af, lw.o_proj)
            x = engine._mlp_swiglu(x, lw)

    # Also audit MTP layer k_norm!
    mtp_kn_eff = (1.0 + engine.mtp_layer.k_norm.float()).cpu().numpy()
    mtp_kn_max = float(np.max(np.abs(mtp_kn_eff)))
    mtp_kn_crest = mtp_kn_max / float(np.sqrt(np.mean(mtp_kn_eff ** 2)))

    # 2) Full 32-Layer End-to-End Logit KL Divergence & Top-1 Parity: FP32 DeltaNet State (48 MiB) vs Per-Column FP8 State (12.38 MiB)
    kl_list = []
    top1_matches = 0
    total_eval_steps = 0
    for p_name, pids in prompts_ids.items():
        logits_0, _, _ = engine.prefill(pids[:-8])
        engine.sync_fp32_states_to_fp8()
        # Save exact FP32 baseline caches, step 8 continuation tokens in FP32 vs FP8 state!
        saved_conv = [c.clone() for c in engine.conv_states]
        saved_k = [kc.clone() for kc in engine.k_caches]
        saved_v = [vc.clone() for vc in engine.v_caches]

        tail = pids[-8:]
        base_len = len(pids) - 8
        out_l = torch.empty((1, 32, 128), device=engine.device, dtype=torch.bfloat16)

        fp32_logits_seq = []
        for step_i, tid in enumerate(tail):
            cur_p = base_len + step_i
            bias = torch.full((1, 1, 1, engine.max_seq_len), float("-inf"), device=engine.device, dtype=torch.bfloat16)
            bias[:, :, :, : cur_p + 1] = 0.0
            lg32, _ = engine.decode_single_step(
                torch.tensor([tid], device=engine.device, dtype=torch.long),
                torch.tensor([cur_p], device=engine.device, dtype=torch.long),
                bias, out_l, use_fp8_state=False,
            )
            fp32_logits_seq.append(lg32.float())

        # Restore conv & KV caches and run exact same 8 steps using 3.88x compressed Per-Column FP8 DeltaNet States!
        for c_dst, c_src in zip(engine.conv_states, saved_conv):
            c_dst.copy_(c_src)
        for k_dst, k_src, v_dst, v_src in zip(engine.k_caches, saved_k, engine.v_caches, saved_v):
            k_dst.copy_(k_src)
            v_dst.copy_(v_src)

        for step_i, tid in enumerate(tail):
            cur_p = base_len + step_i
            bias = torch.full((1, 1, 1, engine.max_seq_len), float("-inf"), device=engine.device, dtype=torch.bfloat16)
            bias[:, :, :, : cur_p + 1] = 0.0
            lg8, _ = engine.decode_single_step(
                torch.tensor([tid], device=engine.device, dtype=torch.long),
                torch.tensor([cur_p], device=engine.device, dtype=torch.long),
                bias, out_l, use_fp8_state=True,
            )
            p_ref = F.softmax(fp32_logits_seq[step_i], dim=-1)
            log_p_ref = F.log_softmax(fp32_logits_seq[step_i], dim=-1)
            log_q_fp8 = F.log_softmax(lg8.float(), dim=-1)
            kl = float((p_ref * (log_p_ref - log_q_fp8)).sum(dim=-1).item())
            kl_list.append(kl)
            if int(fp32_logits_seq[step_i].argmax().item()) == int(lg8.argmax().item()):
                top1_matches += 1
            total_eval_steps += 1

    max_kn = max(r["k_norm_eff_max"] for r in layer_norm_rows)
    max_crest = max(r["k_norm_crest_factor"] for r in layer_norm_rows)

    return {
        "three_generation_sink_comparison": {
            "gen1_qwen25_1p5b_qkv_bias": {
                "mechanism": "Additive k_proj.bias (no QK-Norm, no Output Gate)",
                "max_key_dc_or_knorm_spike": 778.2,
                "crest_factor_x": 49.3,
            },
            "gen2_qwen3_30b_a3b_qknorm_ungated": {
                "mechanism": "Multiplicative QK-Norm + 100% RoPE WITHOUT Output Gate (forced BOS Softmax sink)",
                "max_knorm_weight": 34.50,
                "max_knorm_crest_factor_x": 7.99,
            },
            "gen3_qwen35_9b_partial_rope_sigmoid_gated": {
                "mechanism": "Zero-Centered QK-Norm + 25% Partial-RoPE (192 NoPE dims) + Sigmoid Output Gate o * sigmoid(g)",
                "max_knorm_eff_across_all_8_layers": round(max_kn, 4),
                "max_knorm_crest_factor_x": round(max_crest, 4),
                "mtp_layer_knorm_eff_max": round(mtp_kn_max, 4),
                "mtp_layer_knorm_crest_factor_x": round(mtp_kn_crest, 4),
                "knorm_spike_reduction_vs_qwen3_x": round(34.50 / max(max_kn, 1e-6), 2),
                "mean_nope_192d_key_dc_fraction": round(
                    float(np.mean([r["nope_192d_key_dc_frac"] for r in layer_norm_rows])), 4
                ),
                "mean_gate_shutoff_frac_lt_0p15": round(
                    float(np.mean([r["gate_shutoff_frac_lt_0p15"] for r in layer_norm_rows])), 4
                ),
                "mean_three_gauge_fp8_rmse_reduction_x": round(
                    float(np.mean([r["three_gauge_rmse_reduction_x"] for r in layer_norm_rows])), 3
                ),
            },
        },
        "per_layer_qwen35_full_attention_audit": layer_norm_rows,
        "hybrid_32l_fp8_deltanet_state_fidelity": {
            "fp32_state_mib_per_seq": 48.0,
            "fp8_col_state_mib_per_seq": 12.375,
            "compression_ratio_x": round(48.0 / 12.375, 3),
            "eval_steps": total_eval_steps,
            "top1_token_match_rate": round(top1_matches / max(total_eval_steps, 1), 4),
            "top1_matches": f"{top1_matches}/{total_eval_steps}",
            "mean_kl_divergence": round(float(np.mean(kl_list)), 6),
            "median_kl_divergence": round(float(np.median(kl_list)), 6),
        },
    }


@torch.inference_mode()
def run_experiment_3_full_32l_hybrid_mtp_cudagraph(
    engine: Qwen35Hybrid32LEngine,
    tokenizer: Optional[object],
    prompts_ids: Dict[str, List[int]],
    l2_scrub_buf: torch.Tensor,
    gen_tokens: int = 48,
) -> Dict[str, object]:
    """Benchmark `248K` vs `Top-8K` L2 Shortlist `MTP` & `32`-Layer `CUDA Graph` `Hybrid-MTP-PMST`."""
    device = engine.device

    # --- 3A. Measure 248,320-Vocab (1.90 GiB) Full lm_head vs Top-8K (64.0 MiB < 96 MiB L2) Shortlist MTP Step ---
    mtp_tok = torch.tensor([[42]], device=device, dtype=torch.long)
    mtp_hid = torch.randn((1, 1, 4096), device=device, dtype=torch.bfloat16)
    mtp_pos = torch.tensor([64], device=device, dtype=torch.long)
    mtp_bias = torch.zeros((1, 1, 1, engine.max_seq_len), device=device, dtype=torch.bfloat16)

    def _mtp_full_248k():
        hm = engine.mtp_forward(mtp_tok, mtp_hid, mtp_pos, mtp_bias, engine.max_seq_len)
        return F.linear(hm[:, 0, :], engine.lm_head)

    def _mtp_shortlist_8k():
        hm = engine.mtp_forward(mtp_tok, mtp_hid, mtp_pos, mtp_bias, engine.max_seq_len)
        return F.linear(hm[:, 0, :], engine.shortlist_lm_head)

    mtp_full_cold, mtp_full_warm = _benchmark_gpu_fn(_mtp_full_248k, l2_scrub_buf, warmup=6, cold_iters=12, graph_replays=60)
    mtp_short_cold, mtp_short_warm = _benchmark_gpu_fn(_mtp_shortlist_8k, l2_scrub_buf, warmup=6, cold_iters=12, graph_replays=60)

    # --- 3B. Capture 32-Layer M=1 Greedy CUDA Graph & M_tree=6 Zero-Clone Tree Verify CUDA Graph ---
    m_tree_cap = 6  # Root + up to 5 draft nodes (MTP Top-2 chain + sibling + PLD branch)
    out_lin_1 = torch.empty((1, 32, 128), device=device, dtype=torch.bfloat16)
    cg1_tok = torch.zeros((1,), device=device, dtype=torch.long)
    cg1_pos = torch.zeros((1,), device=device, dtype=torch.long)
    cg1_bias = torch.full((1, 1, 1, engine.max_seq_len), float("-inf"), device=device, dtype=torch.bfloat16)
    cg1_bias[:, :, :, :16] = 0.0

    # Warmup before M=1 CUDA Graph capture
    for _ in range(3):
        engine.decode_single_step(cg1_tok, cg1_pos, cg1_bias, out_lin_1, use_fp8_state=False)
    torch.cuda.synchronize()
    graph_m1 = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph_m1):
        cg1_logits, cg1_pre_h = engine.decode_single_step(cg1_tok, cg1_pos, cg1_bias, out_lin_1, use_fp8_state=False)

    # Static buffers for M_tree=6 Zero-Clone Tree Verify CUDA Graph (FP32 state & FP8 state)
    cgt_toks = torch.zeros((m_tree_cap,), device=device, dtype=torch.long)
    cgt_pos = torch.arange(m_tree_cap, device=device, dtype=torch.long)
    cgt_write_slots = torch.arange(m_tree_cap, device=device, dtype=torch.long)
    cgt_anc = torch.ones((1, m_tree_cap), device=device, dtype=torch.int32)
    cgt_conv_idx = torch.zeros((m_tree_cap, 4), device=device, dtype=torch.long)
    cgt_bias = torch.full((1, 1, m_tree_cap, engine.max_seq_len), float("-inf"), device=device, dtype=torch.bfloat16)
    cgt_bias[:, :, :, :16] = 0.0

    q_c24 = [torch.empty((1, m_tree_cap, 16, 128), device=device, dtype=torch.bfloat16) for _ in range(24)]
    k_c24 = [torch.empty((1, m_tree_cap, 16, 128), device=device, dtype=torch.bfloat16) for _ in range(24)]
    v_c24 = [torch.empty((1, m_tree_cap, 32, 128), device=device, dtype=torch.bfloat16) for _ in range(24)]
    g_c24 = [torch.empty((1, m_tree_cap, 32), device=device, dtype=torch.float32) for _ in range(24)]
    b_c24 = [torch.empty((1, m_tree_cap, 32), device=device, dtype=torch.float32) for _ in range(24)]
    qkv_c24 = [torch.empty((1, m_tree_cap, 8192), device=device, dtype=torch.bfloat16) for _ in range(24)]
    out_tr_buf = torch.empty((1, m_tree_cap, 32, 128), device=device, dtype=torch.bfloat16)

    for _ in range(3):
        engine.verify_tree_step(
            cgt_toks, cgt_pos, cgt_write_slots, cgt_anc, cgt_conv_idx, cgt_bias,
            q_c24, k_c24, v_c24, g_c24, b_c24, qkv_c24, out_tr_buf, use_fp8_state=False,
        )
    torch.cuda.synchronize()
    graph_tree_fp32 = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph_tree_fp32):
        cgt_logits_32, cgt_pre_h_32 = engine.verify_tree_step(
            cgt_toks, cgt_pos, cgt_write_slots, cgt_anc, cgt_conv_idx, cgt_bias,
            q_c24, k_c24, v_c24, g_c24, b_c24, qkv_c24, out_tr_buf, use_fp8_state=False,
        )

    for _ in range(3):
        engine.verify_tree_step(
            cgt_toks, cgt_pos, cgt_write_slots, cgt_anc, cgt_conv_idx, cgt_bias,
            q_c24, k_c24, v_c24, g_c24, b_c24, qkv_c24, out_tr_buf, use_fp8_state=True,
        )
    torch.cuda.synchronize()
    graph_tree_fp8 = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph_tree_fp8):
        cgt_logits_8, cgt_pre_h_8 = engine.verify_tree_step(
            cgt_toks, cgt_pos, cgt_write_slots, cgt_anc, cgt_conv_idx, cgt_bias,
            q_c24, k_c24, v_c24, g_c24, b_c24, qkv_c24, out_tr_buf, use_fp8_state=True,
        )

    # Pre-warm DO_VERIFY=False, DO_COMMIT=True Triton specializations before timed benchmark loop!
    warm_win_b = torch.tensor([1], device=device, dtype=torch.int32)
    engine.commit_winning_tree_branch(
        [0], warm_win_b, cgt_anc, q_c24, k_c24, v_c24, g_c24, b_c24, qkv_c24,
        out_tr_buf, cgt_write_slots, 0, use_fp8_state=False,
    )
    engine.commit_winning_tree_branch(
        [0], warm_win_b, cgt_anc, q_c24, k_c24, v_c24, g_c24, b_c24, qkv_c24,
        out_tr_buf, cgt_write_slots, 0, use_fp8_state=True,
    )
    torch.cuda.synchronize()

    # --- 3C. Run End-to-End Lossless Evaluation Across All 4 Prompts ---
    per_prompt_rows = []
    tot_m1_ms = 0.0
    tot_zc32_ms = 0.0
    tot_zc8_ms = 0.0
    tot_naive_clone_ms = 0.0
    tot_tokens = 0
    tot_lossless_matches = 0
    tot_tree_steps = 0
    sample_decoded_preview = ""

    # Pre-allocate 384 MiB clone pool to measure exact naive state-clone overhead per speculative step
    clone_pool_6 = [torch.empty((m_tree_cap, 32, 128, 128), device=device, dtype=torch.float32) for _ in range(24)]

    for p_name, pids in prompts_ids.items():
        engine.set_shortlist_for_prompt(pids)

        # 1) Baseline A: 32-Layer Sequential Greedy M=1 in CUDA Graph
        lg0, pre_h0, _ = engine.prefill(pids)
        next_tok = int(lg0.argmax().item())
        m1_generated = [next_tok]
        cur_pos = len(pids)

        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(gen_tokens - 1):
            cg1_tok.fill_(next_tok)
            cg1_pos.fill_(cur_pos)
            cg1_bias.fill_(float("-inf"))
            cg1_bias[:, :, :, : cur_pos + 1] = 0.0
            graph_m1.replay()
            next_tok = int(cg1_logits.argmax().item())
            m1_generated.append(next_tok)
            cur_pos += 1
        torch.cuda.synchronize()
        m1_ms = (time.perf_counter() - t0) * 1000.0

        if p_name == "code_triton" and tokenizer is not None:
            sample_decoded_preview = tokenizer.decode(m1_generated, skip_special_tokens=True)[:220]

        # Helper to run Hybrid-MTP-PMST (either Zero-Clone FP32, Zero-Clone FP8, or Naive State-Clone + Full-248K MTP)
        def _run_spec_mode(use_fp8: bool, naive_clone_and_full_vocab: bool) -> Tuple[List[int], float, int, int]:
            lg_init, pre_h_init, _ = engine.prefill(pids)
            if use_fp8:
                engine.sync_fp32_states_to_fp8()
            root_tok = int(lg_init.argmax().item())
            last_target_pre_h = pre_h_init[:, -1:, :].clone()  # [1, 1, 4096] at pos = len(pids) - 1
            mtp_cur_len = len(pids) - 1

            gen_out = [root_tok]
            seq_hist = list(pids) + [root_tok]
            c_len = len(pids)
            n_steps = 0
            mtp_step1_hits = 0

            torch.cuda.synchronize()
            ts = time.perf_counter()
            while len(gen_out) < gen_tokens:
                # Step 1: Official Pretrained 15-Tensor MTP predicts draft_1 (and Top-2 sibling) given (root_tok, last_target_pre_h)!
                mtp_in_tok = torch.tensor([[root_tok]], device=device, dtype=torch.long)
                mtp_p1 = torch.tensor([mtp_cur_len], device=device, dtype=torch.long)
                mb1 = torch.full((1, 1, 1, engine.max_seq_len), float("-inf"), device=device, dtype=torch.bfloat16)
                mb1[:, :, :, : mtp_cur_len + 1] = 0.0
                hm1 = engine.mtp_forward(mtp_in_tok, last_target_pre_h, mtp_p1, mb1, engine.max_seq_len)

                if naive_clone_and_full_vocab:
                    mlg1 = F.linear(hm1[:, 0, :], engine.lm_head)
                    top2_1 = torch.topk(mlg1[0], k=2).indices.tolist()
                    d1_a, d1_b = int(top2_1[0]), int(top2_1[1])
                else:
                    mlg1 = F.linear(hm1[:, 0, :], engine.shortlist_lm_head)
                    top2_local = torch.topk(mlg1[0], k=2).indices
                    top2_global = engine.shortlist_ids.index_select(0, top2_local).tolist()
                    d1_a, d1_b = int(top2_global[0]), int(top2_global[1])

                # Step 2: Self-chained MTP draft step 2 (`d1_a -> d2_a`) + O(1) PLD n-gram suffix branch!
                mtp_in_2 = torch.tensor([[d1_a]], device=device, dtype=torch.long)
                mtp_p2 = torch.tensor([mtp_cur_len + 1], device=device, dtype=torch.long)
                mb2 = torch.full((1, 1, 1, engine.max_seq_len), float("-inf"), device=device, dtype=torch.bfloat16)
                mb2[:, :, :, : mtp_cur_len + 2] = 0.0
                hm2 = engine.mtp_forward(mtp_in_2, hm1, mtp_p2, mb2, engine.max_seq_len)
                if naive_clone_and_full_vocab:
                    d2_a = int(F.linear(hm2[:, 0, :], engine.lm_head).argmax().item())
                else:
                    d2_local = F.linear(hm2[:, 0, :], engine.shortlist_lm_head).argmax()
                    d2_a = int(engine.shortlist_ids[d2_local].item())

                # Step 3: Self-chained MTP draft step 3 (`d2_a -> d3_a`)
                mtp_in_3 = torch.tensor([[d2_a]], device=device, dtype=torch.long)
                mtp_p3 = torch.tensor([mtp_cur_len + 2], device=device, dtype=torch.long)
                mb3 = torch.full((1, 1, 1, engine.max_seq_len), float("-inf"), device=device, dtype=torch.bfloat16)
                mb3[:, :, :, : mtp_cur_len + 3] = 0.0
                hm3 = engine.mtp_forward(mtp_in_3, hm2, mtp_p3, mb3, engine.max_seq_len)
                if naive_clone_and_full_vocab:
                    d3_a = int(F.linear(hm3[:, 0, :], engine.lm_head).argmax().item())
                else:
                    d3_local = F.linear(hm3[:, 0, :], engine.shortlist_lm_head).argmax()
                    d3_a = int(engine.shortlist_ids[d3_local].item())

                pld_cand = _prompt_lookup_suffix_draft(seq_hist, max_draft=4)
                tree: SpeculativeDraftTree = build_polymorphic_multiplexed_tree(
                    root_token=root_tok,
                    pld_branch=pld_cand if pld_cand else None,
                    neural_chains=[[d1_a, d2_a, d3_a], [d1_b]],
                    max_draft_nodes=m_tree_cap - 1,
                )

                # Pad unused slots (if tree.num_nodes < m_tree_cap) as isolated dummy leaves off root
                n_act = tree.num_nodes
                tok_pad = list(tree.node_tokens) + [root_tok] * (m_tree_cap - n_act)
                anc_mat = np.eye(m_tree_cap, dtype=bool)
                anc_mat[:n_act, :n_act] = tree.ancestor_mask_bool
                for p_i in range(n_act, m_tree_cap):
                    anc_mat[p_i, 0] = True
                anc_bits_np = encode_ancestor_bitmask_int32_np(anc_mat)

                # Build 4-tap conv gather indices `[m_tree_cap, 4]` into `[hist_0, hist_1, hist_2, tree_0..tree_{M-1}]`
                conv_idx_np = np.zeros((m_tree_cap, 4), dtype=np.int64)
                for idx_i in range(m_tree_cap):
                    anc_chain = [0, 1, 2] + [3 + j for j in range(idx_i + 1) if anc_mat[idx_i, j]]
                    conv_idx_np[idx_i] = anc_chain[-4:]

                # Temporary KV write slots `[c_len .. c_len + m_tree_cap - 1]` — wait: Full-Attn `_apply_partial_rope`
                # uses `pos_ids` BOTH for RoPE rotation AND `index_copy_` into `k_cache`!
                # Wait: if two sibling nodes share the same tree depth (e.g. `d1_a` and `d1_b` both at `depth = 1`),
                # `c_len + depth` would collide in `index_copy_` if we used `c_len + depth` as cache column!
                # Let's check `_full_attn_block`: at `node 0..M-1`, true RoPE position is `c_len + depth[node]`,
                # while for non-colliding cache storage during verification, wait:
                # Let's check! If `d1_a` and `d1_b` have `depth = 1`, `d1_b` is a leaf of size 1 (`d1_a` never attends to `d1_b`, and `d1_b` never attends to `d1_a`!),
                # EXCEPT if both write to column `c_len + 1`, `index_copy_` overwrites column `c_len + 1` so `d2_a` (child of `d1_a`) would read `d1_b`'s KV!!
                # WHAT A CATCH!! Let's handle separate `rope_pos_ids` vs `cache_slot_ids` cleanly!
                # Wait: look at `_full_attn_block` — if we simply give each tree node its unique cache column `c_len + node_idx`
                # while rotating with `c_len + depth[node_idx]`, let's check! We can update `_full_attn_block` in 2 lines below
                # or pass `rope_pos_ids`! Let's check: updating `_full_attn_block` to accept `write_pos_ids` (defaulting to `pos_ids`) takes 2 lines and makes sibling branches 100.0% collision-free!!
                depths = list(tree.node_depths) + [1] * (m_tree_cap - n_act)
                rope_pos_np = np.array([c_len + d for d in depths], dtype=np.int64)
                slot_pos_np = np.arange(c_len, c_len + m_tree_cap, dtype=np.int64)

                cgt_toks.copy_(torch.tensor(tok_pad, device=device, dtype=torch.long))
                cgt_pos.copy_(torch.tensor(rope_pos_np, device=device, dtype=torch.long))
                cgt_write_slots.copy_(torch.tensor(slot_pos_np, device=device, dtype=torch.long))
                cgt_anc.copy_(torch.tensor(anc_bits_np[None, :], device=device, dtype=torch.int32))
                cgt_conv_idx.copy_(torch.tensor(conv_idx_np, device=device, dtype=torch.long))

                cgt_bias.fill_(float("-inf"))
                cgt_bias[:, :, :, :c_len] = 0.0
                for r_i in range(m_tree_cap):
                    for c_j in range(m_tree_cap):
                        if anc_mat[r_i, c_j]:
                            cgt_bias[0, 0, r_i, c_len + c_j] = 0.0

                if naive_clone_and_full_vocab:
                    # Naive Branch-State Cloning materializes `m_tree_cap` full `[32, 128, 128]` state snapshots across 24 layers!
                    for l_i in range(24):
                        clone_pool_6[l_i].copy_(engine.rec_states_fp32[l_i].expand(m_tree_cap, -1, -1, -1))
                    graph_tree_fp32.replay()
                    # Read back winning branch snapshot
                    logits_np_top1 = cgt_logits_32[:n_act].argmax(dim=-1).cpu().tolist()
                    pre_h_step = cgt_pre_h_32
                elif use_fp8:
                    graph_tree_fp8.replay()
                    logits_np_top1 = cgt_logits_8[:n_act].argmax(dim=-1).cpu().tolist()
                    pre_h_step = cgt_pre_h_8
                else:
                    graph_tree_fp32.replay()
                    logits_np_top1 = cgt_logits_32[:n_act].argmax(dim=-1).cpu().tolist()
                    pre_h_step = cgt_pre_h_32

                if int(logits_np_top1[0]) == d1_a:
                    mtp_step1_hits += 1

                # Exact lossless greedy tree walk using target argmax token IDs!
                cur_node = 0
                win_nodes = [0]
                emitted: List[int] = []
                while True:
                    pred_tok = int(logits_np_top1[cur_node])
                    emitted.append(pred_tok)
                    ch_dict = dict(tree.children_map[cur_node])
                    if pred_tok in ch_dict:
                        nxt_node = ch_dict[pred_tok]
                        win_nodes.append(nxt_node)
                        cur_node = nxt_node
                    else:
                        break

                win_bitmask_val = sum(1 << nid for nid in win_nodes)
                win_b_t = torch.tensor([win_bitmask_val], device=device, dtype=torch.int32)
                old_c_len = c_len
                c_len = engine.commit_winning_tree_branch(
                    win_nodes, win_b_t, cgt_anc,
                    q_c24, k_c24, v_c24, g_c24, b_c24, qkv_c24, out_tr_buf,
                    cgt_write_slots, c_len, use_fp8_state=use_fp8,
                )

                # Advance MTP KV cache cleanly along accepted tokens `[root_tok] + emitted[:-1]`!
                # At step start, MTP already had `0 .. old_c_len - 2` committed; during drafting it wrote `old_c_len - 1 .. old_c_len + 1`.
                # If >1 token accepted or branch differed from `d1_a -> d2_a`, refresh MTP KV for accepted tokens (`1` tiny 1-layer call)!
                acc_toks_for_mtp = [tree.node_tokens[nid] for nid in win_nodes]  # length = len(win_nodes) == len(emitted)
                win_idx_t = torch.tensor(win_nodes, device=device, dtype=torch.long)
                win_pre_h = pre_h_step.index_select(1, win_idx_t)  # [1, n_acc, 4096] at positions old_c_len .. old_c_len + n_acc - 1
                # Remember: MTP at position `p` takes `(token_{p+1}, target_pre_h_p)`!
                # At `p = old_c_len - 1`, `token_{p+1} = root_tok` (already ran in `hm1` at `mtp_cur_len = old_c_len - 1`!).
                # For `k = 0 .. len(emitted) - 2`, position `old_c_len + k` takes `(emitted[k], win_pre_h[:, k])`!
                if len(emitted) > 1:
                    n_extra = len(emitted) - 1
                    ex_toks = torch.tensor([emitted[:-1]], device=device, dtype=torch.long)
                    ex_pos = torch.arange(old_c_len, old_c_len + n_extra, device=device, dtype=torch.long)
                    ex_bias = torch.full((1, 1, n_extra, engine.max_seq_len), float("-inf"), device=device, dtype=torch.bfloat16)
                    for r_e in range(n_extra):
                        ex_bias[0, 0, r_e, : old_c_len + r_e + 1] = 0.0
                    engine.mtp_forward(ex_toks, win_pre_h[:, :-1, :], ex_pos, ex_bias, engine.max_seq_len)

                mtp_cur_len = c_len - 1
                last_target_pre_h = win_pre_h[:, -1:, :].clone()
                root_tok = emitted[-1]

                for et in emitted:
                    if len(gen_out) < gen_tokens:
                        gen_out.append(et)
                        seq_hist.append(et)
                n_steps += 1

            torch.cuda.synchronize()
            elapsed_ms = (time.perf_counter() - ts) * 1000.0
            return gen_out[:gen_tokens], elapsed_ms, n_steps, mtp_step1_hits

        # Note: `cgt_write_slots` is initialized right before Graph capture below!
        zc32_gen, zc32_ms, zc32_steps, mtp_hits = _run_spec_mode(use_fp8=False, naive_clone_and_full_vocab=False)
        zc8_gen, zc8_ms, zc8_steps, _ = _run_spec_mode(use_fp8=True, naive_clone_and_full_vocab=False)
        naive_gen, naive_ms, naive_steps, _ = _run_spec_mode(use_fp8=False, naive_clone_and_full_vocab=True)

        exact_matches = sum(1 for a, b in zip(m1_generated, zc32_gen) if a == b)
        fp8_matches = sum(1 for a, b in zip(m1_generated, zc8_gen) if a == b)

        tot_m1_ms += m1_ms
        tot_zc32_ms += zc32_ms
        tot_zc8_ms += zc8_ms
        tot_naive_clone_ms += naive_ms
        tot_tokens += gen_tokens
        tot_lossless_matches += exact_matches
        tot_tree_steps += zc32_steps

        per_prompt_rows.append(
            {
                "prompt": p_name,
                "prompt_len": len(pids),
                "generated_tokens": gen_tokens,
                "greedy_m1_cg_ms": round(m1_ms, 2),
                "greedy_m1_tok_s": round(gen_tokens * 1000.0 / m1_ms, 2),
                "naive_state_clone_full248k_mtp_ms": round(naive_ms, 2),
                "naive_state_clone_tok_s": round(gen_tokens * 1000.0 / naive_ms, 2),
                "naive_speedup_vs_m1_x": round(m1_ms / naive_ms, 3),
                "zero_clone_fp32_hybrid_mtp_pmst_ms": round(zc32_ms, 2),
                "zero_clone_fp32_tok_s": round(gen_tokens * 1000.0 / zc32_ms, 2),
                "zero_clone_fp32_speedup_vs_m1_x": round(m1_ms / zc32_ms, 3),
                "zero_clone_fp8_hybrid_mtp_pmst_ms": round(zc8_ms, 2),
                "zero_clone_fp8_tok_s": round(gen_tokens * 1000.0 / zc8_ms, 2),
                "zero_clone_fp8_speedup_vs_m1_x": round(m1_ms / zc8_ms, 3),
                "mean_accepted_tokens_per_verify": round((gen_tokens - 1) / max(zc32_steps, 1), 3),
                "mtp_step1_top1_accept_rate": round(mtp_hits / max(zc32_steps, 1), 4),
                "lossless_greedy_parity_fp32": f"{exact_matches}/{gen_tokens}",
                "fp8_state_token_agreement": f"{fp8_matches}/{gen_tokens}",
            }
        )

    del clone_pool_6
    torch.cuda.empty_cache()

    return {
        "mtp_248k_vocab_wall_benchmark": {
            "vocab_size": engine.vocab_size,
            "full_lm_head_mib": round(engine.vocab_size * engine.hidden_size * 2 / (1024.0 * 1024.0), 1),
            "mtp_decoder_layer_mib": 377.5,
            "lm_head_share_of_mtp_bytes_pct": round(1940.0 / (1940.0 + 377.5) * 100.0, 1),
            "shortlist_8k_lm_head_mib": 64.0,
            "full_248k_mtp_step_cold_us": round(mtp_full_cold, 2),
            "full_248k_mtp_step_warm_cg_us": round(mtp_full_warm, 2),
            "shortlist_8k_mtp_step_cold_us": round(mtp_short_cold, 2),
            "shortlist_8k_mtp_step_warm_cg_us": round(mtp_short_warm, 2),
            "shortlist_vs_full_warm_speedup_x": round(mtp_full_warm / max(mtp_short_warm, 1e-6), 3),
            "shortlist_vs_full_cold_speedup_x": round(mtp_full_cold / max(mtp_short_cold, 1e-6), 3),
        },
        "end_to_end_32l_cudagraph_summary": {
            "total_generated_tokens": tot_tokens,
            "overall_greedy_m1_tok_s": round(tot_tokens * 1000.0 / tot_m1_ms, 2),
            "overall_naive_state_clone_mtp_tok_s": round(tot_tokens * 1000.0 / tot_naive_clone_ms, 2),
            "overall_naive_speedup_x": round(tot_m1_ms / tot_naive_clone_ms, 3),
            "overall_zero_clone_fp32_hybrid_mtp_pmst_tok_s": round(tot_tokens * 1000.0 / tot_zc32_ms, 2),
            "overall_zero_clone_fp32_speedup_x": round(tot_m1_ms / tot_zc32_ms, 3),
            "overall_zero_clone_fp8_hybrid_mtp_pmst_tok_s": round(tot_tokens * 1000.0 / tot_zc8_ms, 2),
            "overall_zero_clone_fp8_speedup_x": round(tot_m1_ms / tot_zc8_ms, 3),
            "zero_clone_vs_naive_state_clone_speedup_x": round(tot_naive_clone_ms / tot_zc32_ms, 3),
            "mean_tokens_per_verify_step": round((tot_tokens - len(prompts_ids)) / max(tot_tree_steps, 1), 3),
            "lossless_token_parity": f"{tot_lossless_matches}/{tot_tokens}",
            "sample_decoded_code_preview": sample_decoded_preview,
        },
        "per_prompt_breakdown": per_prompt_rows,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Qwen3.5-9B Gated-DeltaNet + MTP & Ada/Blackwell v0.7 Suite")
    parser.add_argument("--model-dir", type=str, default="Qwen/Qwen3.5-9B")
    parser.add_argument("--output", type=str, required=True)
    parser.add_argument("--triad-only", action="store_true")
    parser.add_argument("--gen-tokens", type=int, default=48)
    parser.add_argument("--prompts-cache", type=str, default=None)
    args = parser.parse_args()

    device = "cuda"
    # 160 MiB L2 scrubber (> 96.0 MiB L2 Cache on L20, RTX 5880, and Blackwell RTX PRO 5000)
    l2_scrub_buf = torch.zeros((40 * 1024 * 1024,), device=device, dtype=torch.float32)

    print(f"[v0.7] Running Experiment 1 (Cross-Silicon Triad) on {torch.cuda.get_device_name(0)}...")
    exp1 = run_experiment_1_cross_silicon_triad(l2_scrub_buf, device=device)
    result: Dict[str, object] = {"experiment_1_cross_silicon_triad": exp1}

    if not args.triad_only:
        print("[v0.7] Loading 32-Layer Qwen3.5-9B + Official 15-Tensor MTP Head...")
        engine = Qwen35Hybrid32LEngine(args.model_dir, device=device, max_seq_len=1024)
        print(f"[v0.7] Loaded Qwen3.5-9B + MTP in {engine.load_seconds}s. Encoding prompts...")
        tok, prompts_ids = _encode_prompts(args.model_dir, cache_json=args.prompts_cache)

        print("[v0.7] Running Experiment 2 (3-Generation Sink Elimination & 32L FP8 State Audit)...")
        exp2 = run_experiment_2_three_gen_sink_and_fp8_audit(engine, prompts_ids)
        result["experiment_2_three_gen_sink_and_fp8_audit"] = exp2

        print("[v0.7] Running Experiment 3 (32L CUDA Graph Hybrid-MTP-PMST vs Naive State-Clone)...")
        exp3 = run_experiment_3_full_32l_hybrid_mtp_cudagraph(
            engine, tok, prompts_ids, l2_scrub_buf, gen_tokens=args.gen_tokens
        )
        result["experiment_3_full_32l_hybrid_mtp_cudagraph"] = exp3

    out_p = Path(args.output)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[v0.7] Saved telemetry to {out_p}")


if __name__ == "__main__":
    main()
