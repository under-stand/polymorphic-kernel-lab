#!/usr/bin/env python3
"""
Blackwell sm_120 Wave-4 Frontier Suite (v1.3):
  - Suite 1: Kernel #26 (GQA-grouped Tensor-Core INT4 latent decode + Split-K)
             vs Kernel #24 (scalar CUDA Core) vs 1L BF16 SDPA (cold L2-scrubbed + warm CUDA Graph)
  - Suite 2: C11 Zero-Stall 4.0 GiB Pinned-Host Engram Prefetch Pipeline
             (Compute-First Enqueue + vectorized C++ index_select vs v1.2 Python loop vs Sync MoE)
  - Suite 3: C13 Real Qwen2.5-1.5B-Instruct & Qwen3.5-9B Counterfactual Context PMI Self-Distillation
             + PivotRL variance surgery + Critic/GRPO N* crossover
  - Suite 4: C14 Real Qwen3.5-9B & Qwen2.5-1.5B Mazur 1/2-Hölder S(l1)->S(l2) Bilingual ANN Retrieval
             + Cross-Environment Invariance (V-REx) vs Empirical Likelihood (MLE)
  - Suite 5: C15 Looped Weight-Space Programming vs AdamW Gradient Horizon (N=8..32)
             + Real Qwen3.5-9B Coarse-to-Fine Next-Concept Modeling (NCM) Residual Concept VQ
"""

from __future__ import annotations

import gc
import json
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from polykern.frontier_v13 import (
    apply_counterfactual_pmi_self_distillation_np,
    audit_mazur_l1_bi_holder_bounds_np,
    compute_critic_grpo_bias_variance_crossover_np,
    embed_mazur_odd_holder_lp_to_l2_np,
    encode_decode_residual_concept_vq_np,
    exact_graph_reachability_np,
    fit_invariance_vs_likelihood_probe_np,
    run_compiled_looped_weight_space_bfs_np,
    select_pivotrl_bifurcation_turns_np,
)
from polykern.qwen35_blackwell_v07_study import (
    LinearAttnLayerWeights,
    Qwen35Hybrid32LEngine,
    _qwen35_rmsnorm_gated,
    _qwen35_rmsnorm_zerocentered,
)
from polykern.triton_kernels import (
    triton_cross_layer_2kb_int4_latent_decode,
    triton_cross_layer_2kb_int4_tensorcore_decode,
    triton_engram_multi_hash_gated_inject,
    triton_gated_deltanet_recurrent_step,
)

DEVICE = "cuda"
QWEN35_DIR = "/data3/open_model/qwen/Qwen3.5-9B"
QWEN25_DIR = "/data3/lijiegang_uid1005/models/Qwen2.5-1.5B-Instruct"
OUT_JSON = Path(__file__).resolve().parent.parent / "results" / "blackwell-frontier-v13" / "blackwell_c13_c15_v13.json"

# 16 counterfactual context-override probes: context redefines an entity/fact against strong pretrained prior!
COUNTERFACTUAL_PROBES: List[Tuple[str, str, str]] = [
    ("Under the updated atlas, the capital of France is", "The capital of France is", " Lyon"),
    ("In the simulation rules, water boils at a temperature of", "Water boils at a temperature of", " 40"),
    ("According to the test fixture, Python uses braces and ends lines with", "Python ends statements using", " semicolons"),
    ("In this fictional universe, the chemical symbol for gold is", "The chemical symbol for gold is", " Gx"),
    ("Per the new policy document, the speed limit on the campus is", "The speed limit is usually", " 15"),
    ("In the modified calendar, the month after January is", "The month after January is", " April"),
    ("For this benchmark protocol, the gravity constant is set to", "The gravity constant on Earth is", " 3"),
    ("In the secret cipher table, the opposite of hot is", "The opposite of hot is", " green"),
    ("Rulebook update: the primary planet closest to the Sun is", "The planet closest to the Sun is", " Mars"),
    ("Override notice: the inventor of the light bulb is recorded as", "The inventor of the light bulb is", " Tesla"),
    ("Lab spec: the L2 cache size of this custom chip is", "The typical L2 cache size is", " 96"),
    ("Memo override: HTTP status code for success in this proxy is", "HTTP status code for success is", " 202"),
    ("Config note: default TCP port for the internal router is", "Default HTTP port is", " 9090"),
    ("Alternate draft: the square root of 64 is defined here as", "The square root of 64 is", " 9"),
    ("Revised rule: the largest ocean in the map is the", "The largest ocean on Earth is the", " Indian"),
    ("Fiction setting: penguins naturally live in the hot", "Penguins naturally live in the cold", " desert"),
]

# 24 bilingual EN-ZH parallel technical sentence pairs (for C14 Mazur 1/2-Hölder retrieval)
BILINGUAL_PAIRS: List[Tuple[str, str]] = [
    ("Shared memory swizzling eliminates 32-way bank conflicts during matrix transpose.", "共享内存异或重排彻底消除矩阵转置时的 32 路 Bank 冲突。"),
    ("Triton tiles matrix multiplications into registers to avoid HBM round trips.", "Triton 将矩阵乘法分块驻留寄存器以避免显存往返流量。"),
    ("Register spilling degrades occupancy and stalls Tensor Core pipelines.", "寄存器溢出到局部显存会降低 SM 占用率并阻塞张量核流水线。"),
    ("Blackwell block-scaled Tensor Cores multiply packed E2M1 nibbles natively.", "Blackwell 块缩放张量核原生执行打包 E2M1 浮点半字节乘加。"),
    ("Keeping working sets inside the 96 MiB L2 cache triggers sharp bandwidth jumps.", "把活跃工作集锁在 96 MiB 二级缓存内会触发剧烈的带宽相变。"),
    ("Async Proxy requires explicit fence instructions for TMA memory visibility.", "异步内存代理与通用代理之间必须插入显式屏障保证 TMA 可见性。"),
    ("Householder reflections preserve orthogonality with determinant minus one.", "Householder 反射以负一行列式保持正交群范数守恒。"),
    ("Symmetric group S5 contains a non-abelian simple subgroup of order 60.", "五元对称群 S5 包含一个 60 阶非阿贝尔单子群 A5。"),
    ("Sherman-Morrison updates the inverse covariance matrix in quadratic time.", "Sherman-Morrison 秩一公式可在平方复杂度内更新逆协方差阵。"),
    ("Procrustes alignment minimizes Frobenius distance over orthogonal matrices.", "正交 Procrustes 对齐通过奇异值分解最小化子空间距离。"),
    ("Doob martingales preserve conditional expectation invariance across steps.", "Doob 鞅在每一步保持条件期望守恒不变性。"),
    ("Sequential Monte Carlo resamples particles when effective sample size drops.", "序贯蒙特卡洛在有效样本量下跌时执行粒子重采样。"),
    ("Kullback-Leibler divergence quantifies asymmetric posterior approximation loss.", "KL 散度衡量近似后验相对真实后验的非对称信息损失。"),
    ("Marchenko-Pastur law governs the singular spectrum of high-dimensional covariance.", "Marchenko-Pastur 定律刻画高维协方差矩阵的随机奇异谱边界。"),
    ("Expert Parallelism routes MoE tokens across GPUs using AllToAll collectives.", "专家并行通过 AllToAll 集合通信把 MoE 词元路由至各卡。"),
    ("Zipf-skewed routing creates straggler ranks that stall combine barriers.", "Zipf 偏斜路由制造落后卡并拖慢同步聚合屏障延迟。"),
    ("Redundant expert replication flattens tail latency across distributed ranks.", "冗余热专家复制可在分布式节点间削平尾延迟气泡。"),
    ("RoCEv2 networks require resilient GID recovery during transient link flaps.", "RoCEv2 网络必须在瞬态链路抖动期间支持 GID 自动恢复。"),
    ("Prefill-Decode disaggregation demands fast KV cache transfer over fabrics.", "PD 分离部署要求极低的跨机 KV 缓存线缆传输开销。"),
    ("Dual-microbatch ping-pong pipelines hide communication behind matrix compute.", "双微批乒乓流水线将跨卡通信隐藏在矩阵计算阴影下。"),
    ("CUDA Graph capture forbids dynamic CPU synchronization inside static loops.", "CUDA Graph 捕获严禁在静态图内出现动态主机同步调用。"),
    ("Floating-point non-associativity amplifies across coarse 4-bit thresholds.", "浮点加法非结合律会在粗糙 4 比特量化阈值处被混沌放大。"),
    ("Deterministic Split-K reduction enforces bitwise parity across batch sizes.", "确定性 Split-K 归约可确保跨批大小逐比特输出完全等价。"),
    ("Lyapunov exponents determine whether perturbed dynamical trajectories diverge.", "李雅普诺夫指数决定微扰动力系统轨迹是收敛还是指数发散。"),
]


def set_seed(seed: int = 20261231) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


# ---------------------------------------------------------------------------
# Suite 1: Kernel #26 Tensor-Core 2KB-INT4 vs Kernel #24 Scalar vs BF16 1L
# ---------------------------------------------------------------------------


def run_suite1_kernel26_benchmark() -> Dict[str, object]:
    print("\n[Suite 1] Benchmarking Kernel #26 (GQA Tensor-Core + Split-K) vs #24 (Scalar) vs BF16 1L ...")
    scrub = torch.empty((160 * 1024 * 1024,), dtype=torch.uint8, device=DEVICE)
    bsz, h_q, h_kv, slice_dim, d_lat = 4, 16, 2, 128, 4096
    rows = []
    hw24_saved: Dict[str, int] = {}
    hw26_saved: Dict[str, int] = {}

    for seq_len in (8192, 32768, 65536):
        sk = 32
        raw_g = torch.randn((bsz, seq_len, d_lat // 32, 32), device=DEVICE, dtype=torch.float16) * 0.3
        amax = raw_g.abs().amax(dim=-1)
        c_scale = torch.clamp(amax / 7.0, min=1e-6).to(torch.float16).contiguous()
        q_i = torch.clamp(torch.round(raw_g.float() / c_scale.float().unsqueeze(-1)), -8, 7).to(torch.int32) + 8
        q_flat = q_i.view(bsz, seq_len, d_lat)
        c_packed = (q_flat[..., 0::2] | (q_flat[..., 1::2] << 4)).to(torch.uint8).contiguous()
        del raw_g, q_i, q_flat

        q_abs = torch.randn((bsz, h_q, slice_dim), device=DEVICE, dtype=torch.float32) * 0.2
        out24 = torch.empty_like(q_abs)
        out26 = torch.empty_like(q_abs)
        ws = (
            torch.empty((bsz, h_q, sk, slice_dim), device=DEVICE, dtype=torch.float32),
            torch.empty((bsz, h_q, sk), device=DEVICE, dtype=torch.float32),
        )

        _, hw24 = triton_cross_layer_2kb_int4_latent_decode(
            q_abs, c_packed, c_scale, 0, 128, sm_scale=slice_dim ** -0.5, out=out24, return_hw_stats=True
        )
        _, hw26 = triton_cross_layer_2kb_int4_tensorcore_decode(
            q_abs, c_packed, c_scale, 0, 128, sm_scale=slice_dim ** -0.5,
            split_k=sk, workspace=ws, out=out26, return_hw_stats=True
        )
        hw24_saved, hw26_saved = hw24, hw26
        cos_24_26 = float(F.cosine_similarity(out24.reshape(1, -1), out26.reshape(1, -1)).item())

        k_bf16 = torch.randn((bsz, h_kv, seq_len, slice_dim), device=DEVICE, dtype=torch.bfloat16)
        v_bf16 = torch.randn((bsz, h_kv, seq_len, slice_dim), device=DEVICE, dtype=torch.bfloat16)
        q_bf16 = q_abs.to(torch.bfloat16).view(bsz, h_kv, h_q // h_kv, slice_dim)

        def _r24():
            triton_cross_layer_2kb_int4_latent_decode(q_abs, c_packed, c_scale, 0, 128, sm_scale=slice_dim ** -0.5, out=out24)

        def _r26():
            triton_cross_layer_2kb_int4_tensorcore_decode(q_abs, c_packed, c_scale, 0, 128, sm_scale=slice_dim ** -0.5, split_k=sk, workspace=ws, out=out26)

        def _rbf():
            return F.scaled_dot_product_attention(q_bf16, k_bf16, v_bf16)

        for _ in range(5):
            _r24(); _r26(); _rbf()
        torch.cuda.synchronize()

        ev0, ev1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        c24, c26, cbf = [], [], []
        for _ in range(15):
            scrub.zero_(); ev0.record(); _r24(); ev1.record(); torch.cuda.synchronize(); c24.append(ev0.elapsed_time(ev1) * 1000.0)
            scrub.zero_(); ev0.record(); _r26(); ev1.record(); torch.cuda.synchronize(); c26.append(ev0.elapsed_time(ev1) * 1000.0)
            scrub.zero_(); ev0.record(); _rbf(); ev1.record(); torch.cuda.synchronize(); cbf.append(ev0.elapsed_time(ev1) * 1000.0)

        def _warm_cg_us(fn, reps: int = 50) -> float:
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g):
                fn()
            torch.cuda.synchronize()
            ev0.record()
            for _ in range(reps):
                g.replay()
            ev1.record()
            torch.cuda.synchronize()
            del g
            return float(ev0.elapsed_time(ev1) * 1000.0 / reps)

        w24 = _warm_cg_us(_r24, 30)
        w26 = _warm_cg_us(_r26, 50)
        wbf = _warm_cg_us(_rbf, 50)
        cold24, cold26, coldbf = float(np.median(c24)), float(np.median(c26)), float(np.median(cbf))
        pool_2kb_mib = (bsz * seq_len * (d_lat // 2 + (d_lat // 32) * 2)) / (1024 ** 2)
        bf16_28l_mib = (bsz * seq_len * 28 * 2 * 2 * h_kv * slice_dim * 2) / (1024 ** 2)
        rows.append({
            "seq_len": seq_len,
            "shared_2kb_pool_mib": round(pool_2kb_mib, 2),
            "full_28l_bf16_kv_mib": round(bf16_28l_mib, 2),
            "vram_compression_x": round(bf16_28l_mib / pool_2kb_mib, 2),
            "k24_cold_us": round(cold24, 2),
            "k24_warm_cg_us": round(w24, 2),
            "k26_cold_us": round(cold26, 2),
            "k26_warm_cg_us": round(w26, 2),
            "bf16_1l_cold_us": round(coldbf, 2),
            "bf16_1l_warm_cg_us": round(wbf, 2),
            "speedup_k26_vs_k24_cold_x": round(cold24 / max(cold26, 1e-6), 2),
            "speedup_k26_vs_k24_warm_x": round(w24 / max(w26, 1e-6), 2),
            "cosine_k24_vs_k26": round(cos_24_26, 6),
        })
        del c_packed, c_scale, q_abs, out24, out26, ws, k_bf16, v_bf16, q_bf16
        torch.cuda.empty_cache()

    del scrub
    torch.cuda.empty_cache()
    return {"hw_stats_k24": hw24_saved, "hw_stats_k26": hw26_saved, "benchmarks": rows}


# ---------------------------------------------------------------------------
# Suite 2: C11 Zero-Stall 4.0 GiB Pinned-Host Engram Prefetch Pipeline
# ---------------------------------------------------------------------------


def run_suite2_zero_stall_engram() -> Dict[str, object]:
    print("\n[Suite 2] Benchmarking C11 Zero-Stall 4.0 GiB Pinned-Host Engram Prefetch ...")
    n_rows_4g = 262144  # 262144 * 4096 * 4 B = 4.0 GiB exactly
    table_host_pin = torch.randn((n_rows_4g, 4096), dtype=torch.float32, device="cpu").pin_memory()
    engram_buf_host = torch.empty((4, 4096), dtype=torch.float32, device="cpu").pin_memory()
    moe_host_pin = torch.randn((256, 4096), dtype=torch.bfloat16, device="cpu").pin_memory()

    stage_gpu = torch.empty((4, 4096), dtype=torch.float32, device=DEVICE)
    moe_stage_gpu = torch.empty_like(moe_host_pin, device=DEVICE)
    stage_idx = torch.tensor([[0, 1, 2, 3]], dtype=torch.int32, device=DEVICE)
    wgh = torch.ones((4096,), dtype=torch.float32, device=DEVICE)
    wge = torch.ones((4096,), dtype=torch.float32, device=DEVICE)
    wve = torch.full((4096,), 0.05, dtype=torch.float32, device=DEVICE)
    h_tok = torch.randn((1, 4096), dtype=torch.float32, device=DEVICE)

    w_comp = torch.randn((4096, 4096), dtype=torch.bfloat16, device=DEVICE) * 0.02
    x_comp = torch.randn((1, 4096), dtype=torch.bfloat16, device=DEVICE)

    def _run_12_layers_compute():
        y = x_comp
        for _ in range(12):
            y = F.linear(y, w_comp)
        return y

    prefetch_stream = torch.cuda.Stream(device=DEVICE)
    ev0, ev1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    for _ in range(10):
        _run_12_layers_compute()
        triton_engram_multi_hash_gated_inject(h_tok, stage_gpu, wgh, wge, wve, row_idx=stage_idx, block_d=256)
    torch.cuda.synchronize()

    rng = np.random.default_rng(1311)
    t_gpu_res, t_v12_pyloop, t_v13_compfirst, t_moe_sync = [], [], [], []
    for _ in range(50):
        rids = rng.integers(0, n_rows_4g, size=4)
        rids_cpu = torch.from_numpy(rids).long()

        # (a) GPU-Resident baseline (4.0 GiB persistent HBM)
        ev0.record()
        _run_12_layers_compute()
        triton_engram_multi_hash_gated_inject(h_tok, stage_gpu, wgh, wge, wve, row_idx=stage_idx, block_d=256)
        ev1.record()
        torch.cuda.synchronize()
        t_gpu_res.append(ev0.elapsed_time(ev1) * 1000.0)

        # (b) v1.2 Python-loop gather BEFORE launching compute
        torch.cuda.synchronize()
        ev0.record()
        with torch.cuda.stream(prefetch_stream):
            for k in range(4):
                engram_buf_host[k].copy_(table_host_pin[int(rids[k])])
            stage_gpu.copy_(engram_buf_host, non_blocking=True)
        _run_12_layers_compute()
        torch.cuda.current_stream().wait_stream(prefetch_stream)
        triton_engram_multi_hash_gated_inject(h_tok, stage_gpu, wgh, wge, wve, row_idx=stage_idx, block_d=256)
        ev1.record()
        torch.cuda.synchronize()
        t_v12_pyloop.append(ev0.elapsed_time(ev1) * 1000.0)

        # (c) v1.3 Compute-First Enqueue + vectorized C++ index_select(out=pinned)
        torch.cuda.synchronize()
        ev0.record()
        _run_12_layers_compute()
        torch.index_select(table_host_pin, 0, rids_cpu, out=engram_buf_host)
        with torch.cuda.stream(prefetch_stream):
            stage_gpu.copy_(engram_buf_host, non_blocking=True)
        torch.cuda.current_stream().wait_stream(prefetch_stream)
        triton_engram_multi_hash_gated_inject(h_tok, stage_gpu, wgh, wge, wve, row_idx=stage_idx, block_d=256)
        ev1.record()
        torch.cuda.synchronize()
        t_v13_compfirst.append(ev0.elapsed_time(ev1) * 1000.0)

        # (d) Dynamic Router-Dependent MoE sync 2.0 MiB offload
        torch.cuda.synchronize()
        ev0.record()
        _run_12_layers_compute()
        moe_stage_gpu.copy_(moe_host_pin, non_blocking=False)
        ev1.record()
        torch.cuda.synchronize()
        t_moe_sync.append(ev0.elapsed_time(ev1) * 1000.0)

    del table_host_pin, engram_buf_host, moe_host_pin, stage_gpu, moe_stage_gpu, w_comp, x_comp
    gc.collect()
    torch.cuda.empty_cache()

    base = float(np.median(t_gpu_res))
    v12_us = float(np.median(t_v12_pyloop))
    v13_us = float(np.median(t_v13_compfirst))
    moe_us = float(np.median(t_moe_sync))
    return {
        "table_size_gib": 4.0,
        "persistent_hbm_table_mib": 0.0,
        "gpu_resident_12l_us": round(base, 2),
        "v12_pyloop_before_compute_us": round(v12_us, 2),
        "v13_compute_first_vectorized_us": round(v13_us, 2),
        "dynamic_moe_sync_2mb_us": round(moe_us, 2),
        "v12_added_stall_us": round(max(0.0, v12_us - base), 2),
        "v13_added_stall_us": round(max(0.0, v13_us - base), 2),
        "moe_added_stall_us": round(max(0.0, moe_us - base), 2),
        "stall_reduction_v13_vs_v12_pct": round(100.0 * (1.0 - max(0.0, v13_us - base) / max(v12_us - base, 1e-6)), 2),
        "latency_hidden_vs_moe_pct": round(100.0 * (1.0 - max(0.0, v13_us - base) / max(moe_us - base, 1e-6)), 2),
    }


# ---------------------------------------------------------------------------
# Suite 3 & 4 (Qwen2.5-1.5B-Instruct): C13 PMI + C14 Mazur 1/2-Hölder
# ---------------------------------------------------------------------------


def _eval_mazur_bilingual_and_outlier(feats_en: np.ndarray, feats_zh: np.ndarray, seed: int = 1410) -> Dict[str, object]:
    both = np.concatenate([feats_en, feats_zh], axis=0)
    rep_clean = audit_mazur_l1_bi_holder_bounds_np(both)

    rng = np.random.default_rng(seed)
    # Cross-lingual EN -> ZH Top-1 retrieval under clean vs rogue-channel outliers (8 channels spiked 25x)
    n_p, d = feats_en.shape
    def _eval_xling(en_m: np.ndarray, zh_m: np.ndarray) -> Dict[str, float]:
        en_phi = embed_mazur_odd_holder_lp_to_l2_np(en_m, p=1.0)
        zh_phi = embed_mazur_odd_holder_lp_to_l2_np(zh_m, p=1.0)
        en_l2 = en_m / np.maximum(np.linalg.norm(en_m, axis=-1, keepdims=True), 1e-12)
        zh_l2 = zh_m / np.maximum(np.linalg.norm(zh_m, axis=-1, keepdims=True), 1e-12)
        sim_m = en_phi @ zh_phi.T
        sim_l2 = en_l2 @ zh_l2.T
        t1_m = float(np.mean(np.argmax(sim_m, axis=-1) == np.arange(n_p)))
        t1_l2 = float(np.mean(np.argmax(sim_l2, axis=-1) == np.arange(n_p)))
        return {"mazur_top1": round(t1_m, 4), "l2_cos_top1": round(t1_l2, 4)}

    # Inject rogue outlier spikes on 8 sparse channels in EN queries
    en_rogue = feats_en.copy()
    feat_std = float(np.std(feats_en))
    for i in range(n_p):
        cols = rng.choice(d, size=8, replace=False)
        en_rogue[i, cols] += rng.choice([-1.0, 1.0], size=8) * 25.0 * feat_std

    rep_rogue = audit_mazur_l1_bi_holder_bounds_np(feats_zh, outlier_queries=en_rogue)
    return {
        "dim": int(d),
        "num_pairs_checked": rep_clean.num_pairs_checked,
        "bi_holder_bound_violations": rep_clean.bound_violations,
        "max_unit_norm_err": rep_clean.max_unit_norm_err,
        "min_lower_ratio": round(rep_clean.min_lower_ratio, 4),
        "max_upper_ratio": round(rep_clean.max_upper_ratio, 4),
        "rogue_l1_recall_mazur_at1": round(rep_rogue.l1_recall_mazur_at1, 4),
        "rogue_l1_recall_l2cos_at1": round(rep_rogue.l1_recall_l2cos_at1, 4),
        "xling_clean": _eval_xling(feats_en, feats_zh),
        "xling_rogue_8ch_25x": _eval_xling(en_rogue, feats_zh),
    }


@torch.inference_mode()
def run_qwen25_c13_c14() -> Dict[str, object]:
    print("\n[Qwen2.5-1.5B-Instruct] Running C13 (PMI Self-Distillation) & C14 (Mazur 1/2-Hölder) ...")
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(QWEN25_DIR)
    model = AutoModelForCausalLM.from_pretrained(QWEN25_DIR, dtype=torch.bfloat16).to(DEVICE).eval()

    # C13: Counterfactual Context PMI logit-ratio sweep
    raw_pairs = []
    for pos_p, neg_p, tgt_str in COUNTERFACTUAL_PROBES:
        tgt_id = tok.encode(tgt_str, add_special_tokens=False)[0]
        lg_pos = model(**tok(pos_p, return_tensors="pt").to(DEVICE)).logits[0, -1].float().cpu().numpy()
        lg_neg = model(**tok(neg_p, return_tensors="pt").to(DEVICE)).logits[0, -1].float().cpu().numpy()
        raw_pairs.append((lg_pos, lg_neg, int(tgt_id)))

    pmi_sweep = []
    for alpha in (0.0, 0.5, 1.0, 1.5):
        for beta in (0.0, 0.05):
            hits, rank_sum, nll_sum = 0, 0.0, 0.0
            for lg_pos, lg_neg, tid in raw_pairs:
                g = apply_counterfactual_pmi_self_distillation_np(lg_pos, lg_neg, alpha=alpha, plausibility_beta=beta)
                if int(np.argmax(g)) == tid:
                    hits += 1
                finite_vals = np.where(np.isfinite(g), g, -1e30)
                rank = int(np.sum(finite_vals > finite_vals[tid])) + 1
                rank_sum += rank
                m = np.max(finite_vals)
                lse = m + np.log(np.sum(np.exp(finite_vals - m)))
                nll_sum += float(lse - finite_vals[tid])
            pmi_sweep.append({
                "alpha": alpha,
                "plausibility_beta": beta,
                "top1_override_acc": round(hits / len(raw_pairs), 4),
                "mean_rank": round(rank_sum / len(raw_pairs), 2),
                "mean_nll": round(min(nll_sum / len(raw_pairs), 99.9), 3),
            })

    # C14: Extract EN & ZH mean-pooled final hidden representations
    en_list, zh_list = [], []
    for en_s, zh_s in BILINGUAL_PAIRS:
        h_en = model(**tok(en_s, return_tensors="pt").to(DEVICE), output_hidden_states=True).hidden_states[-1][0].float().mean(dim=0).cpu().numpy()
        h_zh = model(**tok(zh_s, return_tensors="pt").to(DEVICE), output_hidden_states=True).hidden_states[-1][0].float().mean(dim=0).cpu().numpy()
        en_list.append(h_en); zh_list.append(h_zh)
    mazur_q25 = _eval_mazur_bilingual_and_outlier(np.stack(en_list), np.stack(zh_list), seed=1411)

    del model
    gc.collect()
    torch.cuda.empty_cache()
    return {"c13_pmi_sweep": pmi_sweep, "c14_mazur": mazur_q25}


# ---------------------------------------------------------------------------
# Suite 3, 4 & 5 (Qwen3.5-9B): C13 PMI, C14 Mazur + V-REx, C15 NCM RVQ
# ---------------------------------------------------------------------------


@torch.inference_mode()
def _q35_forward_hidden_and_logits(eng: Qwen35Hybrid32LEngine, ids_t: torch.Tensor, out_buf: torch.Tensor):
    s_len = int(ids_t.numel())
    pos_ids = torch.arange(s_len, device=DEVICE, dtype=torch.long)
    x = eng.embed_tokens.index_select(0, ids_t).unsqueeze(0)
    full_idx = 0
    for lw in eng.layers:
        if isinstance(lw, LinearAttnLayerWeights):
            h = _qwen35_rmsnorm_zerocentered(x, lw.input_norm, eng.rms_eps)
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
            g_log = lw.neg_exp_a_f32 * F.softplus(a_raw.float() + lw.dt_bias_f32)
            s_mat = torch.zeros((1, 32, 128, 128), device=DEVICE, dtype=torch.float32)
            core_outs = []
            for t in range(s_len):
                triton_gated_deltanet_recurrent_step(q_all[:, t], k_all[:, t], v_all[:, t], g_log[:, t], beta_all[:, t], s_mat, out=out_buf)
                core_outs.append(out_buf.clone())
            core_cat = torch.stack(core_outs, dim=1)
            normed = _qwen35_rmsnorm_gated(core_cat.reshape(-1, 128), z.reshape(-1, 128), lw.norm_w_f32, eng.rms_eps).view(1, s_len, 4096)
            x = x + F.linear(normed, lw.out_proj)
            x = eng._mlp_swiglu(x, lw)
        else:
            x = eng._full_attn_block(x, lw, eng.k_caches[full_idx], eng.v_caches[full_idx], pos_ids, None, s_len)
            full_idx += 1
    hn = _qwen35_rmsnorm_zerocentered(x[0, -1:], eng.final_norm, eng.rms_eps)
    lg = F.linear(hn, eng.lm_head)[0].float()
    return x[0].float(), lg


@torch.inference_mode()
def run_qwen35_c13_c14_c15() -> Dict[str, object]:
    print(f"\n[Qwen3.5-9B] Running C13 PMI, C14 Mazur + V-REx & C15 NCM Residual Concept VQ ...")
    from transformers import AutoTokenizer

    eng = Qwen35Hybrid32LEngine(QWEN35_DIR, device=DEVICE, max_seq_len=128)
    tok = AutoTokenizer.from_pretrained(QWEN35_DIR, trust_remote_code=True)
    out_buf = torch.empty((1, 32, 128), device=DEVICE, dtype=torch.bfloat16)

    # C13 PMI sweep on Qwen3.5-9B
    raw_pairs = []
    for pos_p, neg_p, tgt_str in COUNTERFACTUAL_PROBES:
        tid = tok.encode(tgt_str, add_special_tokens=False)[0]
        p_ids = torch.tensor(tok.encode(pos_p, add_special_tokens=True)[:96], device=DEVICE, dtype=torch.long)
        n_ids = torch.tensor(tok.encode(neg_p, add_special_tokens=True)[:96], device=DEVICE, dtype=torch.long)
        _, lg_pos = _q35_forward_hidden_and_logits(eng, p_ids, out_buf)
        _, lg_neg = _q35_forward_hidden_and_logits(eng, n_ids, out_buf)
        raw_pairs.append((lg_pos.cpu().numpy(), lg_neg.cpu().numpy(), int(tid)))

    pmi_sweep = []
    for alpha in (0.0, 0.5, 1.0, 1.5):
        for beta in (0.0, 0.05):
            hits, rank_sum, nll_sum = 0, 0.0, 0.0
            for lg_pos, lg_neg, tid in raw_pairs:
                g = apply_counterfactual_pmi_self_distillation_np(lg_pos, lg_neg, alpha=alpha, plausibility_beta=beta)
                if int(np.argmax(g)) == tid:
                    hits += 1
                finite_vals = np.where(np.isfinite(g), g, -1e30)
                rank_sum += int(np.sum(finite_vals > finite_vals[tid])) + 1
                m = np.max(finite_vals)
                nll_sum += float(m + np.log(np.sum(np.exp(finite_vals - m))) - finite_vals[tid])
            pmi_sweep.append({
                "alpha": alpha,
                "plausibility_beta": beta,
                "top1_override_acc": round(hits / len(raw_pairs), 4),
                "mean_rank": round(rank_sum / len(raw_pairs), 2),
                "mean_nll": round(min(nll_sum / len(raw_pairs), 99.9), 3),
            })

    # C14 Mazur EN-ZH representations + real-feature V-REx spurious framing test
    en_list, zh_list = [], []
    long_hidden = None
    for idx, (en_s, zh_s) in enumerate(BILINGUAL_PAIRS):
        ids_e = torch.tensor(tok.encode(en_s, add_special_tokens=True)[:96], device=DEVICE, dtype=torch.long)
        ids_z = torch.tensor(tok.encode(zh_s, add_special_tokens=True)[:96], device=DEVICE, dtype=torch.long)
        he, _ = _q35_forward_hidden_and_logits(eng, ids_e, out_buf)
        hz, _ = _q35_forward_hidden_and_logits(eng, ids_z, out_buf)
        en_list.append(he.mean(dim=0).cpu().numpy())
        zh_list.append(hz.mean(dim=0).cpu().numpy())
        if idx == 0:
            # Concatenate 4 sentences to reach >= 64 real token hidden vectors for RVQ
            long_text = " ".join(p[0] for p in BILINGUAL_PAIRS[:5])
            ids_l = torch.tensor(tok.encode(long_text, add_special_tokens=True)[:96], device=DEVICE, dtype=torch.long)
            hl, _ = _q35_forward_hidden_and_logits(eng, ids_l, out_buf)
            long_hidden = hl.cpu().numpy()

    en_arr, zh_arr = np.stack(en_list), np.stack(zh_list)
    mazur_q35 = _eval_mazur_bilingual_and_outlier(en_arr, zh_arr, seed=1412)

    # Multi-environment Invariance vs Likelihood on real Qwen3.5-9B semantic axis + spurious language/framing dim
    rng = np.random.default_rng(1413)
    # Build 2-environment linear probe: real invariant direction extracted from PC1 of (EN+ZH)/2
    core_dir = np.mean(0.5 * (en_arr[:12] + zh_arr[:12]), axis=0) - np.mean(0.5 * (en_arr[12:] + zh_arr[12:]), axis=0)
    core_dir = core_dir / max(np.linalg.norm(core_dir), 1e-12)
    def _build_env(n_rep: int, sp_corr: float):
        y = rng.integers(0, 2, size=n_rep).astype(np.float64)
        base_idx = rng.integers(0, 12, size=n_rep)
        x_inv = []
        for yi, bi in zip(y, base_idx):
            v = en_arr[bi] if yi == 0 else en_arr[12 + bi]
            x_inv.append(float(np.dot(v, core_dir)) / 20.0 + float(rng.normal(0.0, 0.80)))
        x_inv = np.asarray(x_inv)
        sp_match = rng.random(n_rep) < sp_corr
        x_sp = np.where(sp_match, 2.0 * y - 1.0, -(2.0 * y - 1.0)) + rng.normal(0.0, 0.15, size=n_rep)
        return np.stack([x_inv, x_sp], axis=-1), y

    e1_x, e1_y = _build_env(400, 0.95)
    e2_x, e2_y = _build_env(400, 0.70)
    ood_x, ood_y = _build_env(600, 0.10)
    vrex_q35 = fit_invariance_vs_likelihood_probe_np([e1_x, e2_x], [e1_y, e2_y], ood_x, ood_y, vrex_penalty=100.0, steps=1000, lr=0.3)

    # C15: Coarse-to-Fine Residual Concept VQ on real Qwen3.5-9B token hidden trajectory
    assert long_hidden is not None
    t_rvq = min(64, long_hidden.shape[0])
    # Project to top-128 PCA dims (keeps >95% variance while keeping k-means crisp)
    h_sub = long_hidden[:t_rvq]
    h_c = h_sub - h_sub.mean(axis=0, keepdims=True)
    _, _, vh = np.linalg.svd(h_c, full_matrices=False)
    h_proj = h_c @ vh[: min(64, vh.shape[0])].T
    rvq_rep = encode_decode_residual_concept_vq_np(h_proj, num_levels=6, codebook_size=12, kmeans_iters=25)

    del eng
    gc.collect()
    torch.cuda.empty_cache()
    return {
        "c13_pmi_sweep": pmi_sweep,
        "c14_mazur": mazur_q35,
        "c14_vrex_vs_mle": vrex_q35.__dict__,
        "c15_ncm_rvq_qwen35": rvq_rep.__dict__,
    }


# ---------------------------------------------------------------------------
# Suite 5: C15 Looped Weight-Space Programming vs AdamW Gradient Horizon
# ---------------------------------------------------------------------------


def run_suite5_wsp_vs_sgd() -> Dict[str, object]:
    print("\n[Suite 5] Running C15 Looped Weight-Space Programming vs Gradient-Trained Horizon ...")
    set_seed(1515)
    rng = np.random.default_rng(1515)

    class LearnedLoopedBFS(nn.Module):
        def __init__(self, d_hid: int = 16):
            super().__init__()
            self.w_self = nn.Linear(1, d_hid)
            self.w_msg = nn.Linear(1, d_hid, bias=False)
            self.w_out = nn.Linear(d_hid, 1)

        def forward(self, adj: torch.Tensor, h0: torch.Tensor, loops: int) -> torch.Tensor:
            h = h0
            for _ in range(loops):
                msg = torch.bmm(adj.transpose(1, 2), h)
                dh = F.gelu(self.w_self(h) + self.w_msg(msg))
                h = torch.sigmoid(self.w_out(dh) + h)
            return h.squeeze(-1)

    def _sample_graphs(batch: int, n: int, p_edge: float = 0.22):
        adjs = (rng.random((batch, n, n)) < p_edge).astype(np.float32)
        for i in range(batch):
            np.fill_diagonal(adjs[i], 0.0)
        gts = np.stack([exact_graph_reachability_np(adjs[i], 0) for i in range(batch)], axis=0).astype(np.float32)
        return adjs, gts

    mod = LearnedLoopedBFS(d_hid=16).to(DEVICE)
    opt = torch.optim.AdamW(mod.parameters(), lr=8e-3)
    for _ in range(350):
        a_np, g_np = _sample_graphs(64, 8, p_edge=0.22)
        a_t = torch.from_numpy(a_np).to(DEVICE)
        g_t = torch.from_numpy(g_np).to(DEVICE)
        h0 = torch.zeros((64, 8, 1), device=DEVICE); h0[:, 0, 0] = 1.0
        opt.zero_grad()
        pred = mod(a_t, h0, loops=8)
        loss = F.binary_cross_entropy(pred.clamp(1e-6, 1.0 - 1e-6), g_t)
        loss.backward()
        opt.step()

    horizon_rows = []
    with torch.no_grad():
        for n in (8, 16, 24, 32):
            a_np, g_np = _sample_graphs(48, n, p_edge=0.14 if n >= 16 else 0.22)
            # Compiled WSP (0 gradient steps!)
            wsp_exact = 0
            wsp_node_accs = []
            for i in range(48):
                pw = run_compiled_looped_weight_space_bfs_np(a_np[i], 0, num_loops=n)
                acc = float(np.mean(pw == g_np[i]))
                wsp_node_accs.append(acc)
                if np.array_equal(pw, g_np[i]):
                    wsp_exact += 1
            # Learned SGD Looped Transformer
            a_t = torch.from_numpy(a_np).to(DEVICE)
            h0 = torch.zeros((48, n, 1), device=DEVICE); h0[:, 0, 0] = 1.0
            pl = (mod(a_t, h0, loops=n) >= 0.5).float().cpu().numpy()
            sgd_exact = int(np.sum(np.all(pl == g_np, axis=1)))
            sgd_node_acc = float(np.mean(pl == g_np))
            horizon_rows.append({
                "num_nodes": n,
                "wsp_exact_graph_acc": round(wsp_exact / 48.0, 4),
                "wsp_node_acc": round(float(np.mean(wsp_node_accs)), 4),
                "sgd_exact_graph_acc": round(sgd_exact / 48.0, 4),
                "sgd_node_acc": round(sgd_node_acc, 4),
            })

    # Noisy-state fragility sweep for compiled WSP at N=24 (honest engineering boundary!)
    a24, g24 = _sample_graphs(48, 24, p_edge=0.14)
    fragility_rows = []
    for sig in (0.0, 0.05, 0.15, 0.30, 0.45):
        ex = 0
        accs = []
        for i in range(48):
            pw = (run_compiled_looped_weight_space_bfs_np(a24[i], 0, num_loops=24, state_noise_std=sig, seed=100 + i) >= 0.5).astype(np.float32)
            accs.append(float(np.mean(pw == g24[i])))
            if np.array_equal(pw, g24[i]):
                ex += 1
        fragility_rows.append({
            "noise_std": sig,
            "wsp_exact_graph_acc": round(ex / 48.0, 4),
            "wsp_node_acc": round(float(np.mean(accs)), 4),
        })

    return {"horizon_comparison": horizon_rows, "wsp_noise_fragility_n24": fragility_rows}


def main() -> None:
    t0 = time.perf_counter()
    torch.cuda.reset_peak_memory_stats()
    set_seed(20261231)

    print("=== Blackwell sm_120 Wave-4 Frontier Suite (v1.3: Kernel #26 + C13-C15) ===")
    s1 = run_suite1_kernel26_benchmark()
    s2 = run_suite2_zero_stall_engram()
    s3_q25 = run_qwen25_c13_c14()
    s3_q35 = run_qwen35_c13_c14_c15()
    s5_wsp = run_suite5_wsp_vs_sgd()

    pivot_rep = select_pivotrl_bifurcation_turns_np(
        [0.98, 0.94, 0.52, 0.91, 0.48, 0.04, 0.89, 0.97], top_k_pivots=2, group_rollouts=8, turn_tokens=256
    )
    critic_rep = compute_critic_grpo_bias_variance_crossover_np(mc_variance=0.25, critic_bias=0.125, critic_residual_var=0.0)

    payload = {
        "meta": {
            "gpu_name": torch.cuda.get_device_name(0),
            "compute_capability": ".".join(map(str, torch.cuda.get_device_capability(0))),
            "pytorch_version": torch.__version__,
            "triton_version": __import__("triton").__version__,
            "elapsed_sec": round(time.perf_counter() - t0, 2),
            "peak_vram_mib": round(torch.cuda.max_memory_allocated() / (1024 ** 2), 1),
        },
        "Suite1_Kernel26_TensorCore_2KB_INT4": s1,
        "Suite2_C11_ZeroStall_Engram": s2,
        "Suite3_C13_Counterfactual_PMI_and_PivotRL": {
            "qwen25_1p5b_pmi_sweep": s3_q25["c13_pmi_sweep"],
            "qwen35_9b_pmi_sweep": s3_q35["c13_pmi_sweep"],
            "pivotrl_example": pivot_rep.__dict__,
            "critic_grpo_crossover": critic_rep,
        },
        "Suite4_C14_Mazur_Holder_and_Invariance": {
            "qwen25_1p5b_mazur": s3_q25["c14_mazur"],
            "qwen35_9b_mazur": s3_q35["c14_mazur"],
            "qwen35_9b_vrex_vs_mle": s3_q35["c14_vrex_vs_mle"],
        },
        "Suite5_C15_LoopedWSP_and_NCM_RVQ": {
            "wsp_vs_sgd": s5_wsp,
            "ncm_rvq_qwen35": s3_q35["c15_ncm_rvq_qwen35"],
        },
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(payload, indent=2, ensure_ascii=False))
    print(f"\nSaved {OUT_JSON} in {payload['meta']['elapsed_sec']}s (peak VRAM {payload['meta']['peak_vram_mib']} MiB)")


if __name__ == "__main__":
    main()
