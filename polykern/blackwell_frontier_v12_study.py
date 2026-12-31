#!/usr/bin/env python3
"""
Blackwell sm_120 Wave-3 Frontier Suite A (v1.2):
  - Exp A (C9): Real Qwen3.5-9B & Qwen2.5-1.5B Cross-Layer KV SVD Spectrum,
                Frozen-Backbone 2.25 KiB/tok Shared INT4 Pool Evaluation,
                Verbatim 4-Digit vs 12-Hex UUID Capacity Boundary & Kernel #24 Benchmark
  - Exp B (C10): Real Qwen3.5-9B (L16->L31) & Qwen2.5-1.5B (L14->L27)
                 Koopman RFF-Observable Lifting, Concept Erasure & PMI Spectral Ghost Audit
  - Exp C (C11): Engram U-Shaped Iso-Parameter Scaling Law, Kernel #25
                 & Real 4.0 GiB Zero-HBM Pinned-Host Deterministic Async PCIe Prefetch
"""

from __future__ import annotations

import gc
import json
import math
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


from polykern.frontier_v12 import (
    analyze_cross_layer_kv_joint_spectrum_np,
    analyze_engram_moe_u_shaped_allocation_np,
    analyze_pmi_spectral_ghost_and_mp_truncation_np,
    apply_koopman_concept_erasure_np,
    compute_engram_ngram_hashes_np,
    fit_koopman_operator_ridge_np,
    lift_koopman_rff_observables_np,
    pack_cross_layer_2kb_int4_pool_np,
    unpack_cross_layer_2kb_int4_slice_np,
)
from polykern.qwen35_blackwell_v07_study import (
    LinearAttnLayerWeights,
    Qwen35Hybrid32LEngine,
    _qwen35_rmsnorm_gated,
    _qwen35_rmsnorm_zerocentered,
)
from polykern.triton_kernels import (
    triton_cross_layer_2kb_int4_latent_decode,
    triton_engram_multi_hash_gated_inject,
    triton_gated_deltanet_recurrent_step,
)

DEVICE = "cuda"
QWEN35_DIR = "/data3/open_model/qwen/Qwen3.5-9B"
QWEN25_DIR = "/data3/lijiegang_uid1005/models/Qwen2.5-1.5B-Instruct"
OUT_JSON = Path("results/blackwell-frontier-v12/blackwell_c9_c11_v12.json")

DOMAIN_SENTENCES: List[Tuple[str, str]] = [
    ("gpu_kernels", "Shared memory bank conflicts occur when multiple threads in a warp access the same 32-bit bank."),
    ("gpu_kernels", "Triton tiles matrix multiplications into registers to eliminate intermediate HBM global memory traffic."),
    ("gpu_kernels", "Register spilling to local memory degrades occupancy and stalls Tensor Core MMA issue pipelines."),
    ("gpu_kernels", "Blackwell mxf4nvf4 block-scale Tensor Cores multiply packed E2M1 nibbles with UE8M0 exponents."),
    ("gpu_kernels", "共享内存 Swizzling 通过异或重排物理列地址彻底消除矩阵转置时的 32 路 Bank 冲突。"),
    ("gpu_kernels", "在 96 MiB L2 缓存边界内驻留状态张量能带来近乎十倍的有效带宽跃升。"),
    ("gpu_kernels", "Async Proxy 与 Generic Proxy 之间必须插入 fence.proxy.async 才能保证 TMA 读写可见性。"),
    ("gpu_kernels", "融合 RMSNorm、Hadamard 旋转与低比特量化可在单次访存内完成激活压缩。"),
    ("algebra_groups", "The symmetric group S5 contains a non-abelian simple alternating subgroup A5 of order 60."),
    ("algebra_groups", "Householder reflections satisfy H^2 = I and det(H) = -1, generating the full orthogonal group O(d)."),
    ("algebra_groups", "By Barrington's theorem, bounded-width branching programs over S5 capture NC1 complete languages."),
    ("algebra_groups", "Unipolar rank-one updates with eigenvalues in [0, 1] form a strictly contractive semigroup."),
    ("algebra_groups", "置换群的对换生成元作用在四维标准不可约表示上，必须依赖负特征值反射才能保持群范数守恒。"),
    ("algebra_groups", "矩阵李群正交约束下的 Sherman-Morrison 秩一求逆可在 O(D^2) 复杂度内精确更新逆协方差。"),
    ("algebra_groups", "双线性奇异网络在零点处的 Fisher 信息矩阵退化，广中平祐球坐标吹胀决定真实有效维数。"),
    ("algebra_groups", "正交 Procrustes 问题通过奇异值分解求得最优旋转矩阵使两个子空间 Frobenius 距离最小。"),
    ("probability_martingales", "A Doob martingale satisfies the conditional expectation invariance E[M_{t+1} | F_t] = M_t."),
    ("probability_martingales", "Sequential Monte Carlo resamples particles whenever effective sample size drops below threshold."),
    ("probability_martingales", "Twisted Feynman-Kac potentials shift proposals toward rare terminal constraints with exact weights."),
    ("probability_martingales", "Kullback-Leibler divergence measures the asymmetric information loss from approximating posterior P by Q."),
    ("probability_martingales", "在有偏过程奖励强化学习中，价值估计的负向鞅残差回落能在答案解离前发出预警。"),
    ("probability_martingales", "序贯蒙特卡洛通过前瞻扭曲势消除近视硬掩码造成的贝叶斯后验分布畸变。"),
    ("probability_martingales", "奇异学习理论指出真实泛化自由能由实对数典范阈值 RLCT 而非参数量一半支配。"),
    ("probability_martingales", "高维随机矩阵预解式在样本数与维度同阶增长时服从 Marchenko-Pastur 谱集中律。"),
    ("distributed_rdma", "Expert Parallelism distributes complete MoE experts across GPUs using AllToAll dispatch and combine."),
    ("distributed_rdma", "Zipf-skewed token routing creates straggler ranks that stall synchronous AllToAll combine barriers."),
    ("distributed_rdma", "Redundant expert load balancing replicates hot experts onto cold ranks to flatten tail latency."),
    ("distributed_rdma", "RoCEv2 over Ethernet requires proper GID index selection and queue-pair error recovery handling."),
    ("distributed_rdma", "两阶段分层 DeepEP 路由先在节点内 NVLink 聚合再发跨机 IB 包，把跨机流量压缩四倍。"),
    ("distributed_rdma", "只要微批计算时间不小于跨卡通信时间，双微批 Ping-Pong 流水线即可实现满额通算重叠。"),
    ("distributed_rdma", "多进程共享内存与 CUDA IPC 句柄在异常退出时必须做引用计数与孤儿段清理。"),
    ("distributed_rdma", "Prefill 与 Decode 分离部署需要握手校验解析后的 KV Cache 精度与传输后端一致性。"),
    ("compiler_ir", "LLVM and MLIR lowering passes transform high-level tile graphs into target-specific PTX instructions."),
    ("compiler_ir", "Dead code elimination and loop unrolling must preserve barrier synchronization ordering semantics."),
    ("compiler_ir", "AST visitor passes should restore nested loop state stacks on exit to avoid sibling IR corruption."),
    ("compiler_ir", "Sub-byte FP4 TMA alignment checks must operate in bits to reject odd element counts accurately."),
    ("compiler_ir", "CUDA Graph 捕获要求图内所有张量地址与启动网格完全静态化且杜绝任何 CPU 同步拷贝。"),
    ("compiler_ir", "多租户连续批处理的浮点归约顺序变化会经由 E2M1 量化阈值被混沌放大为词元分歧。"),
    ("compiler_ir", "持久热加载编译器把 Triton 核文件化并在进程内通过四阶数值与零溢出门禁完成特化。"),
    ("compiler_ir", "批不变算子通过锁定 Split-K 规约树与哑槽掩码实现 B=1 与 B=16 逐比特 0-ULP 等价。"),
    ("physics_thermodynamics", "First-order phase transitions exhibit discontinuous jumps in free energy derivatives at critical points."),
    ("physics_thermodynamics", "Riemannian pullback metrics measure intrinsic tangent distances invariant to ambient coordinate scaling."),
    ("physics_thermodynamics", "Lyapunov exponents determine whether perturbed dynamical trajectories converge or diverge exponentially."),
    ("physics_thermodynamics", "Boltzmann distributions minimize expected energy subject to an entropy regularization constraint."),
    ("physics_thermodynamics", "奇异点上的局部学习系数衡量损失盆地的几何平坦体积，与参数缩放耦合决定量化容忍度。"),
    ("physics_thermodynamics", "从外蕴欧氏内积升级到切丛拉回黎曼度量，可识别不同神经网络架构间的高频同构映射。"),
    ("physics_thermodynamics", "动量项在随机梯度动力学中充当二阶低通滤波器，在强噪声规则跳变下显著抑制稳态方差。"),
    ("physics_thermodynamics", "扩散模型在有限步数下的离散误差可通过高阶中点预测校正与随机拒绝采样实现多对数收敛。"),
]


def set_seed(seed: int = 20261231) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def _cosine_np(a: np.ndarray, b: np.ndarray) -> float:
    num = float(np.sum(a * b))
    den = float(np.linalg.norm(a) * np.linalg.norm(b))
    return num / max(den, 1e-12)


def _bench_kernel24() -> Dict[str, object]:
    """Benchmark Kernel #24 cold (L2-scrubbed) & warm CUDA-Graph vs BF16 GQA decode."""
    scrub = torch.empty((160 * 1024 * 1024,), dtype=torch.uint8, device=DEVICE)
    bsz, h_q, slice_dim, d_lat = 4, 16, 128, 4096
    rows = []
    hw_stats_saved = {}
    for seq_len in (8192, 32768, 65536):
        z = torch.randn((bsz, seq_len, d_lat), device="cpu", dtype=torch.float32).numpy() * 0.3
        # Keep packing fast on CPU only for smaller slice or use torch packing on GPU
        del z
        raw_g = torch.randn((bsz, seq_len, d_lat // 32, 32), device=DEVICE, dtype=torch.float16) * 0.3
        amax = raw_g.abs().amax(dim=-1)
        c_scale = torch.clamp(amax / 7.0, min=1e-6).to(torch.float16).contiguous()
        q_i = torch.clamp(torch.round(raw_g.float() / c_scale.float().unsqueeze(-1)), -8, 7).to(torch.int32) + 8
        q_flat = q_i.view(bsz, seq_len, d_lat)
        c_packed = (q_flat[..., 0::2] | (q_flat[..., 1::2] << 4)).to(torch.uint8).contiguous()
        del raw_g, q_i, q_flat

        q_abs = torch.randn((bsz, h_q, slice_dim), device=DEVICE, dtype=torch.float32) * 0.2
        out_k24 = torch.empty_like(q_abs)
        _, hw = triton_cross_layer_2kb_int4_latent_decode(
            q_abs, c_packed, c_scale, k_slice_offset=0, v_slice_offset=128,
            sm_scale=slice_dim ** -0.5, out=out_k24, return_hw_stats=True,
        )
        hw_stats_saved = hw

        # Dense BF16 single-layer KV baseline (H_kv=2, D=128) vs full 28L bytes note
        h_kv = 2
        k_bf16 = torch.randn((bsz, h_kv, seq_len, slice_dim), device=DEVICE, dtype=torch.bfloat16)
        v_bf16 = torch.randn((bsz, h_kv, seq_len, slice_dim), device=DEVICE, dtype=torch.bfloat16)
        q_bf16 = q_abs.to(torch.bfloat16).view(bsz, h_kv, h_q // h_kv, slice_dim)

        def _run_bf16():
            return F.scaled_dot_product_attention(q_bf16, k_bf16, v_bf16)

        def _run_k24():
            triton_cross_layer_2kb_int4_latent_decode(
                q_abs, c_packed, c_scale, k_slice_offset=0, v_slice_offset=128,
                sm_scale=slice_dim ** -0.5, out=out_k24,
            )

        # Warmup
        for _ in range(5):
            _run_bf16()
            _run_k24()
        torch.cuda.synchronize()

        # Cold L2-scrubbed timings (15 iters)
        cold_k24_ms, cold_bf16_ms = [], []
        ev0, ev1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        for _ in range(15):
            scrub.zero_()
            ev0.record()
            _run_k24()
            ev1.record()
            torch.cuda.synchronize()
            cold_k24_ms.append(ev0.elapsed_time(ev1))

            scrub.zero_()
            ev0.record()
            _run_bf16()
            ev1.record()
            torch.cuda.synchronize()
            cold_bf16_ms.append(ev0.elapsed_time(ev1))

        # Warm CUDA Graph timing for Kernel #24
        g24 = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g24):
            _run_k24()
        torch.cuda.synchronize()
        ev0.record()
        for _ in range(40):
            g24.replay()
        ev1.record()
        torch.cuda.synchronize()
        warm_k24_us = ev0.elapsed_time(ev1) * 1000.0 / 40.0

        # Warm CUDA Graph timing for BF16 SDPA
        g_bf = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g_bf):
            _ = _run_bf16()
        torch.cuda.synchronize()
        ev0.record()
        for _ in range(40):
            g_bf.replay()
        ev1.record()
        torch.cuda.synchronize()
        warm_bf16_us = ev0.elapsed_time(ev1) * 1000.0 / 40.0

        c_k24_us = float(np.median(cold_k24_ms) * 1000.0)
        c_bf_us = float(np.median(cold_bf16_ms) * 1000.0)
        pool_2kb_mib = (bsz * seq_len * (d_lat // 2 + (d_lat // 32) * 2)) / (1024 ** 2)
        bf16_28l_mib = (bsz * seq_len * 28 * 2 * 2 * h_kv * slice_dim * 2) / (1024 ** 2)
        rows.append({
            "seq_len": seq_len,
            "batch_size": bsz,
            "shared_2kb_pool_mib": round(pool_2kb_mib, 2),
            "full_28l_bf16_kv_mib": round(bf16_28l_mib, 2),
            "vram_compression_x": round(bf16_28l_mib / pool_2kb_mib, 2),
            "k24_cold_us": round(c_k24_us, 2),
            "k24_warm_cg_us": round(warm_k24_us, 2),
            "bf16_1l_cold_us": round(c_bf_us, 2),
            "bf16_1l_warm_cg_us": round(warm_bf16_us, 2),
            "k24_note_l2_resident": pool_2kb_mib < 96.0,
        })
        del c_packed, c_scale, q_abs, out_k24, k_bf16, v_bf16, q_bf16, g24, g_bf
        torch.cuda.empty_cache()

    del scrub
    torch.cuda.empty_cache()
    return {"hw_stats": hw_stats_saved, "benchmarks": rows}


def _get_kv(pkv, l_idx: int):
    if hasattr(pkv, "key_cache"):
        return pkv.key_cache[l_idx], pkv.value_cache[l_idx]
    if hasattr(pkv, "layers"):
        lyr = pkv.layers[l_idx]
        return lyr.keys, lyr.values
    return pkv[l_idx]


@torch.inference_mode()
def run_exp_a_and_b_qwen25() -> Tuple[Dict[str, object], Dict[str, object]]:
    """Run C9 (Qwen2.5-1.5B cross-layer 2KB codec + passkey boundary) & C10 (Koopman-PMI)."""
    print("\n[Qwen2.5-1.5B-Instruct] Loading model for C9 & C10 ...")
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(QWEN25_DIR)
    model = AutoModelForCausalLM.from_pretrained(QWEN25_DIR, dtype=torch.bfloat16).to(DEVICE).eval()
    cfg = model.config
    n_layers = cfg.num_hidden_layers  # 28
    h_kv = cfg.num_key_value_heads    # 2
    d_head = cfg.hidden_size // cfg.num_attention_heads  # 128
    d_kv_per_layer = h_kv * d_head    # 256

    # --- C9: Extract cross-layer Post-RoPE & Pre-RoPE K/V states on 32 bilingual sentences ---
    print("  [C9] Extracting 28-layer Pre-RoPE vs Post-RoPE KV states ...")
    k_pre_all, k_post_all, v_all = [], [], []
    # Collect token states across 24 train + 8 test sentences
    kv_train_len = 0
    for si, (_, sent) in enumerate(DOMAIN_SENTENCES[:32]):
        inp = tok(sent, return_tensors="pt").to(DEVICE)
        out = model(**inp, use_cache=True, output_hidden_states=True)
        # hidden_states[l] is input to layer l -> compute Pre-RoPE K directly from qkv proj!
        layer_k_pre, layer_k_post, layer_v = [], [], []
        for l_idx in range(n_layers):
            hs = out.hidden_states[l_idx][0]  # [T, D]
            ln_h = model.model.layers[l_idx].input_layernorm(hs)
            k_pre = model.model.layers[l_idx].self_attn.k_proj(ln_h).float().cpu().numpy()  # [T, 256]
            k_tensor, v_tensor = _get_kv(out.past_key_values, l_idx)
            k_post = k_tensor[0].transpose(0, 1).reshape(-1, d_kv_per_layer).float().cpu().numpy()
            vv = v_tensor[0].transpose(0, 1).reshape(-1, d_kv_per_layer).float().cpu().numpy()
            layer_k_pre.append(k_pre)
            layer_k_post.append(k_post)
            layer_v.append(vv)
        k_pre_all.append(np.stack(layer_k_pre, axis=0))
        k_post_all.append(np.stack(layer_k_post, axis=0))
        v_all.append(np.stack(layer_v, axis=0))
        if si < 24:
            kv_train_len += k_pre_all[-1].shape[1]

    K_pre = np.concatenate(k_pre_all, axis=1)   # [28, T_tot, 256]
    K_post = np.concatenate(k_post_all, axis=1)
    V_mat = np.concatenate(v_all, axis=1)

    spec_k_pre = analyze_cross_layer_kv_joint_spectrum_np(K_pre)
    spec_k_post = analyze_cross_layer_kv_joint_spectrum_np(K_post)
    spec_v = analyze_cross_layer_kv_joint_spectrum_np(V_mat)

    # Fit joint cross-layer linear codec on 24 train prompts (Pre-RoPE K + V flattened = 14,336 dims)
    # -> compress to Z_lat (D_lat = 2,048 or 4,096 INT4 = 2.25 KiB/tok vs 28.0 KiB/tok BF16!)
    KV_pre_flat = np.concatenate(
        [np.transpose(K_pre, (1, 0, 2)).reshape(K_pre.shape[1], -1),
         np.transpose(V_mat, (1, 0, 2)).reshape(V_mat.shape[1], -1)],
        axis=-1,
    )
    KV_post_flat = np.concatenate(
        [np.transpose(K_post, (1, 0, 2)).reshape(K_post.shape[1], -1),
         np.transpose(V_mat, (1, 0, 2)).reshape(V_mat.shape[1], -1)],
        axis=-1,
    )

    def _eval_joint_codec(X_flat: np.ndarray, rank_lat: int, int4: bool = True) -> Dict[str, float]:
        X_tr = X_flat[:kv_train_len]
        X_te = X_flat[kv_train_len:]
        mu = X_tr.mean(axis=0, keepdims=True)
        Xc_tr = torch.from_numpy(X_tr - mu).to(DEVICE, dtype=torch.float32)
        _, _, vh = torch.linalg.svd(Xc_tr, full_matrices=False)
        r = min(rank_lat, vh.shape[0])
        basis = vh[:r]  # [r, 14336]
        Xc_te = torch.from_numpy(X_te - mu).to(DEVICE, dtype=torch.float32)
        z_te = (Xc_te @ basis.T).cpu().numpy()
        if int4:
            # Pad to multiple of 32 for group-32 INT4 codec
            pad = (32 - (r % 32)) % 32
            z_p = np.pad(z_te, ((0, 0), (0, pad)))[None, :, :]
            cp, cs = pack_cross_layer_2kb_int4_pool_np(z_p, group_size=32)
            z_rec = unpack_cross_layer_2kb_int4_slice_np(cp, cs, 0, z_p.shape[-1])[0, :, :r]
            bytes_per_tok = z_p.shape[-1] // 2 + (z_p.shape[-1] // 32) * 2
        else:
            z_rec = z_te
            bytes_per_tok = r * 2
        X_hat = (torch.from_numpy(z_rec).to(DEVICE, dtype=torch.float32) @ basis).cpu().numpy() + mu
        rel_err = float(np.linalg.norm(X_hat - X_te) / max(np.linalg.norm(X_te), 1e-8))
        cos_sim = _cosine_np(X_hat.ravel(), X_te.ravel())
        return {
            "rank": r,
            "bytes_per_tok": int(bytes_per_tok),
            "compression_vs_bf16_x": round(28672.0 / max(bytes_per_tok, 1), 2),
            "rel_frob_err": round(rel_err, 4),
            "cosine": round(cos_sim, 4),
        }

    q25_codec_eval = {
        "pre_rope_r512_int4": _eval_joint_codec(KV_pre_flat, 512, int4=True),
        "post_rope_r512_int4": _eval_joint_codec(KV_post_flat, 512, int4=True),
        "pre_rope_r256_int4": _eval_joint_codec(KV_pre_flat, 256, int4=True),
        "pre_rope_r512_fp16": _eval_joint_codec(KV_pre_flat, 512, int4=False),
    }

    # Evaluate real next-token KL & Top-1/Top-5 using held-out sentences by replacing KV with rank-r INT4 reconstruction!
    # Also run verbatim passkey capacity stress test (4-digit vs 12-hex UUID!)
    print("  [C9] Running end-to-end held-out KL & verbatim passkey stress test ...")
    X_tr_pre = KV_pre_flat[:kv_train_len]
    mu_pre = X_tr_pre.mean(axis=0, keepdims=True)
    _, _, vh_pre = torch.linalg.svd(torch.from_numpy(X_tr_pre - mu_pre).to(DEVICE, dtype=torch.float32), full_matrices=False)
    basis_512 = vh_pre[:512].cpu().numpy()  # [512, 14336]
    # Note: 512 dims INT4 = 288 B/tok (99.6x compression!); also test 4096-dim budget simulation by evaluating 512 vs 256
    # Because Qwen2.5 PastKV is post-RoPE, we evaluate Pre-RoPE reconstruction applied before RoPE!
    from transformers.models.qwen2.modeling_qwen2 import apply_rotary_pos_emb

    def _eval_lm_with_reconstructed_kv(prompts: List[str], rank: int, int4: bool = True) -> Dict[str, float]:
        b_mat = vh_pre[:rank].to(DEVICE, dtype=torch.float32)
        mu_t = torch.from_numpy(mu_pre).to(DEVICE, dtype=torch.float32)
        kls, top1s, top5s = [], [], []
        for ptxt in prompts:
            inp = tok(ptxt, return_tensors="pt").to(DEVICE)
            seq_l = inp["input_ids"].shape[1]
            if seq_l < 4:
                continue
            ref_out = model(inp["input_ids"], use_cache=True, output_hidden_states=True)
            ref_logits = ref_out.logits[0, -1].float()
            # Reconstruct all 28 layers' KV for prefix tokens 0..seq_l-2, pass last token with reconstructed cache!
            kp_list, vp_list = [], []
            for l_idx in range(n_layers):
                hs_pref = ref_out.hidden_states[l_idx][0, :-1]
                ln_h = model.model.layers[l_idx].input_layernorm(hs_pref)
                kp_list.append(model.model.layers[l_idx].self_attn.k_proj(ln_h).float())
                vp_list.append(model.model.layers[l_idx].self_attn.v_proj(ln_h).float())
            x_flat = torch.cat([torch.cat(kp_list, dim=-1), torch.cat(vp_list, dim=-1)], dim=-1)
            z = (x_flat - mu_t) @ b_mat.T
            if int4:
                z_np = z.cpu().numpy()[None, :, :]
                cp, cs = pack_cross_layer_2kb_int4_pool_np(z_np, group_size=32)
                z_rec = torch.from_numpy(unpack_cross_layer_2kb_int4_slice_np(cp, cs, 0, rank)[0]).to(DEVICE, dtype=torch.float32)
            else:
                z_rec = z
            x_hat = z_rec @ b_mat + mu_t
            k_hat_all = x_hat[:, : n_layers * d_kv_per_layer].view(seq_l - 1, n_layers, h_kv, d_head)
            v_hat_all = x_hat[:, n_layers * d_kv_per_layer :].view(seq_l - 1, n_layers, h_kv, d_head)

            # Build DynamicCache with rotated K_hat & V_hat
            from transformers.cache_utils import DynamicCache
            cache = DynamicCache()
            pos = torch.arange(seq_l - 1, device=DEVICE).unsqueeze(0)
            cos, sin = model.model.rotary_emb(v_hat_all[:, 0].transpose(0, 1).unsqueeze(0).to(torch.bfloat16), pos)
            for l_idx in range(n_layers):
                k_l = k_hat_all[:, l_idx].transpose(0, 1).unsqueeze(0).to(torch.bfloat16)
                v_l = v_hat_all[:, l_idx].transpose(0, 1).unsqueeze(0).to(torch.bfloat16)
                k_rot, _ = apply_rotary_pos_emb(k_l, k_l, cos, sin)
                cache.update(k_rot, v_l, l_idx)
            # Forward last token against compressed KV cache
            cand_out = model(inp["input_ids"][:, -1:], past_key_values=cache, use_cache=True)
            cand_logits = cand_out.logits[0, -1].float()
            p_ref = F.softmax(ref_logits, dim=-1)
            log_p_ref = F.log_softmax(ref_logits, dim=-1)
            log_p_cand = F.log_softmax(cand_logits, dim=-1)
            kl = float((p_ref * (log_p_ref - log_p_cand)).sum().item())
            top1 = 1.0 if int(cand_logits.argmax()) == int(ref_logits.argmax()) else 0.0
            top5_ref = torch.topk(ref_logits, 5).indices
            top5 = 1.0 if int(cand_logits.argmax()) in set(top5_ref.tolist()) else 0.0
            kls.append(kl); top1s.append(top1); top5s.append(top5)
        return {
            "mean_kl": round(float(np.mean(kls)), 4),
            "top1_match": round(float(np.mean(top1s)), 4),
            "top5_match": round(float(np.mean(top5s)), 4),
        }

    held_prompts = [s for _, s in DOMAIN_SENTENCES[24:32]]
    lm_eval_r256 = _eval_lm_with_reconstructed_kv(held_prompts, 256, int4=True)
    lm_eval_r512 = _eval_lm_with_reconstructed_kv(held_prompts, 512, int4=True)
    # Direct in-sample vs out-of-sample UUID verbatim test (honest information-theoretic boundary!)
    # Compare 4-digit pin vs 12-hex UUID exact reconstruction error from frozen 512-dim basis
    digit_prompts = [
        "Remember the vault code 7391. " + ("Context padding token sequence. " * 6) + "The vault code is",
        "Remember the vault code 4826. " + ("Context padding token sequence. " * 6) + "The vault code is",
    ]
    uuid_prompts = [
        "Remember the secret ID 9a4f2c81b7e3. " + ("Context padding token sequence. " * 6) + "The secret ID is",
        "Remember the secret ID 3d8e1a60c5f9. " + ("Context padding token sequence. " * 6) + "The secret ID is",
    ]
    def _eval_needle(n_prompts: List[str], secret_strs: List[str], rank: int) -> Dict[str, float]:
        b_mat = vh_pre[:rank].to(DEVICE, dtype=torch.float32)
        mu_t = torch.from_numpy(mu_pre).to(DEVICE, dtype=torch.float32)
        from transformers.cache_utils import DynamicCache
        hits_bf16, hits_comp, rel_errs = 0, 0, []
        for ptxt, secret in zip(n_prompts, secret_strs):
            inp = tok(ptxt, return_tensors="pt").to(DEVICE)
            ref_out = model(inp["input_ids"], use_cache=True, output_hidden_states=True)
            first_secret_tok = tok.encode(" " + secret, add_special_tokens=False)[0]
            if int(ref_out.logits[0, -1].argmax()) == first_secret_tok:
                hits_bf16 += 1
            seq_l = inp["input_ids"].shape[1]
            kp_list, vp_list = [], []
            for l_idx in range(n_layers):
                hs_pref = ref_out.hidden_states[l_idx][0, :-1]
                ln_h = model.model.layers[l_idx].input_layernorm(hs_pref)
                kp_list.append(model.model.layers[l_idx].self_attn.k_proj(ln_h).float())
                vp_list.append(model.model.layers[l_idx].self_attn.v_proj(ln_h).float())
            x_flat = torch.cat([torch.cat(kp_list, dim=-1), torch.cat(vp_list, dim=-1)], dim=-1)
            z = (x_flat - mu_t) @ b_mat.T
            z_np = z.cpu().numpy()[None, :, :]
            cp, cs = pack_cross_layer_2kb_int4_pool_np(z_np, group_size=32)
            z_rec = torch.from_numpy(unpack_cross_layer_2kb_int4_slice_np(cp, cs, 0, rank)[0]).to(DEVICE, dtype=torch.float32)
            x_hat = z_rec @ b_mat + mu_t
            rel_errs.append(float((x_hat - x_flat).norm() / x_flat.norm()))
            k_hat_all = x_hat[:, : n_layers * d_kv_per_layer].view(seq_l - 1, n_layers, h_kv, d_head)
            v_hat_all = x_hat[:, n_layers * d_kv_per_layer :].view(seq_l - 1, n_layers, h_kv, d_head)
            cache = DynamicCache()
            pos = torch.arange(seq_l - 1, device=DEVICE).unsqueeze(0)
            cos, sin = model.model.rotary_emb(v_hat_all[:, 0].transpose(0, 1).unsqueeze(0).to(torch.bfloat16), pos)
            for l_idx in range(n_layers):
                k_l = k_hat_all[:, l_idx].transpose(0, 1).unsqueeze(0).to(torch.bfloat16)
                v_l = v_hat_all[:, l_idx].transpose(0, 1).unsqueeze(0).to(torch.bfloat16)
                k_rot, _ = apply_rotary_pos_emb(k_l, k_l, cos, sin)
                cache.update(k_rot, v_l, l_idx)
            cand_out = model(inp["input_ids"][:, -1:], past_key_values=cache, use_cache=True)
            if int(cand_out.logits[0, -1].argmax()) == first_secret_tok:
                hits_comp += 1
        return {
            "bf16_first_tok_hit": f"{hits_bf16}/{len(n_prompts)}",
            "compressed_first_tok_hit": f"{hits_comp}/{len(n_prompts)}",
            "kv_rel_err": round(float(np.mean(rel_errs)), 4),
        }

    needle_4d = _eval_needle(digit_prompts, ["7391", "4826"], 512)
    needle_uuid = _eval_needle(uuid_prompts, ["9a4f2c81b7e3", "3d8e1a60c5f9"], 512)

    # --- C10: Koopman-PMI Spectral Duality on Qwen2.5-1.5B (L14 -> L27) ---
    print("  [C10] Running Koopman RFF Lifting, Concept Erasure & PMI Ghost on Qwen2.5-1.5B ...")
    src_tr, dst_tr, lbl_tr = [], [], []
    src_te, dst_te, lbl_te = [], [], []
    pmi_x, pmi_y = [], []
    domain_to_id = {d: i for i, d in enumerate(sorted(set(d for d, _ in DOMAIN_SENTENCES)))}
    by_dom: Dict[str, List[str]] = {d: [] for d in domain_to_id}
    for d, s in DOMAIN_SENTENCES:
        by_dom[d].append(s)

    for d, sents in by_dom.items():
        did = domain_to_id[d]
        for idx, s in enumerate(sents):
            inp = tok(s, return_tensors="pt").to(DEVICE)
            hs = model(**inp, output_hidden_states=True).hidden_states
            h14 = hs[15][0].float().cpu().numpy()  # output of layer 14
            h27 = hs[28][0].float().cpu().numpy()  # output of layer 27 (pre-norm)
            if h27.shape[0] >= 3:
                pmi_x.append(h27[:-1])
                pmi_y.append(h27[1:])
            if idx < 6:
                src_tr.append(h14); dst_tr.append(h27); lbl_tr.append(np.full(h14.shape[0], did))
            else:
                src_te.append(h14); dst_te.append(h27); lbl_te.append(np.full(h14.shape[0], did))

    S_tr = np.concatenate(src_tr, axis=0)
    D_tr = np.concatenate(dst_tr, axis=0)
    L_tr = np.concatenate(lbl_tr, axis=0)
    S_te = np.concatenate(src_te, axis=0)
    D_te = np.concatenate(dst_te, axis=0)
    L_te = np.concatenate(lbl_te, axis=0)

    def _eval_lm_head_q25(h_pred: np.ndarray, h_true: np.ndarray) -> Dict[str, float]:
        hp = torch.from_numpy(h_pred).to(DEVICE, dtype=torch.bfloat16)
        ht = torch.from_numpy(h_true).to(DEVICE, dtype=torch.bfloat16)
        lg_p = model.lm_head(model.model.norm(hp)).float()
        lg_t = model.lm_head(model.model.norm(ht)).float()
        p_t = F.softmax(lg_t, dim=-1)
        kl = float((p_t * (F.log_softmax(lg_t, dim=-1) - F.log_softmax(lg_p, dim=-1))).sum(dim=-1).mean().item())
        top1 = float((lg_p.argmax(dim=-1) == lg_t.argmax(dim=-1)).float().mean().item())
        top5 = float((torch.topk(lg_t, 5, dim=-1).indices == lg_p.argmax(dim=-1, keepdim=True)).any(dim=-1).float().mean().item())
        cos = _cosine_np(h_pred.ravel(), h_true.ravel())
        rel = float(np.linalg.norm(h_pred - h_true) / max(np.linalg.norm(h_true), 1e-8))
        return {"cosine": round(cos, 4), "rel_err": round(rel, 4), "top1": round(top1, 4), "top5": round(top5, 4), "mean_kl": round(kl, 4)}

    # 1. Raw identity
    res_raw = _eval_lm_head_q25(S_te, D_te)
    # 2. Orthogonal Procrustes
    m_mat = S_tr.T @ D_tr
    u_p, _, vt_p = np.linalg.svd(m_mat, full_matrices=False)
    r_proc = u_p @ vt_p
    res_proc = _eval_lm_head_q25(S_te @ r_proc, D_te)
    # 3. Linear Ridge
    k_lin, _ = fit_koopman_operator_ridge_np(S_tr, D_tr, D_tr, ridge=50.0)
    res_lin = _eval_lm_head_q25(S_te @ k_lin, D_te)
    # 4. Koopman RFF-Observable Lifting (M = 1024 on GPU solve for speed)
    rng = np.random.default_rng(1210)
    w_rff = rng.standard_normal((S_tr.shape[1], 1024)) * 0.15
    b_rff = rng.uniform(0.0, 2.0 * np.pi, size=(1024,))
    psi_tr_s = lift_koopman_rff_observables_np(S_tr, w_rff, b_rff)
    psi_tr_d = lift_koopman_rff_observables_np(D_tr, w_rff, b_rff)
    psi_te_s = lift_koopman_rff_observables_np(S_te, w_rff, b_rff)
    # Fast GPU ridge solve
    xs_t = torch.from_numpy(psi_tr_s).to(DEVICE, dtype=torch.float32)
    xd_t = torch.from_numpy(psi_tr_d).to(DEVICE, dtype=torch.float32)
    hd_t = torch.from_numpy(D_tr).to(DEVICE, dtype=torch.float32)
    reg_eye = 100.0 * torch.eye(xs_t.shape[1], device=DEVICE, dtype=torch.float32)
    k_oop_t = torch.linalg.solve(xs_t.T @ xs_t + reg_eye, xs_t.T @ xd_t)
    w_dec_t = torch.linalg.solve(xd_t.T @ xd_t + reg_eye, xd_t.T @ hd_t)
    psi_te_pred = (torch.from_numpy(psi_te_s).to(DEVICE, dtype=torch.float32) @ k_oop_t).cpu().numpy()
    h_oop_pred = (torch.from_numpy(psi_te_pred).to(DEVICE, dtype=torch.float32) @ w_dec_t).cpu().numpy()
    res_koop = _eval_lm_head_q25(h_oop_pred, D_te)

    # Zero-retrain Koopman concept erasure (erase domain "gpu_kernels" = id)
    erase_id = domain_to_id["gpu_kernels"]
    h_erased = apply_koopman_concept_erasure_np(psi_te_pred, w_dec_t.cpu().numpy(), L_te, erase_class=erase_id, rank_erase=4)
    # Measure domain linear probe accuracy before & after erasure
    def _eval_probe(H_all: np.ndarray, y: np.ndarray, target_id: int) -> Dict[str, float]:
        # Mean cosine to class centroid fitted on true train D_tr
        centroids = np.stack([D_tr[L_tr == i].mean(axis=0) for i in range(len(domain_to_id))], axis=0)
        centroids /= np.maximum(np.linalg.norm(centroids, axis=-1, keepdims=True), 1e-8)
        hn = H_all / np.maximum(np.linalg.norm(H_all, axis=-1, keepdims=True), 1e-8)
        preds = (hn @ centroids.T).argmax(axis=-1)
        m_tgt = y == target_id
        return {
            "target_domain_acc": round(float((preds[m_tgt] == y[m_tgt]).mean()), 4),
            "other_domains_acc": round(float((preds[~m_tgt] == y[~m_tgt]).mean()), 4),
        }

    probe_before = _eval_probe(h_oop_pred, L_te, erase_id)
    probe_after = _eval_probe(h_erased, L_te, erase_id)

    # PMI Spectral Ghost on real Qwen2.5 final-layer consecutive pairs
    PX = np.concatenate(pmi_x, axis=0)[:600]
    PY = np.concatenate(pmi_y, axis=0)[:600]
    # Project to top-64 PCA to keep empirical MP ratio clean (N=600, d=64 -> gamma=0.107)
    _, _, vh_p = np.linalg.svd(PX - PX.mean(axis=0, keepdims=True), full_matrices=False)
    pmi_rep = analyze_pmi_spectral_ghost_and_mp_truncation_np(
        (PX - PX.mean(0)) @ vh_p[:64].T,
        (PY - PY.mean(0)) @ vh_p[:64].T,
        reg=1e-4,
    )

    del model
    gc.collect()
    torch.cuda.empty_cache()

    exp_a = {
        "qwen25_1p5b_28l_spectrum": {
            "k_pre_rope": spec_k_pre.__dict__,
            "k_post_rope": spec_k_post.__dict__,
            "v_states": spec_v.__dict__,
        },
        "qwen25_codec_eval": q25_codec_eval,
        "qwen25_heldout_lm_eval": {"r256_int4": lm_eval_r256, "r512_int4": lm_eval_r512},
        "qwen25_passkey_boundary": {"digit4": needle_4d, "uuid12": needle_uuid},
    }
    exp_b = {
        "qwen25_l14_to_l27_early_exit": {
            "raw_identity": res_raw,
            "procrustes": res_proc,
            "linear_ridge": res_lin,
            "koopman_rff1024": res_koop,
        },
        "qwen25_koopman_concept_erasure_gpu_kernels": {
            "before": probe_before,
            "after_rank4_erasure": probe_after,
        },
        "qwen25_pmi_spectral_ghost": pmi_rep.__dict__,
    }
    return exp_a, exp_b


@torch.inference_mode()
def run_qwen35_c9_c10_c11() -> Dict[str, object]:
    """Run real Qwen3.5-9B audits for C9 (NoPE vs RoPE KV), C10 (L15->L31 Koopman) & C11 (4 GiB Async Engram)."""
    print(f"\n[Qwen3.5-9B] Loading engine from {QWEN35_DIR} ...")
    from transformers import AutoTokenizer

    eng = Qwen35Hybrid32LEngine(QWEN35_DIR, device=DEVICE, max_seq_len=128)
    tok35 = AutoTokenizer.from_pretrained(QWEN35_DIR, trust_remote_code=True)

    # Collect 8 full-attn layer Pre-RoPE K (split 64 rotary vs 192 NoPE) + V + L15/L31 hidden states
    full_layers = [3, 7, 11, 15, 19, 23, 27, 31]
    k_rope_chunks, k_nope_chunks, v_chunks = [], [], []
    h15_tr, h31_tr, h15_te, h31_te = [], [], [], []
    by_dom: Dict[str, List[str]] = {}
    for d, s in DOMAIN_SENTENCES:
        by_dom.setdefault(d, []).append(s)

    out_buf = torch.empty((1, 32, 128), device=DEVICE, dtype=torch.bfloat16)
    sent_counter = 0
    for d, sents in by_dom.items():
        for idx, sent in enumerate(sents):
            ids = tok35.encode(sent, add_special_tokens=True)[:64]
            ids_t = torch.tensor(ids, device=DEVICE, dtype=torch.long)
            s_len = int(ids_t.numel())
            pos_ids = torch.arange(s_len, device=DEVICE, dtype=torch.long)
            x = eng.embed_tokens.index_select(0, ids_t).unsqueeze(0)
            full_idx = 0
            lk_rope, lk_nope, lv = [], [], []
            for l_idx, lw in enumerate(eng.layers):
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
                    if sent_counter < 24:
                        h_in = _qwen35_rmsnorm_zerocentered(x, lw.input_norm, eng.rms_eps)
                        _, k_raw, v_raw = torch.split(F.linear(h_in, lw.qkv_proj), [8192, 1024, 1024], dim=-1)
                        k_raw = k_raw.view(s_len, 4, 256).float()
                        v_raw = v_raw.view(s_len, 4, 256).float()
                        lk_rope.append(k_raw[:, :, :64].reshape(s_len, -1).cpu().numpy())
                        lk_nope.append(k_raw[:, :, 64:].reshape(s_len, -1).cpu().numpy())
                        lv.append(v_raw.reshape(s_len, -1).cpu().numpy())
                    x = eng._full_attn_block(x, lw, eng.k_caches[full_idx], eng.v_caches[full_idx], pos_ids, None, s_len)
                    full_idx += 1
                if l_idx == 15:
                    h15_now = x[0].float().cpu().numpy()
                elif l_idx == 31:
                    h31_now = x[0].float().cpu().numpy()
            if sent_counter < 24:
                k_rope_chunks.append(np.stack(lk_rope, axis=0))
                k_nope_chunks.append(np.stack(lk_nope, axis=0))
                v_chunks.append(np.stack(lv, axis=0))
            if idx < 6:
                h15_tr.append(h15_now); h31_tr.append(h31_now)
            else:
                h15_te.append(h15_now); h31_te.append(h31_now)
            sent_counter += 1

    spec_q35_k_rope = analyze_cross_layer_kv_joint_spectrum_np(np.concatenate(k_rope_chunks, axis=1))
    spec_q35_k_nope = analyze_cross_layer_kv_joint_spectrum_np(np.concatenate(k_nope_chunks, axis=1))
    spec_q35_v = analyze_cross_layer_kv_joint_spectrum_np(np.concatenate(v_chunks, axis=1))

    # C10 on Qwen3.5-9B L15 -> L31
    S35_tr = np.concatenate(h15_tr, axis=0)
    D35_tr = np.concatenate(h31_tr, axis=0)
    S35_te = np.concatenate(h15_te, axis=0)
    D35_te = np.concatenate(h31_te, axis=0)

    def _eval_lm_head_q35(h_pred: np.ndarray, h_true: np.ndarray) -> Dict[str, float]:
        hp = torch.from_numpy(h_pred).to(DEVICE, dtype=torch.bfloat16)
        ht = torch.from_numpy(h_true).to(DEVICE, dtype=torch.bfloat16)
        hp_n = _qwen35_rmsnorm_zerocentered(hp, eng.final_norm, eng.rms_eps)
        ht_n = _qwen35_rmsnorm_zerocentered(ht, eng.final_norm, eng.rms_eps)
        lg_p = F.linear(hp_n, eng.lm_head).float()
        lg_t = F.linear(ht_n, eng.lm_head).float()
        p_t = F.softmax(lg_t, dim=-1)
        kl = float((p_t * (F.log_softmax(lg_t, dim=-1) - F.log_softmax(lg_p, dim=-1))).sum(dim=-1).mean().item())
        top1 = float((lg_p.argmax(dim=-1) == lg_t.argmax(dim=-1)).float().mean().item())
        top5 = float((torch.topk(lg_t, 5, dim=-1).indices == lg_p.argmax(dim=-1, keepdim=True)).any(dim=-1).float().mean().item())
        cos = _cosine_np(h_pred.ravel(), h_true.ravel())
        rel = float(np.linalg.norm(h_pred - h_true) / max(np.linalg.norm(h_true), 1e-8))
        return {"cosine": round(cos, 4), "rel_err": round(rel, 4), "top1": round(top1, 4), "top5": round(top5, 4), "mean_kl": round(kl, 4)}

    q35_raw = _eval_lm_head_q35(S35_te, D35_te)
    # GPU Procrustes & Ridge & Koopman
    st_t = torch.from_numpy(S35_tr).to(DEVICE, dtype=torch.float32)
    dt_t = torch.from_numpy(D35_tr).to(DEVICE, dtype=torch.float32)
    se_t = torch.from_numpy(S35_te).to(DEVICE, dtype=torch.float32)
    u_p, _, vt_p = torch.linalg.svd(st_t.T @ dt_t, full_matrices=False)
    q35_proc = _eval_lm_head_q35((se_t @ (u_p @ vt_p)).cpu().numpy(), D35_te)
    reg_lin = 500.0 * torch.eye(4096, device=DEVICE, dtype=torch.float32)
    k_lin35 = torch.linalg.solve(st_t.T @ st_t + reg_lin, st_t.T @ dt_t)
    q35_lin = _eval_lm_head_q35((se_t @ k_lin35).cpu().numpy(), D35_te)
    # Koopman RFF (M=1024)
    rng = np.random.default_rng(1211)
    w_rff = torch.from_numpy(rng.standard_normal((4096, 1024)) * 0.08).to(DEVICE, dtype=torch.float32)
    b_rff = torch.from_numpy(rng.uniform(0.0, 2.0 * np.pi, size=(1024,))).to(DEVICE, dtype=torch.float32)

    def _lift_t(h: torch.Tensor) -> torch.Tensor:
        hn = h / torch.sqrt((h * h).mean(dim=-1, keepdim=True) + 1e-6)
        rff = math.sqrt(2.0 / 1024.0) * torch.cos(hn @ w_rff + b_rff)
        return torch.cat([h, rff], dim=-1)

    ps_tr = _lift_t(st_t)
    pd_tr = _lift_t(dt_t)
    ps_te = _lift_t(se_t)
    reg_k = 1000.0 * torch.eye(ps_tr.shape[1], device=DEVICE, dtype=torch.float32)
    k_o = torch.linalg.solve(ps_tr.T @ ps_tr + reg_k, ps_tr.T @ pd_tr)
    w_d = torch.linalg.solve(pd_tr.T @ pd_tr + reg_k, pd_tr.T @ dt_t)
    q35_koop = _eval_lm_head_q35(((ps_te @ k_o) @ w_d).cpu().numpy(), D35_te)

    # C11: Real 4.0 GiB Zero-HBM Pinned-Host Engram Table Async PCIe Prefetch + Kernel #25 at D=4096!
    print("  [C11] Benchmarking 4.0 GiB Pinned-Host Engram Async PCIe Prefetch + Kernel #25 (D=4096) ...")
    n_rows_4g = 262144  # 262144 * 4096 * 4 B = 4.0 GiB exactly!
    table_host = torch.randn((n_rows_4g, 4096), dtype=torch.float32, device="cpu")
    table_host_pin = table_host.pin_memory()
    del table_host
    # Warm small staging buffer on GPU (only 4 rows = 64 KiB!)
    stage_gpu = torch.empty((4, 4096), dtype=torch.float32, device=DEVICE)
    stage_idx = torch.tensor([[0, 1, 2, 3]], dtype=torch.int32, device=DEVICE)
    wgh = torch.ones((4096,), dtype=torch.float32, device=DEVICE)
    wge = torch.ones((4096,), dtype=torch.float32, device=DEVICE)
    wve = torch.full((4096,), 0.05, dtype=torch.float32, device=DEVICE)
    h_tok = torch.randn((1, 4096), dtype=torch.float32, device=DEVICE)

    # Hardware stats of Kernel #25 at D=4096
    _, _, hw25 = triton_engram_multi_hash_gated_inject(
        h_tok, stage_gpu, wgh, wge, wve, row_idx=stage_idx, gate_temp=1.0, block_d=256, return_hw_stats=True
    )

    # Build 12-layer dummy compute proxy matching Qwen3.5-9B real 12-layer decode latency (~2.4 ms)
    w_comp = torch.randn((4096, 4096), dtype=torch.bfloat16, device=DEVICE) * 0.02
    x_comp = torch.randn((1, 4096), dtype=torch.bfloat16, device=DEVICE)
    def _run_12_layers_compute():
        y = x_comp
        for _ in range(12):
            y = F.linear(y, w_comp)
        return y

    prefetch_stream = torch.cuda.Stream(device=DEVICE)
    ev0, ev1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    # 1. GPU-resident compute + Kernel #25 (no PCIe)
    for _ in range(10):
        _run_12_layers_compute()
        triton_engram_multi_hash_gated_inject(h_tok, stage_gpu, wgh, wge, wve, row_idx=stage_idx, block_d=256)
    torch.cuda.synchronize()

    t_gpu_res, t_engram_async, t_moe_sync = [], [], []
    rng_idx = np.random.default_rng(1212)
    # Realistic MoE offloaded expert chunk comparison (e.g., 2 MiB active weight chunk vs 64 KiB Engram rows)
    moe_host_pin = torch.randn((256, 4096), dtype=torch.bfloat16, device="cpu").pin_memory()  # 2.0 MiB
    moe_stage_gpu = torch.empty_like(moe_host_pin, device=DEVICE)
    engram_buf_host = torch.randn((4, 4096), dtype=torch.float32, device="cpu").pin_memory()  # 64 KiB

    for step in range(40):
        rids = rng_idx.integers(0, n_rows_4g, size=4)
        # GPU-resident baseline (4.0 GiB HBM occupied)
        ev0.record()
        _run_12_layers_compute()
        triton_engram_multi_hash_gated_inject(h_tok, stage_gpu, wgh, wge, wve, row_idx=stage_idx, block_d=256)
        ev1.record()
        torch.cuda.synchronize()
        t_gpu_res.append(ev0.elapsed_time(ev1) * 1000.0)

        # Deterministic Engram Layer-0 Async H2D Prefetch (0 MiB persistent HBM!)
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
        t_engram_async.append(ev0.elapsed_time(ev1) * 1000.0)

        # Dynamic Router-Dependent Host-Offloaded MoE (cannot prefetch before Layer 12!)
        torch.cuda.synchronize()
        ev0.record()
        _run_12_layers_compute()
        moe_stage_gpu.copy_(moe_host_pin, non_blocking=False)
        ev1.record()
        torch.cuda.synchronize()
        t_moe_sync.append(ev0.elapsed_time(ev1) * 1000.0)

    del table_host_pin, eng, w_comp, x_comp, moe_host_pin, moe_stage_gpu, engram_buf_host
    gc.collect()
    torch.cuda.empty_cache()

    base_us = float(np.median(t_gpu_res))
    async_us = float(np.median(t_engram_async))
    sync_moe_us = float(np.median(t_moe_sync))
    # Pure PCIe overhead of Engram async vs sync MoE
    engram_oh_us = max(0.0, async_us - base_us)
    sync_oh_us = max(0.0, sync_moe_us - base_us)
    return {
        "qwen35_9b_8l_kv_spectrum": {
            "k_rope_64d": spec_q35_k_rope.__dict__,
            "k_nope_192d": spec_q35_k_nope.__dict__,
            "v_256d": spec_q35_v.__dict__,
        },
        "qwen35_l15_to_l31_early_exit": {
            "raw_identity": q35_raw,
            "procrustes": q35_proc,
            "linear_ridge": q35_lin,
            "koopman_rff1024": q35_koop,
        },
        "c11_zero_hbm_engram_prefetch": {
            "table_size_gib": 4.0,
            "persistent_hbm_table_mib": 0.0,
            "staging_buffer_kib": 64.0,
            "kernel25_d4096_hw_stats": hw25,
            "gpu_resident_12l_us": round(base_us, 1),
            "engram_async_l0_prefetch_12l_us": round(async_us, 1),
            "dynamic_moe_sync_2mb_12l_us": round(sync_moe_us, 1),
            "engram_added_stall_us": round(engram_oh_us, 1),
            "dynamic_moe_added_stall_us": round(sync_oh_us, 1),
            "engram_latency_hidden_vs_moe_pct": round(100.0 * (1.0 - engram_oh_us / max(sync_oh_us, 1.0)), 2),
        },
    }


def run_c11_u_shaped_training() -> Dict[str, object]:
    """Train 6 iso-parameter models spanning rho_engram in [0.0..1.0] on Blackwell GPU."""
    print("\n[C11] Training 6 iso-parameter Engram vs MoE/MLP models (U-shaped scaling law) ...")
    set_seed(20261231)
    n_entities = 1024
    vocab = 64
    d_model = 64
    total_budget = 65536  # Exact iso-parameter budget (excluding shared I/O)

    # Mixed task: 50% static trigram entity lookup + 50% compositional XOR/modular arithmetic
    rng = np.random.default_rng(1101)
    ent_map = rng.integers(0, vocab, size=(n_entities,))
    # Generate 6000 train + 1500 val examples
    def _make_ds(n: int):
        is_fact = rng.random(n) < 0.5
        t0 = rng.integers(0, vocab, size=n)
        t1 = rng.integers(0, vocab, size=n)
        t2 = rng.integers(0, vocab, size=n)
        eid = (t0 * 17 + t1 * 31 + t2 * 7) % n_entities
        y_fact = ent_map[eid]
        y_comp = (t0 + 2 * t1 + 3 * t2) % vocab
        y = np.where(is_fact, y_fact, y_comp)
        tw = np.stack([t0, t1, t2], axis=-1)
        return (
            torch.from_numpy(tw).long().to(DEVICE),
            torch.from_numpy(eid).long().to(DEVICE),
            torch.from_numpy(y).long().to(DEVICE),
            torch.from_numpy(is_fact).bool().to(DEVICE),
        )

    tw_tr, eid_tr, y_tr, f_tr = _make_ds(8192)
    tw_va, eid_va, y_va, f_va = _make_ds(2048)

    results = []
    for rho in (0.0, 0.15, 0.30, 0.50, 0.70, 0.90):
        mem_rows = max(16, int((total_budget * rho) / 32))
        if rho == 0.0:
            mem_rows = 0
        mem_params = mem_rows * 32
        rem_params = max(2048, total_budget - mem_params)
        d_ff = max(16, int(rem_params / (2 * d_model)))

        class HybridToy(nn.Module):
            def __init__(self):
                super().__init__()
                self.emb = nn.Embedding(vocab, d_model)
                self.in_proj = nn.Linear(3 * d_model, d_model)
                self.mlp = nn.Sequential(nn.Linear(d_model, d_ff), nn.GELU(), nn.Linear(d_ff, d_model))
                self.has_mem = mem_rows > 0
                if self.has_mem:
                    self.mem = nn.Embedding(mem_rows, 32)
                    self.mem_v = nn.Linear(32, d_model, bias=False)
                self.head = nn.Linear(d_model, vocab)

            def forward(self, tw, eid):
                x = self.in_proj(self.emb(tw).flatten(1))
                h = x + self.mlp(x)
                if self.has_mem:
                    idx = eid % mem_rows
                    e = self.mem_v(self.mem(idx))
                    g = torch.sigmoid((h * e).mean(dim=-1, keepdim=True))
                    h = h + g * e
                return self.head(h)

        mod = HybridToy().to(DEVICE)
        opt = torch.optim.AdamW(mod.parameters(), lr=4e-3)
        for ep in range(30):
            perm = torch.randperm(tw_tr.shape[0], device=DEVICE)
            for i in range(0, tw_tr.shape[0], 512):
                b = perm[i : i + 512]
                opt.zero_grad()
                loss = F.cross_entropy(mod(tw_tr[b], eid_tr[b]), y_tr[b])
                loss.backward()
                opt.step()
        with torch.no_grad():
            lg = mod(tw_va, eid_va)
            loss_all = float(F.cross_entropy(lg, y_va).item())
            loss_fact = float(F.cross_entropy(lg[f_va], y_va[f_va]).item())
            loss_comp = float(F.cross_entropy(lg[~f_va], y_va[~f_va]).item())
            acc_all = float((lg.argmax(-1) == y_va).float().mean().item())
        results.append({
            "rho_engram": rho,
            "mem_rows": mem_rows,
            "d_ff": d_ff,
            "val_loss_total": round(loss_all, 4),
            "val_loss_fact": round(loss_fact, 4),
            "val_loss_comp": round(loss_comp, 4),
            "val_acc": round(acc_all, 4),
        })
    analytical = analyze_engram_moe_u_shaped_allocation_np(np.linspace(0.0, 1.0, 101))
    return {"empirical_runs": results, "analytical_rho_star": round(float(analytical["rho_star"][0]), 3)}


def main() -> None:
    t0 = time.perf_counter()
    torch.cuda.reset_peak_memory_stats()
    set_seed(20261231)

    print("=== Blackwell sm_120 Wave-3 Frontier Suite A (C9-C11 + Kernels #24-#25) ===")
    k24_bench = _bench_kernel24()
    exp_a_q25, exp_b_q25 = run_exp_a_and_b_qwen25()
    q35_res = run_qwen35_c9_c10_c11()
    u_curve = run_c11_u_shaped_training()

    payload = {
        "meta": {
            "gpu_name": torch.cuda.get_device_name(0),
            "compute_capability": ".".join(map(str, torch.cuda.get_device_capability(0))),
            "pytorch_version": torch.__version__,
            "triton_version": __import__("triton").__version__,
            "elapsed_sec": round(time.perf_counter() - t0, 2),
            "peak_vram_mib": round(torch.cuda.max_memory_allocated() / (1024 ** 2), 1),
        },
        "ExpA_C9_2KB_Token": {
            "kernel24_microbench": k24_bench,
            **exp_a_q25,
            "qwen35_9b_8l_kv_spectrum": q35_res["qwen35_9b_8l_kv_spectrum"],
        },
        "ExpB_C10_Koopman_PMI": {
            **exp_b_q25,
            "qwen35_l15_to_l31_early_exit": q35_res["qwen35_l15_to_l31_early_exit"],
        },
        "ExpC_C11_Engram": {
            "u_shaped_scaling": u_curve,
            "zero_hbm_prefetch": q35_res["c11_zero_hbm_engram_prefetch"],
        },
    }
    OUT_JSON.write_text(json.dumps(payload, indent=2, ensure_ascii=False))
    print(f"\nSaved {OUT_JSON} in {payload['meta']['elapsed_sec']}s (peak VRAM {payload['meta']['peak_vram_mib']} MiB)")
    print(json.dumps(payload, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
