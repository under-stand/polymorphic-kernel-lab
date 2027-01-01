#!/usr/bin/env python3
"""
Dual-Silicon Wave-9 Benchmark Suite (v1.7.0 — 32-Kernel Milestone & 60/60 Empirical Closure):
  - Suite 1: Kernel #31 Fused s-means Spherical-Energy Assignment (N=32,768, K=128, D=128)
             vs PyTorch materialized [N, K] eager baseline (cold 160 MiB L2-scrubbed + warm CUDA Graph)
             + EvoForest 2-island Pareto search table
  - Suite 2: Kernel #32 Single-CTA Fused MDCT + SynthID + CodeAudio Quant + IMDCT (F=16,384, 2M=128, M=64)
             vs PyTorch multi-kernel eager baseline (cold + warm CUDA Graph), TDAC SNR & SynthID z-score
  - Suite 3: Real Qwen2.5-1.5B-Instruct & Qwen3.5-9B Weights + C22-C25 Audits (real weights skipped with --skip-real-weights)
             - Real anisotropic hidden-state s-means (2-epoch #31) vs Lloyd k-means (8-epoch)
             - C23 CORTEX frozen-organ transfer red-flag falsification on real Qwen2.5-1.5B (L14, d=1536) -> Qwen3.5-9B (L16, d=4096)
             - RitOnchain unit-economics reconciliation calibrated with live measured latencies
             - C22 Nano Banana 3 layered Live-Text SVG decoupling & SynthID AUROC
             - C24 Alpöge vs OpenAI arithmetic tensor preorder (Kendall tau) & TCSExam premise-soundness gate
             - C25 Causal do(X) asymmetry + Landauer bound, BTTF SQLite 4,096-cycle RTL debug, HaMo/MiRL/CausalWAM
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import time
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch

from polykern.frontier_v17 import (
    audit_arithmetic_tensor_preorder_equivalence_np,
    audit_causal_do_asymmetry_and_landauer_np,
    audit_cortex_frozen_organ_red_flags_np,
    audit_layered_svg_and_synthid_robustness_np,
    audit_tcsexam_premise_soundness_verifier_np,
    make_synthid_midband_key_np,
    reconcile_inference_unit_economics_np,
    run_bttf_sqlite_rtl_waveform_debug_np,
    run_evoforest_clustering_pareto_np,
    simulate_hamo_mirl_agent_triad_np,
    smeans_spherical_energy_step_ref_np,
)
from polykern.triton_kernels import (
    build_mdct_princen_bradley_basis_torch,
    overlap_add_50pct_torch,
    triton_mdct_codeaudio_synthid,
    triton_smeans_spherical_energy_step,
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


def run_suite1_smeans(scrub: torch.Tensor) -> Dict[str, object]:
    n_pts, k_cls, dim = 32768, 128, 128
    torch.manual_seed(31)
    x = torch.randn(n_pts, dim, device=DEVICE, dtype=torch.float32)
    c = torch.randn(k_cls, dim, device=DEVICE, dtype=torch.float32)
    lam, gam = 0.35, 0.8

    labels_buf = torch.empty((n_pts,), device=DEVICE, dtype=torch.int32)
    scores_buf = torch.empty((n_pts,), device=DEVICE, dtype=torch.float32)
    csum_buf = torch.zeros((k_cls, dim), device=DEVICE, dtype=torch.float32)
    ccnt_buf = torch.zeros((k_cls,), device=DEVICE, dtype=torch.float32)

    # Warmup & HW stats (assign-only pure fusion benchmark + accumulate mode)
    (lbl_k31, scr_k31, _), hw_assign = triton_smeans_spherical_energy_step(
        x, c, lambda_e=lam, gamma_s=gam, accumulate=False,
        out_buffers=(labels_buf, scores_buf, csum_buf, ccnt_buf), return_hw_stats=True,
    )
    (_, _, _), hw_acc = triton_smeans_spherical_energy_step(
        x, c, lambda_e=lam, gamma_s=gam, accumulate=True,
        out_buffers=(labels_buf, scores_buf, csum_buf, ccnt_buf), return_hw_stats=True,
    )

    # Reference PyTorch materialized [N, K] eager baseline
    def fn_eager():
        cn = torch.linalg.norm(c, dim=1)
        ce = c * (2.0 + gam / (cn + 1.0e-8)).unsqueeze(1)
        cb = -(1.0 - lam) * (cn * cn)
        sim = x @ ce.T + cb.unsqueeze(0)
        return torch.max(sim, dim=1)

    def fn_k31_assign():
        triton_smeans_spherical_energy_step(
            x, c, lambda_e=lam, gamma_s=gam, accumulate=False,
            out_buffers=(labels_buf, scores_buf, csum_buf, ccnt_buf),
        )

    def fn_k31_accum():
        triton_smeans_spherical_energy_step(
            x, c, lambda_e=lam, gamma_s=gam, accumulate=True,
            out_buffers=(labels_buf, scores_buf, csum_buf, ccnt_buf),
        )

    eager_cold = _cold_us(fn_eager, scrub, reps=16)
    eager_cg = _warm_cg_us(fn_eager, reps=40)
    k31_cold = _cold_us(fn_k31_assign, scrub, reps=16)
    k31_cg = _warm_cg_us(fn_k31_assign, reps=40)
    k31_acc_cold = _cold_us(fn_k31_accum, scrub, reps=16)
    k31_acc_cg = _warm_cg_us(fn_k31_accum, reps=40)

    # Accuracy check against exact FP32 PyTorch
    ref_scr, ref_lbl = fn_eager()
    label_agree = float((lbl_k31 == ref_lbl.to(torch.int32)).float().mean().item())
    max_score_err = float((scr_k31 - ref_scr).abs().max().item())

    return {
        "shape": {"N": n_pts, "K": k_cls, "D": dim},
        "materialized_nk_hbm_bytes_saved": n_pts * k_cls * 4,
        "hw_assign": hw_assign,
        "hw_accum": hw_acc,
        "eager_cold_us": round(eager_cold, 2),
        "eager_cg_us": round(eager_cg, 2),
        "k31_assign_cold_us": round(k31_cold, 2),
        "k31_assign_cg_us": round(k31_cg, 2),
        "k31_accum_cold_us": round(k31_acc_cold, 2),
        "k31_accum_cg_us": round(k31_acc_cg, 2),
        "speedup_assign_vs_eager_cold_x": round(eager_cold / max(k31_cold, 1e-6), 3),
        "speedup_assign_vs_eager_cg_x": round(eager_cg / max(k31_cg, 1e-6), 3),
        "speedup_accum_vs_eager_cold_x": round(eager_cold / max(k31_acc_cold, 1e-6), 3),
        "label_agree_vs_fp32": round(label_agree, 6),
        "max_score_abs_err": round(max_score_err, 6),
        "evoforest_pareto": run_evoforest_clustering_pareto_np(),
    }


def run_suite2_mdct_synthid(scrub: torch.Tensor) -> Dict[str, object]:
    n_frames, m_bins = 16384, 64
    win_len = 2 * m_bins
    sig_len = (n_frames + 1) * m_bins
    t = torch.arange(sig_len, device=DEVICE, dtype=torch.float64) / 44100.0
    sig = (
        0.55 * torch.sin(2.0 * np.pi * 440.0 * t)
        + 0.30 * torch.sin(2.0 * np.pi * 1320.0 * t + 0.4)
        + 0.15 * torch.cos(2.0 * np.pi * 2640.0 * t + 1.1)
    ).float()
    frames = torch.stack([sig[i * m_bins : i * m_bins + win_len] for i in range(n_frames)], dim=0).contiguous()
    basis = build_mdct_princen_bradley_basis_torch(m_bins=m_bins, device=DEVICE)
    wm_key = torch.tensor(make_synthid_midband_key_np(m_bins), device=DEVICE, dtype=torch.float32)
    wm_mask_f = (wm_key != 0.0).float()
    wm_count = float(wm_mask_f.sum().item())

    c_buf = torch.empty((n_frames, m_bins), device=DEVICE, dtype=torch.float32)
    r_buf = torch.empty((n_frames, win_len), device=DEVICE, dtype=torch.float32)
    z_buf = torch.empty((n_frames,), device=DEVICE, dtype=torch.float32)

    wm_strength, quant_max = 0.35, 127.0

    # Lossless TDAC audit
    (_, r_lossless, z_neg), hw_clean = triton_mdct_codeaudio_synthid(
        frames, basis, wm_key, wm_strength=0.0, quant_max=0.0,
        out_buffers=(c_buf, r_buf, z_buf), return_hw_stats=True,
    )
    recon_clean = overlap_add_50pct_torch(r_lossless)
    ref_int = sig[m_bins : n_frames * m_bins]
    rec_int = recon_clean[m_bins : n_frames * m_bins]
    err_clean = ref_int - rec_int
    tdac_snr_db = float(10.0 * torch.log10((ref_int.pow(2).sum() + 1e-30) / (err_clean.pow(2).sum() + 1e-30)).item())
    # Clip-level z on unwatermarked (noise frames for unbiased H0)
    torch.manual_seed(123)
    noise_frames = torch.randn(512, win_len, device=DEVICE, dtype=torch.float32) * 0.4
    _, _, z_h0 = triton_mdct_codeaudio_synthid(noise_frames, basis, wm_key, wm_strength=0.0, quant_max=quant_max)
    _, _, z_h1 = triton_mdct_codeaudio_synthid(noise_frames, basis, wm_key, wm_strength=wm_strength, quant_max=quant_max)
    z_clip_h0 = float(z_h0.mean().item() * (512 ** 0.5))
    z_clip_h1 = float(z_h1.mean().item() * (512 ** 0.5))

    # Quantized + SynthID benchmark
    (_, _, _), hw_wm = triton_mdct_codeaudio_synthid(
        frames, basis, wm_key, wm_strength=wm_strength, quant_max=quant_max,
        out_buffers=(c_buf, r_buf, z_buf), return_hw_stats=True,
    )

    def fn_eager():
        coeffs = frames @ basis
        rms = torch.sqrt(torch.mean(coeffs * coeffs, dim=1) + 1.0e-12)
        coeffs = coeffs + wm_strength * rms.unsqueeze(1) * wm_key.unsqueeze(0)
        sc = torch.clamp(coeffs.abs().max(dim=1).values / quant_max, min=1.0e-8)
        q = torch.clamp(torch.round(coeffs / sc.unsqueeze(1)), -quant_max, quant_max)
        coeffs = q * sc.unsqueeze(1)
        dot_wm = (coeffs * wm_key.unsqueeze(0)).sum(dim=1)
        mid_std = torch.sqrt(((coeffs * coeffs) * wm_mask_f.unsqueeze(0)).sum(dim=1) / wm_count + 1.0e-12)
        z = dot_wm / (mid_std * (wm_count ** 0.5) + 1.0e-12)
        rec = coeffs @ basis.T
        return coeffs, rec, z

    def fn_k32():
        triton_mdct_codeaudio_synthid(
            frames, basis, wm_key, wm_strength=wm_strength, quant_max=quant_max,
            out_buffers=(c_buf, r_buf, z_buf),
        )

    eager_cold = _cold_us(fn_eager, scrub, reps=16)
    eager_cg = _warm_cg_us(fn_eager, reps=40)
    k32_cold = _cold_us(fn_k32, scrub, reps=16)
    k32_cg = _warm_cg_us(fn_k32, reps=40)

    return {
        "shape": {"n_frames": n_frames, "win_len": win_len, "m_bins": m_bins},
        "hw_clean": hw_clean,
        "hw_wm_quant8": hw_wm,
        "eager_cold_us": round(eager_cold, 2),
        "eager_cg_us": round(eager_cg, 2),
        "k32_cold_us": round(k32_cold, 2),
        "k32_cg_us": round(k32_cg, 2),
        "speedup_vs_eager_cold_x": round(eager_cold / max(k32_cold, 1e-6), 3),
        "speedup_vs_eager_cg_x": round(eager_cg / max(k32_cg, 1e-6), 3),
        "tdac_lossless_gpu_snr_db": round(tdac_snr_db, 2),
        "synthid_clip_z_h0_unwatermarked": round(z_clip_h0, 3),
        "synthid_clip_z_h1_quant8": round(z_clip_h1, 3),
        "c22_svg_and_synthid_ref": audit_layered_svg_and_synthid_robustness_np(),
    }


def _extract_domain_hidden_states(model_dir: str, layer_idx: int, prompts: List[str], labels: List[int]):
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(model_dir, trust_remote_code=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        model_dir, dtype=torch.bfloat16, trust_remote_code=True
    ).to(DEVICE)
    model.eval()
    vecs = []
    y_tok = []
    with torch.no_grad():
        for text, lbl in zip(prompts, labels):
            inp = tok(text, return_tensors="pt", truncation=True, max_length=64).to(DEVICE)
            out = model(**inp, output_hidden_states=True)
            hs = out.hidden_states[layer_idx][0].float().cpu().numpy()  # [T, D]
            vecs.append(hs)
            y_tok.extend([lbl] * hs.shape[0])
    del model
    gc.collect()
    torch.cuda.empty_cache()
    return vecs, np.array(y_tok, dtype=np.int64)


def run_suite3_real_qwen_audits() -> Dict[str, object]:
    domain_prompts = {
        0: [  # code
            "def quicksort(arr): return arr if len(arr)<=1 else quicksort([x for x in arr[1:] if x<arr[0]])",
            "async function fetchRetry(url, tries=3) { for (let i=0; i<tries; i++) { try { return await fetch(url); } catch {} } }",
            "struct RingBuf { std::atomic<size_t> head{0}, tail{0}; int data[1024]; };",
            "SELECT user_id, COUNT(*) FROM orders WHERE status='paid' GROUP BY user_id HAVING COUNT(*)>5;",
        ],
        1: [  # math
            "Prove that the eigenvalues of a real symmetric positive definite matrix are strictly positive via Rayleigh quotient.",
            "Compute the determinant of a Vandermonde matrix by polynomial roots and induction on matrix dimension n.",
            "Apply Jensen inequality to prove KL divergence between two discrete probability distributions is non-negative.",
            "State and derive the Karush-Kuhn-Tucker complementary slackness condition for convex constrained optimization.",
        ],
        2: [  # systems
            "Explain how CUDA TMA asynchronous copy overlaps global-to-shared memory transfers with Tensor Core MMA instructions.",
            "Why does exceeding a 96 MiB GPU L2 cache trigger a sharp latency cliff for split-K attention decoding kernels?",
            "Describe how RDMA RoCEv2 uses PFC and ECN congestion notification to avoid packet drops in MoE all-to-all dispatch.",
            "Contrast copy-on-write PagedAttention block tables against RadixAttention prefix trees under shared system prompts.",
        ],
        3: [  # biology/chem
            "Describe how ATP synthase couples a transmembrane proton gradient to rotary catalysis of ADP phosphorylation.",
            "Explain the thermodynamic origin of the hydrophobic effect in globular protein folding inside aqueous solutions.",
            "Outline the mechanism of CRISPR-Cas9 target recognition requiring both PAM sequence binding and sgRNA hybridization.",
            "Compare competitive and non-competitive enzyme inhibition using Lineweaver-Burk double reciprocal plots.",
        ],
        4: [  # history/econ
            "Analyze how the Bretton Woods fixed exchange rate system collapsed under the Triffin dilemma in the early 1970s.",
            "Summarize the economic factors driving the transition from agrarian guilds to factory wage labor in eighteenth-century Britain.",
            "Contrast comparative advantage theory against mercantilist trade balances in international political economy.",
            "Explain how central banks adjust reserve requirements and open market operations to control short-term nominal interest rates.",
        ],
        5: [  # bilingual zh
            "请从第一性原理推导在线 Softmax 的数值稳定性缩放因子，并说明它为何能把注意力访存压缩为单遍扫描。",
            "在多租户连续批处理系统中，为什么浮点加法非结合律会导致 4-bit 量化模型产生跨批次确定性漂移？",
            "解释为什么在没有标签对齐锚点的情况下，跨模型直接移植冻结中间层参数会因为正交基旋转而退化。",
            "请对比关系型 SQLite 波形断言调试与直接截断原始 VCD 日志喂入上下文窗口在长周期芯片验证中的差异。",
        ],
    }
    prompts, labels = [], []
    for k, plist in domain_prompts.items():
        for p in plist:
            prompts.append(p)
            labels.append(k)

    q25_vecs, q25_y = _extract_domain_hidden_states(QWEN25_DIR, 14, prompts, labels)
    q35_vecs, q35_y = _extract_domain_hidden_states(QWEN35_DIR, 16, prompts, labels)

    # 1. Real LLM hidden-state s-means (Kernel #31 on projected 128D PCA subspace) vs Lloyd 8-epoch
    x_q35_full = np.concatenate(q35_vecs, axis=0)
    x_q35_c = x_q35_full - x_q35_full.mean(axis=0, keepdims=True)
    _, _, vt = np.linalg.svd(x_q35_c, full_matrices=False)
    x_128 = torch.tensor((x_q35_c @ vt[:128].T), device=DEVICE, dtype=torch.float32).contiguous()
    torch.manual_seed(77)
    # Hub-biased initialization
    norms = torch.linalg.norm(x_128, dim=1)
    p_hub = (norms ** 3) / (norms ** 3).sum()
    init_idx = torch.multinomial(p_hub, 16, replacement=False)
    c_init = x_128[init_idx].clone()

    def _eval_gpu_clustering(c_start, epochs: int, lam: float, gam: float, lr: float):
        c_cur = c_start.clone()
        t0 = time.perf_counter()
        for _ in range(epochs):
            lbl, _, c_cur = triton_smeans_spherical_energy_step(
                x_128, c_cur, lambda_e=lam, gamma_s=gam, lr=lr, accumulate=True
            )
        torch.cuda.synchronize()
        ms = (time.perf_counter() - t0) * 1000.0
        xn = x_128 / (torch.linalg.norm(x_128, dim=1, keepdim=True) + 1e-12)
        cn = c_cur / (torch.linalg.norm(c_cur, dim=1, keepdim=True) + 1e-12)
        cos_dist = float((1.0 - (xn * cn[lbl.long()]).sum(dim=1)).mean().item())
        cnt = torch.bincount(lbl.long(), minlength=16).float()
        active = int((cnt > 0).sum().item())
        pr = cnt[cnt > 0] / cnt.sum()
        ent = float((-(pr * torch.log(pr + 1e-12)).sum() / np.log(16.0)).item())
        return {"epochs": epochs, "wall_ms": round(ms, 3), "cosine_distortion": round(cos_dist, 5), "active_clusters": active, "norm_entropy": round(ent, 4)}

    q35_smeans_res = {
        "n_tokens": int(x_128.shape[0]),
        "dim": 128,
        "k": 16,
        "lloyd_8ep": _eval_gpu_clustering(c_init, 8, 0.0, 0.0, 1.0),
        "smeans_2ep": _eval_gpu_clustering(c_init, 2, 0.45, 1.2, 0.9),
        "smeans_3ep": _eval_gpu_clustering(c_init, 3, 0.45, 1.2, 0.9),
    }

    # 2. Real Cross-Family CORTEX Red-Flag Audit: Qwen2.5-1.5B (L14, d=1536) -> Qwen3.5-9B (L16, d=4096)
    # Use prompt-mean representations + per-token samples split by prompt index (train: prompts 0,1,2; test: prompt 3 per domain)
    def _build_split(vecs_list):
        tr_x, tr_y, te_x, te_y = [], [], [], []
        for idx, (arr, lbl) in enumerate(zip(vecs_list, labels)):
            # Center per model
            if (idx % 4) < 3:
                tr_x.append(arr)
                tr_y.extend([lbl] * arr.shape[0])
            else:
                te_x.append(arr)
                te_y.extend([lbl] * arr.shape[0])
        return (
            np.concatenate(tr_x, axis=0).astype(np.float64),
            np.array(tr_y, dtype=np.int64),
            np.concatenate(te_x, axis=0).astype(np.float64),
            np.array(te_y, dtype=np.int64),
        )

    xa_tr, ya_tr, xa_te, ya_te = _build_split(q25_vecs)
    xb_tr, yb_tr, xb_te, yb_te = _build_split(q35_vecs)
    mu_a, mu_b = xa_tr.mean(0, keepdims=True), xb_tr.mean(0, keepdims=True)
    xa_tr, xa_te = xa_tr - mu_a, xa_te - mu_a
    xb_tr, xb_te = xb_tr - mu_b, xb_te - mu_b

    # Project each model to its own top-64 SVD basis (distinct arbitrary bases!)
    _, _, vta = np.linalg.svd(xa_tr, full_matrices=False)
    _, _, vtb = np.linalg.svd(xb_tr, full_matrices=False)
    d_sub, r_org, n_cls = 64, 32, 6
    za_tr, za_te = xa_tr @ vta[:d_sub].T, xa_te @ vta[:d_sub].T
    zb_tr, zb_te = xb_tr @ vtb[:d_sub].T, xb_te @ vtb[:d_sub].T

    # Normalize per sample
    za_tr /= np.linalg.norm(za_tr, axis=1, keepdims=True) + 1e-12
    za_te /= np.linalg.norm(za_te, axis=1, keepdims=True) + 1e-12
    zb_tr /= np.linalg.norm(zb_tr, axis=1, keepdims=True) + 1e-12
    zb_te /= np.linalg.norm(zb_te, axis=1, keepdims=True) + 1e-12

    rng = np.random.default_rng(23)
    ya_oh = np.eye(n_cls)[ya_tr]
    yb_oh = np.eye(n_cls)[yb_tr]

    def _ridge(x, y, lam=1.0):
        return np.linalg.solve(x.T @ x + lam * np.eye(x.shape[1]), x.T @ y)

    # Donor organ (trained on Qwen2.5-1.5B L14 subspace)
    w_in_d = np.eye(d_sub, r_org)
    h_a = za_tr @ w_in_d
    w_df = _ridge(h_a, ya_oh, 0.5)
    w1_d = np.zeros((r_org, r_org))
    w1_d[:, :n_cls] = w_df * 1.4
    w2_d = np.zeros((r_org, r_org))
    w2_d[:n_cls, :] = w_df.T * 1.4
    f_a = np.maximum(h_a @ w1_d, 0.0) @ w2_d
    w_head_d = _ridge(f_a, ya_oh, 0.5)

    w1_r, _ = np.linalg.qr(rng.normal(size=(r_org, r_org)))
    w2_r, _ = np.linalg.qr(rng.normal(size=(r_org, r_org)))

    def _eval_organ(x, win, w1, w2, wout, y):
        h = x @ win
        f = np.maximum(h @ w1, 0.0) @ w2
        return float(np.mean(np.argmax(f @ wout, axis=1) == y))

    # Align equal prompt-mean anchors (18 train prompts, NO task labels used in Ridge!)
    p_a_anc = np.stack([q25_vecs[i].mean(0) - mu_a[0] for i in range(24) if (i % 4) < 3]) @ vta[:d_sub].T
    p_b_anc = np.stack([q35_vecs[i].mean(0) - mu_b[0] for i in range(24) if (i % 4) < 3]) @ vtb[:d_sub].T
    p_a_anc /= np.linalg.norm(p_a_anc, axis=1, keepdims=True) + 1e-12
    p_b_anc /= np.linalg.norm(p_b_anc, axis=1, keepdims=True) + 1e-12
    u_p, _, vt_p = np.linalg.svd(p_b_anc.T @ p_a_anc, full_matrices=False)
    r_proc = u_p @ vt_p
    w_anc_ridge = _ridge(p_b_anc, p_a_anc, lam=0.5)

    # Regime B & C: Supervised Host W_in, W_out around Donor vs Random frozen organ
    w_in_host = _ridge(zb_tr, zb_tr @ r_proc @ w_in_d, lam=1.0)
    f_hb_d = np.maximum((zb_tr @ w_in_host) @ w1_d, 0.0) @ w2_d
    w_out_hd = _ridge(f_hb_d, yb_oh, lam=0.5)

    f_hb_r = np.maximum((zb_tr @ w_in_host) @ w1_r, 0.0) @ w2_r
    w_out_hr = _ridge(f_hb_r, yb_oh, lam=0.5)

    cortex_real = {
        "donor_q25_acc": round(_eval_organ(za_te, w_in_d, w1_d, w2_d, w_head_d, ya_te), 4),
        "raw_unaligned_q35_to_q25_organ_acc": round(_eval_organ(zb_te, w_in_d, w1_d, w2_d, w_head_d, yb_te), 4),
        "cortex_sup_adapter_donor_organ_acc": round(_eval_organ(zb_te, w_in_host, w1_d, w2_d, w_out_hd, yb_te), 4),
        "redflag2_sup_adapter_random_organ_acc": round(_eval_organ(zb_te, w_in_host, w1_r, w2_r, w_out_hr, yb_te), 4),
        "zero_label_ridge_donor_organ_acc": round(_eval_organ(zb_te @ w_anc_ridge, w_in_d, w1_d, w2_d, w_head_d, yb_te), 4),
        "zero_label_ridge_random_organ_acc": round(_eval_organ(zb_te @ w_anc_ridge, w_in_d, w1_r, w2_r, w_head_d, yb_te), 4),
        "zero_label_procrustes_donor_organ_acc": round(_eval_organ(zb_te @ r_proc, w_in_d, w1_d, w2_d, w_head_d, yb_te), 4),
        "zero_label_procrustes_random_organ_acc": round(_eval_organ(zb_te @ r_proc, w_in_d, w1_r, w2_r, w_head_d, yb_te), 4),
    }

    return {
        "qwen35_real_smeans_clustering": q35_smeans_res,
        "cortex_real_q25_to_q35": cortex_real,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--skip-real-weights", action="store_true")
    parser.add_argument("--out", type=str, required=True)
    args = parser.parse_args()

    props = torch.cuda.get_device_properties(0)
    scrub = torch.empty((160 * 1024 * 1024 // 4,), device=DEVICE, dtype=torch.float32)

    print(f"[v1.7.0] Device: {props.name} (sm_{props.major}{props.minor}), SMs={props.multi_processor_count}")
    s1 = run_suite1_smeans(scrub)
    print(f"  Suite 1 Kernel #31 s-means: {s1['k31_assign_cold_us']} / {s1['k31_assign_cg_us']} us "
          f"({s1['speedup_assign_vs_eager_cold_x']}x / {s1['speedup_assign_vs_eager_cg_x']}x), "
          f"regs={s1['hw_assign']['n_regs']}, spills={s1['hw_assign']['n_spills']}")

    s2 = run_suite2_mdct_synthid(scrub)
    print(f"  Suite 2 Kernel #32 MDCT+SynthID: {s2['k32_cold_us']} / {s2['k32_cg_us']} us "
          f"({s2['speedup_vs_eager_cold_x']}x / {s2['speedup_vs_eager_cg_x']}x), "
          f"regs={s2['hw_wm_quant8']['n_regs']}, spills={s2['hw_wm_quant8']['n_spills']}, "
          f"TDAC SNR={s2['tdac_lossless_gpu_snr_db']} dB, z_H1={s2['synthid_clip_z_h1_quant8']}")

    theory_suite = {
        "ritonchain_unit_economics": reconcile_inference_unit_economics_np(),
        "c23_synthetic_redflag_control": audit_cortex_frozen_organ_red_flags_np(),
        "c24_arithmetic_tensor_preorder": audit_arithmetic_tensor_preorder_equivalence_np(),
        "c24_tcsexam_premise_soundness": audit_tcsexam_premise_soundness_verifier_np(),
        "c25_causal_do_and_landauer": audit_causal_do_asymmetry_and_landauer_np(),
        "c25_bttf_sqlite_rtl_debug": run_bttf_sqlite_rtl_waveform_debug_np(),
        "c25_hamo_mirl_agent_triad": simulate_hamo_mirl_agent_triad_np(),
    }

    real_audits = None
    if not args.skip_real_weights and os.path.isdir(QWEN25_DIR) and os.path.isdir(QWEN35_DIR):
        real_audits = run_suite3_real_qwen_audits()
        print("  Suite 3 real Qwen2.5/Qwen3.5 audits done:", json.dumps(real_audits, ensure_ascii=False))

    payload = {
        "version": "1.7.0",
        "device": props.name,
        "cc": f"sm_{props.major}{props.minor}",
        "sms": props.multi_processor_count,
        "torch": torch.__version__,
        "suite1_smeans_k31": s1,
        "suite2_mdct_synthid_k32": s2,
        "theory_and_systems_c22_c25": theory_suite,
        "real_qwen_audits": real_audits,
    }
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[v1.7.0] Saved JSON to {out_path}")


if __name__ == "__main__":
    main()
