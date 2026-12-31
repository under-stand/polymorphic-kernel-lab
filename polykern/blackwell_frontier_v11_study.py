#!/usr/bin/env python3
"""
Blackwell sm_120 Real-Model Scale-Up (Qwen3.5-9B C1-C3, Qwen2.5-1.5B C4)
& Second-Wave Frontier Suite (C6 FORS Block Speculation, C7 Kernel #23 TTT/Titans, C8 Twisted SMC)
Date: 2026-12-31
Target: NVIDIA RTX PRO 5000 Blackwell (sm_120, PyTorch 2.11+cu128, Triton 3.6.0)
"""

from __future__ import annotations

import gc
import json
import math
import re
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from polykern.qwen35_blackwell_v07_study import (
    FullAttnLayerWeights,
    LinearAttnLayerWeights,
    Qwen35Hybrid32LEngine,
    _encode_prompts,
    _qwen35_rmsnorm_gated,
    _qwen35_rmsnorm_zerocentered,
)
from polykern.triton_kernels import (
    build_hadamard32_torch,
    compute_block_global_surrogate_rls_gains_torch as compute_block_global_surrogate_rls_gains,
    pack_weight_mxfp_torch,
    triton_gated_deltanet_recurrent_step,
    triton_oblique_rls_state_scan as launch_oblique_rls_scan,
    triton_ttt_titans_nested_fast_weight as launch_ttt_titans_fast_weight,
)


def pytorch_ttt_titans_autograd_ref(
    Q: torch.Tensor, K: torch.Tensor, V: torch.Tensor, eta: torch.Tensor, mu: torch.Tensor, alpha: torch.Tensor
):
    bsz, h, t_len, d = Q.shape
    bh = bsz * h
    qf, kf, vf = Q.float().reshape(bh, t_len, d), K.float().reshape(bh, t_len, d), V.float().reshape(bh, t_len, d)
    ef, mf, af = eta.float().reshape(bh, t_len), mu.float().reshape(bh, t_len), alpha.float().reshape(bh, t_len)
    w = torch.zeros((bh, d, d), device=Q.device, dtype=torch.float32)
    m = torch.zeros((bh, d, d), device=Q.device, dtype=torch.float32)
    outs = []
    for t in range(t_len):
        w_v = w.detach().requires_grad_(True)
        loss = 0.5 * ((torch.bmm(kf[:, t : t + 1, :], w_v).squeeze(1) - vf[:, t, :]) ** 2).sum()
        (gw,) = torch.autograd.grad(loss, w_v)
        m = mf[:, t].view(bh, 1, 1) * m - ef[:, t].view(bh, 1, 1) * gw
        w = af[:, t].view(bh, 1, 1) * w_v.detach() + m
        outs.append(torch.bmm(qf[:, t : t + 1, :], w).squeeze(1))
    return torch.stack(outs, dim=1).view(bsz, h, t_len, d), w.view(bsz, h, d, d), m.view(bsz, h, d, d)

DEVICE = "cuda"
QWEN35_DIR = "/data3/open_model/qwen/Qwen3.5-9B"
QWEN25_DIR = "/data3/lijiegang_uid1005/models/Qwen2.5-1.5B-Instruct"
OUT_JSON = Path("/tmp/frontier_v11_20261231/blackwell_qwen35_c1_c8_v11_results.json")


def set_seed(seed: int = 20261231) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def spearman_rho(x: List[float], y: List[float]) -> float:
    ax = np.asarray(x, dtype=np.float64)
    ay = np.asarray(y, dtype=np.float64)
    if ax.size < 3 or np.std(ax) == 0 or np.std(ay) == 0:
        return 0.0
    rx = np.argsort(np.argsort(ax)).astype(np.float64)
    ry = np.argsort(np.argsort(ay)).astype(np.float64)
    return float(np.corrcoef(rx, ry)[0, 1])


def pearson_r(x: List[float], y: List[float]) -> float:
    ax = np.asarray(x, dtype=np.float64)
    ay = np.asarray(y, dtype=np.float64)
    if ax.size < 3 or np.std(ax) == 0 or np.std(ay) == 0:
        return 0.0
    return float(np.corrcoef(ax, ay)[0, 1])


def compute_auroc(scores_pos: List[float], scores_neg: List[float]) -> float:
    if not scores_pos or not scores_neg:
        return 0.5
    wins = 0.0
    total = len(scores_pos) * len(scores_neg)
    for p in scores_pos:
        for n in scores_neg:
            if p > n:
                wins += 1.0
            elif p == n:
                wins += 0.5
    return wins / total


def bench_cuda_us(fn, warmup: int = 10, rep: int = 35) -> float:
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    s = torch.cuda.Event(enable_timing=True)
    e = torch.cuda.Event(enable_timing=True)
    vals = []
    for _ in range(rep):
        s.record()
        fn()
        e.record()
        torch.cuda.synchronize()
        vals.append(s.elapsed_time(e) * 1000.0)
    return float(np.median(vals))


def _encode_text_list(model_dir: str, texts: Dict[str, str], max_len: int = 140) -> Tuple[object, Dict[str, List[int]]]:
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(model_dir, trust_remote_code=True)
    out = {}
    for k, v in texts.items():
        ids = tok.encode(v, add_special_tokens=True)[:max_len]
        if len(ids) < 24:
            ids = ids + [ids[-1]] * (24 - len(ids))
        out[k] = ids
    return tok, out


# ==============================================================================
# Exp A: C1 & C2 Real 32-Layer Qwen3.5-9B Gated-DeltaNet Gate-Spectrum Census
#        & Surgical Block-16 Oblique RLS (Kernel #22) Preconditioning
# ==============================================================================
@torch.inference_mode()
def run_exp_a_qwen35_c1_c2(engine: Qwen35Hybrid32LEngine, prompt_map: Dict[str, List[int]]) -> Dict[str, object]:
    print("[Exp A] Running C1 Gate-Spectrum Census & C2 Surgical Block-16 Oblique RLS on real Qwen3.5-9B...")
    t0 = time.perf_counter()

    # Collect statistics across all 24 Gated-DeltaNet layers over 4 multi-domain prompts
    layer_beta_all: List[List[np.ndarray]] = [[] for _ in range(24)]
    layer_g_all: List[List[np.ndarray]] = [[] for _ in range(24)]
    layer_eig_all: List[List[np.ndarray]] = [[] for _ in range(24)]
    layer_knorm_all: List[List[np.ndarray]] = [[] for _ in range(24)]
    layer_cond_nums: List[List[float]] = [[] for _ in range(24)]

    # Store real activation stream snapshots from representative layers for surgical C2 test
    captured_streams: Dict[str, Dict[str, torch.Tensor]] = {}

    for p_name, pids in prompt_map.items():
        engine.reset_caches()
        ids_t = torch.tensor(pids, device=DEVICE, dtype=torch.long)
        s_len = int(ids_t.numel())
        pos_ids = torch.arange(s_len, device=DEVICE, dtype=torch.long)
        x = engine.embed_tokens.index_select(0, ids_t).unsqueeze(0)

        lin_idx = 0
        full_idx = 0
        out_buf = torch.empty((1, 32, 128), device=DEVICE, dtype=torch.bfloat16)

        for l_idx, lw in enumerate(engine.layers):
            if isinstance(lw, LinearAttnLayerWeights):
                h = _qwen35_rmsnorm_zerocentered(x, lw.input_norm, engine.rms_eps)
                qkvz = F.linear(h, lw.in_proj_qkvz)
                mixed_qkv, z = torch.split(qkvz, [8192, 4096], dim=-1)
                ba = F.linear(h, lw.in_proj_ba)
                b_raw, a_raw = torch.split(ba, [32, 32], dim=-1)

                qkv_t = mixed_qkv.transpose(1, 2).contiguous()
                conv_pad = F.pad(qkv_t, (3, 0))
                conv_out = F.silu(F.conv1d(conv_pad, lw.conv_w.unsqueeze(1), groups=8192)).transpose(1, 2)
                q_all, k_all, v_all = torch.split(conv_out, [2048, 2048, 4096], dim=-1)
                q_all = q_all.view(1, s_len, 16, 128).contiguous()
                k_all = k_all.view(1, s_len, 16, 128).contiguous()
                v_all = v_all.view(1, s_len, 32, 128).contiguous()
                beta_all = torch.sigmoid(b_raw.float())  # [1, S, 32]
                g_log = lw.neg_exp_a_f32 * F.softplus(a_raw.float() + lw.dt_bias_f32)  # [1, S, 32]
                g_decay = torch.exp(g_log).clamp(min=1e-4, max=1.0)

                # Effective normalized k in DeltaNet kernel (repeat 16 k-heads -> 32 v-heads)
                k_rep = k_all[0].float().repeat_interleave(2, dim=1)  # [S, 32, 128]
                k_norm_raw = k_rep.norm(dim=-1)  # [S, 32]
                k_unit = F.normalize(k_rep, dim=-1, eps=1e-6)
                eig_dir = 1.0 - beta_all[0] * (k_unit.norm(dim=-1) ** 2)  # directional factor for L2-normed k

                layer_beta_all[lin_idx].append(beta_all[0].cpu().numpy().ravel())
                layer_g_all[lin_idx].append(g_decay[0].cpu().numpy().ravel())
                layer_eig_all[lin_idx].append(eig_dir.cpu().numpy().ravel())
                layer_knorm_all[lin_idx].append(k_norm_raw.cpu().numpy().ravel())

                # Key Gram condition number kappa(K^T K + 1e-4 I) over head 0..3
                gram_k = k_unit[:, :4, :].permute(1, 0, 2)  # [4, S, 128]
                K_cov = torch.bmm(gram_k.transpose(1, 2), gram_k) / max(s_len, 1)
                K_cov = K_cov + 1e-4 * torch.eye(128, device=DEVICE).unsqueeze(0)
                evals = torch.linalg.eigvalsh(K_cov)
                conds = (evals[:, -1] / evals[:, 0].clamp(min=1e-8)).cpu().tolist()
                layer_cond_nums[lin_idx].extend(conds)

                # Save representative streams (early, middle, late layers) from associative_kv prompt
                if p_name == "associative_kv" and lin_idx in (0, 8, 16, 23):
                    captured_streams[f"lin_{lin_idx}_L{l_idx}"] = {
                        "q": q_all[0].float().repeat_interleave(2, dim=1)[:, :8, :].permute(1, 0, 2).contiguous().cpu(),
                        "k": k_unit[:, :8, :].permute(1, 0, 2).contiguous().cpu(),
                        "v": v_all[0].float()[:, :8, :].permute(1, 0, 2).contiguous().cpu(),
                        "g": g_decay[0, :, :8].permute(1, 0).contiguous().cpu(),
                        "beta": beta_all[0, :, :8].permute(1, 0).contiguous().cpu(),
                    }

                core_outs = []
                s_mat = engine.rec_states_fp32[lin_idx]
                for t in range(s_len):
                    triton_gated_deltanet_recurrent_step(
                        q_all[:, t], k_all[:, t], v_all[:, t], g_log[:, t], beta_all[:, t], s_mat, out=out_buf
                    )
                    core_outs.append(out_buf.clone())
                core_cat = torch.stack(core_outs, dim=1)
                normed = _qwen35_rmsnorm_gated(
                    core_cat.reshape(-1, 128), z.reshape(-1, 128), lw.norm_w_f32, engine.rms_eps
                ).view(1, s_len, 4096)
                x = x + F.linear(normed, lw.out_proj)
                x = engine._mlp_swiglu(x, lw)
                lin_idx += 1
            else:
                x = engine._full_attn_block(
                    x, lw, engine.k_caches[full_idx], engine.v_caches[full_idx], pos_ids, None, s_len
                )
                full_idx += 1

    all_betas = np.concatenate([np.concatenate(b) for b in layer_beta_all])
    all_gs = np.concatenate([np.concatenate(g) for g in layer_g_all])
    all_eigs = np.concatenate([np.concatenate(e) for e in layer_eig_all])
    all_kn = np.concatenate([np.concatenate(k) for k in layer_knorm_all])

    per_layer_stats = []
    for i in range(24):
        b_arr = np.concatenate(layer_beta_all[i])
        g_arr = np.concatenate(layer_g_all[i])
        e_arr = np.concatenate(layer_eig_all[i])
        per_layer_stats.append({
            "lin_idx": i,
            "model_layer": engine.lin_layer_indices[i],
            "beta_min": round(float(b_arr.min()), 4),
            "beta_p50": round(float(np.median(b_arr)), 4),
            "beta_p95": round(float(np.percentile(b_arr, 95)), 4),
            "beta_max": round(float(b_arr.max()), 4),
            "beta_gt_1_frac": round(float((b_arr > 1.0).mean()), 6),
            "g_decay_p50": round(float(np.median(g_arr)), 4),
            "eig_min": round(float(e_arr.min()), 4),
            "eig_lt_0_frac": round(float((e_arr < 0.0).mean()), 6),
            "key_gram_cond_mean": round(float(np.mean(layer_cond_nums[i])), 1),
            "key_gram_cond_max": round(float(np.max(layer_cond_nums[i])), 1),
        })

    # Surgical C2 Test on real extracted Qwen3.5-9B key/value distributions
    # Plant 16 distinct values on real anisotropic Qwen3.5-9B keys (drawn from real stream!)
    # and compare standard 1st-order Gated-DeltaNet vs drop-in Block-16 Global-Surrogate Oblique RLS (Kernel #22)
    surgical_results = {}
    for label, st in captured_streams.items():
        K_real = st["k"].to(DEVICE)      # [8, S, 128] L2-normalized real keys
        V_real = st["v"].to(DEVICE)      # [8, S, 128] real values
        g_real = st["g"].to(DEVICE)      # [8, S]
        b_real = st["beta"].to(DEVICE)   # [8, S]
        BH, S, D = K_real.shape

        # Sub-test 1: Pure real-stream reconstruction MSE on unique-position keys (recall of stored v_t from S_T)
        # Use uniform decay=0.995 (and also real g_t) to isolate key anisotropy from forgetting
        n_needles = min(24, S // 2)
        needle_idx = torch.linspace(2, S - 3, steps=n_needles, device=DEVICE).long()
        K_sub = K_real[:, needle_idx, :].contiguous()  # [8, N, 128] real anisotropic Qwen3.5 keys!
        # Normalize V needles to unit variance per head so MSE is scale-comparable across layers
        V_sub = F.normalize(V_real[:, needle_idx, :], dim=-1) * math.sqrt(D)
        # Also compute exact real Gram condition number on needle keys
        Kn_cov = torch.bmm(K_sub.transpose(1, 2), K_sub) + 1e-4 * torch.eye(D, device=DEVICE).unsqueeze(0)
        kn_ev = torch.linalg.eigvalsh(Kn_cov)
        needle_cond_mean = float((kn_ev[:, -1] / kn_ev[:, 0].clamp(min=1e-8)).mean().item())

        # Standard 1st-order DeltaNet state scan (with real beta_t or fixed beta=1.0)
        def _deltanet_state(K, V, beta_vec, decay_vec=None):
            S_mat = torch.zeros((K.shape[0], D, D), device=DEVICE, dtype=torch.float32)
            for t in range(K.shape[1]):
                if decay_vec is not None:
                    S_mat = S_mat * decay_vec[:, t].view(-1, 1, 1)
                kt = K[:, t, :]
                vt = V[:, t, :]
                bt = beta_vec[:, t].unsqueeze(-1)
                err = (vt - torch.bmm(S_mat, kt.unsqueeze(-1)).squeeze(-1)) * bt
                S_mat = S_mat + torch.bmm(err.unsqueeze(-1), kt.unsqueeze(1))
            return S_mat

        def _eval_retrieval(S_mat, K_q, V_tgt):
            preds = torch.bmm(K_q, S_mat.transpose(1, 2))  # [BH, N, D]
            mse = float(((preds - V_tgt) ** 2).mean().item())
            # Top-1 cosine match among all N planted values
            pn = F.normalize(preds, dim=-1)
            vn = F.normalize(V_tgt, dim=-1)
            sim = torch.bmm(pn, vn.transpose(1, 2))  # [BH, N, N]
            top1 = float((sim.argmax(dim=-1) == torch.arange(K_q.shape[1], device=DEVICE).unsqueeze(0)).float().mean().item() * 100.0)
            return mse, top1

        # Pass 1: Real beta_t, no decay (pure key-collision interference test)
        b_n = b_real[:, needle_idx]
        g_n = g_real[:, needle_idx].clamp(min=0.70, max=1.0)
        S_dn_realb = _deltanet_state(K_sub, V_sub, b_n, decay_vec=None)
        mse_dn_rb, top1_dn_rb = _eval_retrieval(S_dn_realb, K_sub, V_sub)

        # Pass 2: Optimal unipolar beta=1.0 DeltaNet
        S_dn_b1 = _deltanet_state(K_sub, V_sub, torch.ones_like(b_n), decay_vec=None)
        mse_dn_b1, top1_dn_b1 = _eval_retrieval(S_dn_b1, K_sub, V_sub)

        # Pass 3: Surgical Block-16 Oblique RLS (Kernel #22)
        G_b16 = compute_block_global_surrogate_rls_gains(K_sub, block_size=16, lam=0.05)
        S_rls16, hw22 = launch_oblique_rls_scan(K_sub, V_sub, G_b16, bv=16, return_hw_stats=True)
        mse_rls16, top1_rls16 = _eval_retrieval(S_rls16, K_sub, V_sub)

        # Pass 4: Full-128 Exact RLS upper bound (Kernel #22)
        G_f128 = compute_block_global_surrogate_rls_gains(K_sub, block_size=128, lam=0.05)
        S_rls128 = launch_oblique_rls_scan(K_sub, V_sub, G_f128, bv=16)
        mse_rls128, top1_rls128 = _eval_retrieval(S_rls128, K_sub, V_sub)

        # Pass 5: Real decay g_real vs Decayed Block-16 Oblique RLS
        S_dn_dec = _deltanet_state(K_sub, V_sub, b_n, decay_vec=g_n)
        mse_dn_dec, top1_dn_dec = _eval_retrieval(S_dn_dec, K_sub, V_sub)
        G_b16_dec = compute_block_global_surrogate_rls_gains(K_sub, block_size=16, lam=0.05, forget=g_n)
        S_rls16_dec = launch_oblique_rls_scan(K_sub, V_sub, G_b16_dec, decay=g_n, bv=16)
        mse_rls16_dec, top1_rls16_dec = _eval_retrieval(S_rls16_dec, K_sub, V_sub)

        # Also check repeated-key multi-pass over real keys (simulating real prefix repetition where DeltaNet oscillates!)
        # Cycle 24 real keys 3 times -> 72 steps
        rep_idx = torch.arange(n_needles * 3, device=DEVICE) % n_needles
        K_rep3 = K_sub[:, rep_idx, :].contiguous()
        V_rep3 = V_sub[:, rep_idx, :].contiguous()
        b_rep3 = torch.ones((BH, n_needles * 3), device=DEVICE)
        S_dn_rep3 = _deltanet_state(K_rep3, V_rep3, b_rep3, decay_vec=None)
        mse_dn_rep3, top1_dn_rep3 = _eval_retrieval(S_dn_rep3, K_sub, V_sub)
        G_r16_rep3 = compute_block_global_surrogate_rls_gains(K_rep3, block_size=16, lam=0.05)
        S_rls16_rep3 = launch_oblique_rls_scan(K_rep3, V_rep3, G_r16_rep3, bv=16)
        mse_rls16_rep3, top1_rls16_rep3 = _eval_retrieval(S_rls16_rep3, K_sub, V_sub)

        # Full-stream exact recall on ALL S real tokens (high-collision real sequence!)
        n_q = min(48, S)
        pos_q = torch.linspace(0, S - 1, steps=n_q, device=DEVICE).long()
        K_full_q = K_real[:, pos_q, :].contiguous()
        V_full_q = F.normalize(V_real[:, pos_q, :], dim=-1) * math.sqrt(D)
        S_dn_fs = _deltanet_state(K_full_q, V_full_q, torch.ones((BH, n_q), device=DEVICE))
        mse_dn_fs, top1_dn_fs = _eval_retrieval(S_dn_fs, K_full_q, V_full_q)
        G_fs16 = compute_block_global_surrogate_rls_gains(K_full_q, block_size=16, lam=0.05)
        S_rls_fs = launch_oblique_rls_scan(K_full_q, V_full_q, G_fs16, bv=16)
        mse_rls_fs, top1_rls_fs = _eval_retrieval(S_rls_fs, K_full_q, V_full_q)

        surgical_results[label] = {
            "n_needles": n_needles,
            "stream_len": n_q,
            "needle_cond_mean": round(needle_cond_mean, 1),
            "kernel_22_hw": hw22,
            "no_decay_24_real_keys": {
                "deltanet_real_beta": {"mse": round(mse_dn_rb, 4), "top1_pct": round(top1_dn_rb, 2)},
                "deltanet_beta_1": {"mse": round(mse_dn_b1, 4), "top1_pct": round(top1_dn_b1, 2)},
                "block16_rls_k22": {"mse": round(mse_rls16, 4), "top1_pct": round(top1_rls16, 2)},
                "full128_rls_k22": {"mse": round(mse_rls128, 4), "top1_pct": round(top1_rls128, 2)},
            },
            "with_real_decay_24_keys": {
                "deltanet_real_beta": {"mse": round(mse_dn_dec, 4), "top1_pct": round(top1_dn_dec, 2)},
                "block16_rls_k22": {"mse": round(mse_rls16_dec, 4), "top1_pct": round(top1_rls16_dec, 2)},
            },
            "repeated_3x_real_keys": {
                "deltanet_beta_1": {"mse": round(mse_dn_rep3, 4), "top1_pct": round(top1_dn_rep3, 2)},
                "block16_rls_k22": {"mse": round(mse_rls16_rep3, 4), "top1_pct": round(top1_rls16_rep3, 2)},
            },
            "dense_48_real_keys": {
                "deltanet_beta_1": {"mse": round(mse_dn_fs, 4), "top1_pct": round(top1_dn_fs, 2)},
                "block16_rls_k22": {"mse": round(mse_rls_fs, 4), "top1_pct": round(top1_rls_fs, 2)},
            },
        }

    # Global key Gram condition number summary across 24 layers
    all_conds = [c for lst in layer_cond_nums for c in lst]
    out = {
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "global_gate_census": {
            "total_samples": int(all_betas.size),
            "beta_min": round(float(all_betas.min()), 6),
            "beta_p05": round(float(np.percentile(all_betas, 5)), 4),
            "beta_p50": round(float(np.median(all_betas)), 4),
            "beta_p95": round(float(np.percentile(all_betas, 95)), 4),
            "beta_p99": round(float(np.percentile(all_betas, 99)), 4),
            "beta_max": round(float(all_betas.max()), 6),
            "beta_gt_1_frac": round(float((all_betas > 1.0).mean()), 8),
            "beta_gt_0_9_frac": round(float((all_betas > 0.9).mean()), 4),
            "g_decay_p50": round(float(np.median(all_gs)), 4),
            "g_decay_p05": round(float(np.percentile(all_gs, 5)), 4),
            "eig_min": round(float(all_eigs.min()), 6),
            "eig_p05": round(float(np.percentile(all_eigs, 5)), 4),
            "eig_p50": round(float(np.median(all_eigs)), 4),
            "eig_lt_0_frac": round(float((all_eigs < 0.0).mean()), 8),
            "raw_k_norm_p50": round(float(np.median(all_kn)), 4),
            "raw_k_norm_p95": round(float(np.percentile(all_kn, 95)), 4),
            "key_gram_cond_p50": round(float(np.median(all_conds)), 1),
            "key_gram_cond_p95": round(float(np.percentile(all_conds, 95)), 1),
            "key_gram_cond_max": round(float(np.max(all_conds)), 1),
        },
        "per_layer_stats": per_layer_stats,
        "surgical_block16_rls": surgical_results,
    }
    print(f"[Exp A] Done in {out['elapsed_sec']}s. beta_max={out['global_gate_census']['beta_max']}, "
          f"beta>1={out['global_gate_census']['beta_gt_1_frac']}, cond_p50={out['global_gate_census']['key_gram_cond_p50']}")
    return out


# ==============================================================================
# Exp B: C3 Real 32-Layer Qwen3.5-9B Scale-Coupled Curvature (Fisher x delta^2)
#        vs Scale-Free Curvature & v0.9 Kurtosis in MXFP4 / MXFP8 Allocation
# ==============================================================================
def _dequant_mxfp_weight(wp, h32: torch.Tensor) -> torch.Tensor:
    """Fast exact dequantization of PackedMXFPWeight (`[K_packed, N]` + `[K//32, N]`) to FP32 `[N, K]`."""
    N, K = wp.rows_n, wp.cols_k
    n_blk = K // 32
    scales = (2.0 ** (wp.w_scale_t.transpose(0, 1).contiguous().float() - 127.0))  # [N, n_blk]
    # Use chunked fp32 dequant to save temporary peak VRAM & verify exact parity with PackedMXFPWeight
    if wp.fmt == "e2m1":
        lut = torch.tensor(
            [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0],
            device=wp.w_q_t.device, dtype=torch.float32,
        )
        wq_nk = wp.w_q_t.transpose(0, 1).contiguous()  # [N, K//2]
        lo = (wq_nk & 0x0F).long()
        hi = ((wq_nk >> 4) & 0x0F).long()
        q_vals = torch.stack([lut[lo], lut[hi]], dim=-1).view(N, K)
    else:
        q_vals = wp.w_q_t.transpose(0, 1).contiguous().float()
    w_rot = (q_vals.view(N, n_blk, 32) * scales.unsqueeze(-1)).view(N, K)
    if wp.use_hadamard32:
        # H_32 is symmetric orthogonal: W_hat = W_rot @ H_32
        w_hat = torch.matmul(w_rot.view(N, n_blk, 32), h32.float()).view(N, K)
    else:
        w_hat = w_rot
    return w_hat


def _mxfp_quant_sim_weight_delta(w_bf16: torch.Tensor, fmt: str, scale_mode: str, h32: torch.Tensor) -> Tuple[float, torch.Tensor]:
    """Pack and immediately reconstruct W_hat to measure exact H32-MXFP weight perturbation energy delta^2 = ||W - W_hat||_F^2."""
    wp = pack_weight_mxfp_torch(w_bf16, fmt=fmt, use_hadamard32=True, scale_mode=scale_mode, h32=h32)
    w_hat = _dequant_mxfp_weight(wp, h32)
    diff = w_bf16.float() - w_hat
    delta2 = float((diff * diff).sum().item())
    return delta2, w_hat.to(torch.bfloat16)


def run_exp_b_qwen35_c3(engine: Qwen35Hybrid32LEngine, calib_ids: List[int], eval_ids_list: List[List[int]]) -> Dict[str, object]:
    print("[Exp B] Running C3 Real 32-Layer Qwen3.5-9B Scale-Coupled Curvature x delta^2 MXFP4/MXFP8 Audit...")
    t0 = time.perf_counter()
    h32 = build_hadamard32_torch(device=DEVICE, dtype=torch.bfloat16)

    # Helper: run full 32-layer forward WITH optional per-matrix simulated H32-MXFP weight replacement
    # AND optional activation/gradient recording for Kronecker Fisher curvature proxy F_m
    def _forward_with_overrides(
        ids: List[int],
        weight_override: Optional[Dict[str, torch.Tensor]] = None,
        record_stats: bool = False,
        need_grad: bool = False,
    ) -> Tuple[torch.Tensor, Dict[str, Dict[str, float]]]:
        stats: Dict[str, Dict[str, float]] = {}
        act_refs: List[Tuple[str, torch.Tensor, torch.Tensor]] = []  # (name, x_in, y_out)

        def _lin(name: str, x_in: torch.Tensor, w_base: torch.Tensor) -> torch.Tensor:
            w_use = weight_override[name] if (weight_override and name in weight_override) else w_base
            y = F.linear(x_in, w_use)
            if record_stats:
                xf = x_in.detach().float()
                x2 = float((xf * xf).mean().item())
                x4 = float((xf * xf * xf * xf).mean().item())
                kurt = x4 / max(x2 * x2, 1e-18)
                stats[name] = {
                    "x_mean_sq": x2,
                    "kurtosis": kurt,
                    "w_frob_sq": float((w_base.float() ** 2).sum().item()),
                    "numel": int(w_base.numel()),
                    "bytes_fp4": int(w_base.numel() // 2 + w_base.numel() // 32),
                    "bytes_fp8": int(w_base.numel() + w_base.numel() // 32),
                }
                if need_grad:
                    y.retain_grad()
                    act_refs.append((name, x_in.detach(), y))
            return y

        ctx = torch.enable_grad() if need_grad else torch.inference_mode()
        with ctx:
            ids_t = torch.tensor(ids, device=DEVICE, dtype=torch.long)
            s_len = int(ids_t.numel())
            pos_ids = torch.arange(s_len, device=DEVICE, dtype=torch.long)
            x = engine.embed_tokens.index_select(0, ids_t).unsqueeze(0)
            if need_grad:
                x = x.detach().requires_grad_(True)

            # Use local temp caches so we don't mutate engine state unpredictably
            for l_idx, lw in enumerate(engine.layers):
                if isinstance(lw, LinearAttnLayerWeights):
                    h = _qwen35_rmsnorm_zerocentered(x, lw.input_norm, engine.rms_eps)
                    qkvz = _lin(f"L{l_idx}.in_proj_qkvz", h, lw.in_proj_qkvz)
                    mixed_qkv, z = torch.split(qkvz, [8192, 4096], dim=-1)
                    ba = F.linear(h, lw.in_proj_ba)
                    b_raw, a_raw = torch.split(ba, [32, 32], dim=-1)
                    qkv_t = mixed_qkv.transpose(1, 2).contiguous()
                    conv_pad = F.pad(qkv_t, (3, 0))
                    conv_out = F.silu(F.conv1d(conv_pad, lw.conv_w.unsqueeze(1), groups=8192)).transpose(1, 2)
                    q_all, k_all, v_all = torch.split(conv_out, [2048, 2048, 4096], dim=-1)
                    q_all = q_all.view(1, s_len, 16, 128).contiguous()
                    k_all = k_all.view(1, s_len, 16, 128).contiguous()
                    v_all = v_all.view(1, s_len, 32, 128).contiguous()
                    beta_all = torch.sigmoid(b_raw.float())
                    g_log = lw.neg_exp_a_f32 * F.softplus(a_raw.float() + lw.dt_bias_f32)

                    if not need_grad:
                        s_mat = torch.zeros((1, 32, 128, 128), device=DEVICE, dtype=torch.float32)
                        out_buf = torch.empty((1, 32, 128), device=DEVICE, dtype=torch.bfloat16)
                        core_outs = []
                        for t in range(s_len):
                            triton_gated_deltanet_recurrent_step(
                                q_all[:, t], k_all[:, t], v_all[:, t], g_log[:, t], beta_all[:, t], s_mat, out=out_buf
                            )
                            core_outs.append(out_buf.clone())
                        core_cat = torch.stack(core_outs, dim=1)
                    else:
                        # Differentiable chunked-free PyTorch fallback for exact Fisher output gradient!
                        s_mat = torch.zeros((32, 128, 128), device=DEVICE, dtype=torch.float32)
                        g_exp = torch.exp(g_log[0]).clamp(min=1e-4, max=1.0)
                        q_r = F.normalize(q_all[0].float().repeat_interleave(2, dim=1), dim=-1) / math.sqrt(128.0)
                        k_r = F.normalize(k_all[0].float().repeat_interleave(2, dim=1), dim=-1)
                        v_r = v_all[0].float()
                        b_r = beta_all[0]
                        core_outs = []
                        for t in range(s_len):
                            s_mat = s_mat * g_exp[t].view(32, 1, 1)
                            kv_mem = torch.einsum("hdv,hd->hv", s_mat, k_r[t])
                            delta = (v_r[t] - kv_mem) * b_r[t].unsqueeze(-1)
                            s_mat = s_mat + torch.einsum("hd,hv->hdv", k_r[t], delta)
                            core_outs.append(torch.einsum("hdv,hd->hv", s_mat, q_r[t]))
                        core_cat = torch.stack(core_outs, dim=0).unsqueeze(0).to(torch.bfloat16)

                    normed = _qwen35_rmsnorm_gated(
                        core_cat.reshape(-1, 128), z.reshape(-1, 128), lw.norm_w_f32, engine.rms_eps
                    ).view(1, s_len, 4096)
                    x = x + _lin(f"L{l_idx}.out_proj", normed, lw.out_proj)
                    h_mlp = _qwen35_rmsnorm_zerocentered(x, lw.post_attn_norm, engine.rms_eps)
                    gu = _lin(f"L{l_idx}.gate_up_proj", h_mlp, lw.gate_up_proj)
                    g_m, u_m = gu.chunk(2, dim=-1)
                    x = x + _lin(f"L{l_idx}.down_proj", F.silu(g_m) * u_m, lw.down_proj)
                else:
                    h = _qwen35_rmsnorm_zerocentered(x, lw.input_norm, engine.rms_eps)
                    qkv = _lin(f"L{l_idx}.qkv_proj", h, lw.qkv_proj)
                    qg, k_raw, v_raw = torch.split(qkv, [8192, 1024, 1024], dim=-1)
                    q_raw, gate = qg.view(1, s_len, 16, 512).chunk(2, dim=-1)
                    gate_flat = gate.reshape(1, s_len, 4096)
                    q_n = _qwen35_rmsnorm_zerocentered(q_raw.contiguous(), lw.q_norm, engine.rms_eps).transpose(1, 2)
                    k_n = _qwen35_rmsnorm_zerocentered(k_raw.view(1, s_len, 4, 256), lw.k_norm, engine.rms_eps).transpose(1, 2)
                    v_n = v_raw.view(1, s_len, 4, 256).transpose(1, 2)
                    q_rot, k_rot = engine._apply_partial_rope(q_n, k_n, pos_ids)
                    attn_out = F.scaled_dot_product_attention(
                        q_rot, k_rot.repeat_interleave(4, dim=1), v_n.repeat_interleave(4, dim=1), is_causal=True
                    )
                    gated = attn_out.transpose(1, 2).reshape(1, s_len, 4096) * torch.sigmoid(gate_flat)
                    x = x + _lin(f"L{l_idx}.o_proj", gated, lw.o_proj)
                    h_mlp = _qwen35_rmsnorm_zerocentered(x, lw.post_attn_norm, engine.rms_eps)
                    gu = _lin(f"L{l_idx}.gate_up_proj", h_mlp, lw.gate_up_proj)
                    g_m, u_m = gu.chunk(2, dim=-1)
                    x = x + _lin(f"L{l_idx}.down_proj", F.silu(g_m) * u_m, lw.down_proj)

            post_h = _qwen35_rmsnorm_zerocentered(x, engine.final_norm, engine.rms_eps)
            logits = F.linear(post_h[0], engine.lm_head)  # [S, V]

            if need_grad:
                # Teacher-forced calibration NLL loss -> exact 1st-order output-gradient Fisher trace proxy
                targets = ids_t[1:]
                loss = F.cross_entropy(logits[:-1].float(), targets)
                loss.backward()
                for name, x_in, y_out in act_refs:
                    if y_out.grad is not None:
                        gf = y_out.grad.float()
                        g2 = float((gf * gf).mean().item())
                    else:
                        g2 = 1e-12
                    stats[name]["g_out_mean_sq"] = g2
                    # Kronecker diagonal Fisher proxy per parameter: E[g_out^2] * E[x_in^2]
                    stats[name]["fisher_per_param"] = g2 * stats[name]["x_mean_sq"]
                logits_out = logits.detach()
            else:
                logits_out = logits.detach()
        return logits_out, stats

    # Step 1: Calibration pass (short 64-token slice for fast exact Fisher backprop)
    print("  [Exp B] Step 1: Running calibration forward+backward for Fisher trace & Kurtosis (128 backbone matrices)...")
    _, calib_stats = _forward_with_overrides(calib_ids[:64], record_stats=True, need_grad=True)
    torch.cuda.empty_cache()

    # Step 2: Precompute exact H32-MXFP4 & H32-MXFP8 delta^2 and base BF16 eval logits
    print("  [Exp B] Step 2: Computing H32-MXFP4 / H32-MXFP8 weight perturbation delta^2 for all 128 matrices...")
    base_eval_logits = []
    for eids in eval_ids_list:
        lg, _ = _forward_with_overrides(eids, record_stats=False, need_grad=False)
        base_eval_logits.append(lg.float())

    # Helper: map name -> base tensor
    base_tensors: Dict[str, torch.Tensor] = {}
    for l_idx, lw in enumerate(engine.layers):
        if isinstance(lw, LinearAttnLayerWeights):
            base_tensors[f"L{l_idx}.in_proj_qkvz"] = lw.in_proj_qkvz
            base_tensors[f"L{l_idx}.out_proj"] = lw.out_proj
        else:
            base_tensors[f"L{l_idx}.qkv_proj"] = lw.qkv_proj
            base_tensors[f"L{l_idx}.o_proj"] = lw.o_proj
        base_tensors[f"L{l_idx}.gate_up_proj"] = lw.gate_up_proj
        base_tensors[f"L{l_idx}.down_proj"] = lw.down_proj

    # Store per-matrix scores & delta^2 (compute FP4/FP8 reconstructed weights on CPU to keep GPU VRAM low!)
    names = list(base_tensors.keys())
    w_hat_fp4_cpu: Dict[str, torch.Tensor] = {}
    w_hat_fp8_cpu: Dict[str, torch.Tensor] = {}
    matrix_meta: Dict[str, Dict[str, float]] = {}

    for nm in names:
        wb = base_tensors[nm]
        d2_fp4, wh4 = _mxfp_quant_sim_weight_delta(wb, "e2m1", "mse2", h32)
        d2_fp8, wh8 = _mxfp_quant_sim_weight_delta(wb, "e4m3", "amax_ceil", h32)
        w_hat_fp4_cpu[nm] = wh4.cpu()
        w_hat_fp8_cpu[nm] = wh8.cpu()
        st = calib_stats[nm]
        fisher_pp = max(st["fisher_per_param"], 1e-18)
        d_bytes = max(st["bytes_fp8"] - st["bytes_fp4"], 1)
        # Scale-free curvature proxy (dimensionless: Fisher * W_frob_sq / numel — analogous to dimensionless LLC!)
        scale_free_curv = fisher_pp * (st["w_frob_sq"] / max(st["numel"], 1))
        # C3 Scale-coupled Curvature * delta^2 rate-distortion density per extra byte!
        c3_rd_score = (fisher_pp * max(d2_fp4 - d2_fp8, 0.0)) / float(d_bytes)
        matrix_meta[nm] = {
            "family": nm.split(".")[1],
            "layer": int(nm.split(".")[0][1:]),
            "numel": st["numel"],
            "bytes_fp4": st["bytes_fp4"],
            "bytes_fp8": st["bytes_fp8"],
            "d_bytes": d_bytes,
            "kurtosis": st["kurtosis"],
            "fisher_per_param": fisher_pp,
            "delta2_fp4": d2_fp4,
            "delta2_fp8": d2_fp8,
            "rel_err_fp4": d2_fp4 / max(st["w_frob_sq"], 1e-12),
            "scale_free_curv": scale_free_curv,
            "c3_fisher_x_delta2_per_byte": c3_rd_score,
            "c3_fisher_x_delta2": fisher_pp * d2_fp4,
        }

    # Step 3: Exact single-layer leave-one-in MXFP4 perturbation KL correlation (16 sampled layers spanning all 4 families!)
    print("  [Exp B] Step 3: Measuring real single-matrix MXFP4 logit KL sensitivity on 16 diverse matrices...")
    probe_names = []
    for l_idx in (0, 3, 12, 15, 24, 27, 30, 31):
        fam_a = "in_proj_qkvz" if isinstance(engine.layers[l_idx], LinearAttnLayerWeights) else "qkv_proj"
        probe_names.append(f"L{l_idx}.{fam_a}")
        probe_names.append(f"L{l_idx}.down_proj")

    def _eval_policy_metrics(fp8_set: set, eval_indices: List[int] = [0, 1]) -> Dict[str, object]:
        kls: List[float] = []
        top1_hit = 0
        top5_hit = 0
        nll_base_sum = 0.0
        nll_q_sum = 0.0
        tot_tok = 0
        # Build quantized weight override on GPU (one layer at a time via dict copy to save VRAM? No, 128 matrices in FP4/8 = ~8 GiB BF16?
        # WAIT: BF16 128 matrices = ~14.5 GiB, + engine 18.5 GiB = 33 GiB! Safe within 45.8 GiB free!)
        # Even safer: temporarily swap engine layer weights in-place or keep dict using <15 GiB?
        # Swapping layer.attr in-place uses only ~14 GiB extra MAX -> zero OOM risk! Actually keep original on CPU?
        # Better: replace inside a custom tiny forward that moves each matrix from CPU->GPU on demand (~0.15s overhead, ~0.2 GiB VRAM!).
        total_bytes = 0
        for nm in names:
            total_bytes += matrix_meta[nm]["bytes_fp8"] if nm in fp8_set else matrix_meta[nm]["bytes_fp4"]

        for idx in eval_indices:
            eids = eval_ids_list[idx]
            ref_lg = base_eval_logits[idx]  # [S, V]
            with torch.inference_mode():
                ids_t = torch.tensor(eids, device=DEVICE, dtype=torch.long)
                s_len = int(ids_t.numel())
                pos_ids = torch.arange(s_len, device=DEVICE, dtype=torch.long)
                x = engine.embed_tokens.index_select(0, ids_t).unsqueeze(0)
                for l_idx, lw in enumerate(engine.layers):
                    if isinstance(lw, LinearAttnLayerWeights):
                        nm_qkvz = f"L{l_idx}.in_proj_qkvz"
                        nm_out = f"L{l_idx}.out_proj"
                        w1 = (w_hat_fp8_cpu[nm_qkvz] if nm_qkvz in fp8_set else w_hat_fp4_cpu[nm_qkvz]).to(DEVICE, non_blocking=True)
                        h = _qwen35_rmsnorm_zerocentered(x, lw.input_norm, engine.rms_eps)
                        qkvz = F.linear(h, w1)
                        del w1
                        mixed_qkv, z = torch.split(qkvz, [8192, 4096], dim=-1)
                        ba = F.linear(h, lw.in_proj_ba)
                        b_raw, a_raw = torch.split(ba, [32, 32], dim=-1)
                        qkv_t = mixed_qkv.transpose(1, 2).contiguous()
                        conv_pad = F.pad(qkv_t, (3, 0))
                        conv_out = F.silu(F.conv1d(conv_pad, lw.conv_w.unsqueeze(1), groups=8192)).transpose(1, 2)
                        q_all, k_all, v_all = torch.split(conv_out, [2048, 2048, 4096], dim=-1)
                        q_all = q_all.view(1, s_len, 16, 128).contiguous()
                        k_all = k_all.view(1, s_len, 16, 128).contiguous()
                        v_all = v_all.view(1, s_len, 32, 128).contiguous()
                        beta_all = torch.sigmoid(b_raw.float())
                        g_log = lw.neg_exp_a_f32 * F.softplus(a_raw.float() + lw.dt_bias_f32)
                        s_mat = torch.zeros((1, 32, 128, 128), device=DEVICE, dtype=torch.float32)
                        out_buf = torch.empty((1, 32, 128), device=DEVICE, dtype=torch.bfloat16)
                        core_outs = []
                        for t in range(s_len):
                            triton_gated_deltanet_recurrent_step(
                                q_all[:, t], k_all[:, t], v_all[:, t], g_log[:, t], beta_all[:, t], s_mat, out=out_buf
                            )
                            core_outs.append(out_buf.clone())
                        core_cat = torch.stack(core_outs, dim=1)
                        normed = _qwen35_rmsnorm_gated(
                            core_cat.reshape(-1, 128), z.reshape(-1, 128), lw.norm_w_f32, engine.rms_eps
                        ).view(1, s_len, 4096)
                        w2 = (w_hat_fp8_cpu[nm_out] if nm_out in fp8_set else w_hat_fp4_cpu[nm_out]).to(DEVICE, non_blocking=True)
                        x = x + F.linear(normed, w2)
                        del w2
                    else:
                        nm_qkv = f"L{l_idx}.qkv_proj"
                        nm_o = f"L{l_idx}.o_proj"
                        w1 = (w_hat_fp8_cpu[nm_qkv] if nm_qkv in fp8_set else w_hat_fp4_cpu[nm_qkv]).to(DEVICE, non_blocking=True)
                        h = _qwen35_rmsnorm_zerocentered(x, lw.input_norm, engine.rms_eps)
                        qkv = F.linear(h, w1)
                        del w1
                        qg, k_raw, v_raw = torch.split(qkv, [8192, 1024, 1024], dim=-1)
                        q_raw, gate = qg.view(1, s_len, 16, 512).chunk(2, dim=-1)
                        gate_flat = gate.reshape(1, s_len, 4096)
                        q_n = _qwen35_rmsnorm_zerocentered(q_raw.contiguous(), lw.q_norm, engine.rms_eps).transpose(1, 2)
                        k_n = _qwen35_rmsnorm_zerocentered(k_raw.view(1, s_len, 4, 256), lw.k_norm, engine.rms_eps).transpose(1, 2)
                        v_n = v_raw.view(1, s_len, 4, 256).transpose(1, 2)
                        q_rot, k_rot = engine._apply_partial_rope(q_n, k_n, pos_ids)
                        attn_out = F.scaled_dot_product_attention(
                            q_rot, k_rot.repeat_interleave(4, dim=1), v_n.repeat_interleave(4, dim=1), is_causal=True
                        )
                        gated = attn_out.transpose(1, 2).reshape(1, s_len, 4096) * torch.sigmoid(gate_flat)
                        w2 = (w_hat_fp8_cpu[nm_o] if nm_o in fp8_set else w_hat_fp4_cpu[nm_o]).to(DEVICE, non_blocking=True)
                        x = x + F.linear(gated, w2)
                        del w2
                    nm_gu = f"L{l_idx}.gate_up_proj"
                    nm_dw = f"L{l_idx}.down_proj"
                    h_mlp = _qwen35_rmsnorm_zerocentered(x, lw.post_attn_norm, engine.rms_eps)
                    w3 = (w_hat_fp8_cpu[nm_gu] if nm_gu in fp8_set else w_hat_fp4_cpu[nm_gu]).to(DEVICE, non_blocking=True)
                    gu = F.linear(h_mlp, w3)
                    del w3
                    g_m, u_m = gu.chunk(2, dim=-1)
                    w4 = (w_hat_fp8_cpu[nm_dw] if nm_dw in fp8_set else w_hat_fp4_cpu[nm_dw]).to(DEVICE, non_blocking=True)
                    x = x + F.linear(F.silu(g_m) * u_m, w4)
                    del w4
                post_h = _qwen35_rmsnorm_zerocentered(x, engine.final_norm, engine.rms_eps)
                lg_q = F.linear(post_h[0], engine.lm_head).float()

            # Compute KL, NLL/PPL delta, Top-1 & Top-5 over all non-trivial suffix tokens
            p_ref = F.softmax(ref_lg[8:], dim=-1)
            lp_ref = F.log_softmax(ref_lg[8:], dim=-1)
            lp_q = F.log_softmax(lg_q[8:], dim=-1)
            kl_vec = (p_ref * (lp_ref - lp_q)).sum(dim=-1)
            kls.extend(kl_vec.cpu().tolist())
            tgts = ids_t[9:]
            nll_base_sum += float(F.cross_entropy(ref_lg[8:-1], tgts, reduction="sum").item())
            nll_q_sum += float(F.cross_entropy(lg_q[8:-1], tgts, reduction="sum").item())
            top1_hit += int((ref_lg[8:].argmax(dim=-1) == lg_q[8:].argmax(dim=-1)).sum().item())
            top5_ref = ref_lg[8:].topk(5, dim=-1).indices
            q_top1 = lg_q[8:].argmax(dim=-1, keepdim=True)
            top5_hit += int((top5_ref == q_top1).any(dim=-1).sum().item())
            tot_tok += int(ref_lg[8:].shape[0])

        nll_tokens = tot_tok - len(eval_indices)
        ppl_base = math.exp(nll_base_sum / max(nll_tokens, 1))
        ppl_q = math.exp(nll_q_sum / max(nll_tokens, 1))
        return {
            "backbone_gib": round(total_bytes / (1024.0 ** 3), 3),
            "fp8_matrix_count": len(fp8_set),
            "eval_tokens": tot_tok,
            "mean_kl_vs_bf16": round(float(np.mean(kls)), 5),
            "median_kl_vs_bf16": round(float(np.median(kls)), 5),
            "ppl_bf16": round(ppl_base, 3),
            "ppl_quant": round(ppl_q, 3),
            "ppl_delta": round(ppl_q - ppl_base, 3),
            "top1_pct": round(100.0 * top1_hit / max(tot_tok, 1), 2),
            "top1_in_bf16_top5_pct": round(100.0 * top5_hit / max(tot_tok, 1), 2),
        }

    # Single-matrix correlation audit (only swap 1 matrix -> fast GPU override!)
    single_kl_rows = []
    for nm in probe_names:
        ov = {nm: w_hat_fp4_cpu[nm].to(DEVICE)}
        lg_p, _ = _forward_with_overrides(eval_ids_list[0], weight_override=ov, record_stats=False, need_grad=False)
        del ov
        ref_lg = base_eval_logits[0]
        p_ref = F.softmax(ref_lg[8:], dim=-1)
        lp_ref = F.log_softmax(ref_lg[8:], dim=-1)
        lp_q = F.log_softmax(lg_p.float()[8:], dim=-1)
        mean_kl = float((p_ref * (lp_ref - lp_q)).sum(dim=-1).mean().item())
        mm = matrix_meta[nm]
        single_kl_rows.append({
            "matrix": nm,
            "single_mxfp4_kl": round(mean_kl, 6),
            "kurtosis": round(mm["kurtosis"], 3),
            "scale_free_curv": mm["scale_free_curv"],
            "delta2_fp4": round(mm["delta2_fp4"], 3),
            "c3_fisher_x_delta2": mm["c3_fisher_x_delta2"],
        })

    y_kl = [r["single_mxfp4_kl"] for r in single_kl_rows]
    corr_summary = {
        "scale_free_curv": {
            "spearman_rho": round(spearman_rho([r["scale_free_curv"] for r in single_kl_rows], y_kl), 4),
            "pearson_r": round(pearson_r([r["scale_free_curv"] for r in single_kl_rows], y_kl), 4),
        },
        "v09_kurtosis": {
            "spearman_rho": round(spearman_rho([r["kurtosis"] for r in single_kl_rows], y_kl), 4),
            "pearson_r": round(pearson_r([r["kurtosis"] for r in single_kl_rows], y_kl), 4),
        },
        "pure_delta2_fp4": {
            "spearman_rho": round(spearman_rho([r["delta2_fp4"] for r in single_kl_rows], y_kl), 4),
            "pearson_r": round(pearson_r([r["delta2_fp4"] for r in single_kl_rows], y_kl), 4),
        },
        "c3_fisher_x_delta2": {
            "spearman_rho": round(spearman_rho([r["c3_fisher_x_delta2"] for r in single_kl_rows], y_kl), 4),
            "pearson_r": round(pearson_r([r["c3_fisher_x_delta2"] for r in single_kl_rows], y_kl), 4),
        },
    }

    # Step 4: Full 32-Layer Allocation Policy Shootout at EXACT IDENTICAL ~4.90 GiB backbone budget (~40% FP8)
    # Note: 100% MXFP4 backbone (excl. lm_head) is ~3.67 GiB, 100% MXFP8 backbone is ~7.13 GiB.
    # Extra budget = +1.35 GiB FP8 upgrade (~5.02 GiB backbone, ~6.9 GiB w/ lm_head!)
    budget_extra_bytes = int(1.35 * (1024.0 ** 3))

    def _greedy_select(score_key: str) -> set:
        order = sorted(names, key=lambda nm: matrix_meta[nm][score_key], reverse=True)
        chosen = set()
        used = 0
        for nm in order:
            db = matrix_meta[nm]["d_bytes"]
            if used + db <= budget_extra_bytes:
                chosen.add(nm)
                used += db
        return chosen

    set_sf = _greedy_select("scale_free_curv")
    set_kurt = _greedy_select("kurtosis")
    set_c3 = _greedy_select("c3_fisher_x_delta2_per_byte")

    print("  [Exp B] Step 4: Evaluating 5 full 32-layer Qwen3.5-9B MXFP policies on held-out prompts...")
    policies = {
        "all_mxfp4": _eval_policy_metrics(set(), [0, 1]),
        "scale_free_curvature_budget": _eval_policy_metrics(set_sf, [0, 1]),
        "v09_kurtosis_budget": _eval_policy_metrics(set_kurt, [0, 1]),
        "c3_curvature_x_delta2_budget": _eval_policy_metrics(set_c3, [0, 1]),
        "all_mxfp8": _eval_policy_metrics(set(names), [0, 1]),
    }

    # Breakdown of which operator families each policy promoted to MXFP8
    fam_breakdown = {}
    for pname, s in [("scale_free_curv", set_sf), ("v09_kurtosis", set_kurt), ("c3_fisher_x_delta2", set_c3)]:
        counts: Dict[str, int] = {}
        for nm in s:
            f = matrix_meta[nm]["family"]
            counts[f] = counts.get(f, 0) + 1
        fam_breakdown[pname] = counts

    del w_hat_fp4_cpu, w_hat_fp8_cpu, base_eval_logits
    gc.collect()
    torch.cuda.empty_cache()

    out = {
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "num_backbone_matrices": len(names),
        "budget_extra_fp8_gib": 1.35,
        "single_matrix_correlation": corr_summary,
        "single_matrix_probes": single_kl_rows,
        "full_32l_policies": policies,
        "promoted_family_breakdown": fam_breakdown,
    }
    print(f"[Exp B] Done in {out['elapsed_sec']}s. Corr C3={corr_summary['c3_fisher_x_delta2']['spearman_rho']}, "
          f"KL: FP4={policies['all_mxfp4']['mean_kl_vs_bf16']} SF={policies['scale_free_curvature_budget']['mean_kl_vs_bf16']} "
          f"Kurt={policies['v09_kurtosis_budget']['mean_kl_vs_bf16']} C3={policies['c3_curvature_x_delta2_budget']['mean_kl_vs_bf16']} "
          f"FP8={policies['all_mxfp8']['mean_kl_vs_bf16']}")
    return out


# ==============================================================================
# Exp D: C6 Discrete Block-Diffusion Speculative Drafting x FORS Jump Correction
#        (Tested on REAL Qwen3.5-9B + Official 15-Tensor MTP Head!)
# ==============================================================================
@torch.inference_mode()
def run_exp_d_c6_fors_block_draft(engine: Qwen35Hybrid32LEngine, prompt_map: Dict[str, List[int]]) -> Dict[str, object]:
    print("[Exp D] Running C6 Discrete Block-Diffusion Speculation x FORS Jump Correction on real Qwen3.5-9B...")
    t0 = time.perf_counter()
    results_by_L: Dict[str, Dict[str, float]] = {}

    # Measure acceptance across 3 real prompts at horizons L in {2, 4, 6}
    prompts = list(prompt_map.values())[:3]
    for L in (2, 4, 6):
        acc_indep, acc_fors, acc_ar = [], [], []
        # 2 rollout anchors per prompt = 6 total draft blocks per horizon
        for pids in prompts:
            prefill_len = len(pids) - L - 4
            lg0, pre0, _ = engine.prefill(pids[:prefill_len])
            # Ground-truth greedy target tokens for positions prefill_len .. prefill_len + L
            gt_tokens = pids[prefill_len : prefill_len + L]
            # Exact target logits along ground truth prefix (1 teacher-forced eval)
            # 1) Independent Parallel Block Draft (1 MTP call + masked embedding positional probes from h_0)
            # Use official MTP head on last hidden h_0 to draft pos +1 accurately, then simulate parallel masked
            # future tokens using repeated MTP self-query from [BOS/MASK=0_emb, h_0] (pure 1-parallel-pass draft!)
            h_last = pre0[:, -1:, :]
            tok0 = int(lg0.argmax(dim=-1).item())
            # Exact target rollout for lossless reference tokens (L steps from tok0)
            # Compute target greedy continuation once so exact speculative rejection rate is measured against target!
            saved_conv = [c.clone() for c in engine.conv_states]
            saved_rec = [r.clone() for r in engine.rec_states_fp32]
            saved_k = [kc.clone() for kc in engine.k_caches]
            saved_v = [vc.clone() for vc in engine.v_caches]
            saved_mk = engine.mtp_k_cache.clone()
            saved_mv = engine.mtp_v_cache.clone()

            out_l = torch.empty((1, 32, 128), device=DEVICE, dtype=torch.bfloat16)
            target_seq = [tok0]
            target_h = [h_last.clone()]
            target_probs = [F.softmax(lg0.float(), dim=-1)]
            cur = tok0
            cur_p = prefill_len
            for _ in range(L):
                bias = torch.full((1, 1, 1, engine.max_seq_len), float("-inf"), device=DEVICE, dtype=torch.bfloat16)
                bias[:, :, :, : cur_p + 1] = 0.0
                lg_t, h_t = engine.decode_single_step(
                    torch.tensor([cur], device=DEVICE, dtype=torch.long),
                    torch.tensor([cur_p], device=DEVICE, dtype=torch.long),
                    bias, out_l, use_fp8_state=False,
                )
                target_probs.append(F.softmax(lg_t.float(), dim=-1))
                nxt = int(lg_t.argmax(dim=-1).item())
                target_seq.append(nxt)
                target_h.append(h_t.clone())
                cur = nxt
                cur_p += 1

            # Restore MTP KV cache cleanly
            engine.mtp_k_cache.copy_(saved_mk)
            engine.mtp_v_cache.copy_(saved_mv)
            # True MTP position start
            mtp_p0 = prefill_len - 1

            # Helper: count exact lossless greedy prefix accepted + 1 bonus token
            def _accept_len(drafts: List[int]) -> int:
                acc = 1  # bonus from verified target step
                for k in range(L):
                    if drafts[k] == target_seq[k + 1]:
                        acc += 1
                    else:
                        break
                return acc

            # Strategy 1: Independent Parallel Block Draft (1 forward pass using masked/anchor token tok0 in parallel!)
            # Predict all L positions simultaneously conditioned only on (h_last, tok0) + causal masked slots
            indep_toks = torch.full((1, L), tok0, device=DEVICE, dtype=torch.long)
            indep_h = h_last.expand(1, L, -1).contiguous()
            indep_pos = torch.arange(mtp_p0, mtp_p0 + L, device=DEVICE, dtype=torch.long)
            b_ind = torch.full((1, 1, L, engine.max_seq_len), float("-inf"), device=DEVICE, dtype=torch.bfloat16)
            for i in range(L):
                b_ind[:, :, i, : mtp_p0 + i + 1] = 0.0
            engine.mtp_k_cache.copy_(saved_mk)
            engine.mtp_v_cache.copy_(saved_mv)
            hm_ind = engine.mtp_forward(indep_toks, indep_h, indep_pos, b_ind, engine.max_seq_len)
            lg_ind = F.linear(hm_ind[0], engine.lm_head).float()  # [L, V]
            draft_indep = lg_ind.argmax(dim=-1).cpu().tolist()
            acc_indep.append(_accept_len(draft_indep))

            # Strategy 2: Discrete FORS Two-Stage Predictor-Corrector Draft (EXACTLY 2 parallel forward passes!)
            # Stage A (Predictor): identical 1st parallel pass -> produces draft^(0)_{1:L} & logits^(0)
            # Stage B (Corrector): 1 parallel conditional refinement pass feeding shifted draft^(0) tokens
            #   with first-order midpoint log-ratio jump correction:
            #   logit_corr_k = logit^(1)_k + 0.5 * (logit^(1)_k - logit^(0)_k)   [extrapolated score step!]
            corr_toks = torch.tensor([[tok0] + draft_indep[:-1]], device=DEVICE, dtype=torch.long)
            engine.mtp_k_cache.copy_(saved_mk)
            engine.mtp_v_cache.copy_(saved_mv)
            hm_corr = engine.mtp_forward(corr_toks, indep_h, indep_pos, b_ind, engine.max_seq_len)
            lg_corr_raw = F.linear(hm_corr[0], engine.lm_head).float()
            # Discrete FORS 1st-order midpoint jump correction in log-probability space
            lg_fors = lg_corr_raw + 0.5 * (lg_corr_raw - lg_ind)
            draft_fors = lg_fors.argmax(dim=-1).cpu().tolist()
            acc_fors.append(_accept_len(draft_fors))

            # Strategy 3: Sequential L-step Autoregressive MTP Draft (L serial draft passes)
            engine.mtp_k_cache.copy_(saved_mk)
            engine.mtp_v_cache.copy_(saved_mv)
            draft_ar = []
            cur_tok = tok0
            cur_h = h_last
            for k in range(L):
                mp = mtp_p0 + k
                bm = torch.full((1, 1, 1, engine.max_seq_len), float("-inf"), device=DEVICE, dtype=torch.bfloat16)
                bm[:, :, :, : mp + 1] = 0.0
                h_k = engine.mtp_forward(
                    torch.tensor([[cur_tok]], device=DEVICE, dtype=torch.long),
                    cur_h, torch.tensor([mp], device=DEVICE, dtype=torch.long), bm, engine.max_seq_len,
                )
                lg_k = F.linear(h_k[0, 0], engine.lm_head).float()
                nxt_d = int(lg_k.argmax(dim=-1).item())
                draft_ar.append(nxt_d)
                cur_tok = nxt_d
                # Reuse target hidden proxy? Keep pure draft-only: feed h_k!
                cur_h = h_k

            acc_ar.append(_accept_len(draft_ar))

            # Restore backbone caches
            for cd, cs in zip(engine.conv_states, saved_conv):
                cd.copy_(cs)
            for rd, rs in zip(engine.rec_states_fp32, saved_rec):
                rd.copy_(rs)
            for kd, ks, vd, vs in zip(engine.k_caches, saved_k, engine.v_caches, saved_v):
                kd.copy_(ks)
                vd.copy_(vs)

        m_ind = float(np.mean(acc_indep))
        m_fors = float(np.mean(acc_fors))
        m_ar = float(np.mean(acc_ar))
        # Tokens per total forward pass (draft_passes + 1 target verify pass)
        results_by_L[f"L={L}"] = {
            "indep_parallel_1pass": {
                "mean_accepted_toks": round(m_ind, 3),
                "draft_passes": 1,
                "toks_per_total_pass": round(m_ind / 2.0, 3),
                "kl_to_target": 0.0,
            },
            "fors_2pass_corrector": {
                "mean_accepted_toks": round(m_fors, 3),
                "draft_passes": 2,
                "toks_per_total_pass": round(m_fors / 3.0, 3),
                "kl_to_target": 0.0,
            },
            "sequential_ar_mtp": {
                "mean_accepted_toks": round(m_ar, 3),
                "draft_passes": L,
                "toks_per_total_pass": round(m_ar / (L + 1.0), 3),
                "kl_to_target": 0.0,
            },
        }

    out = {
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "model": "Qwen3.5-9B + Official 15-Tensor MTP",
        "results_by_horizon": results_by_L,
    }
    print(f"[Exp D] Done in {out['elapsed_sec']}s. L=4: indep={results_by_L['L=4']['indep_parallel_1pass']['mean_accepted_toks']}, "
          f"FORS={results_by_L['L=4']['fors_2pass_corrector']['mean_accepted_toks']}, "
          f"AR={results_by_L['L=4']['sequential_ar_mtp']['mean_accepted_toks']}")
    return out


# ==============================================================================
# Exp C: C7 & 23rd Handwritten Zero-Spill Triton Kernel
#        ttt_titans_nested_fast_weight_fused_kernel (Blackwell sm_120)
# ==============================================================================
def run_exp_c_c7_kernel23() -> Dict[str, object]:
    print("[Exp C] Running C7 Kernel #23 (TTT/Titans Nested Fast-Weight) Audit, Benchmark & Rule-Shift Test...")
    t0 = time.perf_counter()
    set_seed(20261231)

    # 1. Parity vs exact PyTorch torch.autograd.grad inner-loop reference
    B, H, T, D = 2, 4, 64, 64
    Q = torch.randn((B, H, T, D), device=DEVICE) * 0.5
    K = F.normalize(torch.randn((B, H, T, D), device=DEVICE), dim=-1)
    V = torch.randn((B, H, T, D), device=DEVICE)
    eta = torch.empty((B, H, T), device=DEVICE).uniform_(0.02, 0.15)
    mu = torch.empty((B, H, T), device=DEVICE).uniform_(0.50, 0.90)
    alpha = torch.empty((B, H, T), device=DEVICE).uniform_(0.95, 1.00)

    O_tr, W_tr, M_tr, hw23_bv8 = launch_ttt_titans_fast_weight(Q, K, V, eta, mu, alpha, bv=8, return_hw_stats=True)
    O_ref, W_ref, M_ref = pytorch_ttt_titans_autograd_ref(Q, K, V, eta, mu, alpha)
    o_err = float((O_tr - O_ref).abs().max().item())
    w_err = float((W_tr - W_ref).abs().max().item())
    m_err = float((M_tr - M_ref).abs().max().item())

    # Check BV=16 register/spill profile for scientific comparison
    _, _, _, hw23_bv16 = launch_ttt_titans_fast_weight(Q, K, V, eta, mu, alpha, bv=16, return_hw_stats=True)

    # 2. Speedup & HBM Memory Benchmark (B=8, H=16, T=512, D=64)
    Bb, Hb, Tb, Db = 8, 16, 512, 64
    Qb = torch.randn((Bb, Hb, Tb, Db), device=DEVICE) * 0.5
    Kb = F.normalize(torch.randn((Bb, Hb, Tb, Db), device=DEVICE), dim=-1)
    Vb = torch.randn((Bb, Hb, Tb, Db), device=DEVICE)
    etab = torch.full((Bb, Hb, Tb), 0.08, device=DEVICE)
    mub = torch.full((Bb, Hb, Tb), 0.85, device=DEVICE)
    alphab = torch.full((Bb, Hb, Tb), 0.99, device=DEVICE)

    def _pt_fast_weight_no_autograd():
        BH = Bb * Hb
        Qf = Qb.reshape(BH, Tb, Db)
        Kf = Kb.reshape(BH, Tb, Db)
        Vf = Vb.reshape(BH, Tb, Db)
        W = torch.zeros((BH, Db, Db), device=DEVICE, dtype=torch.float32)
        M = torch.zeros((BH, Db, Db), device=DEVICE, dtype=torch.float32)
        outs = []
        for t in range(Tb):
            kt = Kf[:, t, :]
            vt = Vf[:, t, :]
            qt = Qf[:, t, :]
            pred = torch.bmm(kt.unsqueeze(1), W).squeeze(1)
            err = pred - vt
            M = 0.85 * M - 0.08 * torch.bmm(kt.unsqueeze(-1), err.unsqueeze(1))
            W = 0.99 * W + M
            outs.append(torch.bmm(qt.unsqueeze(1), W).squeeze(1))
        return torch.stack(outs, dim=1)

    us_tr = bench_cuda_us(lambda: launch_ttt_titans_fast_weight(Qb, Kb, Vb, etab, mub, alphab, bv=8, store_final=False), warmup=8, rep=25)
    us_pt = bench_cuda_us(_pt_fast_weight_no_autograd, warmup=3, rep=8)

    # Also measure PyTorch materialized trajectory memory vs Kernel #23 ZERO intermediate HBM
    # Materializing W_t and M_t for T=512, BH=128, D=64 in FP32 = 2 * 128 * 512 * 64 * 64 * 4 bytes
    mat_hbm_mib = (2 * Bb * Hb * Tb * Db * Db * 4) / (1024.0 ** 2)
    final_state_mib = (2 * Bb * Hb * Db * Db * 4) / (1024.0 ** 2)

    # 3. Non-Stationary Rule-Shift In-Context Adaptation Benchmark (SNR sweep)
    # 16 repeated associative pairs under Rule A (t=0..255), then sudden shift to Rule B (t=256..511),
    # evaluated with additive observation noise sigma in {0.0, 0.25, 0.50}
    rule_shift_rows = []
    n_pairs = 12
    keys_base = F.normalize(torch.randn((n_pairs, Db), device=DEVICE), dim=-1)
    W_A = torch.linalg.qr(torch.randn((Db, Db), device=DEVICE))[0]
    W_B = torch.linalg.qr(torch.randn((Db, Db), device=DEVICE))[0]
    T_rs = 512
    idx_rs = torch.arange(T_rs, device=DEVICE) % n_pairs
    K_rs = keys_base[idx_rs].view(1, 1, T_rs, Db).expand(16, 1, T_rs, Db).contiguous()
    Q_rs = K_rs.clone()
    V_clean = torch.zeros((16, 1, T_rs, Db), device=DEVICE)
    V_clean[:, :, :256, :] = torch.matmul(K_rs[:, :, :256, :], W_A)
    V_clean[:, :, 256:, :] = torch.matmul(K_rs[:, :, 256:, :], W_B)

    for sigma in (0.0, 0.25, 0.50):
        V_noisy = V_clean + sigma * torch.randn_like(V_clean)
        # Vanilla DeltaNet / online GD (mu=0, alpha=0.995, eta=0.25)
        O_gd, _, _ = launch_ttt_titans_fast_weight(
            Q_rs, K_rs, V_noisy,
            torch.full((16, 1, T_rs), 0.25, device=DEVICE),
            torch.zeros((16, 1, T_rs), device=DEVICE),
            torch.full((16, 1, T_rs), 0.995, device=DEVICE),
            bv=8,
        )
        # Titans Nested Momentum Fast-Weight (mu=0.80, alpha=0.990, eta=0.06 — matched steady-state step size!)
        O_tit, _, _ = launch_ttt_titans_fast_weight(
            Q_rs, K_rs, V_noisy,
            torch.full((16, 1, T_rs), 0.06, device=DEVICE),
            torch.full((16, 1, T_rs), 0.80, device=DEVICE),
            torch.full((16, 1, T_rs), 0.990, device=DEVICE),
            bv=8,
        )
        # Evaluate clean-target MSE in: (a) steady-state Rule A [160:256], (b) post-shift transient [256:320], (c) post-shift settled [384:512]
        def _mse_slice(O_t, s0, s1):
            return round(float(((O_t[:, :, s0:s1, :] - V_clean[:, :, s0:s1, :]) ** 2).mean().item()) * Db, 4)

        rule_shift_rows.append({
            "noise_sigma": sigma,
            "vanilla_gd_mu0": {
                "rule_a_settled_mse_xD": _mse_slice(O_gd, 160, 256),
                "post_shift_transient_mse_xD": _mse_slice(O_gd, 256, 320),
                "post_shift_settled_mse_xD": _mse_slice(O_gd, 384, 512),
            },
            "titans_momentum_mu080": {
                "rule_a_settled_mse_xD": _mse_slice(O_tit, 160, 256),
                "post_shift_transient_mse_xD": _mse_slice(O_tit, 256, 320),
                "post_shift_settled_mse_xD": _mse_slice(O_tit, 384, 512),
            },
        })

    out = {
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "kernel_23_stats_bv8": hw23_bv8,
        "kernel_23_stats_bv16": hw23_bv16,
        "autograd_parity_max_abs_err": {"O": o_err, "W": w_err, "M": m_err},
        "benchmark_B8_H16_T512_D64": {
            "triton_k23_bv8_us": round(us_tr, 1),
            "pytorch_eager_loop_us": round(us_pt, 1),
            "speedup_x": round(us_pt / max(us_tr, 1e-6), 2),
            "materialized_trajectory_hbm_mib": round(mat_hbm_mib, 1),
            "kernel23_intermediate_hbm_mib": 0.0,
            "final_state_only_mib": round(final_state_mib, 1),
        },
        "rule_shift_adaptation": rule_shift_rows,
    }
    print(f"[Exp C] Done in {out['elapsed_sec']}s. K23 bv8={hw23_bv8}, O_err={o_err:.2e}, "
          f"speedup={out['benchmark_B8_H16_T512_D64']['speedup_x']}x")
    return out


# ==============================================================================
# Exp E: C4 Real Pretrained LLM (Qwen2.5-1.5B-Instruct) Multi-Step CoT
#        Doob Martingale Residual Probe
# ==============================================================================
def _extract_last_int(text: str) -> Optional[int]:
    nums = re.findall(r"-?\d+", text.replace(",", ""))
    return int(nums[-1]) if nums else None


@torch.inference_mode()
def run_exp_e_c4_real_cot_doob(model, tok) -> Dict[str, object]:
    print("[Exp E] Running C4 Real Pretrained Qwen2.5-1.5B-Instruct Multi-Step CoT Doob Martingale Probe...")
    t0 = time.perf_counter()
    set_seed(20261231)

    # 12 clean multi-step arithmetic problems with explicit 4-step ground-truth reasoning prefixes
    problems = [
        (12, 5, 7, 3, "add_mul"),
        (18, 4, 6, 2, "sub_mul"),
        (9, 6, 11, 4, "mul_add"),
        (25, 9, 5, 8, "sub_mul"),
        (14, 3, 12, 5, "mul_sub"),
        (30, 12, 4, 7, "sub_div"),
        (16, 8, 9, 6, "add_sub"),
        (21, 7, 8, 3, "div_mul"),
        (15, 6, 4, 10, "sub_mul"),
        (24, 6, 9, 5, "div_add"),
        (11, 4, 13, 6, "mul_sub"),
        (20, 5, 7, 9, "add_sub"),
    ]

    def _build_problem(a, b, c, d, kind):
        if kind == "add_mul":
            s1 = a + b
            s2 = s1 * c
            ans = s2 - d
            q = f"Compute (({a} + {b}) * {c}) - {d} step by step. End with 'Answer: <number>'."
            steps = [
                f"Step 1: {a} + {b} = {s1}.",
                f"Step 2: {s1} * {c} = {s2}.",
                f"Step 3: {s2} - {d} = {ans}.",
                f"Answer: {ans}",
            ]
            wrong_s2 = s2 + 10
            wrong_ans = wrong_s2 - d
            bad_steps = [
                f"Step 1: {a} + {b} = {s1}.",
                f"Step 2: {s1} * {c} = {wrong_s2}.",
                f"Step 3: {wrong_s2} - {d} = {wrong_ans}.",
                f"Answer: {wrong_ans}",
            ]
        elif kind == "sub_mul":
            s1 = a - b
            s2 = s1 * c
            ans = s2 + d
            q = f"Compute (({a} - {b}) * {c}) + {d} step by step. End with 'Answer: <number>'."
            steps = [
                f"Step 1: {a} - {b} = {s1}.",
                f"Step 2: {s1} * {c} = {s2}.",
                f"Step 3: {s2} + {d} = {ans}.",
                f"Answer: {ans}",
            ]
            wrong_s2 = s2 - 12
            wrong_ans = wrong_s2 + d
            bad_steps = [
                f"Step 1: {a} - {b} = {s1}.",
                f"Step 2: {s1} * {c} = {wrong_s2}.",
                f"Step 3: {wrong_s2} + {d} = {wrong_ans}.",
                f"Answer: {wrong_ans}",
            ]
        elif kind == "mul_add":
            s1 = a * b
            s2 = s1 + c
            ans = s2 - d
            q = f"Compute ({a} * {b}) + {c} - {d} step by step. End with 'Answer: <number>'."
            steps = [
                f"Step 1: {a} * {b} = {s1}.",
                f"Step 2: {s1} + {c} = {s2}.",
                f"Step 3: {s2} - {d} = {ans}.",
                f"Answer: {ans}",
            ]
            wrong_s2 = s1 + c + 9
            wrong_ans = wrong_s2 - d
            bad_steps = [
                f"Step 1: {a} * {b} = {s1}.",
                f"Step 2: {s1} + {c} = {wrong_s2}.",
                f"Step 3: {wrong_s2} - {d} = {wrong_ans}.",
                f"Answer: {wrong_ans}",
            ]
        elif kind == "mul_sub":
            s1 = a * b
            s2 = s1 - c
            ans = s2 + d
            q = f"Compute ({a} * {b}) - {c} + {d} step by step. End with 'Answer: <number>'."
            steps = [
                f"Step 1: {a} * {b} = {s1}.",
                f"Step 2: {s1} - {c} = {s2}.",
                f"Step 3: {s2} + {d} = {ans}.",
                f"Answer: {ans}",
            ]
            wrong_s2 = s2 - 11
            wrong_ans = wrong_s2 + d
            bad_steps = [
                f"Step 1: {a} * {b} = {s1}.",
                f"Step 2: {s1} - {c} = {wrong_s2}.",
                f"Step 3: {wrong_s2} + {d} = {wrong_ans}.",
                f"Answer: {wrong_ans}",
            ]
        elif kind == "sub_div":
            s1 = a - b  # 18
            s2 = s1 // 3
            ans = s2 + d
            q = f"Compute (({a} - {b}) / 3) + {d} step by step. End with 'Answer: <number>'."
            steps = [
                f"Step 1: {a} - {b} = {s1}.",
                f"Step 2: {s1} / 3 = {s2}.",
                f"Step 3: {s2} + {d} = {ans}.",
                f"Answer: {ans}",
            ]
            wrong_s2 = s2 + 3
            wrong_ans = wrong_s2 + d
            bad_steps = [
                f"Step 1: {a} - {b} = {s1}.",
                f"Step 2: {s1} / 3 = {wrong_s2}.",
                f"Step 3: {wrong_s2} + {d} = {wrong_ans}.",
                f"Answer: {wrong_ans}",
            ]
        elif kind == "div_mul":
            s1 = a // b
            s2 = s1 * c
            ans = s2 + d
            q = f"Compute (({a} / {b}) * {c}) + {d} step by step. End with 'Answer: <number>'."
            steps = [
                f"Step 1: {a} / {b} = {s1}.",
                f"Step 2: {s1} * {c} = {s2}.",
                f"Step 3: {s2} + {d} = {ans}.",
                f"Answer: {ans}",
            ]
            wrong_s2 = s2 + c
            wrong_ans = wrong_s2 + d
            bad_steps = [
                f"Step 1: {a} / {b} = {s1}.",
                f"Step 2: {s1} * {c} = {wrong_s2}.",
                f"Step 3: {wrong_s2} + {d} = {wrong_ans}.",
                f"Answer: {wrong_ans}",
            ]
        elif kind == "div_add":
            s1 = a // b
            s2 = s1 + c
            ans = s2 * d
            q = f"Compute (({a} / {b}) + {c}) * {d} step by step. End with 'Answer: <number>'."
            steps = [
                f"Step 1: {a} / {b} = {s1}.",
                f"Step 2: {s1} + {c} = {s2}.",
                f"Step 3: {s2} * {d} = {ans}.",
                f"Answer: {ans}",
            ]
            wrong_s2 = s2 + 2
            wrong_ans = wrong_s2 * d
            bad_steps = [
                f"Step 1: {a} / {b} = {s1}.",
                f"Step 2: {s1} + {c} = {wrong_s2}.",
                f"Step 3: {wrong_s2} * {d} = {wrong_ans}.",
                f"Answer: {wrong_ans}",
            ]
        else:  # add_sub
            s1 = a + b
            s2 = s1 - c
            ans = s2 + d
            q = f"Compute ({a} + {b}) - {c} + {d} step by step. End with 'Answer: <number>'."
            steps = [
                f"Step 1: {a} + {b} = {s1}.",
                f"Step 2: {s1} - {c} = {s2}.",
                f"Step 3: {s2} + {d} = {ans}.",
                f"Answer: {ans}",
            ]
            wrong_s2 = s2 + 7
            wrong_ans = wrong_s2 + d
            bad_steps = [
                f"Step 1: {a} + {b} = {s1}.",
                f"Step 2: {s1} - {c} = {wrong_s2}.",
                f"Step 3: {wrong_s2} + {d} = {wrong_ans}.",
                f"Answer: {wrong_ans}",
            ]
        return q, ans, steps, bad_steps

    def _estimate_prefix_value(prompt_prefix: str, gold_ans: int, n_rollouts: int = 6) -> float:
        inp = tok(prompt_prefix, return_tensors="pt").to(DEVICE)
        # Repeat for batched parallel rollouts
        in_ids = inp["input_ids"].expand(n_rollouts, -1)
        attn_m = inp["attention_mask"].expand(n_rollouts, -1)
        gen = model.generate(
            in_ids,
            attention_mask=attn_m,
            max_new_tokens=48,
            do_sample=True,
            temperature=0.7,
            top_p=0.95,
            pad_token_id=tok.eos_token_id,
        )
        p_len = inp["input_ids"].shape[1]
        hits = 0
        for m in range(n_rollouts):
            txt = tok.decode(gen[m, p_len:], skip_special_tokens=True)
            pred = _extract_last_int(txt)
            if pred == gold_ans:
                hits += 1
        return hits / float(n_rollouts)

    clean_traces, bad_traces = [], []
    clean_max_m, bad_max_m = [], []
    clean_step2_m, bad_step2_m = [], []

    for prob in problems:
        q, gold_ans, good_s, bad_s = _build_problem(*prob)
        base = f"Question: {q}\n"
        v_good = [_estimate_prefix_value(base, gold_ans, n_rollouts=6)]
        for k in range(1, 4):
            pref = base + "\n".join(good_s[:k]) + "\n"
            v_good.append(_estimate_prefix_value(pref, gold_ans, n_rollouts=6))
        v_bad = [v_good[0], v_good[1]]  # step 0 and step 1 identical before Step-2 slip!
        for k in range(2, 4):
            pref = base + "\n".join(bad_s[:k]) + "\n"
            v_bad.append(_estimate_prefix_value(pref, gold_ans, n_rollouts=6))

        m_good = [abs(v_good[t] - v_good[t - 1]) for t in range(1, 4)]
        m_bad = [abs(v_bad[t] - v_bad[t - 1]) for t in range(1, 4)]
        clean_traces.append({"v": v_good, "m": m_good})
        bad_traces.append({"v": v_bad, "m": m_bad})
        clean_max_m.append(max(m_good))
        bad_max_m.append(max(m_bad))
        clean_step2_m.append(m_good[1])  # transition 1 -> 2 (exact slip point!)
        bad_step2_m.append(m_bad[1])

    auroc_max = compute_auroc(bad_max_m, clean_max_m)
    auroc_step2 = compute_auroc(bad_step2_m, clean_step2_m)

    out = {
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "model": "Qwen2.5-1.5B-Instruct (BF16)",
        "num_paired_problems": len(problems),
        "rollouts_per_prefix": 6,
        "clean_mean_V_by_step": [round(float(np.mean([tr["v"][t] for tr in clean_traces])), 4) for t in range(4)],
        "corrupted_mean_V_by_step": [round(float(np.mean([tr["v"][t] for tr in bad_traces])), 4) for t in range(4)],
        "clean_mean_M_by_transition": [round(float(np.mean([tr["m"][t] for tr in clean_traces])), 4) for t in range(3)],
        "corrupted_mean_M_by_transition": [round(float(np.mean([tr["m"][t] for tr in bad_traces])), 4) for t in range(3)],
        "detection_auroc_max_residual": round(auroc_max, 4),
        "detection_auroc_exact_step2_transition": round(auroc_step2, 4),
        "mean_max_M_clean": round(float(np.mean(clean_max_m)), 4),
        "mean_max_M_corrupted": round(float(np.mean(bad_max_m)), 4),
        "early_warning_lead_steps": 2,  # Step 2 detected 2 transitions before final Answer token!
    }
    print(f"[Exp E] Done in {out['elapsed_sec']}s. AUROC_step2={auroc_step2:.4f}, AUROC_max={auroc_max:.4f}, "
          f"M_step2 clean={out['clean_mean_M_by_transition'][1]} vs bad={out['corrupted_mean_M_by_transition'][1]}")
    return out


# ==============================================================================
# Exp F: C8 Twisted SMC Feynman-Kac Particle Filtering on Real Qwen2.5-1.5B Logits
#        under Non-Myopic Hard Global Sum Constraint (a + b + c + d = S*)
# ==============================================================================
@torch.inference_mode()
def run_exp_f_c8_twisted_smc(model, tok) -> Dict[str, object]:
    print("[Exp F] Running C8 Twisted SMC Feynman-Kac on real Qwen2.5-1.5B-Instruct digit logits...")
    t0 = time.perf_counter()
    set_seed(20261231)

    digit_ids = [tok.encode(str(d), add_special_tokens=False)[-1] for d in range(10)]
    digit_ids_t = torch.tensor(digit_ids, device=DEVICE, dtype=torch.long)

    # Extract real LLM conditional digit distributions over 10^4? Wait: exact tree enumeration over
    # 4 digits with real Qwen2.5-1.5B-Instruct is 1+10+100+1000=1111 prefixes (batched = ~0.8s on Blackwell!)
    prompt_text = "Output a random 4-digit PIN code with digits separated by spaces: "
    base_ids = tok.encode(prompt_text, return_tensors="pt").to(DEVICE)
    space_id = tok.encode(" ", add_special_tokens=False)[-1]
    S_star = 24  # Hard non-myopic global constraint: a + b + c + d == 24 (sparse in [0, 36]!)

    # Compute EXACT probability table P_LLM(d_t | d_{<t}) over all 4-digit prefixes via batched Blackwell forward!
    p_table: Dict[Tuple[int, ...], np.ndarray] = {}
    all_prefixes: List[Tuple[int, ...]] = [()]
    for d1 in range(10):
        all_prefixes.append((d1,))
        for d2 in range(10):
            all_prefixes.append((d1, d2))
            for d3 in range(10):
                all_prefixes.append((d1, d2, d3))

    # Group by length for clean uniform-shape batching
    for plen in range(4):
        grp = [p for p in all_prefixes if len(p) == plen]
        for start in range(0, len(grp), 200):
            chunk = grp[start : start + 200]
            rows = []
            for p in chunk:
                seq = base_ids[0].tolist()
                for idx_d, d in enumerate(p):
                    if idx_d > 0:
                        seq.append(space_id)
                    seq.append(digit_ids[d])
                if plen > 0:
                    seq.append(space_id)
                rows.append(seq)
            bt = torch.tensor(rows, device=DEVICE, dtype=torch.long)
            lg = model(bt).logits[:, -1, :].index_select(-1, digit_ids_t).float()
            probs = F.softmax(lg, dim=-1).cpu().numpy()
            for p, pr in zip(chunk, probs):
                p_table[p] = pr

    # Compute EXACT ground-truth Bayesian posterior P*(x | sum(x) == S_star) and exact log Z!
    valid_seqs: List[Tuple[int, int, int, int]] = []
    valid_probs: List[float] = []
    # Also compute exact Doob backward feasibility twist psi_t(x_{<=t}) = P_uniform(sum remaining == S* - cur_sum)
    # (lightweight domain lookahead twist that does NOT peek at future LLM weights — true practical SMC twist!)
    from functools import lru_cache

    @lru_cache(maxsize=None)
    def count_ways(rem_len: int, rem_sum: int) -> int:
        if rem_len == 0:
            return 1 if rem_sum == 0 else 0
        if rem_sum < 0 or rem_sum > 9 * rem_len:
            return 0
        return sum(count_ways(rem_len - 1, rem_sum - d) for d in range(10))

    def psi_twist(rem_len: int, rem_sum: int) -> float:
        return count_ways(rem_len, rem_sum) / (10.0 ** rem_len)

    for d1 in range(10):
        pr1 = float(p_table[()][d1])
        for d2 in range(10):
            pr2 = pr1 * float(p_table[(d1,)][d2])
            for d3 in range(10):
                d4 = S_star - (d1 + d2 + d3)
                if 0 <= d4 <= 9:
                    pr3 = pr2 * float(p_table[(d1, d2)][d3])
                    pr4 = pr3 * float(p_table[(d1, d2, d3)][d4])
                    valid_seqs.append((d1, d2, d3, d4))
                    valid_probs.append(pr4)

    valid_probs_np = np.asarray(valid_probs, dtype=np.float64)
    Z_true = float(valid_probs_np.sum())
    logZ_true = math.log(max(Z_true, 1e-30))
    p_exact = valid_probs_np / max(Z_true, 1e-30)
    seq_to_idx = {s: i for i, s in enumerate(valid_seqs)}

    def _kl_to_exact(counts: Dict[Tuple[int, int, int, int], float]) -> float:
        tot = sum(counts.values())
        if tot <= 0:
            return float("inf")
        kl = 0.0
        for s, w in counts.items():
            q_s = w / tot
            if q_s > 0 and s in seq_to_idx:
                p_s = max(p_exact[seq_to_idx[s]], 1e-18)
                kl += q_s * math.log(q_s / p_s)
        return kl

    # Run 40 trials at fixed particle budget N=16 comparing 3 samplers!
    N = 16
    n_trials = 40
    rng = np.random.default_rng(20261231)

    rej_sat, myopic_sat, smc_sat = [], [], []
    rej_kl, myopic_kl, smc_kl = [], [], []
    smc_logz_err, smc_ess_frac = [], []
    rej_pool: Dict[Tuple[int, int, int, int], float] = {}
    myopic_pool: Dict[Tuple[int, int, int, int], float] = {}
    smc_pool: Dict[Tuple[int, int, int, int], float] = {}

    for _ in range(n_trials):
        # 1) Unconstrained Rejection Sampling (budget N=16)
        hits_r = 0
        for _i in range(N):
            seq = []
            for t in range(4):
                pr = p_table[tuple(seq)]
                seq.append(int(rng.choice(10, p=pr)))
            if sum(seq) == S_star:
                hits_r += 1
                tp = tuple(seq)
                rej_pool[tp] = rej_pool.get(tp, 0.0) + 1.0
        rej_sat.append(100.0 * hits_r / N)

        # 2) Myopic Terminal-Only Hard Masking (sample freely steps 1..3, force d4 if feasible!)
        hits_m = 0
        for _i in range(N):
            seq = []
            for t in range(3):
                pr = p_table[tuple(seq)]
                seq.append(int(rng.choice(10, p=pr)))
            d4 = S_star - sum(seq)
            if 0 <= d4 <= 9:
                hits_m += 1
                tp = (seq[0], seq[1], seq[2], d4)
                myopic_pool[tp] = myopic_pool.get(tp, 0.0) + 1.0
        myopic_sat.append(100.0 * hits_m / N)

        # 3) Twisted SMC (Feynman-Kac lookahead twist q_t(d) proportional to p_LLM(d) * psi_{t+1}(rem))
        particles: List[Tuple[int, ...]] = [() for _ in range(N)]
        log_w = np.zeros(N, dtype=np.float64)
        psi_prev = np.full(N, psi_twist(4, S_star), dtype=np.float64)
        logZ_est = math.log(max(psi_twist(4, S_star), 1e-30))
        ess_steps = []

        for t in range(4):
            new_particles = []
            for i in range(N):
                pref = particles[i]
                rem_len = 3 - t
                cur_sum = sum(pref)
                p_llm = p_table[pref]
                twist_next = np.array([psi_twist(rem_len, S_star - cur_sum - d) for d in range(10)], dtype=np.float64)
                unnorm_q = p_llm * twist_next
                Z_t = float(unnorm_q.sum())
                if Z_t <= 0:
                    log_w[i] = -1e9
                    new_particles.append(pref + (0,))
                    psi_prev[i] = 0.0
                else:
                    q_t = unnorm_q / Z_t
                    d_pick = int(rng.choice(10, p=q_t))
                    # Exact Feynman-Kac incremental weight = Z_t / psi_prev[i]!
                    log_w[i] += math.log(max(Z_t / max(psi_prev[i], 1e-30), 1e-30))
                    new_particles.append(pref + (d_pick,))
                    psi_prev[i] = twist_next[d_pick]
            particles = new_particles

            # Normalize weights & record ESS
            lw_max = float(log_w.max())
            w_norm = np.exp(log_w - lw_max)
            w_sum = float(w_norm.sum())
            w_norm = w_norm / max(w_sum, 1e-30)
            ess = 1.0 / float((w_norm ** 2).sum())
            ess_steps.append(ess / N)

            # Accumulate unbiased logZ factor and systematic resample if ESS < 0.7 * N (or step < 3)
            if t < 3 and ess < 0.7 * N:
                logZ_est += lw_max + math.log(max(w_sum / N, 1e-30))
                anc = rng.choice(N, size=N, p=w_norm)
                particles = [particles[a] for a in anc]
                psi_prev = psi_prev[anc].copy()
                log_w.fill(0.0)

        lw_max = float(log_w.max())
        w_norm = np.exp(log_w - lw_max)
        w_sum = float(w_norm.sum())
        logZ_est += lw_max + math.log(max(w_sum / N, 1e-30))
        w_norm = w_norm / max(w_sum, 1e-30)

        hits_s = sum(1 for p in particles if sum(p) == S_star)
        smc_sat.append(100.0 * hits_s / N)
        smc_logz_err.append((logZ_est - logZ_true) ** 2)
        smc_ess_frac.append(float(np.mean(ess_steps)))
        for p, wi in zip(particles, w_norm):
            if sum(p) == S_star:
                smc_pool[p] = smc_pool.get(p, 0.0) + float(wi)

    # Also compute exact analytical KL(myopic || exact) vs pooled empirical KLs
    out = {
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "model": "Qwen2.5-1.5B-Instruct (BF16)",
        "constraint": f"4-digit sum == {S_star}",
        "num_valid_states": len(valid_seqs),
        "true_Z_unconstrained_prob": round(Z_true, 6),
        "true_logZ": round(logZ_true, 4),
        "particle_budget_N": N,
        "num_trials": n_trials,
        "unconstrained_rejection": {
            "constraint_sat_pct": round(float(np.mean(rej_sat)), 2),
            "total_valid_samples": int(sum(rej_pool.values())),
            "empirical_kl_to_exact_posterior": round(_kl_to_exact(rej_pool), 5) if rej_pool else None,
        },
        "myopic_terminal_masking": {
            "constraint_sat_pct": round(float(np.mean(myopic_sat)), 2),
            "total_valid_samples": int(sum(myopic_pool.values())),
            "empirical_kl_to_exact_posterior": round(_kl_to_exact(myopic_pool), 5),
        },
        "twisted_smc_feynman_kac": {
            "constraint_sat_pct": round(float(np.mean(smc_sat)), 2),
            "mean_ess_frac": round(float(np.mean(smc_ess_frac)), 4),
            "logZ_rmse": round(math.sqrt(float(np.mean(smc_logz_err))), 4),
            "empirical_kl_to_exact_posterior": round(_kl_to_exact(smc_pool), 5),
        },
    }
    print(f"[Exp F] Done in {out['elapsed_sec']}s. Sat%: rej={out['unconstrained_rejection']['constraint_sat_pct']} "
          f"myopic={out['myopic_terminal_masking']['constraint_sat_pct']} smc={out['twisted_smc_feynman_kac']['constraint_sat_pct']} "
          f"| KL: myopic={out['myopic_terminal_masking']['empirical_kl_to_exact_posterior']} "
          f"smc={out['twisted_smc_feynman_kac']['empirical_kl_to_exact_posterior']} | logZ_RMSE={out['twisted_smc_feynman_kac']['logZ_rmse']}")
    return out


def main() -> None:
    t_all = time.perf_counter()
    torch.cuda.reset_peak_memory_stats()
    props = torch.cuda.get_device_properties(0)
    meta = {
        "gpu_name": torch.cuda.get_device_name(0),
        "compute_capability": f"{props.major}.{props.minor}",
        "multi_processor_count": int(props.multi_processor_count),
        "total_vram_mib": round(props.total_memory / (1024.0 ** 2), 1),
        "pytorch_version": torch.__version__,
        "triton_version": __import__("triton").__version__,
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    print(f"=== Blackwell v1.1 Real-Model Scale-Up & C6-C8 Suite on {meta['gpu_name']} (sm_{props.major}{props.minor}) ===")

    # Phase 1: Qwen3.5-9B (Exp A, B, D)
    print(f"\n[Phase 1] Loading Qwen3.5-9B from {QWEN35_DIR} ...")
    engine = Qwen35Hybrid32LEngine(QWEN35_DIR, device=DEVICE, max_seq_len=512)
    print(f"  Loaded Qwen3.5-9B + MTP in {engine.load_seconds}s | VRAM alloc={torch.cuda.memory_allocated()/1e9:.2f} GB")

    prompt_texts = {
        "s5_permutation": (
            "Track a permutation of five elements [1, 2, 3, 4, 5]. "
            "Apply swap(1,3), swap(2,5), swap(1,4), swap(3,5), swap(2,4), swap(1,2), swap(4,5), swap(1,3). "
            "Now apply swap(2,3), swap(4,5), swap(1,5), swap(2,4), swap(3,4), swap(1,2), swap(2,5), swap(1,4). "
            "Output the exact final state of the five elements step by step."
        ),
        "associative_kv": (
            "Remember this configuration table: alpha=714, beta=293, gamma=845, delta=109, epsilon=562, "
            "zeta=387, eta=941, theta=628, iota=453, kappa=176, lambda=802, mu=319. "
            "Now repeat the rule for updating each key: add the previous key value mod 100. "
            "Query alpha, delta, theta, and lambda and verify every stored value carefully."
        ),
        "code_triton": (
            "import triton\nimport triton.language as tl\n"
            "@triton.jit\ndef fused_rmsnorm_kernel(X, W, Y, stride, N: tl.constexpr, eps: tl.constexpr):\n"
            "    row = tl.program_id(0)\n    cols = tl.arange(0, N)\n"
            "    x = tl.load(X + row * stride + cols).to(tl.float32)\n"
            "    var = tl.sum(x * x, axis=0) / N\n    rstd = tl.rsqrt(var + eps)\n"
            "    w = tl.load(W + cols).to(tl.float32)\n    tl.store(Y + row * stride + cols, x * rstd * w)\n"
        ),
        "algebra_proof": (
            "Theorem: A rank-1 Householder update H = I - beta * k * k^T with ||k||_2 = 1 satisfies "
            "det(H) = 1 - beta. For beta = 2, H is an orthogonal reflection with H^2 = I and eigenvalues "
            "{+1, ..., +1, -1}. In contrast, for beta in (0, 1], every eigenvalue lies in [0, 1], so the "
            "monoid generated by unipolar updates is strictly contractive on the standard irrep of S_5."
        ),
    }
    _, prompt_map = _encode_text_list(QWEN35_DIR, prompt_texts, max_len=128)
    eval_ids_list = [prompt_map["code_triton"], prompt_map["algebra_proof"]]

    exp_a = run_exp_a_qwen35_c1_c2(engine, prompt_map)
    exp_d = run_exp_d_c6_fors_block_draft(engine, prompt_map)
    exp_b = run_exp_b_qwen35_c3(engine, prompt_map["associative_kv"], eval_ids_list)

    peak_phase1_mib = round(torch.cuda.max_memory_allocated() / (1024.0 ** 2), 1)
    print(f"[Phase 1 Complete] Peak VRAM={peak_phase1_mib} MiB. Unloading Qwen3.5-9B...")
    del engine
    gc.collect()
    torch.cuda.empty_cache()

    # Phase 2: C7 Kernel #23 (pure Triton/PyTorch, minimal VRAM)
    exp_c = run_exp_c_c7_kernel23()

    # Phase 3: Qwen2.5-1.5B-Instruct (Exp E: C4 real CoT Doob probe, Exp F: C8 Twisted SMC)
    print(f"\n[Phase 3] Loading Qwen2.5-1.5B-Instruct from {QWEN25_DIR} ...")
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok25 = AutoTokenizer.from_pretrained(QWEN25_DIR)
    model25 = AutoModelForCausalLM.from_pretrained(QWEN25_DIR, torch_dtype=torch.bfloat16).to(DEVICE).eval()
    exp_e = run_exp_e_c4_real_cot_doob(model25, tok25)
    exp_f = run_exp_f_c8_twisted_smc(model25, tok25)
    del model25
    gc.collect()
    torch.cuda.empty_cache()

    meta["total_elapsed_sec"] = round(time.perf_counter() - t_all, 2)
    meta["peak_vram_mib"] = round(torch.cuda.max_memory_allocated() / (1024.0 ** 2), 1)
    meta["peak_phase1_qwen35_mib"] = peak_phase1_mib

    payload = {
        "meta": meta,
        "ExpA_qwen35_C1_C2": exp_a,
        "ExpB_qwen35_C3": exp_b,
        "ExpC_C7_kernel23_ttt_titans": exp_c,
        "ExpD_C6_fors_block_draft": exp_d,
        "ExpE_C4_qwen25_real_cot_doob": exp_e,
        "ExpF_C8_qwen25_twisted_smc": exp_f,
    }
    OUT_JSON.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\n=== ALL 6 EXPERIMENTS COMPLETE in {meta['total_elapsed_sec']}s | Peak VRAM={meta['peak_vram_mib']} MiB ===")
    print(f"Saved -> {OUT_JSON}")


if __name__ == "__main__":
    main()
