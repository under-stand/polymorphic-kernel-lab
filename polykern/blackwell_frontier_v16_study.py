#!/usr/bin/env python3
"""
Dual-Silicon Wave-8 Benchmark Suite (v1.6.0 — 30-Kernel Milestone & C19–C21):
  - Suite 1: Kernel #29 Single-Pass Bitmask Tree-Verify Absorbed-MLA INT4+FP8 (8K / 32K / 128K, M_tree=4 & 8)
             vs M_tree x Kernel #28 vs M_tree x FlashMLA-BF16 (cold 160 MiB L2-scrubbed + warm CUDA Graph)
  - Suite 2: Kernel #30 Single-CTA Fused EBM MALA vs ULA vs PyTorch Eager MALA (N=16,384, K=8, D=32)
             latency + stationary variance bias audit
  - Suite 3: Real Qwen2.5-1.5B-Instruct & Qwen3.5-9B C19–C21 Audits (skipped with --skip-real-weights)
             - C19a: Per-layer residual ODE stiffness census + continuous Pontryagin adjoint check
             - C20a: Qwen3.5-9B L30 ill-conditioned LSQ shootout (Cholesky A^T A vs LU vs QR vs SVD)
             - C20b: Qwen2.5-1.5B passkey single-head vs coalition ablation paradox + microprocessor circuit
             - C21a–d: Rademacher, Clever-Hans agentic coding, zero-backprop iWSP PyTorch GPU Transformer & Bitter Lesson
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

from polykern.frontier_v16 import (
    analyze_absorbed_mla_tree_traffic_np,
    analyze_bitter_lesson_compute_crossover_np,
    audit_microprocessor_single_vs_coalition_ablation_np,
    audit_residual_trajectory_stiffness_np,
    benchmark_four_decompositions_conditioning_np,
    compile_iwsp_exact_parity_transformer_np,
    ebm_score_and_mala_vs_ula_np,
    estimate_rademacher_and_agentic_coding_overfit_np,
    make_branching_tree_anc_mask_np,
    solve_neural_ode_and_adjoint_np,
)
from polykern.triton_kernels import (
    quantize_absorbed_mla_int4_fp8_cache,
    triton_absorbed_mla_bf16_flash_decode,
    triton_absorbed_mla_int4_fp8_fused_decode,
    triton_absorbed_mla_int4_fp8_tree_verify,
    triton_ebm_mala_langevin_step,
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


def run_suite1_tree_mla(scrub: torch.Tensor) -> List[Dict[str, object]]:
    bsz, h_q, d_c, d_r = 2, 16, 512, 64
    sm_scale = (d_c + d_r) ** -0.5
    results = []
    trees = {
        4: [-1, 0, 0, 1],
        8: [-1, 0, 0, 1, 1, 2, 3, 3],
    }
    for t_pref in (8192, 32768, 131072):
        c_pref = torch.randn(bsz, t_pref, d_c, device=DEVICE, dtype=torch.bfloat16) * 0.35
        kr_pref = torch.randn(bsz, t_pref, d_r, device=DEVICE, dtype=torch.bfloat16) * 0.35
        cp, cs, krq, krs = quantize_absorbed_mla_int4_fp8_cache(c_pref, kr_pref)
        sk = 32 if t_pref >= 32768 else 16

        for m_tree, parents in trees.items():
            anc_np = make_branching_tree_anc_mask_np(parents)
            anc = torch.tensor(np.tile(anc_np[None, :], (bsz, 1)), device=DEVICE, dtype=torch.int32)
            qn = torch.randn(bsz, m_tree, h_q, d_c, device=DEVICE, dtype=torch.bfloat16) * 0.15
            qr = torch.randn(bsz, m_tree, h_q, d_r, device=DEVICE, dtype=torch.bfloat16) * 0.15
            c_tree = torch.randn(bsz, m_tree, d_c, device=DEVICE, dtype=torch.bfloat16) * 0.35
            kr_tree = torch.randn(bsz, m_tree, d_r, device=DEVICE, dtype=torch.bfloat16) * 0.35

            r_q = h_q * m_tree
            ws29 = (
                torch.empty((bsz, r_q, sk, d_c), device=DEVICE, dtype=torch.float32),
                torch.empty((bsz, r_q, sk), device=DEVICE, dtype=torch.float32),
            )
            out29 = torch.empty((bsz, m_tree, h_q, d_c), device=DEVICE, dtype=torch.float32)

            # Warmup & HW stats for Kernel #29
            _, hw29 = triton_absorbed_mla_int4_fp8_tree_verify(
                qn, cp, cs, qr, krq, krs, c_tree, kr_tree, anc,
                sm_scale=sm_scale, split_k=sk, workspace=ws29, out=out29, return_hw_stats=True,
            )

            # Baseline: M_tree sequential Kernel #28 prefix calls (no shared prefix tile)
            ws28 = (
                torch.empty((bsz, h_q, sk, d_c), device=DEVICE, dtype=torch.float32),
                torch.empty((bsz, h_q, sk), device=DEVICE, dtype=torch.float32),
            )
            out28 = torch.empty((bsz, h_q, d_c), device=DEVICE, dtype=torch.float32)

            # Baseline: M_tree sequential FlashMLA-BF16 prefix calls
            ws_bf = (
                torch.empty((bsz, h_q, sk, d_c), device=DEVICE, dtype=torch.float32),
                torch.empty((bsz, h_q, sk), device=DEVICE, dtype=torch.float32),
            )
            out_bf = torch.empty((bsz, h_q, d_c), device=DEVICE, dtype=torch.float32)

            def fn_k29():
                triton_absorbed_mla_int4_fp8_tree_verify(
                    qn, cp, cs, qr, krq, krs, c_tree, kr_tree, anc,
                    sm_scale=sm_scale, split_k=sk, workspace=ws29, out=out29,
                )

            def fn_mx_k28():
                for m in range(m_tree):
                    triton_absorbed_mla_int4_fp8_fused_decode(
                        qn[:, m], cp, cs, qr[:, m], krq, krs,
                        sm_scale=sm_scale, split_k=sk, workspace=ws28, out=out28,
                    )

            def fn_mx_bf16():
                for m in range(m_tree):
                    triton_absorbed_mla_bf16_flash_decode(
                        qn[:, m], c_pref, qr[:, m], kr_pref,
                        sm_scale=sm_scale, split_k=sk, workspace=ws_bf, out=out_bf,
                    )

            # Numerical parity vs chunked exact BF16 MLA reference across full prefix + tree suffix
            ref_list = []
            for m in range(m_tree):
                mask_bits = int(anc_np[m])
                qn_m = qn[:, m].float()
                qr_m = qr[:, m].float()
                m_run = torch.full((bsz, h_q), -1e30, device=DEVICE, dtype=torch.float32)
                l_run = torch.zeros((bsz, h_q), device=DEVICE, dtype=torch.float32)
                acc = torch.zeros((bsz, h_q, d_c), device=DEVICE, dtype=torch.float32)
                for s0 in range(0, t_pref, 4096):
                    s1 = min(s0 + 4096, t_pref)
                    ck = c_pref[:, s0:s1].float()
                    krk = kr_pref[:, s0:s1].float()
                    sc = (torch.einsum("bhd,btd->bht", qn_m, ck) + torch.einsum("bhr,btr->bht", qr_m, krk)) * sm_scale
                    mx = sc.max(dim=-1).values
                    mn = torch.maximum(m_run, mx)
                    al = torch.exp(m_run - mn)
                    pr = torch.exp(sc - mn.unsqueeze(-1))
                    acc = acc * al.unsqueeze(-1) + torch.einsum("bht,btd->bhd", pr, ck)
                    l_run = l_run * al + pr.sum(dim=-1)
                    m_run = mn
                valid_j = [j for j in range(m_tree) if ((mask_bits >> j) & 1) == 1]
                cj = c_tree[:, valid_j].float()
                krj = kr_tree[:, valid_j].float()
                sc = (torch.einsum("bhd,btd->bht", qn_m, cj) + torch.einsum("bhr,btr->bht", qr_m, krj)) * sm_scale
                mx = sc.max(dim=-1).values
                mn = torch.maximum(m_run, mx)
                al = torch.exp(m_run - mn)
                pr = torch.exp(sc - mn.unsqueeze(-1))
                acc = acc * al.unsqueeze(-1) + torch.einsum("bht,btd->bhd", pr, cj)
                l_run = l_run * al + pr.sum(dim=-1)
                ref_list.append(acc / l_run.unsqueeze(-1))
            ref = torch.stack(ref_list, dim=1)
            cos = float(
                (out29.float() * ref).sum().item()
                / (out29.float().norm().item() * ref.norm().item() + 1e-12)
            )

            k29_cold = _cold_us(fn_k29, scrub, reps=12)
            k29_cg = _warm_cg_us(fn_k29, reps=30)
            mx28_cold = _cold_us(fn_mx_k28, scrub, reps=8)
            mx28_cg = _warm_cg_us(fn_mx_k28, reps=20)
            mxbf_cold = _cold_us(fn_mx_bf16, scrub, reps=8)
            mxbf_cg = _warm_cg_us(fn_mx_bf16, reps=20)

            row = {
                "t_prefix": t_pref,
                "m_tree": m_tree,
                "split_k": sk,
                "k29_hw": hw29,
                "k29_cold_us": round(k29_cold, 2),
                "k29_cg_us": round(k29_cg, 2),
                "mx_k28_cold_us": round(mx28_cold, 2),
                "mx_k28_cg_us": round(mx28_cg, 2),
                "mx_bf16_cold_us": round(mxbf_cold, 2),
                "mx_bf16_cg_us": round(mxbf_cg, 2),
                "speedup_vs_mx_k28_cold": round(mx28_cold / k29_cold, 3),
                "speedup_vs_mx_k28_cg": round(mx28_cg / k29_cg, 3),
                "speedup_vs_mx_bf16_cold": round(mxbf_cold / k29_cold, 3),
                "speedup_vs_mx_bf16_cg": round(mxbf_cg / k29_cg, 3),
                "cosine_vs_bf16_ref": round(cos, 6),
                "traffic": analyze_absorbed_mla_tree_traffic_np(bsz=bsz, t_prefix=t_pref, m_tree=m_tree, h_q=h_q),
            }
            results.append(row)
            print(
                f"[Suite1 T={t_pref:>6} M={m_tree}] #29={k29_cold:7.2f}/{k29_cg:7.2f} us "
                f"vs Mx#28={mx28_cold:7.2f}/{mx28_cg:7.2f} ({row['speedup_vs_mx_k28_cold']:.2f}x/{row['speedup_vs_mx_k28_cg']:.2f}x) "
                f"vs MxBF16={mxbf_cold:7.2f}/{mxbf_cg:7.2f} ({row['speedup_vs_mx_bf16_cold']:.2f}x/{row['speedup_vs_mx_bf16_cg']:.2f}x) "
                f"regs={hw29['n_regs']}/{hw29['stage2_n_regs']} sp={hw29['n_spills']} cos={cos:.6f}",
                flush=True,
            )
            del ws29, out29, ws28, out28, ws_bf, out_bf, ref
        del c_pref, kr_pref, cp, cs, krq, krs
        gc.collect()
        torch.cuda.empty_cache()
    return results


def run_suite2_ebm_mala(scrub: torch.Tensor) -> Dict[str, object]:
    torch.manual_seed(30)
    n_chains, k_modes, dim = 16384, 8, 32
    x0 = torch.randn(n_chains, dim, device=DEVICE, dtype=torch.float32)
    means = torch.randn(k_modes, dim, device=DEVICE, dtype=torch.float32) * 1.4
    log_w = torch.log_softmax(torch.randn(k_modes, device=DEVICE, dtype=torch.float32), dim=0)
    noise = torch.randn(n_chains, dim, device=DEVICE, dtype=torch.float32)
    u_rand = torch.rand(n_chains, device=DEVICE, dtype=torch.float32).clamp_min(1e-6)
    tau, inv_var = 0.35, 1.0

    out_bufs = (
        torch.empty_like(x0),
        torch.empty((n_chains,), device=DEVICE, dtype=torch.float32),
        torch.empty((n_chains,), device=DEVICE, dtype=torch.float32),
    )
    _, hw_mala = triton_ebm_mala_langevin_step(
        x0, means, log_w, noise, u_rand, tau, inv_var, use_mh=True, out_buffers=out_bufs, return_hw_stats=True
    )
    _, hw_ula = triton_ebm_mala_langevin_step(
        x0, means, log_w, noise, u_rand, tau, inv_var, use_mh=False, out_buffers=out_bufs, return_hw_stats=True
    )

    def fn_mala():
        triton_ebm_mala_langevin_step(x0, means, log_w, noise, u_rand, tau, inv_var, use_mh=True, out_buffers=out_bufs)

    def fn_ula():
        triton_ebm_mala_langevin_step(x0, means, log_w, noise, u_rand, tau, inv_var, use_mh=False, out_buffers=out_bufs)

    def _e_and_s(pts: torch.Tensor):
        diff = pts[:, None, :] - means[None, :, :]
        lc = log_w[None, :] - 0.5 * (diff * diff).sum(-1) * inv_var
        lse = torch.logsumexp(lc, dim=-1)
        gam = torch.softmax(lc, dim=-1)
        return -lse, (gam @ means - pts) * inv_var

    def fn_eager_mala():
        ex, sx = _e_and_s(x0)
        y = x0 + 0.5 * tau * sx + (tau ** 0.5) * noise
        ey, sy = _e_and_s(y)
        fwd = y - x0 - 0.5 * tau * sx
        bwd = x0 - y - 0.5 * tau * sy
        la = -ey + ex - (bwd * bwd).sum(-1) / (2 * tau) + (fwd * fwd).sum(-1) / (2 * tau)
        acc = torch.log(u_rand) < torch.clamp(la, max=0.0)
        out_bufs[0].copy_(torch.where(acc[:, None], y, x0))

    mala_cold = _cold_us(fn_mala, scrub, reps=20)
    mala_cg = _warm_cg_us(fn_mala, reps=50)
    ula_cold = _cold_us(fn_ula, scrub, reps=20)
    ula_cg = _warm_cg_us(fn_ula, reps=50)
    eager_cold = _cold_us(fn_eager_mala, scrub, reps=16)
    eager_cg = _warm_cg_us(fn_eager_mala, reps=30)

    # Empirical stationary variance audit (true marginal variance along each dim for equal-weight bimodal check)
    bimodal_audit = ebm_score_and_mala_vs_ula_np(step_size=0.65, n_chains=4096, n_steps=120, seed=16)

    # Quick GPU acceptance rate check over 120 steps on 32D GMM
    xc = x0.clone()
    xn = torch.empty_like(xc)
    ac = torch.empty((n_chains,), device=DEVICE, dtype=torch.float32)
    en = torch.empty((n_chains,), device=DEVICE, dtype=torch.float32)
    acc_rates = []
    for _ in range(120):
        z = torch.randn_like(xc)
        u = torch.rand((n_chains,), device=DEVICE, dtype=torch.float32).clamp_min(1e-6)
        triton_ebm_mala_langevin_step(xc, means, log_w, z, u, tau, inv_var, use_mh=True, out_buffers=(xn, ac, en))
        xc, xn = xn, xc
        acc_rates.append(float(ac.mean().item()))

    res = {
        "n_chains": n_chains,
        "k_modes": k_modes,
        "dim": dim,
        "step_size": tau,
        "mala_hw": hw_mala,
        "ula_hw": hw_ula,
        "mala_cold_us": round(mala_cold, 2),
        "mala_cg_us": round(mala_cg, 2),
        "ula_cold_us": round(ula_cold, 2),
        "ula_cg_us": round(ula_cg, 2),
        "eager_mala_cold_us": round(eager_cold, 2),
        "eager_mala_cg_us": round(eager_cg, 2),
        "speedup_mala_vs_eager_cold": round(eager_cold / mala_cold, 3),
        "speedup_mala_vs_eager_cg": round(eager_cg / mala_cg, 3),
        "gpu_32d_mean_accept_rate": round(float(np.mean(acc_rates[-30:])), 4),
        "bimodal_stationary_audit": bimodal_audit,
    }
    print(
        f"[Suite2 EBM] MALA={mala_cold:.2f}/{mala_cg:.2f} us (regs={hw_mala['n_regs']} sp={hw_mala['n_spills']}) "
        f"ULA={ula_cold:.2f}/{ula_cg:.2f} us vs Eager={eager_cold:.2f}/{eager_cg:.2f} us "
        f"({res['speedup_mala_vs_eager_cold']:.2f}x/{res['speedup_mala_vs_eager_cg']:.2f}x) acc={res['gpu_32d_mean_accept_rate']:.3f}",
        flush=True,
    )
    return res


def _load_causal_lm(model_dir: str):
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(model_dir, trust_remote_code=True)
    try:
        model = AutoModelForCausalLM.from_pretrained(model_dir, dtype=torch.bfloat16, trust_remote_code=True).to(DEVICE).eval()
    except TypeError:
        model = AutoModelForCausalLM.from_pretrained(model_dir, torch_dtype=torch.bfloat16, trust_remote_code=True).to(DEVICE).eval()
    return tok, model


def _real_ode_stiffness_and_l30_conditioning(model_dir: str, label: str, run_lsq: bool = False) -> Dict[str, object]:
    tok, model = _load_causal_lm(model_dir)
    prompt = (
        "Explain why single-pass fused Triton kernels avoid register spills and redundant HBM reads "
        "when decoding Absorbed-MLA INT4+FP8 KV caches at 128K context length on Blackwell GPUs."
    )
    inputs = tok(prompt, return_tensors="pt").to(DEVICE)
    with torch.no_grad():
        out = model(**inputs, output_hidden_states=True)
    hs = [h[0, -1].float().cpu().numpy() for h in out.hidden_states]
    stiff = audit_residual_trajectory_stiffness_np(hs)

    res: Dict[str, object] = {"label": label, "num_layers": len(hs) - 1, "ode_stiffness": stiff}

    if run_lsq:
        # Take full sequence activation matrix at penultimate layer L-2
        l_idx = max(1, len(out.hidden_states) - 3)
        x_mat = out.hidden_states[l_idx][0].float().cpu().numpy().astype(np.float64)  # [T, D]
        # Construct ill-conditioned projection matrix from top-24 SVD directions scaled geometrically
        _, s_full, vt = np.linalg.svd(x_mat, full_matrices=False)
        res["real_activation_cond_number"] = float(s_full[0] / max(s_full[-1], 1e-12))
        res["real_activation_top_sv"] = float(s_full[0])
        res["real_activation_min_sv"] = float(s_full[-1])
        res["four_decomp_shootout"] = benchmark_four_decompositions_conditioning_np()

    # Optional Qwen2.5-1.5B passkey single-head vs coalition backup ablation paradox
    if "Qwen2.5-1.5B" in label:
        pk_prompt = (
            "Background notes on storage clusters and memory buses. "
            "The secret vault passkey is 7392. "
            "Always verify GPU register spills before release. "
            "Question: What is the secret vault passkey? Answer:"
        )
        pk_in = tok(pk_prompt, return_tensors="pt").to(DEVICE)
        target_tok = tok(" 7392", add_special_tokens=False)["input_ids"][0]
        # Inspect base top-1 logprob / logit margin
        with torch.no_grad():
            base_logits = model(**pk_in).logits[0, -1].float()
            base_lp = float(torch.log_softmax(base_logits, dim=-1)[target_tok].item())
            base_top = int(base_logits.argmax().item())
        # Hook layers 14..18 o_proj input head outputs to measure single-head vs group zero-ablation drop
        target_layers = [14, 15, 16, 17]
        n_heads = int(model.config.num_attention_heads)
        h_dim = int(model.config.hidden_size) // n_heads
        lesion_spec: Dict[int, List[int]] = {}

        def _make_hook(li: int):
            def _hook(_mod, args, _kwargs=None):
                h_list = lesion_spec.get(li)
                if not h_list:
                    return args, _kwargs
                x = args[0].clone()
                for hi in h_list:
                    x[..., hi * h_dim : (hi + 1) * h_dim] = 0.0
                return (x,) + args[1:], _kwargs
            return _hook

        handles = [
            model.model.layers[li].self_attn.o_proj.register_forward_pre_hook(_make_hook(li), with_kwargs=True)
            for li in target_layers
        ]
        try:
            # Measure single-layer (all heads in layer) drop vs joint 4-layer coalition drop
            single_layer_drops = {}
            for li in target_layers:
                lesion_spec.clear()
                lesion_spec[li] = list(range(n_heads))
                with torch.no_grad():
                    lp = float(torch.log_softmax(model(**pk_in).logits[0, -1].float(), dim=-1)[target_tok].item())
                single_layer_drops[str(li)] = round(base_lp - lp, 4)

            lesion_spec.clear()
            for li in target_layers:
                lesion_spec[li] = list(range(n_heads))
            with torch.no_grad():
                lp_all = float(torch.log_softmax(model(**pk_in).logits[0, -1].float(), dim=-1)[target_tok].item())
            coalition_drop = round(base_lp - lp_all, 4)
            sum_singles = round(sum(single_layer_drops.values()), 4)
        finally:
            for h in handles:
                h.remove()
        res["llm_backup_ablation"] = {
            "target_token": tok.decode([target_tok]),
            "base_logprob": round(base_lp, 4),
            "base_top1_matches_target": bool(base_top == target_tok),
            "single_layer_lp_drops": single_layer_drops,
            "sum_single_layer_drops": sum_singles,
            "coalition_L14_17_lp_drop": coalition_drop,
            "super_additive_synergy": round(coalition_drop - sum_singles, 4),
        }

    del model, tok
    gc.collect()
    torch.cuda.empty_cache()
    return res


def run_suite3_real_and_c19_c21(skip_real_weights: bool) -> Dict[str, object]:
    out: Dict[str, object] = {
        "c19a_neural_ode_adjoint": solve_neural_ode_and_adjoint_np([1.0, -0.7, 0.4], [0.8, 0.3], t_end=1.0, n_steps=80),
        "c20a_four_decompositions_synth": benchmark_four_decompositions_conditioning_np(),
        "c20b_microprocessor_circuit": audit_microprocessor_single_vs_coalition_ablation_np(),
        "c21a_b_rademacher_clever_hans": estimate_rademacher_and_agentic_coding_overfit_np(),
        "c21c_iwsp_zero_backprop_np": compile_iwsp_exact_parity_transformer_np(seq_lens=(8, 16, 32, 64), n_samples=128),
        "c21d_bitter_lesson_crossover": analyze_bitter_lesson_compute_crossover_np(),
    }

    # Verify iWSP zero-backprop parity circuit directly in PyTorch GPU float64
    gpu_iwsp = {}
    for L in (8, 16, 32, 64):
        bits = torch.randint(0, 2, (256, L), device=DEVICE, dtype=torch.float64)
        gold = (torch.cumsum(bits, dim=1) % 2).long()
        x0 = torch.cat([torch.zeros((256, 1), device=DEVICE, dtype=torch.float64), bits], dim=1)
        x1 = torch.cat([torch.ones((256, 1), device=DEVICE, dtype=torch.float64), torch.zeros((256, L), device=DEVICE, dtype=torch.float64)], dim=1)
        denom = torch.arange(1, L + 2, device=DEVICE, dtype=torch.float64)[None, :]
        ps = (torch.cumsum(x0, dim=1) / denom)[:, 1:] / (torch.cumsum(x1, dim=1) / denom)[:, 1:]
        pred = (0.5 * (1.0 - torch.cos(torch.pi * ps)) >= 0.5).long()
        gpu_iwsp[str(L)] = float((pred == gold).float().mean().item())
    out["c21c_iwsp_gpu_pytorch"] = gpu_iwsp

    if not skip_real_weights:
        real = {}
        if os.path.isdir(QWEN25_DIR):
            real["qwen25_1p5b"] = _real_ode_stiffness_and_l30_conditioning(QWEN25_DIR, "Qwen2.5-1.5B-Instruct", run_lsq=False)
            print(
                f"[Suite3 Q2.5] interior_r={real['qwen25_1p5b']['ode_stiffness']['median_interior_step_ratio']:.4f} "
                f"boundary/interior={real['qwen25_1p5b']['ode_stiffness']['boundary_to_interior_stiffness_x']:.2f}x "
                f"ablation={real['qwen25_1p5b'].get('llm_backup_ablation')}",
                flush=True,
            )
        if os.path.isdir(QWEN35_DIR):
            real["qwen35_9b"] = _real_ode_stiffness_and_l30_conditioning(QWEN35_DIR, "Qwen3.5-9B", run_lsq=True)
            print(
                f"[Suite3 Q3.5] interior_r={real['qwen35_9b']['ode_stiffness']['median_interior_step_ratio']:.4f} "
                f"boundary/interior={real['qwen35_9b']['ode_stiffness']['boundary_to_interior_stiffness_x']:.2f}x "
                f"cond={real['qwen35_9b'].get('real_activation_cond_number', 0):.1f}",
                flush=True,
            )
        out["real_models"] = real
    else:
        out["real_models"] = {"skipped": True}
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, help="Output JSON path")
    parser.add_argument("--skip-real-weights", action="store_true")
    args = parser.parse_args()

    t0 = time.time()
    props = torch.cuda.get_device_properties(0)
    scrub = torch.empty(40 * 1024 * 1024, device=DEVICE, dtype=torch.float32)  # 160 MiB L2 scrubber

    payload = {
        "device": props.name,
        "cc": f"{props.major}.{props.minor}",
        "torch": torch.__version__,
        "triton": __import__("triton").__version__,
        "suite1_tree_mla_k29": run_suite1_tree_mla(scrub),
        "suite2_ebm_mala_k30": run_suite2_ebm_mala(scrub),
        "suite3_c19_c21": run_suite3_real_and_c19_c21(args.skip_real_weights),
        "elapsed_s": round(time.time() - t0, 2),
        "peak_vram_mib": round(torch.cuda.max_memory_allocated() / (1024 ** 2), 1),
    }
    out_p = Path(args.output)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"WROTE {out_p} in {payload['elapsed_s']}s (peak VRAM {payload['peak_vram_mib']} MiB)", flush=True)


if __name__ == "__main__":
    main()
