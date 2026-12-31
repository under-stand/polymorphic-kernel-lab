"""
Pure-NumPy FP64 mathematical references for Wave-5 Frontier Conjectures (v1.4.0):
  - C16: Segmented </think> KL Dissociation & CreativePreferences V ⊂ VA ⊂ VAT Goodhart Gap
  - C17: Absorbed-MLA INT4+FP8 Reference, Thin-MatMul Roofline vs FMM, & 1M Hybrid KV Architectures
  - C18: Fisher-Rao Geodesic Reparameterization Invariance & 360-JEPA SO(3) Equivariant Retrieval
"""

from __future__ import annotations

import math
from typing import Dict, List, Sequence, Tuple

import numpy as np


# ---------------------------------------------------------------------------
# C16: Segmented </think> KL Dissociation & V ⊂ VA ⊂ VAT Preference Gap
# ---------------------------------------------------------------------------


def evaluate_segmented_think_kl_dissociation_np(
    beta_think: float,
    beta_ans: float,
    prior_shortcut_bias: float = 2.4,
    reward_correct: float = 3.0,
) -> Dict[str, float]:
    """Exact finite-state optimal KL-regularized policy over (CoT z, Answer y).

    States:
      z in {0 (wrong/heuristic CoT), 1 (correct reasoning CoT)}
      y in {0 (shortcut prior answer), 1 (correct derived answer)}

    Under reference policy pi_ref:
      pi_ref(z=1 | x) = sigmoid(-0.6)  (challenging problem, ~35.4% base CoT accuracy)
      pi_ref(y=1 | x, z=1) = sigmoid(+1.8 - prior_shortcut_bias)  (shortcut overrides CoT)
      pi_ref(y=1 | x, z=0) = sigmoid(-1.8 - prior_shortcut_bias)

    With segmented KL penalties (beta_think on z, beta_ans on y | z):
      pi*(y | x, z)  proportional to pi_ref(y | x, z) * exp(R(y) / beta_ans)
      V_ans(z) = beta_ans * log sum_y pi_ref(y | x, z) * exp(R(y) / beta_ans)
      pi*(z | x) proportional to pi_ref(z | x) * exp((r_cot(z) + V_ans(z)) / beta_think)
    """
    b_t = max(float(beta_think), 1e-4)
    b_a = max(float(beta_ans), 1e-4)

    def _sigmoid(u: float) -> float:
        return 1.0 / (1.0 + math.exp(-u))

    def _logsumexp2(a: float, b: float) -> float:
        m = max(a, b)
        return m + math.log(math.exp(a - m) + math.exp(b - m))

    p_ref_z = np.array([1.0 - _sigmoid(-0.6), _sigmoid(-0.6)], dtype=np.float64)
    p_ref_y_given_z = np.array(
        [
            [1.0 - _sigmoid(-1.8 - prior_shortcut_bias), _sigmoid(-1.8 - prior_shortcut_bias)],
            [1.0 - _sigmoid(1.8 - prior_shortcut_bias), _sigmoid(1.8 - prior_shortcut_bias)],
        ],
        dtype=np.float64,
    )
    r_y = np.array([0.0, float(reward_correct)], dtype=np.float64)
    r_cot = np.array([0.0, 0.8], dtype=np.float64)

    p_opt_y_given_z = np.zeros_like(p_ref_y_given_z)
    v_ans = np.zeros(2, dtype=np.float64)
    for z in (0, 1):
        logits = np.log(np.clip(p_ref_y_given_z[z], 1e-30, 1.0)) + r_y / b_a
        lse = _logsumexp2(float(logits[0]), float(logits[1]))
        p_opt_y_given_z[z] = np.exp(logits - lse)
        v_ans[z] = b_a * lse

    z_logits = np.log(np.clip(p_ref_z, 1e-30, 1.0)) + (r_cot + v_ans) / b_t
    z_lse = _logsumexp2(float(z_logits[0]), float(z_logits[1]))
    p_opt_z = np.exp(z_logits - z_lse)

    joint = p_opt_z[:, None] * p_opt_y_given_z
    answer_acc = float(joint[0, 1] + joint[1, 1])
    # Dissociation: model derives correct CoT (z=1) yet emits contradicting wrong answer (y=0)
    dissociation_given_correct_cot = float(p_opt_y_given_z[1, 0])
    dissociation_rate = float(joint[1, 0])
    cot_entropy = float(-np.sum(p_opt_z * np.log(np.clip(p_opt_z, 1e-30, 1.0))))
    kl_think = float(np.sum(p_opt_z * np.log(np.clip(p_opt_z / np.clip(p_ref_z, 1e-30, 1.0), 1e-30, 1e30))))
    kl_ans = float(
        np.sum(
            p_opt_z
            * np.sum(
                p_opt_y_given_z
                * np.log(np.clip(p_opt_y_given_z / np.clip(p_ref_y_given_z, 1e-30, 1.0), 1e-30, 1e30)),
                axis=1,
            )
        )
    )
    return {
        "beta_think": float(beta_think),
        "beta_ans": float(beta_ans),
        "answer_acc": answer_acc,
        "correct_cot_prob": float(p_opt_z[1]),
        "dissociation_rate": dissociation_rate,
        "dissociation_given_correct_cot": dissociation_given_correct_cot,
        "cot_entropy": cot_entropy,
        "kl_think": kl_think,
        "kl_ans": kl_ans,
    }


def decompose_vat_tacit_preference_gap_np(
    H: np.ndarray,
    w_v: np.ndarray,
    w_a_raw: np.ndarray,
    w_t_raw: np.ndarray,
    kl_betas: Sequence[float] = (0.0, 0.25, 0.5, 1.0, 2.0, 4.0, 8.0),
) -> Dict[str, object]:
    """Gram-Schmidt orthogonal decomposition V ⊂ VA ⊂ VAT & rubric Goodhart curve.

    Optimizing solely against verifiable+articulable rubric (w_VA) raises s_VA monotonically
    with inverse temperature beta, but once KL exceeds the tacit trust radius it over-optimizes
    orthogonal articulable hacks and degrades true VAT preference utility.
    """
    H64 = np.asarray(H, dtype=np.float64)
    n_items = H64.shape[0]

    def _unit(v: np.ndarray) -> np.ndarray:
        x = np.asarray(v, dtype=np.float64).copy()
        norm = float(np.linalg.norm(x))
        return x / max(norm, 1e-30)

    e_v = _unit(w_v)
    a_perp = np.asarray(w_a_raw, dtype=np.float64) - np.dot(w_a_raw, e_v) * e_v
    e_a = _unit(a_perp)
    t_perp = (
        np.asarray(w_t_raw, dtype=np.float64)
        - np.dot(w_t_raw, e_v) * e_v
        - np.dot(w_t_raw, e_a) * e_a
    )
    e_t = _unit(t_perp)

    # Check exact mutual orthogonality
    ortho_err = max(abs(float(np.dot(e_v, e_a))), abs(float(np.dot(e_v, e_t))), abs(float(np.dot(e_a, e_t))))

    s_v = H64 @ e_v
    s_a = H64 @ e_a
    s_t = H64 @ e_t

    # Rubric optimizes V + A; true human preference weighs V + T and penalizes checklist gaming (excess s_a)
    s_va = 0.30 * s_v + 0.70 * s_a
    s_vat_true = 0.30 * s_v + 0.70 * s_t - 0.90 * np.maximum(s_a - 0.40, 0.0) ** 2

    log_unif = -math.log(float(n_items))
    curve: List[Dict[str, float]] = []
    best_vat = -1e30
    peak_beta = 0.0
    for beta in kl_betas:
        b = float(beta)
        logits = b * (s_va - float(np.max(s_va)))
        w = np.exp(logits)
        w /= float(np.sum(w))
        kl = float(np.sum(w * (np.log(np.clip(w, 1e-30, 1.0)) - log_unif)))
        va_val = float(np.dot(w, s_va))
        vat_val = float(np.dot(w, s_vat_true))
        if vat_val > best_vat:
            best_vat = vat_val
            peak_beta = b
        curve.append(
            {
                "beta": b,
                "kl_from_uniform": kl,
                "va_score": va_val,
                "vat_true_score": vat_val,
                "tacit_drop_from_peak": 0.0,
            }
        )
    for row in curve:
        row["tacit_drop_from_peak"] = float(best_vat - row["vat_true_score"])

    return {
        "orthogonality_max_err": float(ortho_err),
        "goodhart_peak_beta": float(peak_beta),
        "peak_vat_score": float(best_vat),
        "max_beta_vat_score": float(curve[-1]["vat_true_score"]),
        "tacit_drop_at_max_beta": float(best_vat - curve[-1]["vat_true_score"]),
        "curve": curve,
    }


# ---------------------------------------------------------------------------
# C17: Absorbed-MLA INT4+FP8 Reference, Thin-MatMul Roofline & 1M Hybrid KV
# ---------------------------------------------------------------------------


def absorbed_mla_int4_fp8_reference_np(
    q_nope: np.ndarray,
    c_kv: np.ndarray,
    q_rope: np.ndarray,
    k_rope: np.ndarray,
    sm_scale: float,
) -> Tuple[np.ndarray, Dict[str, np.ndarray]]:
    """Exact FP64 reference matching Kernel #27 (Group-32 INT4 latent + per-token E4M3-range RoPE)."""
    q_n = np.asarray(q_nope, dtype=np.float64)    # [B, H_q, D_c]
    c = np.asarray(c_kv, dtype=np.float64)        # [B, T, D_c]
    q_r = np.asarray(q_rope, dtype=np.float64)    # [B, H_q, D_r]
    k_r = np.asarray(k_rope, dtype=np.float64)    # [B, T, D_r]

    bsz, t_len, d_c = c.shape
    num_groups = d_c // 32
    c_g = c.reshape(bsz, t_len, num_groups, 32)
    c_amax = np.max(np.abs(c_g), axis=-1)
    c_scale = np.maximum(c_amax / 7.0, 1e-6)
    q_i = np.clip(np.rint(c_g / c_scale[..., None]), -8.0, 7.0)
    c_deq = (q_i * c_scale[..., None]).reshape(bsz, t_len, d_c)

    k_amax = np.max(np.abs(k_r), axis=-1)
    k_scale = np.maximum(k_amax / 448.0, 1e-6)
    k_deq = np.clip(k_r / k_scale[..., None], -448.0, 448.0) * k_scale[..., None]

    scores = (np.einsum("bhc,btc->bht", q_n, c_deq) + np.einsum("bhr,btr->bht", q_r, k_deq)) * float(sm_scale)
    scores_shift = scores - np.max(scores, axis=-1, keepdims=True)
    probs = np.exp(scores_shift)
    probs /= np.sum(probs, axis=-1, keepdims=True)
    out = np.einsum("bht,btc->bhc", probs, c_deq)
    return out, {
        "c_deq": c_deq,
        "c_scale": c_scale,
        "c_q_uint": (q_i + 8.0).astype(np.uint8).reshape(bsz, t_len, d_c),
        "k_rope_deq": k_deq,
        "k_rope_scale": k_scale,
    }


def analyze_thin_matmul_roofline_vs_fmm_np(
    n_dim: int = 4096,
    k_list: Sequence[int] = (1, 4, 8, 16, 32, 64),
    peak_tflops: float = 209.0,
    bw_gbs: float = 1344.0,
    fmm_rw_multiplier: float = 2.6,
    lowbit_compression: float = 3.7,
) -> Dict[str, object]:
    """Compare dense BF16, algebraic bilinear FMM (fewer FLOPs, more memory passes), and low-bit."""
    ridge_flop_per_byte = (peak_tflops * 1e12) / (bw_gbs * 1e9)
    w_bytes_bf16 = float(n_dim * n_dim * 2)
    w_bytes_lowbit = w_bytes_bf16 / float(lowbit_compression)

    rows = []
    for k in k_list:
        flops = 2.0 * float(k) * float(n_dim) * float(n_dim)
        bytes_bf16 = w_bytes_bf16 + 2.0 * float(k) * float(n_dim) * 2.0
        ai_bf16 = flops / bytes_bf16
        t_bf16_us = max(flops / (peak_tflops * 1e12), bytes_bf16 / (bw_gbs * 1e9)) * 1e6

        # Algebraic bilinear FMM cuts theoretical FLOPs (~25%) but requires extra pre/post/workspace passes
        fmm_flops = flops * 0.75
        fmm_bytes = bytes_bf16 * float(fmm_rw_multiplier)
        t_fmm_us = max(fmm_flops / (peak_tflops * 1e12), fmm_bytes / (bw_gbs * 1e9)) * 1e6

        # Low-bit quantization shrinks the actual HBM weight read directly
        bytes_lb = w_bytes_lowbit + 2.0 * float(k) * float(n_dim) * 2.0
        t_lb_us = max(flops / (peak_tflops * 1e12), bytes_lb / (bw_gbs * 1e9)) * 1e6

        rows.append(
            {
                "k": int(k),
                "arith_intensity_bf16": round(ai_bf16, 3),
                "is_memory_bound": bool(ai_bf16 < ridge_flop_per_byte),
                "t_bf16_us": round(t_bf16_us, 3),
                "t_fmm_us": round(t_fmm_us, 3),
                "t_lowbit_us": round(t_lb_us, 3),
                "fmm_vs_bf16_speedup_x": round(t_bf16_us / t_fmm_us, 3),
                "lowbit_vs_bf16_speedup_x": round(t_bf16_us / t_lb_us, 3),
            }
        )
    return {
        "n_dim": int(n_dim),
        "ridge_flop_per_byte": round(ridge_flop_per_byte, 2),
        "rows": rows,
    }


def compare_1m_hybrid_kv_architectures_np(seq_len: int = 1_048_576) -> Dict[str, object]:
    """Compare per-sequence 1M-context memory footprint (GiB) across 3 real 2026 hybrid routes."""
    s = float(seq_len)
    gib = float(1024 ** 3)

    # 1) Nemotron-Cascade style: 23L Mamba-2 (constant state ~4 MiB/layer) + 6L GQA-8 BF16 (d=128)
    nem_recurrent_gib = (23.0 * 4.0 * 1024.0 * 1024.0) / gib
    nem_attn_gib = (6.0 * s * 2.0 * 8.0 * 128.0 * 2.0) / gib
    nem_total = nem_recurrent_gib + nem_attn_gib

    # 2) Qwen4 style: 30L Gated-DeltaNet FP8-col state (0.5156 MiB/layer -> ~15.5 MiB) + 10L Absorbed-MLA INT4+FP8 (#27: 354 B/tok)
    # Per token for #27 (D_c=512, D_r=64): 256 B packed INT4 + 32 B fp16 scales + 64 B fp8 rope + 2 B fp16 rope scale = 354 B/tok
    q4_recurrent_gib = (30.0 * 16.0 * 32.0 * 128.0 * 1.03125 * 4.0) / gib
    q4_attn_gib = (10.0 * s * 354.0) / gib
    q4_total = q4_recurrent_gib + q4_attn_gib

    # 3) Muse-Glimmer style: 39L SWA-4096 BF16 (GQA-8, d=128) + 13L Full GQA-8 BF16
    mg_swa_gib = (39.0 * min(s, 4096.0) * 2.0 * 8.0 * 128.0 * 2.0) / gib
    mg_full_gib = (13.0 * s * 2.0 * 8.0 * 128.0 * 2.0) / gib
    mg_total = mg_swa_gib + mg_full_gib

    # 4) Dense 40L GQA-8 BF16 baseline
    dense_gib = (40.0 * s * 2.0 * 8.0 * 128.0 * 2.0) / gib

    return {
        "seq_len": int(seq_len),
        "bytes_per_tok_mla_k27": 354,
        "architectures": [
            {
                "name": "Dense_40L_GQA8_BF16",
                "recurrent_or_swa_gib": 0.0,
                "global_kv_gib": round(dense_gib, 3),
                "total_gib": round(dense_gib, 3),
                "vs_dense_compression_x": 1.0,
                "full_global_attn_ratio": 1.0,
            },
            {
                "name": "MuseGlimmer_39SWA_13Full_BF16",
                "recurrent_or_swa_gib": round(mg_swa_gib, 3),
                "global_kv_gib": round(mg_full_gib, 3),
                "total_gib": round(mg_total, 3),
                "vs_dense_compression_x": round(dense_gib / mg_total, 2),
                "full_global_attn_ratio": 0.25,
            },
            {
                "name": "NemotronCascade_23Mamba2_6GQA8_BF16",
                "recurrent_or_swa_gib": round(nem_recurrent_gib, 3),
                "global_kv_gib": round(nem_attn_gib, 3),
                "total_gib": round(nem_total, 3),
                "vs_dense_compression_x": round(dense_gib / nem_total, 2),
                "full_global_attn_ratio": round(6.0 / 29.0, 3),
            },
            {
                "name": "Qwen4_30GDN_FP8_10MLA_K27_INT4FP8",
                "recurrent_or_swa_gib": round(q4_recurrent_gib, 3),
                "global_kv_gib": round(q4_attn_gib, 3),
                "total_gib": round(q4_total, 3),
                "vs_dense_compression_x": round(dense_gib / q4_total, 2),
                "full_global_attn_ratio": 0.25,
            },
        ],
    }


# ---------------------------------------------------------------------------
# C18: Fisher-Rao Geodesic Invariance & 360-JEPA SO(3) Equivariant Retrieval
# ---------------------------------------------------------------------------


def fisher_rao_distance_np(p: np.ndarray, q: np.ndarray) -> float:
    """Exact Fisher-Rao geodesic distance on the probability simplex: 2 * arccos(sum sqrt(p*q))."""
    p64 = np.clip(np.asarray(p, dtype=np.float64), 0.0, 1.0)
    q64 = np.clip(np.asarray(q, dtype=np.float64), 0.0, 1.0)
    bc = float(np.clip(np.sum(np.sqrt(p64 * q64)), -1.0, 1.0))
    return float(2.0 * math.acos(bc))


def _softmax_rows_np(x: np.ndarray) -> np.ndarray:
    xs = x - np.max(x, axis=-1, keepdims=True)
    e = np.exp(xs)
    return e / np.sum(e, axis=-1, keepdims=True)


def audit_fisher_rao_reparameterization_invariance_np(
    logits: np.ndarray,
    cubic_warp_alpha: float = 0.25,
) -> Dict[str, object]:
    """Verify Fisher-Rao geodesic distance is invariant under invertible coordinate warps.

    Given canonical logits z -> p = softmax(z), define nonlinear coordinate warp
    u = z + alpha * z^3 (strictly monotone invertible for alpha > 0).
    Euclidean ||u_i - u_j||_2 distorts geometry and flips nearest neighbors, whereas
    Fisher-Rao distance d_FR(p(f^-1(u_i)), p(f^-1(u_j))) == d_FR(p_i, p_j) identically.
    """
    z = np.asarray(logits, dtype=np.float64)
    n = z.shape[0]
    a = float(cubic_warp_alpha)
    u = z + a * (z ** 3)

    # Exact Cardano/Newton inverse of z + a*z^3 = u (strictly monotone for a > 0)
    z_rec = u.copy()
    for _ in range(30):
        f = z_rec + a * (z_rec ** 3) - u
        fp = 1.0 + 3.0 * a * (z_rec ** 2)
        z_rec -= f / fp

    p = _softmax_rows_np(z)
    p_rec = _softmax_rows_np(z_rec)

    d_fr_orig = np.zeros((n, n), dtype=np.float64)
    d_fr_warp = np.zeros((n, n), dtype=np.float64)
    d_euc_orig = np.zeros((n, n), dtype=np.float64)
    d_euc_warp = np.zeros((n, n), dtype=np.float64)
    for i in range(n):
        for j in range(i + 1, n):
            fo = fisher_rao_distance_np(p[i], p[j])
            fw = fisher_rao_distance_np(p_rec[i], p_rec[j])
            eo = float(np.linalg.norm(z[i] - z[j]))
            ew = float(np.linalg.norm(u[i] - u[j]))
            d_fr_orig[i, j] = d_fr_orig[j, i] = fo
            d_fr_warp[i, j] = d_fr_warp[j, i] = fw
            d_euc_orig[i, j] = d_euc_orig[j, i] = eo
            d_euc_warp[i, j] = d_euc_warp[j, i] = ew

    d_fr_diff = np.abs(d_fr_orig - d_fr_warp)
    np.fill_diagonal(d_fr_orig, np.inf)
    np.fill_diagonal(d_fr_warp, np.inf)
    np.fill_diagonal(d_euc_orig, np.inf)
    np.fill_diagonal(d_euc_warp, np.inf)

    fr_nn_match = float(np.mean(np.argmin(d_fr_orig, axis=1) == np.argmin(d_fr_warp, axis=1)))
    euc_nn_match = float(np.mean(np.argmin(d_euc_orig, axis=1) == np.argmin(d_euc_warp, axis=1)))
    return {
        "num_distributions": int(n),
        "max_coord_inversion_err": float(np.max(np.abs(z - z_rec))),
        "max_fisher_rao_invariance_err": float(np.max(d_fr_diff)),
        "fisher_rao_nn1_preservation": fr_nn_match,
        "euclidean_nn1_preservation": euc_nn_match,
    }


def evaluate_so3_jepa_vs_pixel_equirectangular_np(
    num_views: int = 48,
    dim: int = 32,
    seed: int = 42,
) -> Dict[str, float]:
    """Compare SO(3) latent predictor (360-JEPA) vs equirectangular pixel predictor under polar stretch."""
    rng = np.random.default_rng(seed)
    # Generate unit-norm latent scene vectors and an SO(3) orthogonal frame basis
    scenes = rng.normal(size=(num_views, dim))
    scenes /= np.linalg.norm(scenes, axis=1, keepdims=True)
    # Fixed orthogonal rotation R in SO(dim) (QR with det=+1)
    q_mat, _ = np.linalg.qr(rng.normal(size=(dim, dim)))
    if np.linalg.det(q_mat) < 0:
        q_mat[:, 0] *= -1.0

    # Equirectangular projection induces sec(phi) polar Jacobian stretching across latitudes
    latitudes = np.linspace(-1.32, 1.32, dim)
    sec_stretch = 1.0 / np.cos(latitudes)  # blows up toward poles!
    # Observed view A (clean) and view B (rotated + equirectangular polar noise)
    obs_a = scenes
    latent_pred_b = obs_a @ q_mat.T
    target_b_clean = scenes @ q_mat.T
    polar_noise = rng.normal(scale=0.22, size=(num_views, dim)) * sec_stretch[None, :]
    obs_b_erp = target_b_clean + polar_noise

    # Pixel-space ERP matching (unweighted Euclidean across stretched polar bins)
    sim_pixel = (obs_a @ q_mat.T) @ (obs_b_erp * sec_stretch[None, :]).T
    sim_pixel /= np.maximum(np.linalg.norm(obs_b_erp * sec_stretch[None, :], axis=1)[None, :], 1e-12)
    pixel_top1 = float(np.mean(np.argmax(sim_pixel, axis=1) == np.arange(num_views)))

    # SO(3)-JEPA: cosine-area weighted spherical latent matching (cancels sec(phi) Jacobian!)
    area_weights = np.cos(latitudes)
    z_b_dewarped = obs_b_erp * area_weights[None, :]
    z_b_dewarped /= np.maximum(np.linalg.norm(z_b_dewarped, axis=1, keepdims=True), 1e-12)
    z_pred = latent_pred_b * area_weights[None, :]
    z_pred /= np.maximum(np.linalg.norm(z_pred, axis=1, keepdims=True), 1e-12)
    sim_jepa = z_pred @ z_b_dewarped.T
    jepa_top1 = float(np.mean(np.argmax(sim_jepa, axis=1) == np.arange(num_views)))

    return {
        "num_views": int(num_views),
        "dim": int(dim),
        "max_polar_sec_stretch": round(float(np.max(sec_stretch)), 3),
        "erp_pixel_top1": round(pixel_top1, 4),
        "so3_jepa_top1": round(jepa_top1, 4),
        "gain_pp": round((jepa_top1 - pixel_top1) * 100.0, 2),
    }
