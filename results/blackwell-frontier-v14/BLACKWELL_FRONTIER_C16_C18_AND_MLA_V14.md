# Blackwell & Ada `v1.4.0` Wave-5 Frontier Report: Kernel `#27` (`Absorbed-MLA INT4+FP8`), Thin-MatMul FMM Falsification & Real `C16–C18` Empirical Closure

**Hardware & Software Environment**
- **Primary Silicon (`Blackwell sm_120`)**: `NVIDIA RTX PRO 5000 Blackwell` (`96.0 MiB` L2, GDDR7), `PyTorch 2.11.0+cu128`, `Triton 3.6.0` — Full suite `110/110 OK (0 skipped, 0 spills, 40.354s)`, study elapsed `31.76s`, peak VRAM `17,228.7 MiB`.
- **Cross-Generation Silicon (`Ada sm_89`)**: `NVIDIA RTX 5880 Ada Generation` (`96.0 MiB` L2, GDDR6), `PyTorch 2.6.0+cu124`, `Triton 3.2.0` — Frontier `v1.4` suite `14/14 OK (0 skipped, 0 spills)`.
- **Local CPU**: `110/110 OK (skipped=41, 0.268s)`.
- **Real Model Weights**: `Qwen2.5-1.5B-Instruct` (`152K` vocab) & `Qwen3.5-9B` (`248K` vocab).
- **Persisted Raw Telemetry**: [`blackwell_c16_c18_v14.json`](blackwell_c16_c18_v14.json) | [`ada5880_kernel27_v14.json`](ada5880_kernel27_v14.json).

---

## Executive Summary

| Track | Key Result | Exact Evidence |
| --- | --- | --- |
| **Kernel `#27`: `Absorbed-MLA INT4-Latent + FP8-Decoupled-RoPE + Split-K`** | **`354 B/tok`, `0` spills on both `sm_120` & `sm_89`, `128K = 88.50 MiB < 96 MiB` L2** | **`5.79×`** smaller than `GQA-4 BF16` (`512.0 MiB`), **`3.25×`** smaller than `BF16-MLA` (`288.0 MiB`), `cos = 0.995366–0.995517`; honest `pid_vd` 4-slice diagnosis explains `4×` redundant `C_packed` reads (`1,560.58 µs` vs `1,245.18 µs` `BF16-MLA`) and prescribes single-pass fusion. |
| **Thin-MatMul Roofline vs `FMM-2pass` (`N=4096, K=1..64`)** | **Live GPU falsification of Pathway-style bilinear FMM on memory-bound GPUs** | `FMM-2pass` is **`0.268×–0.377×` (`2.65×–3.73×` slower)** than `cuBLAS BF16` on `Blackwell sm_120` (ridge `155.51 FLOP/B`) and **`0.316×–0.338×`** on `Ada sm_89` (ridge `186.46 FLOP/B`), whereas real **`Kernel #17 MXFP4`** hits **`1.00×–1.45×` faster than `cuBLAS BF16`**. |
| **`C16`: `</think>` Segmented-KL & `V ⊂ VA ⊂ VAT` Goodhart** | **Eliminates CoT dissociation analytically & measures real-weight shortcut override** | Segmented KL (`β_think=1.2, β_ans=0.35`): acc **`99.64%`**, dissociation **`0.035%`** (vs **`40.13%`** uniform low KL `β=3.0`). Real `Qwen2.5-1.5B` & `Qwen3.5-9B` follow explicit CoT **`6/8 (75.0%)`** and wrong CoT **`2/4 (50.0%)`**. `Qwen3.5-9B` tacit rubric drop **`0.7017`** (`-0.146 → -0.8477`). |
| **`C17`: `1M`-Context Hybrid KV (`seq_len = 1,048,576`)** | **`46.18×` compression across 3-route hybrid serving ledger** | `Dense 40L GQA-8 BF16`: **`160.00 GiB`** → `Muse Glimmer`: **`52.61 GiB` (`3.04×`)** → `Nemotron Cascade`: **`24.09 GiB` (`6.64×`)** → **`Qwen4 + #27`: `3.465 GiB` (`46.18×`)**. |
| **`C18`: `Fisher-Rao` Geodesic Invariance & `360°-JEPA`** | **`0.00e+00` invariance error & `+33.3 pp` NN@1 rescue on `Qwen3.5-9B`** | Real `Qwen2.5` (`152K`) & `Qwen3.5` (`248K`) Top-64 slices: `FR NN@1 = 100.0%` vs Euclidean **`91.67%` (`Q2.5`) / `66.67%` (`Q3.5`)**. `360°-JEPA` (`max polar sec(φ) = 4.029×`): ERP **`33.33%`** → cosine-weighted `SO(3)-JEPA` **`81.25%` (`+47.92 pp`)**. |

---

## Suite 1 — Kernel `#27`: `Absorbed-MLA` Group-32 `INT4` Latent + `FP8` Decoupled RoPE + Split-K

Geometry: `B=2, H_q=16, D_c=512` (Group-32 symmetric `INT4` packed + `FP16` scales = `288 B/tok`), `D_r=64` (`FP8 E4M3FN` + scale = `66 B/tok`), total **`354 B/tok`**, `Split-K=16`.

**Hardware Register & SMEM Audit (`0` spills on both generations)**
| Silicon | Stage 1 Regs / Spills / SMEM | Stage 2 Regs / Spills |
| --- | ---: | ---: |
| `Blackwell RTX PRO 5000 (sm_120, Triton 3.6.0)` | **`127 / 0 / 10,240 B`** | **`38 / 0`** |
| `Ada RTX 5880 (sm_89, Triton 3.2.0)` | **`218 / 0 / 22,528 B`** | **`40 / 0`** |

**Latency & Pool Memory Scaling (`cold / warm CG µs`)**

| `seq_len` | `#27` Pool | `BF16-MLA` | `GQA-4 BF16` | Comp. vs `GQA-4` / `MLA` | `Blackwell sm_120` (`#27` / `BF16-MLA` / `GQA-4`) | `Ada 5880 sm_89` (`#27` / `BF16-MLA` / `GQA-4`) | `cos` vs `BF16-MLA` |
| ---: | ---: | ---: | ---: | ---: | --- | --- | ---: |
| `8,192` | **`5.53 MiB`** | `18.0 MiB` | `32.0 MiB` | `5.79× / 3.25×` | `106.50 / 105.15` \| `79.87 / 62.37` \| `45.06 / 25.34` | `132.10 / 131.07` \| `97.28 / 65.47` \| `71.94 / 30.72` | `0.995366` |
| `32,768` | **`22.12 MiB`** | `72.0 MiB` | `128.0 MiB` | `5.79× / 3.25×` | `397.34 / 388.77` \| `342.02 / 215.78` \| `131.07 / 122.53` | `490.50 / 481.28` \| `394.24 / 191.49` \| `250.46 / 184.32` | `0.995517` |
| **`131,072`** | **`88.50 MiB (<96 MiB L2)`** | `288.0 MiB` | `512.0 MiB` | **`5.79× / 3.25×`** | `1,560.58 / 1,528.64` \| `1,245.18 / 1,197.41` \| `471.04 / 455.04` | `1,900.93 / 1,680.32` \| `1,403.01 / 1,224.70` \| `789.50 / 690.78` | `—` |

> **Honest Hardware Speed Diagnosis (`pid_vd` 4-Slice Redundant-Read Tax)**: While splitting `D_c=512` across `4` `pid_vd` CTAs (`128d` each) guarantees **`0` register spills** cleanly on both `Triton 3.2` and `3.6`, **every `pid_vd` slice recomputes the exact same `Q @ C^T` attention logits**. At `128K`, that turns `88.50 MiB` of physical KV bytes into **`354.0 MiB` (`4×`) of effective `C_packed` traffic**, explaining why `#27` runs `0.80×` (`sm_120`) / `0.74×` (`sm_89`) of `BF16-MLA` cold. **Production Prescription**: fuse all `D_c=512` value accumulators inside a single CTA (`num_warps=8` or SMEM staging of `P`) to collapse `4×` redundant reads back to `1×` (`88.50 MiB < 96 MiB` L2) while preserving the `354 B/tok` memory envelope.

---

## Suite 2 — Live GPU Thin-MatMul Roofline Falsification (`N=4096, K=1..64`)

Falsifies the naive hypothesis that Pathway-style 2-pass bilinear fast matrix multiplication (`FMM-2pass`) speeds up memory-bound GPU decode (`K << ridge_flop_per_byte`).

**`Blackwell RTX PRO 5000 (sm_120)` — Ridge `155.51 FLOP/B`** (`int4_read_proxy_us` executes real **`Kernel #17 MXFP4`**)

| `K` | `AI` (BF16) | Analytical `t_BF16 / t_FMM / t_4bit` (`µs`) | Live `cuBLAS BF16` (`µs`) | Live `FMM-2pass` (`µs`) | `FMM / cuBLAS` | Live **`Kernel #17 MXFP4`** (`µs`) | **`#17 / cuBLAS`** |
| ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: |
| `1` | `1.00` | `24.98 / 64.94 / 6.76` | `38.91` | `145.41` | `0.268×` | **`38.91`** | `1.000×` |
| `4` | `3.99` | `25.02 / 65.04 / 6.80` | `53.25` | `155.65` | `0.342×` | **`38.91`** | **`1.368×`** |
| `8` | `7.97` | `25.06 / 65.17 / 6.85` | `57.34` | `155.65` | `0.368×` | **`40.96`** | **`1.400×`** |
| `16` | `15.88` | `25.16 / 65.42 / 6.94` | `59.39` | `157.70` | `0.377×` | **`40.96`** | **`1.450×`** |
| `32` | `31.51` | `25.36 / 65.93 / 7.14` | `59.39` | `163.84` | `0.363×` | **`40.96`** | **`1.450×`** |
| `64` | `62.06` | `25.75 / 66.94 / 10.28` | `47.10` | `149.50` | `0.315×` | **`43.01`** | `1.095×` |

**`Ada RTX 5880 (sm_89)` — Ridge `186.46 FLOP/B`**
- `cuBLAS BF16`: **`67.58–76.80 µs`** across `K=1..64`.
- `FMM-2pass`: **`214.02–227.46 µs`** (**`0.316×–0.338×` = `2.96×–3.16×` slower** than `cuBLAS BF16`).
- *(Transparency note: `int4_read_proxy_us = 168.70–168.96 µs` recorded in `ada5880_kernel27_v14.json` came from an eager `w_i4.to(torch.int16)` temporary-allocation fallback before `Blackwell` switched to native `Kernel #17 MXFP4`, confirming the eager cast-allocation tax vs fused Triton packing.)*

---

## Suite 3 — `C16`: `</think>` Segmented-KL Dissociation & `V ⊂ VA ⊂ VAT` Goodhart Gap

**Analytic Segmented-KL (`prior_shortcut_bias=2.4, reward=3.0`)**
| Regime (`β_think, β_ans`) | Answer Accuracy | `P(correct CoT)` | Dissociation Rate | `P(dissoc \| correct CoT)` | CoT Entropy | `KL_think / KL_ans` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Uniform low KL (`3.0, 3.0`) | `33.53%` | `52.92%` | `21.24%` | **`40.13%`** | `0.691` | `0.064 / 0.072` |
| Uniform mid KL (`1.0, 1.0`) | `83.52%` | `88.09%` | `7.33%` | `8.32%` | `0.365` | `0.601 / 0.671` |
| **Segmented (`1.2, 0.35`)** | **`99.64%`** | `72.91%` | **`0.025%`** | **`0.035%`** | **`0.584`** | `0.291 / 1.864` |

**Real-Weight Multi-Token CoT-Swap (`8` probes, `4` wrong-CoT) & `V ⊂ VA ⊂ VAT` Rubric Goodhart**
| Model | CoT Follow (`8` probes) | Wrong-CoT Follow (`4` probes) | Mean Logit Margin | Orthogonality Max Err | Tacit Drop at Max `β` (`V ⊂ VA ⊂ VAT`) |
| --- | ---: | ---: | ---: | ---: | ---: |
| `Qwen2.5-1.5B-Instruct` | `6/8 (75.0%)` | **`2/4 (50.0%)`** | `+5.345` | `1.26e-17` | `0.0000` (`peak=0.29, max_β=0.29` on 12 prompts) |
| **`Qwen3.5-9B`** | `6/8 (75.0%)` | **`2/4 (50.0%)`** | `+5.117` | `1.99e-17` | **`0.7017` (`-0.1460 → -0.8477`)** |

---

## Suite 4 — `C18`: `Fisher-Rao` Geodesic Invariance & `360°-JEPA`

- **Real Top-64 Posterior Slices (`12` distributions each, `Qwen2.5` `152K` & `Qwen3.5` `248K` vocab)**:
  - `max_coord_inversion_err`: **`0.00e+00`** on both models.
  - `max_fisher_rao_invariance_err`: **`0.00e+00`** on both models.
  - **`Fisher-Rao NN@1` preservation**: **`100.0%`** on both models.
  - Warped Euclidean coordinate `NN@1` preservation: drops to **`91.67%` (`Qwen2.5-1.5B`)** and **`66.67%` (`Qwen3.5-9B`, `-33.33 pp` collapse)**.
- **`360°-JEPA` Spherical Equivariance (`48` views, `d=32`, max polar stretch `sec(φ) = 4.029×`)**:
  - ERP pixel Top-1: **`33.33%`** → cosine-weighted `SO(3)-JEPA` Top-1: **`81.25%` (`+47.92 pp`)**.

---

## Suite 5 — `C17`: `1M`-Context 3-Route Hybrid KV Ledger (`seq_len = 1,048,576`)

| Architecture | Recurrent / SWA (`GiB`) | Global KV (`GiB`) | Total (`GiB`) | Compression vs Dense | Full Global Attn Ratio |
| --- | ---: | ---: | ---: | ---: | ---: |
| `Dense_40L_GQA8_BF16` | `0.000` | `160.000` | **`160.000`** | `1.00×` | `100.0%` |
| `MuseGlimmer_39SWA_13Full_BF16` | `0.609` | `52.000` | **`52.609`** | `3.04×` | `25.0%` |
| `NemotronCascade_23Mamba2_6GQA8_BF16` | `0.090` | `24.000` | **`24.090`** | `6.64×` | `20.7%` |
| **`Qwen4_30GDN_FP8_10MLA_K27_INT4FP8`** | **`0.008`** | **`3.457`** | **`3.465`** | **`46.18×`** | `25.0%` |
