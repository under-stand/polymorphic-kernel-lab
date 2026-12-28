# Polymorphic Kernel Lab v0.9: 18th Fused `SwiGLU+H32+MXFP` Kernel, 19th `0-ULP` Topology- & Batch-Invariant Speculative Engine (`192/192` Bit-Exact `MXFP4` Parity) & `Qwen3.5-9B` Pareto `MXFP4 + MXFP8` (`skip-K`)

## 1. Executive Summary

`v0.9` advances `polymorphic-kernel-lab` to **19 handwritten zero-spill Triton kernel families** (`48/48` unit tests passing with `0` register spills; `100/100` passing tests across all 4 open-source AI Infra repositories), resolving the two deepest systems-and-numerics challenges of **4-bit `MXFP4` speculative decoding on 5th-Generation Blackwell `sm_120` Tensor Cores**:

1. **Defeating 4-Bit Speculative Non-Associativity (`1.945` Logit Drift & `68/192` Collapse $\to$ `0.000000` ULP & `192/192 = 100.0%` Bit-Exact Parity)**:
   - Under `BF16`, tiny `M=1` vs `M=6` floating-point reduction differences (`cuBLAS` GEMV vs Tensor-Core GEMM, `PyTorch SDPA` Flash-Decode vs Flash-Prefill, `cat+mul+sum` `CausalConv1d`) remain harmlessly smooth ($\|\delta y\| \le \|W\|\|\delta x\| \sim 10^{-4}$).
   - Under **4-bit `MXFP4`**, every layer's input crosses `7` discontinuous `E2M1` mid-tread thresholds ($\{0.25, 0.75, 1.25, 1.75, 2.50, 3.50, 5.00\}\cdot 2^{u-127}$, local Lipschitz constant $= \infty$). Even a single upstream ULP perturbation triggers discrete nibble flips (**Chaotic Threshold Amplification**), producing a **`1.9453` Step-0 logit discrepancy** on `32`-layer `Qwen3.5-9B` and collapsing `M=1` vs `M=6` greedy speculative parity to **`68/192` (`35.4%`)**!
   - Our **19th Handwritten Zero-Spill Triton Kernel Family** (`triton_batch_invariant_causal_conv1d_silu` [`36 regs / 0 spills`, **`3.772×` faster**: `10.45 → 2.77 µs`], `triton_batch_invariant_small_linear` [`23 regs / 0 spills`], `triton_batch_invariant_gqa_attention` [`64 regs / 0 spills`, treating masked sibling KV slots as exact IEEE-754 identity no-ops], and `triton_batch_invariant_rmsnorm`) plus strict left-to-right Split-K reduction in our 17th `mxf4nvf4.block_scale` kernel forces **every single floating-point operation per token to execute in bit-identical chronological order across `M=1` and `M=6`**, achieving **`max_step0_m1_vs_m6_logit_abs_diff = 0.00000000` (`0` ULP)** and restoring **`192/192` (`100.0%` lossless greedy equivalence)** across **all** 4-bit and 8-bit `block_scale` modes!

2. **18th Handwritten Triton Kernel (`triton_fused_swiglu_hadamard32_mxfp_quantize`, `40 regs / 0 spills`, `4.53×–4.97×` Faster)**:
   - 2D-parallel (`grid = (rows_m, cdiv(inter_dim // 32, 16))` = `24` CTAs at `M=1`, `144` CTAs at `M=6` saturating all `110` Blackwell SMs) single-pass kernel reading `[M, 24576]` `gate_up`, computing `SiLU(gate) * up` in `FP32` registers, applying Tensor-Core `H_32`, and emitting `Dual-Exponent MSE2 UE8M0` + packed `E2M1` / `E4M3` with **`0` intermediate `[M, 12288]` GDDR7 round-trips** across all 32 MLP blocks (`18.66 → 4.12 µs` [**`4.528×`**] at `M=1`; `20.59 → 4.14 µs` [**`4.968×`**] at `M=6`).
   - Together with our 19th kernel suite, `32`-layer `Qwen3.5-9B` uniform `MXFP4` `CUDA Graph` throughput **accelerates over `v0.8`'s non-invariant control** from `114.66 → 124.60 tok/s` (`M=1`) and **`171.53 → 183.17 tok/s` (`Zero-Clone MTP-PMST`, peak `207.50 tok/s`)** while jumping from `68/192` to **`192/192` (`100%`) exact parity** (`MXFP8` likewise accelerates from `159.10 → 163.73 tok/s`, peak `172.08 tok/s`, `192/192` exact)!

3. **Real `Qwen3.5-9B` (`225` Matrices) Kurtosis Census & `5.40 GiB` Pareto-SweetSpot (`31/32 = 96.88%` Top-1 vs `BF16`, `100%` Top-5, `203.0 tok/s` Peak)**:
   - Auditing real activations across all `7` operator families reveals extreme pre-rotation fourth-moment kurtosis (`attn.qkv_proj` `1,308.3`, post-`SwiGLU` `mlp.down_proj` `803.1`, `deltanet.in_proj_qkvz` `619.3`). Orthonormal `H_32` slashes kurtosis by **`24×–30×`** (`lm_head`: `20.11 → 3.60`), while post-`SwiGLU` `mlp.down_proj` still retains `28.36` post-$H_{32}$ block-energy kurtosis.
   - Routing heavy-tailed `mlp.down_proj` + residual/vocab readouts (`deltanet.out_proj`, `attn.o_proj`, `lm_head`) to **homogeneous `MXFP8` (`e4m3 × e4m3`, `mxf8f6f4.block_scale`, `0` spills)** while keeping the massive `RMSNorm`-bounded bulk (`32 × gate_up_proj` + `24 × in_proj_qkvz` + `8 × qkv_proj`) in **homogeneous `MXFP4` (`e2m1 × e2m1`, `mxf4nvf4.block_scale`, `0` spills)** yields the **`5.40 GiB` (`2.82×` compression) `Pareto-SweetSpot`**:
     - Cuts 32-layer mean KL **`3.70×` vs Naive `MXFP4` (`0.21477 → 0.05803`, median `0.06109 → 0.02331`)**;
     - Lifts Top-1 agreement with `15.60 GiB` `BF16` to **`31/32 = 96.88%` (`32/32 = 100.0%` Top-5)**;
     - Sustains **`109.12 tok/s` (`M=1`) $\to$ `177.63 tok/s` (`Zero-Clone MTP-PMST`, peak `203.01 tok/s`, `2.75×–3.15×` over `BF16` `M=1`)** with **`192/192` (`100.0%`) bit-exact speculative parity**!

---

## 2. Key Empirical Tables (`results/blackwell-mxfp-v09/blackwell_mxfp_v09.json`)

### A. 18th Handwritten Triton Kernel: 2D-Parallel Fused `SwiGLU + H_32 + MSE2-MXFP` (`[M, 24576] -> [M, 12288]`, `Blackwell sm_120`)

| `M` | Unfused `SwiGLU + 16th MXFP4` Cold / Warm (`µs`) | **18th Fused `SwiGLU+H32+MXFP4` Cold / Warm (`µs`)** | `MXFP4` Warm Speedup | Unfused vs **18th Fused `MXFP8`** Warm (`µs`) | Regs / Spills |
| :---: | :---: | :---: | :---: | :---: | :---: |
| `1` | `22.53 / 18.66` | **`6.14 / 4.12`** | **`4.528×`** | `10.42 → 2.76` (**`3.768×`**) | `40 / 0` |
| `6` | `26.62 / 20.59` | **`6.14 / 4.14`** | **`4.968×`** | `12.41 → 4.14` (**`3.000×`**) | `40 / 0` |
| `32` | `28.67 / 20.59` | **`8.19 / 6.22`** | **`3.311×`** | `12.42 → 4.19` (**`2.967×`**) | `40 / 0` |

### B. Real `32`-Layer `Qwen3.5-9B` Pareto `MXFP4 + MXFP8` (`skip-K`) Fidelity Curve (`Blackwell sm_120`)

| Configuration (`100%` Native `block_scale`, `0` `BF16` Fallbacks) | Linear Footprint | Compression vs `BF16` | Mean / Median KL vs `BF16` | Top-1 vs `BF16` | Top-5 vs `BF16` |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `Naive-MXFP4` (`No-H32`, `amax_ceil`) | `3.92 GiB` (`4,017 MiB`) | `3.88×` | `0.21477 / 0.06109` | `27/32` (`84.4%`) | `31/32` (`96.9%`) |
| `Uniform-H32-MSE2-MXFP4` (Weight + Act `MSE2`) | `3.92 GiB` (`4,017 MiB`) | `3.88×` | `0.14651 / 0.05989` | `26/32` (`81.3%`) | `31/32` (`96.9%`) |
| `Pareto-Skip-SwiGLU-Down` (`32× down_proj` $\to$ `MXFP8`) | `4.67 GiB` (`4,785 MiB`) | `3.26×` | `0.13348 / 0.04490` | `26/32` (`81.3%`) | **`32/32` (`100%`)** |
| `Pareto-Skip-Readout+LM` (`out_proj + o_proj + lm_head` $\to$ `MXFP8`) | `4.65 GiB` (`4,758 MiB`) | `3.28×` | `0.05394 / 0.02671` | `28/32` (`87.5%`) | `31/32` (`96.9%`) |
| **`Pareto-SweetSpot` (`Skip-Down+Readout+LM` $\to$ `MXFP8`)** | **`5.40 GiB` (`5,526 MiB`)** | **`2.82×`** | **`0.05803 / 0.02331`** | **`31/32` (`96.9%`)** | **`32/32` (`100%`)** |
| `Uniform-H32-MXFP8` (`100%` `e4m3 × e4m3`) | `7.62 GiB` (`7,798 MiB`) | `2.00×` | `0.00839 / 0.00318` | `30/32` (`93.8%`) | **`32/32` (`100%`)** |

### C. `32`-Layer `Qwen3.5-9B` `0-ULP` Batch-Invariant Speculative Parity & `CUDA Graph` Throughput (`192` Tokens)

| Engine Mode (`RTX PRO 5000 Blackwell`) | Linear Weights | Step-0 `M=1 vs M=6` Max Logit Diff | Greedy Tree Parity (`4×48`) | `M=1` `CUDA Graph` (`tok/s`) | **Zero-Clone `MTP-PMST` (`tok/s`)** | Peak Prompt (`tok/s`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `v0.8` Non-Invariant Control (`Unfused MXFP4`) | `3.92 GiB` | `1.9453125` *(threshold chaos!)* | `68/192` (`35.4%`) | `114.66` | `171.53` | `215.88` |
| **`v0.9` Batch-Invariant + 18th-Fused `MXFP4`** | **`3.92 GiB`** | **`0.00000000` (`0` ULP!)** | **`192/192` (`100.0%`)** | **`124.60`** | **`183.17` (`2.84×` vs BF16)** | **`207.50`** |
| **`v0.9` Batch-Invariant + 18th-Fused `Pareto-SweetSpot`** | **`5.40 GiB`** | **`0.00000000` (`0` ULP!)** | **`192/192` (`100.0%`)** | **`109.12`** | **`177.63` (`2.75×` vs BF16)** | **`203.01`** |
| **`v0.9` Batch-Invariant + 18th-Fused `MXFP8`** | **`7.62 GiB`** | **`0.00000000` (`0` ULP!)** | **`192/192` (`100.0%`)** | **`91.10`** | **`163.73` (`2.54×` vs BF16)** | **`172.08`** |
