# Polymorphic Kernel Lab

First-principles **OpenAI Triton (`3.2–3.9`) GPU kernels** (`19` handwritten kernel families, `48/48` tests, `0` spills) and a **Tiered Persistent Hot-Reload Harness (`Sinter-Lite`)** verified across **two NVIDIA GPU microarchitectures (`Ada Lovelace sm_89`: L20 `92` SMs & RTX 5880 `110` SMs; `Blackwell sm_120`: RTX PRO 5000 `110` SMs GDDR7, all sharing a `96.0 MiB` L2 Cache)**:

1. **Breaking the Softmax & KV Bandwidth Wall (`Ark` Selective Softmax vs. The Fine-Grained Sparse Attention Trap)**:
   * Why does `87.5%` fine-grained scattered token sparsity (`p = 12.5%` kept tokens) fail to deliver an `8x` speedup on real GPUs?
   * How much speedup comes from **GQA group-shared Tensor-Core `tl.dot`** (`[16, D] x [D, BLOCK_N]`), **read-time index gather**, **write-time stream compaction + overflow-proof shared log-domain normalizer (`m_* = max(m_exact, 0)`)**, and **crossing the GPU's 96 MiB L2 cache residency cliff**?
2. **Continual Polymorphic Specialization vs. Static Kernel Schedules (`TKCC / Sinter` Fidelity Study)**:
   * Unlike CPU-calibrated simulators that omit real GPU compilation, register pressure, L2 cache scrubbing, and CUDA Graphs, `PersistentKernelEngine` hot-loads file-backed `@triton.jit` modules in-process (`< 1 ms` import, `~200 ms` JIT + 4-stage numerical/spill gate) and captures full decode blocks (`RMSNorm + RoPE + Attention + Residual`) into `torch.cuda.CUDAGraph`.
3. **Procrustes-Lookahead Async Sparse Decode (`PLASD`) on Real `Qwen2.5-1.5B-Instruct` Weights ([`QWEN25_PLASD.md`](results/l20-sm89/QWEN25_PLASD.md))**:
   * Unites **`Plato's Key`** (Orthogonal Procrustes subspace alignment), **`MiniMax Sparse Attention 2`** (Shared-KV block-max routing + 2-layer lookahead), and **`Async Attention / BraidKV`** (dual-stream Pinned-Host PCIe Gen4 DMA overlap):
   * Discovers and resolves the **Marchenko-Pastur `N < d` nullspace scrambling collapse** via **Identity-Gauge Ridge Orthogonal Procrustes** (`L6 -> L18` factual entity transplant jumps **`2/10 -> 10/10`**, 2-layer query cosine reaches **`0.9523`**), achieves **`5/5 (100%)` zero-training 8K multi-depth passkey recall** at `12.5%` KV via Triton 3.6 (`StreamingLLM` gets `1/5`), and **hides `81.46%` of PCIe Gen4 H2D offload latency** (`38.40 -> 22.67 ms`, **`1.694x` speedup**, `3.50 GiB -> 48 MiB` GPU KV VRAM).
4. **Post-Training Sharpening Tax (`PTGS`), `LeJEPA / SIGReg` Spectral Audit & Early-Exit Boundary Study ([`QWEN25_V03_BOUNDARIES.md`](results/l20-sm89/QWEN25_V03_BOUNDARIES.md))**:
   * Eliminates the **`25.0pp` Sharpening Tax** on `Qwen2.5-1.5B` multi-step math reasoning via token-entropy-adaptive tempering (`PTGS`: **`pass@16` jumps from `75.0%` to `100.0%`**, `pass@8` `68.7% -> 78.3%`); resolves the `LeJEPA / SIGReg` anisotropy-vs-invariance tension (`Layer 28` cone `d_eff = 11.76`, BOS sink `d_eff = 1.00`, ZCA de-coning `Acc@1` **`54.2% -> 83.3%`**); and proves why unit-sphere orthogonal `Plato-Spec` beats unconstrained linear lenses (`30.8% vs 18.5%` acceptance) while establishing the exact nonlinear MLP ceiling separating untied LLMs from weight-tied `Floodgates` looped models.
5. **Native `sm_89` `FP8 E4M3FN` Secondary `128K` L2 Phase Transition, Three-Gauge `FP8` KV Triad & L2-Resident Polymorphic `Plato-EAGLE (OPD)` ([`QWEN25_V04_FP8_EAGLE.md`](results/l20-sm89/QWEN25_V04_FP8_EAGLE.md))**:
   * **Handwritten Triton 3.6 Native `tl.float8e4nv` Kernels (`128K` L2 Re-Capture)**: At `L = 131,072` (`B=4`), `Ark BF16` (`128.5 MiB > 96 MiB` L2) spills out of L20's L2 cache (`33.9 -> 188.4 µs`), whereas **`Ark Per-Tile FP8` (`64.5 MiB < 96 MiB` L2, `16x` KV compression)** re-captures L2 residency, achieving **`139.3 µs` cold (`11.10x` vs Dense BF16) and `41.19 µs` warm CUDA Graph (`34.90x` vs Dense BF16, `4.57x` vs `Ark BF16`, `cosine = 0.9998`)**.
   * **Three-Gauge `FP8` KV Triad on Real 28-Layer `Qwen2.5-1.5B-Instruct`**: Uncovers Layer 0's **`49.3x` QKV-bias Key DC offset (`||mu_K|| = 778.2` vs `||sigma_K|| = 15.8`)** and `E4M3FN` Hadamard Sink cancellation duality; combining Softmax Shift-Invariant Key Centering ($k_j - \mu_K$) + $H_{128}$ Hadamard + `BLOCK_N=64` Per-Tile FP8 slashes 28-layer KL divergence by **`334.4x` (`1.2834 -> 0.00384`)**, lifts Top-1 match to **`16/16` (`100%`)**, and flips `4K` 4-depth passkey recall from **`0/4` to `4/4` (`100%`) even at `16x` KV compression**.
   * **L2-Resident `16K`-Shortlist `Plato-EAGLE (OPD)` + Polymorphic `PLD` Cascade**: Exposes `Qwen2.5-1.5B`'s `151,936`-vocab `lm_head` L2 thrash (`445.1 MiB = 81.9%` of 1-layer draft weight bytes); replacing draft-only readout with an anti-leakage `48.0 MiB < 96 MiB` L2 shortlist + logit-margin dynamic halting + $O(1)$ variable-length `PLD` cascade breaks `v0.3`'s `0.543x` linear ceiling to reach **`1.477x` overall (`98.33 vs 66.58 tok/s`), `1.227x` open-domain, and `1.853x` grounded Agent/Code speedup (up to `2.839x`)** with **`1024/1024` (`100%`) lossless target verification**.
6. **Production Calibration vs C++/CUDA `FlashInfer 0.6.11` & `PyTorch 2.11 SDPA`, 10th Fused Write Kernel, `PMST` Multiplexed Prefix-Trie Speculation & Full-28L CUDA-Graph Batch Crossover ([`QWEN25_V05_FLASHINFER_PMST.md`](results/l20-sm89/QWEN25_V05_FLASHINFER_PMST.md))**:
   * **Zero-Strawman `FlashInfer 0.6.11` Head-to-Head + 10th Fused Epilogue Kernel**: Handwritten Triton 3.6 Dense BF16 matches C++ `FlashInfer 0.6.11` within **`0.02%` (`1,437.5 vs 1,437.2 µs`, `cos = 0.999993`)** at `128K`, while `Ark Per-Tile FP8` beats **`FlashInfer 0.6.11` C++ Paged FP8** (`512 MiB > 96 MiB` L2) by **`6.71x` cold and `17.99x` warm L2 (`41.08 vs 738.90 µs`)** and slashes `Qwen2.5-1.5B` Layer-0 FP8 RMSE by **`7.53x`**. Our 10th `@triton.jit` kernel fuses `RoPE + (k - mu_K) + H_128 + Tile-64 E4M3FN` into 1 zero-spill pass (**`5.39x–12.92x` faster** than PyTorch eager).
   * **Polymorphic Multiplexed Speculative Tree (`PMST`) & Full-Model `28`-Layer CUDA Graph (`B = 1..128`)**: Multiplexes `PLD` and parallel-sibling `Plato-EAGLE (OPD)` Top-K branches into an `M <= 8` prefix-trie verified in 1 2D ancestor-masked pass (`100.59 tok/s` eager, pure neural open-domain **`1.043x -> 1.164x`** up to `1.290x`, `PMST` open-domain **`1.273x`** up to `1.510x`, `1024/1024` lossless). Full 28-layer CUDA Graph removes `59.0%` CPU launch tax (`M=1: 14.83 -> 6.08 ms`, **`257.5 tok/s` with `PMST`**) and maps the exact `B = 1 -> 128` adaptive tree-throttling schedule (`7 -> 5 -> 1 -> 0`, scaling from **`257.5` to `14,064.5 tok/s`** while avoiding fixed-tree `0.65x / 0.32x` Tensor-Core saturation collapse at `B = 64 / 128`).
7. **Paged 1-`int32` Bitmask `FP8` Tree Verification, Cross-Generation `Qwen3` `QK-Norm` Mega-Wavelength Beacon Migration & `48`-Layer `30.5B` `W4A16` Sparse MoE `CUDA Graph` Speculative Wall ([`QWEN3_MOE_V06_PAGED_TREE_AND_BEACONS.md`](results/l20-sm89/QWEN3_MOE_V06_PAGED_TREE_AND_BEACONS.md))**:
   * **11th Handwritten Triton Kernel (`triton_paged_tree_fp8_gqa_verify`)**: Packs `GQA * M_tree = 64` tree queries into 1 `[64, 128]` native `FP8` Tensor-Core tile (`100%` MMA row utilization — verifying `8` tree nodes in `1.18x` the latency of `1` token!), streams scrambled Paged `FP8` KV strictly ONCE, and evaluates heterogeneous 2D prefix-trie masks from 1 `int32` bitmask register (`0` HBM mask bytes), beating C++ **`FlashInfer 0.6.11` `BatchPrefill(custom_mask)` by `1.68x` (Dense FP8) and `10.88x` (`Ark-FP8` `<96 MiB` L2, `135.2 vs 1,470.8 µs`, `43.0x` vs `8x FlashInfer FP8`)** at `128K`.
   * **Cross-Generation `Qwen3-30B-A3B` `QK-Norm` Beacon Migration & Cauchy-Schwarz Four-Gauge Quartet**: Proves across **all `48/48` layers** of real `Qwen3-30B-A3B` that removing QKV biases causes attention beacons to migrate into multiplicative `k_norm.weight` spikes (`34.50` / `7.99x` crest in Layer 3 at `2.22M`-token wavelength RoPE pair `j=53`); derives the closed-form Cauchy-Schwarz optimal channel gauge $s_d^* = \sqrt{\sigma_{K,d}/\sigma_{Q,d}}$ slashing Layer-3 `FP8` RMSE by **`4.46x` over Three-Gauge (`cos: 0.9772 -> 0.9989`)** and winning across all audited layers (up to **`4.00x`** vs stock `FP8` on Layer 36).
   * **12th & 13th Handwritten Triton Kernels (`W4A16` Grouped MoE + Zero-Sync Single-CTA Packer) & `48`-Layer `30.5B` `CUDA Graph` (`EC-PMST`)**: Compresses `6,144` experts (`56.9 -> 18.1 GiB` VRAM) with **`4.26x–12.40x`** speedup over `BF16` Gather (`27.3x–44.2x` vs PyTorch `W4A16`), captures **all `48` layers of `30.5B` `Qwen3-30B-A3B` into 1 `torch.cuda.CUDAGraph()`** (`11.97 ms/step = 83.6 tok/s` greedy, up to **`182.7 tok/s` [`2.15x`] on grounded Code/SQL**), exposes the `4.41x` (`8 -> 35.3` experts/layer) MoE Expert-Union Wall, and restores net gain via lossless **`EC-PMST`** (`89.4 tok/s` CG / `1.45x` zero-sync eager) without the `3,940x` KL collapse of lossy router biasing.
8. **Cross-Silicon `Ada (sm_89)` vs `Blackwell (sm_120)` Roofline Triad, `Qwen3.5-9B` Zero-Clone `Gated DeltaNet` Tree Verification, Three-Generation Sink Elimination & Native `MTP` `CUDA Graph` Engine ([`QWEN35_DELTANET_MTP_AND_BLACKWELL_V07.md`](results/blackwell-and-qwen35/QWEN35_DELTANET_MTP_AND_BLACKWELL_V07.md))**:
   * **Controlled `96.0 MiB`-L2 Architectural Triad (`L20 92SM Ada` $\to$ `RTX 5880 110SM Ada` $\to$ `RTX PRO 5000 110SM Blackwell sm_120`) & 14th/15th Triton Kernels**: All **`36/36`** GPU+CPU unit tests pass with `0` spills on `Ada` and native **`Blackwell sm_120` (`PyTorch 2.14+cu132`, `Triton 3.9.0`)**. Isolates the exact **`1.400x–1.412x` GDDR7-vs-GDDR6 cold bandwidth scaling** at identical `110` SMs (`W4A16` MoE `119.4 -> 85.3 µs`). Our **14th Triton kernel** (`triton_gated_deltanet_recurrent_step`) hits **`1,997.3 GB/s`** Blackwell L2 R+W bandwidth (`7.63x` vs PyTorch) and switches polymorphically at $B \ge 4$ (`192 MiB > 96 MiB` L2) to decay-safe **Per-Column `FP8 E4M3FN` state (`48.0 -> 12.38 MiB/seq`, `3.88x`, keeping $B \le 7$ in L2)** for **`1.86x–1.91x` Ada speedup** with **`32/32` (`100%`) Top-1 match (`median KL = 7.4e-5`)**. Our **15th Triton kernel** (`triton_gated_deltanet_tree_verify`) uses the `1-int32` DFS parent identity `(anc[i] & ~(1 << i)) == anc[i - 1]` to verify `M_tree = 8` trees with **`0` branch state-clone bytes** (eliminating `384 MiB` L2 thrash: **`11.39x–17.41x` cold / `2.02x–2.40x` warm `CUDA Graph` speedup**).
   * **Three-Generation Attention-Sink Elimination & `32`-Layer `Qwen3.5-9B` + Official `15`-Tensor `MTP` `CUDA Graph` (`Hybrid-MTP-PMST`)**: Audits all `8` full-attention layers + `MTP` layer of `Qwen3.5-9B`, proving Sigmoid output gating $\mathbf{o}\odot\sigma(\mathbf{g})$ (`94.95%` Layer-3 channel shutoff `< 0.15`) + `25%` Partial-RoPE (`68.7%` Key DC in `192` `NoPE` dims) collapses `Qwen3`'s `34.50` `k_norm` spike by **`11.81x` (`max = 2.92`, `L3 = 2.17`)**. Shaves `MTP`'s `248,320`-vocab `1.90 GiB` `lm_head` (`83.7%` of draft bytes) to a `64.0 MiB < 96 MiB` L2 shortlist (**`3.58x–3.91x` faster `MTP` step**), accelerating `32`-layer `CUDA Graph` lossless decoding across all 3 GPUs (**`L20`: `41.8 -> 76.1 tok/s` [`1.82x`, `192/192`]; `RTX 5880`: `44.1 -> 83.6 tok/s` [`1.90x`, up to `89.6 tok/s` / `2.03x`, `192/192`]; `Blackwell RTX PRO 5000`: `64.2 -> 118.6 tok/s` [`1.85x`, up to `127.5 tok/s` / `1.99x`]**, `66.7%–94.4%` pretrained `MTP` Step-1 hit rate).
9. **Native Blackwell `sm_120` 5th-Gen Block-Scaled Tensor Cores (`MXFP4` / `MXFP8`), `UE8M0` Deadband Rescue, `FlashInfer 0.7.6` `128K` Calibration & `215.1 tok/s` `Qwen3.5-9B` Engine ([`BLACKWELL_MXFP_AND_FLASHINFER076_V08.md`](results/blackwell-mxfp-v08/BLACKWELL_MXFP_AND_FLASHINFER076_V08.md))**:
   * **5th-Gen `block_scale` PTX Lowering Law & 16th/17th Triton Kernels (`42/42` GPU Tests on `Blackwell sm_120` & `Ada sm_89`)**: Audits `Triton 3.9 / CUDA 13.2` PTX on `sm_120`, proving homogeneous `e2m1 x e2m1` emits **`64 x mma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4.block_scale.scale_vec::2X`** (`0` spills, `4x` denser than `BF16`) and `e4m3 x e4m3` emits `128 x m16n8k32.kind::mxf8f6f4.block_scale` (`0` spills), whereas mixed `e4m3 x e2m1` silently degrades to software `bf16` MMA with `16` spills. Our **16th** (`triton_fused_hadamard32_mxfp_quantize`, fusing `(1+w)` `RMSNorm + H_32 + Dual-Exponent MSE2 UE8M0`) + **17th** (`triton_mxfp_block_scaled_linear`) kernels beat iso-silicon software-emulated `E2M1 -> BF16` MMA by **`5.98x–10.99x`**, accelerate `mlp.gate_up [24576, 4096]` (`192 -> 51.0 MiB < 96 MiB` L2) by **`5.331x`** over `RMSNorm + cuBLAS BF16`, and accelerate `Qwen3.5-9B`'s `248,320 x 4,096` `lm_head` (`1,940 -> 515.3 MiB`) by **`3.705x`** (`1,708.6 -> 461.2 µs`, **`1,094.8 GB/s` cold GDDR7 bandwidth**).
   * **`FlashInfer 0.7.6` `128K` Blackwell Calibration & `215.1 tok/s` `32`-Layer `Qwen3.5-9B` `MXFP4/MXFP8` `CUDA Graph`**: At `128K` (`B=2, M_tree=8`), our 11th Paged-Tree `Ark-FP8` bitmask kernel (`92.36 µs`) beats C++/CUDA **`FlashInfer 0.7.6` `BatchPrefill(custom_mask)` (`454.46 µs`) by `4.921x` (`38.29x` vs `8x FlashInfer 0.7.6 BF16`)**. On real `32`-layer `Qwen3.5-9B`, `H_32 + MSE2` doubles `{4.0, 6.0}` `E2M1` ring usage (`7.5% -> 15.7%`) and cuts median KL **`2.28x`** (`H32-MXFP8`: `median KL = 0.00155`, `31/32` Top-1, `100%` Top-5), reaching **`159.10 tok/s` (peak `171.71`, `2.47x`) in `7.80 GiB` `H32-MXFP8`** and **`132.13 tok/s` (`M=1`, `2.05x`) -> `188.06 tok/s` (peak `215.09 tok/s`, `2.92x` vs BF16 `M=1`) in `4.02 GiB` `H32-MSE2-MXFP4`**.
10. **18th Fused `SwiGLU+H32+MXFP` Kernel, 19th `0-ULP` Topology- & Batch-Invariant Speculative Engine (`192/192` Bit-Exact `MXFP4` Parity) & `5.40 GiB` Pareto `MXFP4+MXFP8` (`skip-K`) ([`BLACKWELL_PARETO_AND_BATCH_INVARIANT_V09.md`](results/blackwell-mxfp-v09/BLACKWELL_PARETO_AND_BATCH_INVARIANT_V09.md))**:
   * **Defeating 4-Bit `E2M1` Threshold Chaos (`68/192 -> 192/192 = 100%` Bit-Exact Parity) & 18th/19th Triton Kernels (`48/48` Tests, `0` Spills)**: Exposes how tiny upstream `M=1` vs `M=6` floating-point non-associativity gets discontinuously amplified across 7 `E2M1` mid-tread thresholds (`1.9453` Step-0 logit drift, collapsing non-invariant 4-bit speculative parity to `68/192`). Our **18th** 2D-parallel fused `SwiGLU + H_32 + MSE2-MXFP` kernel (`40 regs / 0 spills`, **`4.53x–4.97x` faster**: `20.59 -> 4.14 µs`) and **19th** topology- & batch-invariant kernel suite (`triton_batch_invariant_causal_conv1d_silu` [`3.77x` faster], `small_linear`, `gqa_attention` with masked identity no-ops, and `rmsnorm` + left-associative Split-K) eliminate **100% of `M=1` vs `M=6` drift (`0.000000` ULP)**, restoring **`192/192` (`100.0%`) lossless greedy equivalence** across uniform `MXFP4` (**`183.17 tok/s`, peak `207.50`**), `Pareto-SweetSpot` (**`177.63 tok/s`, peak `203.01`**), and `MXFP8` (**`163.73 tok/s`, peak `172.08`**)!
   * **Real `Qwen3.5-9B` (`225` Matrices) Kurtosis Census & `5.40 GiB` `Pareto-SweetSpot`**: Measures `24x–30x` fourth-moment kurtosis suppression under $H_{32}$ (`1,308.3 -> 43.2`, `SwiGLU down_proj` `803.1 -> 28.4`, `lm_head` `20.1 -> 3.60`). Routing heavy-tailed `mlp.down_proj` + residual/vocab readouts (`out_proj`, `o_proj`, `lm_head`) to homogeneous `MXFP8` (`mxf8f6f4.block_scale`) while keeping the `RMSNorm`-bounded bulk in homogeneous `MXFP4` (`mxf4nvf4.block_scale`) reaches **`31/32` (`96.88%`) Top-1 & `32/32` (`100%`) Top-5 agreement with `BF16`** at **`5.40 GiB` (`2.82x` compression)** and **`177.63–203.01 tok/s`**!

## Real NVIDIA L20 (`sm_89`, `PyTorch 2.11+cu130`, `Triton 3.6.0`) Highlights at `L = 65,536`

Configuration: `B = 4, H_q = 32, H_kv = 4 (GQA 8:1), D = 128, BF16` (`512 MiB` dense KV cache vs. `64.5 MiB` Ark compacted landmarks + `O(D^2)` recurrent linear summary; `160 MiB` L2 scrub buffer `> 96 MiB` L2 cache):

| GPU Kernel Path (`L = 65,536`) | Cold L2-Scrubbed (`µs`) | Warm CUDA Graph (`µs`) | `sm_89` Regs / Spills | Max Abs Err vs FP32 | Key Hardware Diagnosis |
| --- | ---: | ---: | ---: | ---: | --- |
| `pytorch_eager_materialized` | `1418.24` | `1387.61` | — | `1.81e-4` | Materializes `[B, H_q, L]` logits/probs in GDDR6 |
| `triton_naive_per_head_v0` | `1347.58` | `1289.57` | `72 / 0` | `6.09e-5` | Reads shared KV `8x` (`4 GiB` logical traffic) |
| `triton_gqa_flash_decode` | `835.58` | `728.37` | `86 / 0` | `8.14e-5` | Reads `512 MiB` once (`642.5 GB/s` = `74.4%` pin peak) |
| `triton_gqa_query_divergent_sparse_trap_12p5` | `616.45` (`1.36x`) | `507.23` (`1.44x`) | `154 / 0` | finite | **GQA Union Trap**: `87.5%` per-head sparsity still fetches **`65.7%`** KV rows + `154` regs! |
| `triton_sparse_trap_12p5` (KV-shared mask) | `212.99` (`3.92x`) | `152.81` (`4.77x`) | `128 / 0` | finite | **Tile MMA Trap**: `100%` of `64`-token tiles stay active (`128` regs, `4.26x` slower than Ark CG) |
| `triton_ark_paged_gather_12p5` | `157.70` (`5.30x`) | `46.52` (`15.66x`) | `94 / 0` | `9.0e-7` | Read-time index gather + fused `O(D^2)` linear summary |
| **`triton_ark_compacted_12p5` (Write-Time)** | **`138.24` (`6.04x`)** | **`35.85` (`20.32x`)** | **`86 / 0`** | **`9.0e-7`** | **`64.5 MiB < 96 MiB` L2 residency phase transition (`3,883 GB/s` dense-equiv!)** |

## Polymorphic Traffic-Regime Crossover (`PersistentKernelEngine`)

| Traffic Regime | Warm Eager (`µs`) | Launch Tax Removed by CUDA Graph | Optimal Schedule | Suboptimal Valid Schedule (`b64_sk2_w4` vs `b64_sk32_w4`) |
| --- | ---: | ---: | --- | --- |
| **Short Interactive Burst (`B=1, L=1024`)** | `173.99` | `-146.94 µs` (`84.5%` was launch tax!) | **`b64_sk2_w4` (`25.91 µs`, `6.72x`)** | `b64_sk32_w4` degrades to `32.51 µs` (`+25.5%` Split-K reduction overhead) |
| **64K Agentic Decode (`B=4, L=65536`)** | `174.45` | `-117.10 µs` (`67.1%` launch tax) | **`b64_sk8_w4` (`57.34 µs`, `3.04x`)** | `b64_sk2_w4` degrades to `108.26 µs` (`1.89x` slower — leaves 60/92 SMs idle!) |

## Repository Structure

```text
polymorphic-kernel-lab/
  polykern/
    math_ref.py            # Exact FP64 dense & Ark shared-normalizer reference + roofline traffic model
    triton_kernels.py      # 19 handwritten Triton kernels (BF16, FP8, Paged-Tree, W4A16 MoE, DeltaNet, MXFP4/8, Fused SwiGLU & 0-ULP Batch-Invariant)
    persistent_harness.py  # In-process hot-reload engine, 160 MiB L2 scrubber, 4-stage gate & CUDA Graph bench
    plasd.py               # Identity-Gauge Ridge Procrustes (Plato's Key), MSA2 Shared-KV router & dual-stream model
    qwen_l20_study.py      # Real Qwen2.5-1.5B-Instruct 28-layer transplant, 8K passkey & PCIe dual-stream runner
    spec_and_spectrum.py   # Self-speculative speedup envelope, Cramér-Wold SIGReg test, d_eff & PTGS entropy tempering
    qwen_v03_l20_study.py  # Real Qwen2.5-1.5B-Instruct PTGS pass@16, SIGReg spectral paradox & Plato-Spec boundary runner
    fp8_and_eagle.py       # Exact E4M3FN LUT, Three-Gauge Hadamard/Centering/Tile codecs, 128K L2 & EAGLE byte-cost models
    qwen_v04_l20_study.py  # Real L20 128K Ark-FP8 L2 recapture, Qwen2.5 334x KL FP8 Triad & Polymorphic Plato-EAGLE OPD
    pmst_and_flashinfer.py # Level-order Prefix-Trie PMST, 2D ancestor mask, lossless tree-walk & Batch Roofline throttling
    qwen_v05_l20_study.py  # FlashInfer 0.6.11 head-to-head, 10th fused FP8 write kernel, PMST & 28L CUDA-Graph crossover
    moe_and_paged_tree.py  # 1-int32 tree bitmask, W4A16-G32 MoE codec, Cauchy-Schwarz 4-Gauge & EC-PMST coalition pruning
    qwen3_moe_v06_l20_study.py # Real 48L Qwen3-30B-A3B (6,144 experts) CUDA-Graph MoE, QK-Norm beacons & Paged-Tree FP8
    deltanet_mtp_and_blackwell.py # Gated DeltaNet FP8 state, Zero-Clone tree walk, Output-Gate sink audit & Blackwell roofline
    qwen35_blackwell_v07_study.py # 3-GPU (L20 / RTX 5880 / Blackwell 5000) Roofline triad & 32L Qwen3.5-9B + MTP CUDA Graph
    blackwell_mxfp.py      # OCP MXFP4 (E2M1+UE8M0) deadband, H_32+MSE2, kurtosis/Pareto solver & E2M1 threshold chaos
    blackwell_mxfp_v08_study.py # Blackwell sm_120 PTX audit, FlashInfer 0.7.6 128K & 32L Qwen3.5-9B MXFP4/MXFP8 CUDA Graph
    blackwell_mxfp_v09_study.py # 18th Fused SwiGLU, 19th 0-ULP Batch-Invariant 192/192 MXFP4 parity & 5.40GiB Pareto study
  results/
    blackwell-mxfp-v09/
      blackwell_mxfp_v09.json # Persisted Blackwell sm_120 18th/19th kernels, kurtosis census, Pareto KL & 192/192 parity
      BLACKWELL_PARETO_AND_BATCH_INVARIANT_V09.md # Defeating 4-bit speculative chaos & 5.40 GiB Pareto Qwen3.5-9B report
    blackwell-mxfp-v08/
      blackwell_mxfp_v08.json # Persisted Blackwell sm_120 PTX, FlashInfer 0.7.6 128K & 32L Qwen3.5-9B MXFP4/MXFP8 telemetry
      BLACKWELL_MXFP_AND_FLASHINFER076_V08.md # 5th-Gen block_scale PTX law, UE8M0 deadband & 215 tok/s Qwen3.5 report
    blackwell-and-qwen35/
      qwen35_blackwell_v07.json # Full 3-GPU (Blackwell sm_120 + Ada 5880 + Ada L20) & 32L Qwen3.5-9B + MTP telemetry
      QWEN35_DELTANET_MTP_AND_BLACKWELL_V07.md # Cross-silicon Roofline, Zero-Clone DeltaNet, 3-Gen Sink & MTP report
    l20-sm89/
      benchmark_l20.json   # Full persisted NVIDIA L20 (sm_89) telemetry, register counts & latencies
      EXPERIMENT.md        # First-principles hardware analysis of the L20 measurements
      qwen25_plasd_l20.json # Real Qwen2.5-1.5B-Instruct 28-layer Procrustes, 8K passkey & PCIe DMA telemetry
      QWEN25_PLASD.md      # Mathematical & systems report for the Qwen2.5-1.5B PLASD study
      qwen25_v03_l20.json  # Real Qwen2.5-1.5B-Instruct PTGS pass@K, SIGReg spectrum & early-exit telemetry
      QWEN25_V03_BOUNDARIES.md # Empirical report on Sharpening Tax, SIGReg paradox & early-exit nonlinear ceiling
      qwen25_v04_l20.json  # Real L20 128K FP8 phase transition, 28-layer FP8 KL/passkey & Plato-EAGLE OPD telemetry
      QWEN25_V04_FP8_EAGLE.md  # First-principles report on 128K Ark-FP8, Three-Gauge FP8 Triad & Polymorphic Speculation
      qwen25_v05_l20.json  # Real L20 FlashInfer 0.6.11 head-to-head, 10th fused FP8 kernel, PMST & 28L CUDA-Graph telemetry
      QWEN25_V05_FLASHINFER_PMST.md # Production FlashInfer calibration, PMST prefix-trie & B=1..128 Roofline report
      qwen3_moe_v06_l20.json # Real L20 128K Paged-Tree FP8, 48L Qwen3-30B-A3B QK-Norm beacons & W4A16 MoE telemetry
      QWEN3_MOE_V06_PAGED_TREE_AND_BEACONS.md # Paged-Tree FP8, Cauchy-Schwarz 4-Gauge & 30.5B MoE Expert-Union report
  tests/
    test_polykern.py       # CPU FP64 invariant tests + GPU Triton-vs-FP64 parity & zero-spill tests
    test_plasd.py          # Marchenko-Pastur Ridge Procrustes, chaining, Shared-KV needle & dual-stream tests
    test_spec_and_spectrum.py # SIGReg Cramér-Wold test, full-vs-subspace whitening, self-spec & pass@K tests
    test_fp8_and_eagle.py  # Hadamard involution, E4M3FN cancellation duality, Three-Gauge Triad & sm_89 FP8 kernel parity
    test_pmst_and_flashinfer.py # Prefix-trie multiplexing, 2D ancestor mask, lossless hedge rescue & 10th fused kernel parity
    test_moe_and_paged_tree.py # 1-int32 bitmask, W4A16-G32 roundtrip, Cauchy-Schwarz 4-Gauge & 11th-13th GPU kernel parity
    test_deltanet_mtp_and_blackwell.py # Zero-Clone DeltaNet tree walk, FP8 col state, Output-Gate audit & 14th-15th GPU parity
    test_blackwell_mxfp.py # UE8M0 deadband, H_32+MSE2, kurtosis Pareto, E2M1 chaos & 16th-19th zero-spill/0-ULP kernels
```

## Quick Start

```bash
# Run mathematical & roofline invariant unit tests (works on any CPU or GPU host)
python3 -m unittest discover -s tests -v

# On an NVIDIA GPU host with PyTorch + Triton >= 3.0:
python3 -m polykern.persistent_harness --output results/l20-sm89/benchmark_l20.json
```
