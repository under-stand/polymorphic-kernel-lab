# v0.6 Study: Single-Read Paged + 1-`int32` Bitmask `FP8` Tree Verification (`10.88x` vs `FlashInfer 0.6.11`), Cross-Generation `Qwen3` `QK-Norm` Mega-Wavelength Beacon Migration & Cauchy-Schwarz Four-Gauge Rescue, and Full `48`-Layer `30.5B` `W4A16` Sparse MoE `CUDA Graph` Speculative-MoE Wall on NVIDIA L20

**Hardware & Software Stack**: NVIDIA L20 (`Ada sm_89`, `92` SMs, **`96.0 MiB` L2 Cache**, `48 GiB` GDDR6 @ `864 GB/s`), verified portable with **`0` register spills** across both `PyTorch 2.11.0+cu130 / OpenAI Triton 3.6.0 / FlashInfer 0.6.11.post2` and `PyTorch 2.6.0+cu124 / Triton 3.2.0`; real **`Qwen3-VL-30B-A3B-Instruct`** (`48` layers, **`128` routed experts/layer = `6,144` total experts**, `Top-8` active/token, `W4A16` Group-32 symmetric INT4, `QK-Norm` `GQA 32:4`, `D = 128`, `rope_theta = 5,000,000`) and real **`Qwen2.5-1.5B-Instruct`** (`28` layers, Dense `GQA 12:2`, QKV-Bias).
**Raw Telemetry**: [`qwen3_moe_v06_l20.json`](qwen3_moe_v06_l20.json) · **Unit Tests**: `29/29` passing (`73/73` across the 4 portfolio repositories).

---

## 1. 11th Handwritten Triton Kernel (`triton_paged_tree_fp8_gqa_verify`): Paged `FP8` + Register-Bitmask 2D Ancestor Tree Verification vs C++/CUDA `FlashInfer 0.6.11` & `PyTorch 2.11 SDPA`

### 1.1 Why Standard Serving Kernels Fracture Under Speculative Prefix-Tries (`M_tree = 8`)
In `v0.5`, `BatchDecodeWithPagedKVCacheWrapper` could only decode `M = 1` query token per sequence (requiring `8` separate launches that stream a `128K` Paged KV cache **`8x`**), whereas `BatchPrefillWithPagedKVCacheWrapper(custom_mask=...)` and `PyTorch 2.11 SDPA` require materializing a `[B, M_tree, L_prefix + M_tree]` boolean mask in HBM even though **100% of the `128K` prefix is unmasked** and only the tiny `[8, 8]` suffix carries a 2D prefix-trie topology!

**Our 11th Handwritten `@triton.jit` Kernel (`_paged_tree_fp8_gqa_stage1_kernel` + `_paged_tree_fp8_gqa_stage2_kernel`, `8` warps, `0` spills)**:
1. **Zero-Waste GQA × Tree Tensor-Core Packing**: Packs all `G = 8` query heads × `M_tree = 8` tree nodes sharing one KV head into a single **`[64, 128]` native `tl.float8e4nv` Tensor-Core MMA tile**, lifting MMA row utilization from `50%` (`8/16` padded at `M = 1`) to **`100.0%` (`64/64`)** while streaming scrambled physical Paged `FP8` KV blocks (`page_table[b, log_p]`) **strictly ONCE**.
2. **Zero-HBM-Mask `int32` Register Bitmask**: Encodes each request's heterogeneous `[8, 8]` 2D prefix-trie ancestor matrix into **`8` `int32` integers (`32` bytes total vs `4.19 MiB` full mask at `128K`)**, evaluating `((anc_bits[:, None] >> offs_j[None, :]) & 1) != 0` directly in registers inside Stage-2 alongside Softmax-shift Key DC centering and inverse $H_{128}$ projection (`cosine = 0.99891` vs exact `BF16` tree attention).

| Sequence (`B=4, M_tree=8, GQA 32:4`) | Engine / Verification Path | Cold `160 MiB`-Scrubbed (`µs`) | Warm CUDA Graph / Burst (`µs`) | Warm Speedup vs `FlashInfer Custom-Mask` | Warm Speedup vs `8x FlashInfer FP8` |
| --- | --- | ---: | ---: | ---: | ---: |
| **`64K`** (`65,536`) | `PyTorch 2.11 SDPA BF16 (materialized 2D mask)` | `54,608.70` | `54,448.89` | `0.014x` | `0.054x` |
| **`64K`** (`65,536`) | `8x FlashInfer 0.6.11 BatchDecode Paged BF16` | `6,565.89` | `5,823.80` | `0.128x` | `0.505x` |
| **`64K`** (`65,536`) | `8x FlashInfer 0.6.11 BatchDecode Paged FP8` | `3,073.02` | `2,943.09` | `0.252x` | `1.000x` |
| **`64K`** (`65,536`) | `FlashInfer 0.6.11 BatchPrefill Paged BF16 (custom_mask)` | `848.90` | `742.76` | `1.000x` | `3.962x` |
| **`64K`** (`65,536`) | **`Triton 3.6 Paged-Tree FP8 (Dense 100%, 1-int32 Bitmask)`** | **`635.90`** | **`474.15`** | **`1.566x`** | **`6.207x`** |
| **`64K`** (`65,536`) | **`Triton 3.6 Paged-Tree Ark-FP8` (`32.0 MiB < 96M` L2)** | **`108.54`** | **`85.96`** | **`8.640x`** | **`34.236x`** |
| **`128K`** (`131,072`) | `PyTorch 2.11 SDPA BF16 (materialized 2D mask)` | `116,219.90` | `115,914.58` | `0.013x` | `0.050x` |
| **`128K`** (`131,072`) | `8x FlashInfer 0.6.11 BatchDecode Paged BF16` | `12,978.18` | `11,478.40` | `0.128x` | `0.506x` |
| **`128K`** (`131,072`) | `8x FlashInfer 0.6.11 BatchDecode Paged FP8` | `5,944.32` | `5,812.90` | `0.253x` | `1.000x` |
| **`128K`** (`131,072`) | `FlashInfer 0.6.11 BatchPrefill Paged BF16 (custom_mask)` | `1,579.46` | `1,470.83` | `1.000x` | `3.952x` |
| **`128K`** (`131,072`) | **`Triton 3.6 Paged-Tree FP8 (Dense 100%, 1-int32 Bitmask)`** | **`958.46`** | **`873.08`** | **`1.685x`** | **`6.658x`** |
| **`128K`** (`131,072`) | **`Triton 3.6 Paged-Tree Ark-FP8` (`64.0 MiB < 96M` L2)** | **`202.72`** | **`135.17`** | **`10.881x`** | **`43.005x`** |

### 1.2 Near-Free `M_tree = 1 -> 8` Verification via Tensor-Core Row Filling (`128K` Paged `FP8`)
| Speculative Tree Nodes `M_tree` | Packed `G * M_tree` Query Rows | Tensor-Core MMA Row Utilization | Dense Paged `FP8` Cold / Warm (`µs`) | `Ark` Paged `FP8` Cold / Warm (`µs`) | Dense Latency Ratio vs `M_tree=1` |
| ---: | ---: | ---: | ---: | ---: | ---: |
| **`1`** (Single Token) | `8` (padded to `16`) | `50.0%` | `845.73` / `741.10` | `151.55` / `61.35` | `1.000x` |
| **`2`** | `16` | **`100.0%`** | `852.99` / `750.00` | `152.70` / `62.19` | **`1.012x` (`+1.2%`!)** |
| **`4`** | `32` | **`100.0%`** | `875.36` / `776.72` | `166.91` / `86.11` | **`1.048x` (`+4.8%`!)** |
| **`8`** (Full `PMST` Tree) | `64` | **`100.0%`** | **`958.46` / `872.89`** | **`202.62` / `135.18`** | **`1.178x` (`6.79x` amortization!)** |

---

## 2. Cross-Generation Attention-Beacon Migration Law (`Qwen2.5` QKV-Bias $\to$ `Qwen3-30B-A3B` `48`-Layer `QK-Norm`) & Cauchy-Schwarz Optimal Four-Gauge Quartet

A widespread assumption in 2026 LLM engineering is that `Qwen3`'s removal of QKV biases (`attention_bias=False`) and insertion of per-head `QK-Norm` (`RMSNorm[128]` before `RoPE`) eliminates Key channel outliers and DC offsets for `FP8` KV quantization. Auditing **all `48` layers** of real `Qwen3-VL-30B-A3B-Instruct` refutes this assumption and reveals a deeper conservation law:

1. **48/48 Layers Migrate Attention Beacons into Mega-Wavelength `k_norm.weight` Channels**:
   - Across **all `48/48` layers (`100%`)** of `Qwen3-30B-A3B`, `k_norm.weight` concentrates significantly higher RMS energy in **ultra-low-frequency RoPE channels** ($j = d \bmod 64 \in [42, 63]$, rotary wavelength $\lambda_j \in [26\text{K}, 24.7\text{M}]$ tokens at $\theta = 5\times 10^6$) than in high-frequency local channels (`mean 2.459 vs 1.379`).
   - **Global Peak at Layer 3**: `k_norm.weight[53]` reaches **`34.50` (`7.993x` RMS crest, `ultra_low_freq_rms = 6.811` vs `high_freq_rms = 1.472`)** at rotary pair `j = 53` (**rotary wavelength $\lambda_{53} = 2,216,993$ tokens**)! Because $\cos(p \omega_{53}) \approx 1$ stays phase-locked over long contexts, Layer 3 regenerates a **`7.12x` coherent post-RoPE Key DC offset (`||mu_K|| = 144.80` vs `||sigma_K|| = 20.32`)** even without `k_proj.bias`!
2. **Why Unweighted Hadamard (`Three-Gauge`) Degrades Layer 3 & The Cauchy-Schwarz Optimal Four-Gauge Theorem**:
   - On Layer 3, channel `53` has huge Key scale (`34.50`) but small Query scale (`q_norm` does not spike on `53`). Applying unweighted $H_{128}$ broadcasts $34.50^2 / 128$ quantization variance into all 127 high-query-sensitivity channels, degrading `Three-Gauge` Cosine to `0.9772` (`RMSE = 0.002241` vs `0.000719` stock).
   - **Theorem (Cauchy-Schwarz Optimal Pre-Hadamard Diagonal Gauge)**: Scaling centered post-RoPE Keys by $s_d^{-1}$ before $H_{128}$ and scaling Queries by $s_d$ (`[H_kv, 128] = 1 KiB/layer`) yields expected logit MSE:
     $$\mathbb{E}\big[(q^\top \delta k)^2\big] = \frac{\varepsilon_{\text{fp8}}^2}{D} \left(\sum_{d=1}^{D} \sigma_{Q,d}^2 s_d^2\right) \left(\sum_{c=1}^{D} \frac{\sigma_{K,c}^2}{s_c^2}\right) \ge \frac{\varepsilon_{\text{fp8}}^2}{D} \left(\sum_{d=1}^{D} \sigma_{Q,d}\sigma_{K,d}\right)^2$$
     whose unique global minimum is **$s_d^* = \sqrt{\sigma_{K,d} / \sigma_{Q,d}}$**!

| Model & Layer (`1,024`-Token Real Corpus) | `||mu_K|| / ||sigma_K||` | `k_norm` Crest | Stock Per-Tensor `FP8` RMSE / Cos | `v0.4` Three-Gauge `FP8` RMSE / Cos | **`v0.6` Four-Gauge ($s_d^*$) `FP8` RMSE / Cos** | **Four-Gauge Gain vs Stock / 3-Gauge** |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `Qwen2.5-1.5B` **Layer 0** (`k_proj.bias`) | **`43.31x`** | — | `0.13915` / `0.90284` | `0.00828` / `0.99966` | **`0.00836` / `0.99965`** | **`16.64x` vs Stock** |
| `Qwen3-30B-A3B` **Layer 0** (`j=51, 1.37M` $\lambda$) | `2.43x` | `7.27x` | `0.000132` / `0.99940` | `0.000106` / `0.99959` | **`0.000094` / `0.99969`** | **`1.40x` / `1.13x`** |
| `Qwen3-30B-A3B` **Layer 3** (`j=53, 2.22M` $\lambda$, `34.5`!) | **`7.12x`** | **`7.99x`** | `0.000719` / `0.99775` | `0.002241` / `0.97721` | **`0.000502` / `0.99886`** | **`1.43x` / `4.46x` Rescue!** |
| `Qwen3-30B-A3B` **Layer 12** (`j=53, 2.22M` $\lambda$) | `2.56x` | `5.29x` | `0.000838` / `0.99836` | `0.000721` / `0.99879` | **`0.000420` / `0.99959`** | **`2.00x` / `1.72x`** |
| `Qwen3-30B-A3B` **Layer 24** (`j=53, 2.22M` $\lambda$) | `1.50x` | `4.66x` | `0.002064` / `0.99831` | `0.001275` / `0.99929` | **`0.001065` / `0.99948`** | **`1.94x` / `1.20x`** |
| `Qwen3-30B-A3B` **Layer 36** (`j=53, 2.22M` $\lambda$) | `1.53x` | `4.69x` | `0.006258` / `0.99380` | `0.001707` / `0.99952` | **`0.001565` / `0.99959`** | **`4.00x` / `1.09x`** |
| `Qwen3-30B-A3B` **Layer 47** (`j=52, 1.74M` $\lambda$) | `1.34x` | `2.83x` | `0.010351` / `0.99954` | `0.011004` / `0.99948` | **`0.008796` / `0.99967`** | **`1.18x` / `1.25x`** |

---

## 3. 12th & 13th Handwritten Triton Kernels (`W4A16` Grouped MoE + Zero-Sync Single-CTA Packer) & The `48`-Layer `30.5B` `CUDA Graph` Speculative-MoE Expert-Union Wall

### 3.1 Real `Qwen3-30B-A3B` Layer-0 `128`-Expert `W4A16` Grouped MoE Benchmark (`0` Spills, `cos = 0.999995`)
Decompressing all `6,144` experts of `Qwen3-30B-A3B` to `BF16` would require **`56.87 GiB` VRAM** (exceeding an entire `48 GiB` L20!). Keeping all `6,144` experts in `compressed-tensors` offset-binary (`+8`) `W4A16` Group-32 (`18.10 GiB` total model VRAM, **`3.14x` whole-model compression**, `5.14s` warm load) and executing in-register bitwise INT4 unpack + `BLOCK_M=16` token-coalesced Tensor-Core MMA (`_fused_w4a16_grouped_moe_gemm_kernel`) paired with our single-CTA zero-CPU-sync GPU tile packer (`_pack_moe_expert_blocks_kernel`) delivers:

| Verified Tokens `M` | Active Unique Experts (`U / 128`) | `PyTorch W4A16 Unpack` Warm (`µs`) | `BF16 Gather+BMM` (`3.56x` VRAM) Warm (`µs`) | **`Triton W4A16 Grouped` Cold / Warm (`µs`)** | **Warm Speedup vs `PyTorch W4A16`** | **Warm Speedup vs `BF16 Gather`** |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **`1`** | `8` | `1,941.73` | `302.25` | **`121.86` / `71.02`** | **`27.34x`** | **`4.26x`** |
| **`2`** | `14` | `4,114.78` | `627.20` | **`188.42` / `104.48`** | **`39.38x`** | **`6.00x`** |
| **`4`** | `31` | `9,271.48` | `1,380.25` | **`346.11` / `209.79`** | **`44.19x`** | **`6.58x`** |
| **`8`** | `50` | `15,509.43` | `2,777.21` | **`526.34` / `416.58`** | **`37.23x`** | **`6.67x`** |
| **`16`** | `71` | `23,485.31` | `5,372.02` | **`699.39` / `606.39`** | **`38.73x`** | **`8.86x`** |
| **`32`** | `102` | `36,701.32` | `10,822.69` | **`946.18` / `872.45`** | **`42.07x`** | **`12.40x`** |

### 3.2 Full `48`-Layer `30.5B` `Qwen3-30B-A3B` Single-`CUDAGraph` Capture & The Expert-Union Wall (`M = 1 .. 32`)
Eliminating all 48 host-device `.cpu()` syncs enables capturing **the entire `48`-layer `30.5B` (`6,144`-expert) `Qwen3-30B-A3B` forward pass into 1 single `torch.cuda.CUDAGraph()`**, slashing `M = 1` step latency from `49.43 ms` (`20.0 tok/s` sync-eager) $\to$ `38.16 ms` (`25.0 tok/s` zero-sync eager) $\to$ **`11.97 ms` (`83.6 tok/s` single-stream `30.5B` decode on 1 L20 GPU — `4.13x` faster!)**, and exposing the **Fine-Grained MoE Expert-Union Wall**:

| Tree / Batch Tokens `M` | Coupon-Collector $E[U_{\text{iid}}(M)]$ | **Real 48-Layer Mean Unique Experts $U_{\text{real}}(M)$** | Semantic Coalition Savings | Active MoE Weights Streamed (`48` Layers) | Zero-Sync Eager 48L (`ms`) | **Full 48-Layer `30.5B` `CUDA Graph` (`ms`)** |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **`1`** | `8.00` | **`8.00`** (`1.00x`) | — | **`0.95 GiB`** (`20.25 MiB/L`) | `38.16` | **`11.97 ms`** (`1.00x`) |
| **`2`** | `15.50` | **`13.27`** (`1.66x`) | `29.7%` | **`1.57 GiB`** (`33.59 MiB/L`) | `39.37` | **`15.81 ms`** (`1.32x`) |
| **`4`** | `29.12` | **`22.19`** (`2.77x`) | `32.8%` | **`2.63 GiB`** (`56.16 MiB/L`) | `39.68` | **`18.90 ms`** (`1.58x`) |
| **`8`** (`PMST` `B=7`) | `51.62` | **`35.31`** (**`4.41x`!**) | `37.4%` | **`4.19 GiB`** (`89.38 MiB/L`) | `39.82` | **`23.80 ms`** (**`1.99x`!**) |
| **`16`** | `82.42` | **`48.48`** (`6.06x`) | `45.6%` | **`5.75 GiB`** (`122.71 MiB/L`) | `39.59` | **`29.64 ms`** (`2.48x`) |
| **`32`** | `111.77` | **`67.10`** (`8.39x`) | `43.0%` | **`7.96 GiB`** (`169.86 MiB/L`) | `41.27` | **`38.33 ms`** (`3.20x`) |

- **Why Lossy Router Biasing Fails**: Adding cache-affinity bias $\tilde{z}_{m,e} = z_{m,e} + \beta \mathbb{1}[e \in \mathcal{E}_{\text{root}}]$ shrinks unique experts `35.27 -> 11.58` at $\beta = 2.5$, **but explodes 48-layer logit KL divergence by `3,940x` (`0.00138 -> 5.442`) and flips `6/7` draft predictions**!
- **Why Lossless `EC-PMST` (Expert-Coalition Submodular Pruning) Wins**: On Dense `Qwen2.5-1.5B` (`v0.5`), `M = 1 -> 8` cost only `+6%` step latency, making fixed `7`-node `PMST` universally optimal at `B = 1`. On `128`-Expert `Qwen3-30B-A3B`, `M = 1 -> 8` **doubles** CUDA-Graph verification latency (`11.97 -> 23.80 ms` via `4.41x` expert weight traffic): unpruned `PMST` achieves **`2.15x` (`182.7 tok/s`)** on grounded Code/SQL prompts (`4.36` tok/cycle) but drops to **`0.650x`** on open-domain prompts (`0.999x` overall = `85.22 tok/s`). **`EC-PMST`** preserves `2.14x` lossless grounded acceleration (`48/48` exact match) while pruning low-survival cold-expert branches to lift Zero-Sync Eager throughput to **`36.32 tok/s` (`1.453x` vs `25.01 tok/s` greedy)** and Full 48-Layer `CUDA Graph` throughput to **`89.44 tok/s` (`1.048x` overall, `+6.7%` open-domain gain over unpruned `PMST`)** with zero router distortion.
