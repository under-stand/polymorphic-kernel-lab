# v0.4 Study: Native `sm_89` `FP8 E4M3FN` Secondary L2 Phase Transition at `128K`, Three-Gauge `FP8` KV Triad & L2-Resident Polymorphic `Plato-EAGLE (OPD)` on Real `Qwen2.5-1.5B-Instruct`

**Hardware & Software Stack**: NVIDIA L20 (`Ada sm_89`, `92` SMs, **`96.0 MiB` L2 Cache**, `48 GiB` GDDR6 @ `864 GB/s`), `PyTorch 2.11.0+cu130`, `OpenAI Triton 3.6.0` (native `tl.float8e4nv` Ada Tensor-Core MMA), real `Qwen2.5-1.5B-Instruct` (`28` layers, `GQA 12:2`, `D = 128`, `V = 151,936`, `BF16`).
**Raw Telemetry**: [`qwen25_v04_l20.json`](qwen25_v04_l20.json) · **Unit Tests**: `18/18` passing (`tests/test_fp8_and_eagle.py` + `v0.1–v0.3` suites).

---

## 1. `128K` (`L = 131,072`) Secondary L2 Cache Residency Phase Transition via Native `sm_89` `tl.float8e4nv`

In `v0.1`, write-time stream compaction (`Ark BF16`, `12.5%` exact landmarks + recurrent `ELU+1` linear summary with shared log-domain normalizer $m_* = \max(m_{\text{ex}}, 0)$) shrank the `64K` (`B=4, H_q=32, H_kv=4, D=128`) KV working set from `512.0 MiB` to **`64.50 MiB < 96.0 MiB` L2**, triggering a `20.32x–21.33x` warm CUDA Graph phase transition.

However, doubling sequence length to **`128K` (`L = 131,072`)** pushes `Ark BF16` (`16,384` landmarks $\times$ `2 bytes`) to **`128.50 MiB > 96.0 MiB` L2**, spilling back out to off-chip GDDR6 DRAM! By writing native Ada `sm_89` `tl.float8e4nv` (`OCP FLOAT8E4M3FN`) Tensor-Core Split-K kernels (`_gqa_per_tile_fp8_tensorcore_stage1_kernel` and `_gqa_fp8_tensorcore_stage1_kernel`, `0` register spills), `Ark-FP8` halves the `128K` landmark working set back to **`64.54 MiB < 96.0 MiB` L2**, re-capturing full on-chip L2 residency:

| Context (`B=4, GQA 8:1`) | Kernel Path | Active KV Footprint | Fits `96 MiB` L2? | Cold `160 MiB`-Scrubbed (`µs`) | Warm CUDA Graph (`µs`) | Warm Speedup vs Dense BF16 | Warm Speedup vs `Ark BF16` | Cosine vs `Ark BF16` (`Sink=1800`) |
| --- | --- | ---: | :---: | ---: | ---: | ---: | ---: | ---: |
| **`64K`** (`65,536`) | `Dense BF16` (`86 regs / 0 spills`) | `512.00 MiB` | No (`5.33x`) | `834.56` | `723.38` | `1.00x` | — | `1.00000` |
| **`64K`** (`65,536`) | `Dense Hadamard-FP8` (`135 regs`) | `256.00 MiB` | No (`2.67x`) | `480.26` (`1.74x`) | `375.85` | `1.92x` | — | `0.13396` (Sink cancel) |
| **`64K`** (`65,536`) | `Ark BF16` (`12.5%` landmarks) | `64.50 MiB` | **Yes (`0.67x`)** | `136.19` (`6.13x`) | `33.92` | `21.33x` | `1.00x` | `1.00000` |
| **`64K`** (`65,536`) | **`Ark Per-Tile FP8`** (`BLOCK_N=64`) | **`32.52 MiB`** | **Yes (`0.34x`)** | **`76.80` (`10.87x`)** | **`31.77`** | **`22.77x`** | **`1.07x`** (`1.77x` cold) | **`0.99980`** |
| **`128K`** (`131,072`) | `Dense BF16` (`746.9 GB/s` warm) | `1,024.00 MiB` | No (`10.67x`) | `1,545.22` | `1,437.61` | `1.00x` | — | `1.00000` |
| **`128K`** (`131,072`) | `Dense Hadamard-FP8` | `512.00 MiB` | No (`5.33x`) | `840.70` (`1.84x`) | `734.83` | `1.96x` | — | `0.13151` (Sink cancel) |
| **`128K`** (`131,072`) | **`Ark BF16` (L2 Spill!)** | **`128.50 MiB`** | **No (`1.34x`)** | `261.12` (`5.92x`) | **`188.40`** (`5.55x` worse!) | `7.63x` | `1.00x` | `1.00000` |
| **`128K`** (`131,072`) | `Ark Per-Head Hadamard-FP8` | `64.50 MiB` | **Yes (`0.67x`)** | `143.36` (`10.78x`) | `52.28` | `27.50x` | `3.60x` | `0.13139` (Sink cancel) |
| **`128K`** (`131,072`) | **`Ark Per-Tile FP8` (`16x` KV)** | **`64.54 MiB`** | **Yes (`0.67x`)** | **`139.26` (`11.10x`)** | **`41.19`** | **`34.90x`** | **`4.57x`** (`1.875x` cold) | **`0.99980`** |

**Physical Proof of Secondary L2 Phase Transition**:
- From `64K` to `128K` (`2.0x` tokens), `Ark Per-Tile FP8` cold DRAM latency scales linearly (`76.80 -> 139.26 µs`, `1.81x`), and warm L2 latency barely moves (`31.77 -> 41.19 µs`, `1.30x`) because `64.54 MiB < 96.0 MiB` stays resident in L2.
- Over the exact same `64K -> 128K` step, `Ark BF16` crosses `64.50 MiB -> 128.50 MiB` (`> 96.0 MiB` L2), causing warm CUDA Graph latency to **jump `5.55x` (`33.92 -> 188.40 µs`)**! Thus `1`-byte native `FP8` delivers **`4.57x` warm speedup (`1.875x` cold)** over `2`-byte `Ark BF16` — far exceeding the `2x` byte ratio purely by re-crossing the on-chip L2 residency cliff.

---

## 2. `FLOAT8E4M3FN` vs `INT4` Hadamard Cancellation Duality & The Three-Gauge `FP8` KV Triad on Real `Qwen2.5-1.5B-Instruct`

### 2.1 Why Naive `INT4` Intuition Fails on Floating-Point `E4M3FN`
In uniform `INT4` quantization (`QuaRot` / `SpinQuant`), quantization noise is *additive* across coordinates, so global Walsh-Hadamard rotation $H_D$ strictly improves worst-case error. In **`OCP FLOAT8E4M3FN`** (`1` sign, `4` exponent, `3` mantissa; normal dynamic range $448 / 2^{-6} = \mathbf{28,672\times}$), coordinate error is **multiplicative** ($|\delta x_i| \le 2^{-4}|x_i|$):
1. **Orthogonal Sink Cancellation Duality**: When a BOS Attention-Sink token carries an extreme spike $k_{\text{sink}} = M e_{j^*}$ orthogonal to the query ($q_{j^*} = 0$), axis-aligned quantization preserves $0 \times M = 0$ identically, whereas global $H_{128}$ mixes dense query energy across all 128 coordinates so every rotated entry incurs $\pm 2^{-4} (M/\sqrt{128}) (\|q\|_2/\sqrt{128})$ catastrophic floating-point cancellation (`cosine` collapses to `0.1314`, whereas `BLOCK_N=64` Per-Tile scaling isolates the BOS sink to Tile 0 and restores `cosine = 0.99980`).
2. **The Hidden `49.3x` QKV-Bias DC Offset in Real `Qwen2.5-1.5B`**: Auditing all 28 layers of real `Qwen2.5-1.5B-Instruct` reveals **three simultaneous Key pathologies**:
   - **Massive Constant Key DC Offset (`k_proj.bias`)**: In Layer 0, per-head Key mean norm is **`||mu_K||_2 = 778.22`** while semantic token variation is only **`||sigma_K||_2 = 15.77`** (**`49.35x` DC-to-signal ratio**; Layer 1 is `7.76x`, Layer 15 is `5.46x`)! Because $H_{128}$ is orthogonal, $\|H_{128}\mu_K\|_2 = \|\mu_K\|_2 = 778.22$: rotating without centering leaves `3`-bit `E4M3` mantissa step sizes ($\pm 6.25\% \times 778 \approx \pm 48.6$) **larger than the entire `15.77` semantic token signal**!
   - **Per-Channel Crest Spikes**: Layer 20 reaches raw channel crest factor `amax / rms = 10.94` (`28`-layer mean max crest `8.19`), which $H_{128}$ compresses `3.03x` down to `3.61` (`28`-layer mean `3.44`).
   - **Per-Token BOS Sink Norm Spikes**: Isolated by `BLOCK_N=64` per-tile FP8 scales.

### 2.2 The Parameter-Free Three-Gauge `FP8` KV Triad (`334.4x` KL Reduction & `16x` KV `4/4` Passkey)
Exploiting **Softmax Shift Invariance** ($\text{softmax}(q^\top (k_j - \mu_K) / \sqrt{D}) \equiv \text{softmax}(q^\top k_j / \sqrt{D})$ because $q^\top \mu_K$ cancels identically across all keys $j$), we combine:
1. **Shift Gauge**: Center keys per head $k_j \leftarrow k_j - \mu_K$ (annihilating Layer 0's `778.22` DC bias before 3-bit `E4M3`),
2. **Orthogonal Gauge**: Rotate $(q H_{128}, (k_j - \mu_K) H_{128}, v_j H_{128})$ and invert $o H_{128}$ once in Split-K Stage 2,
3. **Per-Tile Scale Gauge**: Quantize each `BLOCK_N = 64` token tile to native `tl.float8e4nv` with FP16 per-tile scales.

| 28-Layer `Qwen2.5-1.5B` KV Mode (Triton 3.6 Decode) | KV Compression vs BF16 | Mean Next-Token KL vs BF16 Oracle | KL Reduction vs Naive FP8 | Top-1 Argmax Match (`16` Passages) | `4,128`-Token 4-Depth 6-Digit Passkey Recall |
| --- | ---: | ---: | ---: | :---: | :---: |
| `Naive Per-Head FP8` (`E4M3FN`) | `2.0x` | `1.28339` | `1.0x` | `10 / 16` (`62.5%`) | `0 / 4` (`0%` — garbage punctuation) |
| `Per-Tile Axis-Aligned FP8` (`BLOCK_N=64`) | `2.0x` | `1.39819` | `0.92x` | `11 / 16` (`68.8%`) | `0 / 4` (`0%`) |
| `Uncentered Per-Head Hadamard-FP8` | `2.0x` | `0.39199` | `3.27x` | `14 / 16` (`87.5%`) | `0 / 4` (`0%` — Layer 0 DC swamps E4M3!) |
| `Uncentered Per-Tile Hadamard-FP8` | `2.0x` | `0.72449` | `1.77x` | `14 / 16` (`87.5%`) | `0 / 4` (`0%` — partial digits `"829..."`) |
| **`Three-Gauge Centered Tile-Hadamard FP8`** | **`2.0x`** | **`0.003838`** | **`334.4x`** | **`16 / 16` (`100%`)** | **`4 / 4` (`100%`: `739184, 482915, 916402, 265837`)** |
| **`Compacted Three-Gauge FP8` (`12.5% × FP8`)** | **`16.0x`** | **`0.003838`** | **`334.4x`** | **`16 / 16` (`100%`)** | **`4 / 4` (`100%`: `739184, 482915, 916402, 265837`)** |

---

## 3. Breaking `v0.3`'s Speculative Ceiling: The Multilingual `151,936`-Vocab `lm_head` L2 Tax & Polymorphic `PLD + Plato-EAGLE (OPD)`

### 3.1 Discovering the Small-Backbone Large-Vocabulary `lm_head` Bandwidth Tax
Standard EAGLE benchmarks focus on `Llama-2` (`V = 32,000`), where `lm_head` is `< 2%` of target weights. On `Qwen2.5-1.5B-Instruct` (`H = 1,536, V = 151,936`), a single Transformer layer is **`89.25 MiB`**, whereas the BF16 `lm_head` alone is **`445.13 MiB`** (`15.1%` of the entire `2,944.1 MiB` target model, and **`4.6x` larger than L20's `96.0 MiB` L2 cache**!):
- In a naive 1-layer EAGLE draft step, `lm_head` accounts for **`81.92%` of per-step draft weight bytes**, inflating effective byte-traffic draft cost ratio to $c_{\text{full}} = \mathbf{18.46\%}$ (requiring $\alpha^* = 45.1\%$ i.i.d. acceptance just to break even at $\gamma = 4$!) and flushing L20's `96 MiB` L2 cache on every serial draft step.
- Replacing ONLY the draft-time readout with a strictly anti-leakage **`V_short = 16,384` Active-Vocab Draft Shortlist (`48.0 MiB < 96.0 MiB` L2)** while keeping the **full `151,936`-vocab `lm_head` in 28-layer target verification** preserves **`100.0%` lossless greedy semantics**, stops L2 thrashing, and slashes draft byte cost **`3.72x`** down to $c_{\text{short}} = \mathbf{4.97\%}$ ($\alpha^* = 13.2\%$).

### 3.2 Real L20 Wall-Clock Benchmark (`8` Strictly Disjoint Held-Out Prompts, `max_5gram_jaccard = 0.0588`, `1,024` Generated Tokens)
Distilling a `51.5M`-parameter 1-layer nonlinear `Plato-EAGLE` head (warm-started from Layer 27 with learnable native residual coordinate highway $\alpha_{\text{gate}} f_{u-1} + W_{\text{fuse}}[\text{RMSNorm}_f(f_{u-1}); \text{RMSNorm}_e(e_u)]$, converging to $\alpha_{\text{gate}} = 0.455$) takes only **`28.1s`** on L20 (`13.27s` Stage-A Teacher-Forced + `14.80s` Stage-B 3-hop On-Policy Student-Rollout `OPD`):

| Decoder Architecture (`Qwen2.5-1.5B` on L20) | Wall Time (`1,024` tok) | Throughput (`tok/s`) | Overall Speedup | Open-Domain Speedup (`P0–P3`) | Grounded Agent/Code Speedup (`P4–P7`) | Mean Tokens / Verify Cycle | Target-Verify Lossless Parity |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| `28-Layer Greedy Baseline` | `15,379.2 ms` | `66.58` | `1.000x` | `1.000x` | `1.000x` | `1.000` | Reference |
| `v0.3 Orthogonal Early-Exit Plato-Spec` (`L=24, g=4`) | `28,337.1 ms` | `36.14` | `0.543x` | — | — | `1.470` (`32.2%` acc) | `1024 / 1024` |
| `1-Layer Plato-EAGLE (TF, Full 445MiB Vocab, g=4)` | `18,851.8 ms` | `54.32` | `0.816x` | — | — | `1.269` (`step2: 3.62%`) | `1024 / 1024` |
| `1-Layer Plato-EAGLE (OPD, Full 445MiB Vocab, g=4)` | `18,418.7 ms` | `55.60` | `0.835x` | — | — | `1.291` (`step2: 4.70%`, **`+30%`**) | `1024 / 1024` |
| **`1-Layer Plato-EAGLE (OPD + 48MiB L2-Shortlist + Margin Halt)`** | **`15,073.3 ms`** | **`67.93`** | **`1.020x`** | **`1.049x`** (`up to 1.111x`) | `0.992x` | `1.267` (`1.59` drafted/cyc) | **`1024 / 1024` (`100%`)** |
| **`Polymorphic PLD (g<=6) + L2-Shortlist Plato-EAGLE (OPD)`** | **`10,414.1 ms`** | **`98.33`** | **`1.477x`** | **`1.227x`** (`1.09x–1.34x`) | **`1.853x`** (`1.38x–2.84x`) | **`1.781`** (`34.0%` acc) | **`1024 / 1024` (`100%`)** |

**Key Takeaways**:
1. **On-Policy Distillation (`OPD`) Mitigates Multi-Hop Exposure Bias**: Under identical fixed-$\gamma=4$ full-vocab decoding, `14.8s` of 3-hop student-rollout `OPD` lifts step-2 acceptance **`+30.0%` (`3.62% -> 4.70%`)** and step-3 acceptance **`+35.9%` (`0.75% -> 1.03%`)**.
2. **Eliminating the `445 MiB` `lm_head` L2 Thrash Crosses `> 1.0x` Purely Neurally**: Combining `48.0 MiB < 96.0 MiB` L2-resident shortlist readout with EAGLE-2 logit-margin halting ($\tau = 1.45$, cutting wasted serial draft calls from `4.00 -> 1.59/cycle`) lifts pure neural speculative throughput from `55.60 -> 67.93 tok/s` (**`1.049x` on open-domain novel synthesis**, zero prompt-lookup).
3. **Polymorphic Fast/Slow Speculative Cascade Wins on `8/8` Held-Out Prompts**: Routing $O(1)$ variable-length suffix-automaton `PLD` (`28.7%` of cycles, zero draft GPU launches, deferred EAGLE KV batch-resync) ahead of L2-resident margin-gated `Plato-EAGLE (OPD)` (`71.3%` of cycles) delivers **`1.477x` overall speedup (`98.33 tok/s`)**, **`1.227x` on open-domain synthesis**, and **`1.853x` on grounded production Agent/Code/SQL/YAML/JSON tasks (peaking at `2.839x` on Python class refactoring)** with **`1,024 / 1,024` (`100.0%`) lossless target-greedy verification** (and `M=1` GEMV vs `M>1` GEMM BF16 rounding differences confined strictly to `<= 0.125` = `1 BF16 ULP` logit ties).
