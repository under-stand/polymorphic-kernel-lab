# v0.5 Study: Head-to-Head Calibration vs C++/CUDA `FlashInfer 0.6.11` & `PyTorch 2.11 SDPA`, 10th Fused Three-Gauge `FP8` Write Kernel, Polymorphic Multiplexed Speculative Tree (`PMST`) & Full-Model `28`-Layer CUDA-Graph Roofline Crossover on NVIDIA L20

**Hardware & Software Stack**: NVIDIA L20 (`Ada sm_89`, `92` SMs, **`96.0 MiB` L2 Cache**, `48 GiB` GDDR6 @ `864 GB/s`), `PyTorch 2.11.0+cu130`, `OpenAI Triton 3.6.0`, **`FlashInfer 0.6.11.post2`** (`BatchDecodeWithPagedKVCacheWrapper` C++/CUDA Tensor-Core Paged BF16 & Native `FP8 E4M3FN`), real `Qwen2.5-1.5B-Instruct` (`28` layers, `GQA 12:2`, `D = 128`, `V = 151,936`, `BF16`).
**Raw Telemetry**: [`qwen25_v05_l20.json`](qwen25_v05_l20.json) · **Unit Tests**: `22/22` passing (`66/66` across the 4 portfolio repositories).

---

## 1. Zero-Strawman Production Calibration vs `FlashInfer 0.6.11` (C++/CUDA) & `PyTorch 2.11 SDPA` + 10th Handwritten Triton 3.6 Fused Write Kernel

### 1.1 Head-to-Head Decode Latency at `64K` & `128K` (`B=4, H_q=32, H_kv=4, D=128`)
To eliminate any "self-built baseline" concern, we benchmarked our handwritten Triton 3.6 kernels directly against **`FlashInfer 0.6.11.post2`** (`kv_layout="HND", page_size=16, use_tensor_cores=True, use_cuda_graph=True`, in both `BF16` and native `float8_e4m3fn`) and **`PyTorch 2.11` FlashAttention/cuDNN `SDPA` (`enable_gqa=True`)** under identical `160 MiB` L2-scrubbed Cold DRAM and Warm CUDA Graph protocols:

| Sequence (`B=4, GQA 8:1`) | Engine / Kernel Path | Active KV Footprint | Cold `160 MiB`-Scrubbed (`µs`) | Warm CUDA Graph (`µs`) | Warm Speedup vs `FlashInfer BF16` | Warm Speedup vs `FlashInfer FP8` |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| **`64K`** (`65,536`) | `PyTorch 2.11 SDPA BF16` (C++) | `512.00 MiB` | `831.49` | `720.97` | `1.003x` | — |
| **`64K`** (`65,536`) | `FlashInfer 0.6.11 Paged BF16` (`page=16`) | `512.00 MiB` | `837.47` | `722.91` | `1.000x` | — |
| **`64K`** (`65,536`) | **`Triton 3.6 Dense BF16` (Ours, `cos=0.999994`)** | `512.00 MiB` | **`832.51` (`1.006x` FI)** | **`723.56` (`0.999x` FI)** | **`0.999x`** | — |
| **`64K`** (`65,536`) | `FlashInfer 0.6.11 Paged FP8 E4M3FN` | `256.00 MiB` | `486.40` | `370.92` | `1.949x` | `1.000x` |
| **`64K`** (`65,536`) | **`Triton 3.6 Ark Per-Tile FP8` (`<96M` L2)** | **`32.51 MiB`** | **`76.80` (`6.33x` vs FI-FP8)** | **`31.72`** | **`22.79x`** | **`11.69x`** |
| **`128K`** (`131,072`) | `PyTorch 2.11 SDPA BF16` (C++) | `1,024.00 MiB` | `1,538.05` | `1,427.46` | `1.007x` | — |
| **`128K`** (`131,072`) | `FlashInfer 0.6.11 Paged BF16` (`page=16`) | `1,024.00 MiB` | `1,550.34` | `1,437.24` | `1.000x` | — |
| **`128K`** (`131,072`) | **`Triton 3.6 Dense BF16` (Ours, `cos=0.999993`)** | `1,024.00 MiB` | **`1,545.09` (`1.003x` FI)** | **`1,437.53` (`1.000x` FI)** | **`1.000x`** | — |
| **`128K`** (`131,072`) | `FlashInfer 0.6.11 Paged FP8 E4M3FN` (`>96M` L2) | `512.00 MiB` | `934.91` | `738.90` | `1.945x` | `1.000x` |
| **`128K`** (`131,072`) | **`Triton 3.6 Ark Per-Tile FP8` (`<96M` L2)** | **`64.52 MiB`** | **`139.26` (`6.71x` vs FI-FP8)** | **`41.08`** | **`34.98x`** | **`17.99x`** |

- **Zero-Strawman Proof**: Our dense Triton 3.6 Split-K GQA kernel matches C++/CUDA `FlashInfer 0.6.11` within **`0.02%` (`1,437.53 vs 1,437.24 µs`)** at `128K` (`cosine = 0.999993`).
- **Why `Ark Per-Tile FP8` Beats `FlashInfer 0.6.11` C++ Paged FP8 by `17.99x` Warm / `6.71x` Cold**: Dense Paged FP8 at `128K` still occupies `512.0 MiB > 96.0 MiB` L2 (`738.90 µs`), whereas `Ark Per-Tile FP8` compacts active landmarks + recurrent summary into `64.52 MiB < 96.0 MiB` L2 (`41.08 µs`).
- **Real `Qwen2.5-1.5B` Layer-0 Accuracy Audit vs Stock `FlashInfer 0.6.11` Native FP8**: Under Layer 0's massive QKV-bias Key DC offset (`||mu_K|| = 778.69`), stock uncentered `FlashInfer 0.6.11` `single_decode_with_kv_cache(..., k_scale, v_scale)` degrades to `cosine = 0.9785, RMSE = 0.05479`, whereas our Three-Gauge fused pipeline achieves **`cosine = 0.99962, RMSE = 0.00728` (`7.53x` lower RMSE)**.

### 1.2 10th Handwritten Triton 3.6 Kernel: Fused Write-Time `RoPE + Key-DC Centering + H_128 + Tile-64 FP8` (`12.92x` Speedup)
`_fused_rope_three_gauge_fp8_append_kernel` (`175 regs/thread`, **`0` register spills**, `16 KiB` shared memory) exploits the block-matrix identity $[k_{\text{lo}}, k_{\text{hi}}] H_{128} = k_{\text{lo}} H_{\text{top}} + k_{\text{hi}} H_{\text{bot}}$ right after half-split RoPE and $(k_{\text{rope}} - \mu_K)$ in registers, replacing 5 separate PyTorch ATen passes with **1 single Tensor-Core pass**:

| Chunk Length (`B=4, H_kv=4, D=128`) | PyTorch Eager 5-Op Cold / Warm (`µs`) | Triton 3.6 Fused 1-Pass Cold / Warm (`µs`) | Cold DRAM Speedup | Warm CUDA Graph Speedup |
| ---: | ---: | ---: | ---: | ---: |
| **`64`** (1 Online Decode Tile) | `70.53` / `41.14` | **`14.24` / `7.63`** | **`4.95x`** | **`5.39x`** |
| **`4,096`** (`4K` Prefill) | `542.72` / `491.67` | **`100.35` / `56.89`** | **`5.41x`** | **`8.64x`** |
| **`16,384`** (`16K` Prefill) | `3,932.29` / `3,861.54` | **`342.02` / `298.83`** | **`11.50x`** | **`12.92x`** |

---

## 2. Polymorphic Multiplexed Speculative Tree (`PMST`): Prefix-Trie 2D Ancestor-Masked Verification (`> 100 tok/s` Eager / `257.5 tok/s` CUDA Graph)

In `v0.4`, linear chain speculation suffered two structural inefficiencies: (1) whenever a short `PLD` suffix match was a *false positive*, the entire 28-layer verify cycle committed `0` draft tokens; (2) on novel open-domain prompts, chaining a single top-1 candidate wasted `15–20%` of steps where the target's greedy token was `Plato-EAGLE`'s top-2 or top-3 choice.

**`PMST` Architecture (`polykern/pmst_and_flashinfer.py`)**:
- **Level-Order Breadth-First Prefix-Trie Multiplexing (`M_tree <= 8 <= 16` single Tensor-Core MMA tile)**: Merges `PLD` suffix candidates with `Plato-EAGLE (OPD)` Top-3 depth-1 + parallel `[1, 2, H]` sibling-batched depth-2 branches into one deduplicated prefix trie (`0 <= parent < child` strictly).
- **2D Ancestor Causal Mask & Overwrite-Safe $O(\text{depth})$ In-Place KV Compaction**: Verifies all branches simultaneously in **1 single 28-layer pass**; deterministic greedy tree-walk extracts the exact winning root-to-leaf path (`1,024 / 1,024` lossless) and compacts winning KV slots forward in-place without temporary buffers because `accepted_path[j] >= j` strictly.

| Decoder on Real `Qwen2.5-1.5B` (`8` Disjoint Held-Out Prompts, `1,024` Tokens) | Wall Time (`ms`) | Throughput (`tok/s`) | Overall Speedup | Open-Domain Speedup (`P0–P3`) | Grounded Speedup (`P4–P7`) | Mean Tokens / Cycle | Lossless Target Parity |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| `28-Layer Greedy Baseline` | `15,138.9` | `67.64` | `1.000x` | `1.000x` | `1.000x` | `1.000` | Reference |
| `v0.4 Pure Neural Chain (OPD + 48MiB L2-Shortlist)` | `14,888.5` | `68.78` | `1.017x` | `1.043x` | — | `1.267` | `1024 / 1024` |
| **`v0.5 Pure Neural Dynamic Tree (B_nodes=7, 0 PLD!)`** | **`13,810.3`** | **`74.15`** | **`1.096x`** | **`1.164x`** (`up to 1.290x`) | — | **`1.471`** | **`1024 / 1024`** |
| `v0.4 Polymorphic Chain Cascade (PLD -> Chain)` | `10,284.1` | `99.57` | `1.472x` | `1.221x` | **`1.852x`** | `1.781` | `1024 / 1024` |
| **`v0.5 PMST Multiplexed Prefix-Trie Tree (B_nodes=7)`** | **`10,180.2`** | **`100.59`** | **`1.487x`** | **`1.273x`** (`up to 1.510x`) | **`1.788x`** (`up to 2.694x`) | **`1.928`** | **`1024 / 1024`** |

- **Pure Neural Open-Domain Breakthrough**: Without any `PLD` lookup, upgrading linear chain drafting to parallel-sibling `7`-node tree verification lifts open-domain speedup nearly **`4x` further above break-even (`+4.3% -> +16.4%`, peaking at `1.290x` on P0)**!
- **Zero-Penalty `PLD` Hedging**: Across 154 `PLD`-active cycles, `PMST` rescued **5 `PLD` false-positive cycles** on the fly via sibling neural hedge branches in the exact same verify pass, pushing open-domain P0 to **`1.510x`** and overall eager throughput past **`100.59 tok/s`**.

---

## 3. Full-Model `28`-Layer CUDA Graph vs Python Eager Roofline & Batch-Adaptive Tree Throttling (`B = 1 .. 128`)

Why did Python Eager 28-layer latency appear flat (`14.83 -> 17.17 ms`) from `M = 1` all the way to `M = 256` tokens? Capturing the entire 28-layer `Qwen2.5-1.5B` + `445 MiB` `lm_head` forward pass into a single **`torch.cuda.CUDAGraph()`** across `M = 1 .. 1,024` exposes all three physical hardware regimes on NVIDIA L20:
- At **`M = 1`**, Full-Model CUDA Graph slashes 28-layer step latency from `14.83 ms` to **`6.084 ms` (`2.437x` faster, `164.37 tok/s` single-stream greedy — proving `58.97%` of Python Eager latency was 340-op CPU dispatch overhead, and achieving `507.4 GB/s` = `58.7%` sustained GDDR6 weight bandwidth!)**.
- At **`M >= 512`**, Python Eager (`23.04 ms`) and Full-Model CUDA Graph (`22.37 ms`) **converge completely** (`53.89 vs 53.08 ms` at `M = 1,024`), proving Ada Tensor Cores (`~51.8 µs/token` compute slope) have fully hidden CPU launch overhead!

### Real L20 CUDA-Graphed Multi-Request Batch Speculative Crossover (`B = 1 -> 128`)

| Concurrent Batch `B` | Standard CUDA-Graph Batch (`tok/s`) | Fixed `7`-Node Tree (`M = 8B`) (`tok/s` / Speedup) | **Adaptive Optimal Tree `B_nodes*(B)`** | **Adaptive CUDA-Graph System Throughput (`tok/s`)** | **Adaptive Speedup vs Standard** | **Gain vs Fixed `B_nodes=7`** |
| ---: | ---: | ---: | :---: | ---: | ---: | ---: |
| **`1`** | `164.4` | `257.4` (`1.566x`) | **`7` (`M = 8`)** | **`257.4 tok/s`** (`3.81x` vs Eager!) | **`1.566x`** | `1.000x` |
| **`2`** | `277.7` | `493.1` (`1.775x`) | **`5` (`M = 12`)** | **`508.1 tok/s`** | **`1.829x`** | `1.030x` |
| **`4`** | `531.7` | `936.6` (`1.761x`) | **`5` (`M = 24`)** | **`980.8 tok/s`** | **`1.844x`** | `1.047x` |
| **`8`** | `1,170.2` | `1,778.1` (`1.519x`) | **`5` (`M = 48`)** | **`1,853.1 tok/s`** | **`1.584x`** | `1.042x` |
| **`16`** | `2,284.2` | `3,109.5` (`1.361x`) | **`5` (`M = 96`)** | **`3,311.2 tok/s`** | **`1.450x`** | `1.065x` |
| **`32`** | `4,299.8` | `4,677.7` (`1.088x`) | **`5` (`M = 192`)** | **`5,944.8 tok/s`** | **`1.383x`** | **`1.271x` (`+27.1%`)** |
| **`64`** | `8,118.4` | `5,291.4` (**`0.652x` Regression!**) | **`1` (`M = 128`)** | **`9,210.7 tok/s`** | **`1.135x`** | **`1.741x` (`+74.1%`)** |
| **`128`** | `14,064.5` | `4,545.6` (**`0.323x` Collapse!**) | **`0` (`M = 128`, Auto-Off)** | **`14,064.5 tok/s`** | **`1.000x`** | **`3.094x`** |
