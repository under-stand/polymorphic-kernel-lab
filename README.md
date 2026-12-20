# Polymorphic Kernel Lab

First-principles **OpenAI Triton 3.6 GPU kernels** and a **Tiered Persistent Hot-Reload Harness (`Sinter-Lite`)** investigating two frontier LLM inference questions on real **NVIDIA L20 (`Ada sm_89`, 92 SMs, 96 MiB L2 Cache)** silicon:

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
    triton_kernels.py      # 10 handwritten Triton 3.6 kernels (BF16, Native sm_89 FP8 Split-K/Ark & Fused 3-Gauge Write)
    persistent_harness.py  # In-process hot-reload engine, 160 MiB L2 scrubber, 4-stage gate & CUDA Graph bench
    plasd.py               # Identity-Gauge Ridge Procrustes (Plato's Key), MSA2 Shared-KV router & dual-stream model
    qwen_l20_study.py      # Real Qwen2.5-1.5B-Instruct 28-layer transplant, 8K passkey & PCIe dual-stream runner
    spec_and_spectrum.py   # Self-speculative speedup envelope, Cramér-Wold SIGReg test, d_eff & PTGS entropy tempering
    qwen_v03_l20_study.py  # Real Qwen2.5-1.5B-Instruct PTGS pass@16, SIGReg spectral paradox & Plato-Spec boundary runner
    fp8_and_eagle.py       # Exact E4M3FN LUT, Three-Gauge Hadamard/Centering/Tile codecs, 128K L2 & EAGLE byte-cost models
    qwen_v04_l20_study.py  # Real L20 128K Ark-FP8 L2 recapture, Qwen2.5 334x KL FP8 Triad & Polymorphic Plato-EAGLE OPD
    pmst_and_flashinfer.py # Level-order Prefix-Trie PMST, 2D ancestor mask, lossless tree-walk & Batch Roofline throttling
    qwen_v05_l20_study.py  # FlashInfer 0.6.11 head-to-head, 10th fused FP8 write kernel, PMST & 28L CUDA-Graph crossover
  results/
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
  tests/
    test_polykern.py       # CPU FP64 invariant tests + GPU Triton-vs-FP64 parity & zero-spill tests
    test_plasd.py          # Marchenko-Pastur Ridge Procrustes, chaining, Shared-KV needle & dual-stream tests
    test_spec_and_spectrum.py # SIGReg Cramér-Wold test, full-vs-subspace whitening, self-spec & pass@K tests
    test_fp8_and_eagle.py  # Hadamard involution, E4M3FN cancellation duality, Three-Gauge Triad & sm_89 FP8 kernel parity
    test_pmst_and_flashinfer.py # Prefix-trie multiplexing, 2D ancestor mask, lossless hedge rescue & 10th fused kernel parity
```

## Quick Start

```bash
# Run mathematical & roofline invariant unit tests (works on any CPU or GPU host)
python3 -m unittest discover -s tests -v

# On an NVIDIA GPU host with PyTorch + Triton >= 3.0:
python3 -m polykern.persistent_harness --output results/l20-sm89/benchmark_l20.json
```
