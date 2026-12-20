# NVIDIA L20 (`sm_89`) First-Principles Study: Breaking the Softmax Wall & Persistent Kernel Specialization

* **Hardware**: `NVIDIA L20` (`Ada Lovelace sm_89`, `92` SMs, `44.52 GiB` GDDR6 `864 GB/s` theoretical peak, **`96.0 MiB` L2 Cache**)
* **Software Stack**: `PyTorch 2.11.0+cu130`, `OpenAI Triton 3.6.0`
* **Raw Telemetry**: [`benchmark_l20.json`](benchmark_l20.json)

## 1. Three Hardware Discoveries on Real Silicon

### Discovery A — The Dual Anatomy of the Fine-Grained Sparse Attention Trap
Under `GQA 8:1` (`H_q = 32, H_kv = 4, D = 128`), throwing away `87.5%` of tokens (`keep_ratio = 12.5%`) via read-time masks hits two orthogonal hardware walls:
1. **GQA Union Bandwidth Amplification (`triton_gqa_query_divergent_sparse_trap_12p5`)**: When each query head dynamically picks `12.5%` tokens at decode time, the union of KV rows needed across the `8` query heads sharing one KV head is $1 - (1 - 0.125)^8 = 65.64\%$ (measured **`65.66%`** at `64K`). Thus `336 MiB` out of `512 MiB` is still pulled from GDDR6, register usage bloats from `86` to **`154` regs/thread**, and `64K` cold latency barely moves (`835.58 µs -> 616.45 µs`, only **`1.36x`**!).
2. **100% Tile Activation & Register Bloat (`triton_sparse_trap_12p5`)**: Even if all 8 GQA heads share an identical KV-level scattered mask (allowing full 256-byte rows to predicate off DRAM loads), $1 - (1 - 0.125)^{64} = 99.98\%$ (measured **`100.0%`**) of `BLOCK_N = 64` tiles remain active, executing `100%` of Tensor-Core MMA + Online-Softmax instructions at `128` regs/thread (`152.81 µs` CUDA Graph vs **`35.85 µs`** for write-time compacted `Ark` — **`4.26x` slower**).

### Discovery B — Crossing the `96 MiB` L2 Residency Cliff (`20.32x` Warm Decode Speedup)
At `B = 4, L = 65,536`, full dense `BF16` KV cache occupies **`512.0 MiB`** (`5.33x` larger than L20's `96.0 MiB` L2 cache), forcing every decode step to stream from off-chip GDDR6 (`835.58 µs` cold / `728.37 µs` warm CUDA Graph, `642.51 GB/s`).
By routing at write time into contiguous stream-compacted landmarks (`12.5%` = `64.0 MiB`) plus a constant-size $O(D^2)$ recurrent linear summary (`S_lin, z_lin` = `0.5 MiB` across `B=4, H_kv=4`) fused via the overflow-proof shared log-domain anchor $m_* = \max(m_{\text{exact}}, 0)$:
* **160 MiB L2-Scrubbed Cold Latency** drops `835.58 µs -> 138.24 µs` (**`6.04x`** faster than Dense FlashDecoding, **`10.26x`** faster than PyTorch Eager, `max_abs_err = 9.0e-7` vs FP32, `0` register spills).
* **Consecutive Autoregressive CUDA-Graph Latency** collapses `728.37 µs -> 35.85 µs` (**`20.32x` speedup**) because the entire **`64.5 MiB` active working set fits inside L20's `96.0 MiB` L2 SRAM**!

### Discovery C — Why Static Kernel Schedules Lose Under Shifting Traffic (`Polymorphic Inference`)
Inside `PersistentKernelEngine` (full `RMSNorm + RoPE + Ark Decode + Residual` block):
* **CUDA Graph eliminates `146.94 µs` (`84.5%`) of pure CPU launch overhead** on short interactive bursts (`B=1, L=1024`: `173.99 µs -> 27.06 µs`), experimentally confirming the Together Compiler finding that graph capture alone recovers the vast majority of megakernel launch savings.
* **Schedule Crossover**: `b64_sk2_w4` (`SPLIT_K=2`) wins on short bursts (`25.91 µs` vs `32.51 µs` for `SPLIT_K=32`), but loses badly on `64K` batch-4 agentic decode (`108.26 µs`, leaving `60/92` SMs idle!) where hot-switching to `b64_sk8_w4` (`128` CTAs across `92` SMs) cuts latency to **`57.34 µs` (`1.89x` faster; `2.74x` over `b32_sk2_w2`)** with sub-millisecond Python module hot-swap and strict 4-stage spill/fidelity gating.
