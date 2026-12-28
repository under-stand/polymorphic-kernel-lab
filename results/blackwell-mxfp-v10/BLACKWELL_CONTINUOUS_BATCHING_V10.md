# Polymorphic Kernel Lab v1.0: 20th Handwritten Slot-Pool Continuous-Batching Triton Kernel Suite, `2,590–2,660 tok/s` Single-Card `Qwen3.5-9B` Blackwell Scaling & `0-ULP` Multi-Tenant Determinism (`128/128` Bit-Exact)

## 1. Executive Summary

`v1.0` marks the **20-kernel production milestone** of `polymorphic-kernel-lab` (**`20` handwritten zero-spill OpenAI Triton kernel families**, **`54/54` unit tests passing** on both **`NVIDIA RTX PRO 5000 Blackwell sm_120`** and **`NVIDIA RTX 5880 Ada sm_89`**, and **`106/106` passing unit tests** across all four companion AI Infrastructure repositories):

1. **Defeating Multi-Tenant Continuous-Batching Nondeterminism in 4-Bit `MXFP4` (`20.98` Logit Divergence & `69/128` Collapse $\to$ `0.00000000` `0-ULP` & `128/128 = 100.0%` Bit-Exact Parity)**:
   - Production LLM APIs exhibit notorious `temperature=0` nondeterminism because dynamic continuous batching co-schedules a user's request (`B=1` solo vs `B=16` co-batched) alongside arbitrary co-tenants of heterogeneous sequence lengths and padded `CUDA Graph` dummy slots. Under **4-bit `MXFP4`**, even a `1-ULP` batch-dependent reduction difference flips discontinuous `E2M1` mid-tread thresholds ($\{0.25, 0.75, 1.25, 1.75, 2.50, 3.50, 5.00\} \cdot 2^{u-127}$): on real `32`-layer `Qwen3.5-9B`, standard non-invariant multi-tenant batching (`B=1` solo vs `B=16` heterogeneous batch) diverges by **`2.78125` at Step 0** and **`20.984375` over 32 steps**, collapsing greedy token parity to **`69/128` (`53.9%`; `sql_analytics = 2/32`, `systems_prose = 6/32`)**.
   - Combining our **20th Handwritten Zero-Spill Triton Slot-Pool Kernel Suite** with **`BLOCK_M=16` cubin-locked 5th-Gen `m16n8k64.kind::mxf4nvf4.block_scale` schedules** enforces strict row- and co-tenant-independence across every layer, driving `B=1` solo vs `B=16` adversarial co-batched (`50x` heavy-tail co-tenants + scattered non-contiguous slots + `slot_id = -1` dummy rows) logit error to **`0.00000000` (`0` ULP) across all `248,320` vocabulary logits** and **`128/128` (`100.0%`) bit-exact greedy trajectory equivalence**, with **`0-bit` state mutation** on parked idle slots.

2. **`2,590.1–2,659.8 tok/s` Real `32`-Layer `Qwen3.5-9B` Continuous-Batching `CUDA Graph` Scaling on a Single `48 GB` Workstation Blackwell GPU (`19.18×–20.01×` over `B=1`)**:
   - Because `m16n8k64.kind::mxf4nvf4.block_scale` packs `16` concurrent tenant rows into a single hardware MMA tile, scaling from `B=1` (`7.406 ms/step`) to `B=16` (`9.670 ms/step`) increases step latency by **only `+30.6%` (`+2.26 ms`) while delivering `16×` more tokens (`135.03 → 1,654.53 tok/s`, `12.25×`)**!
   - At `B=32`, a single `NVIDIA RTX PRO 5000 Blackwell` reaches:
     - **`2,590.11 tok/s` (`19.18×` over `B=1`, `12.36 ms` TPOT)** in `3.92 GiB` `H32-MSE2-MXFP4` + **`688.0 MiB` 32-Slot Hybrid `Per-Column FP8` State Pool** (`4.59 GiB` total model + 32-tenant state footprint; **`2,659.83 tok/s` / `19.65×`** with `FP32` DeltaNet pool).
     - **`2,249.16 tok/s` (`19.32×` over `B=1`, `14.23 ms` TPOT)** in our **`5.40 GiB` Lagrangian `Pareto-SweetSpot` (`MXFP4 + MXFP8`, `31/32` Top-1 & `100%` Top-5 vs `BF16`)**.
     - **`1,918.23 tok/s` (`20.01×` over `B=1`, `16.68 ms` TPOT)** in `7.62 GiB` `Uniform H32-MXFP8`.

3. **20th Handwritten Zero-Spill Triton Slot-Pool Kernel Suite & Honest `96 MiB` L2 Crossover Diagnosis**:
   - Fuses non-contiguous physical slot indirection (`slot_id = slot_indices[b]`) and `CUDA Graph` negative-sentinel dummy-slot hardware no-ops (`slot_id < 0` $\implies$ zero state-pool reads/writes, clean zero outputs) across:
     - `triton_batched_slot_causal_conv1d_silu_step` (`34 regs / 0 spills`, `28.98 µs` for 24 layers at `B=1`, `86.28 µs` at `B=32`)
     - `triton_batched_slot_deltanet_recurrent_step` (`56 regs / 0 spills` for `Per-Column FP8`, `54 regs / 0 spills` for `FP32`)
     - `triton_batched_slot_gqa_decode` (`64 regs / 0 spills`, 100% device-driven `write_pos` KV append + `BLOCK_KV=16` prefix/tail `0-ULP` online softmax without host `.item()` sync!)
   - Across `24` `Gated-DeltaNet` layers, `Per-Column FP8` shrinks recurrent state from **`48.00 → 12.38 MiB/tenant` (`3.88×`, `63/64 = 98.44%` 32-layer Top-1 agreement with `FP32` state pool, `median KL = 0.00746`)**, keeping `B <= 7` (`86.6 MiB < 96.0 MiB` L2) inside Blackwell's L2 cache and overtaking `FP32` state-pool latency by **`1.052×` (`B=8`) $\to$ `1.199×–1.207×` (`B=16`, `1,618.9 → 1,350.1 µs`)** once `FP32` spills past `96 MiB` L2 (`384–1,536 MiB`).

---

## 2. Experiment 1: 20th Slot-Pool Kernel Suite & `24`-Layer `96 MiB` L2 Phase Transition (`RTX PRO 5000 sm_120`)

| Batch `B` | Active `FP32` Pool (`MiB`) | Active `FP8` Pool (`MiB`) | `FP8` Fits `96 MiB` L2? | 24L `FP32` Warm CG (`µs`) | 24L `FP8` Warm CG (`µs`) | `FP8 vs FP32` Warm Speedup | 24L Slot `Conv1d` (`µs`) | 8L Hetero Slot `GQA` (`µs`) | Physical Regime Diagnosis |
| ---: | ---: | ---: | :---: | ---: | ---: | ---: | ---: | ---: | --- |
| `1` | `48.0` | `12.38` | Yes | `70.03` (`1,437 GB/s`) | `138.38` | `0.506×` | `28.98` | `47.35` | Both reside in `96 MiB` L2; `FP32` avoids quant ALU |
| `2` | `96.0` | `24.75` | Yes | `129.36` (`1,556 GB/s`) | `205.20` | `0.630×` | `29.06` | `75.90` | `FP32` touches `96 MiB` L2 ceiling |
| `4` | `192.0` | `49.50` | Yes | `348.86` (`1,154 GB/s`) | `370.00` | `0.943×` | `34.98` | `75.95` | `FP32` begins spilling L2; `FP8` stays 100% L2-resident |
| **`8`** | **`384.0`** | **`99.00`** | **Edge** | **`714.06`** | **`678.70`** | **`1.052×`** | **`39.33`** | **`124.50`** | **`FP8` overtakes `FP32` as GDDR7 R+W traffic dominates** |
| **`16`** | **`768.0`** | **`198.00`** | No | **`1,618.86`** | **`1,350.14`** | **`1.199×` (`1.207×` cold)** | **`53.43`** | **`146.43`** | **`3.88×` smaller GDDR7 R+W cuts `268.7 µs/step`** |
| **`32`** | **`1,536.0`** | **`396.00`** | No | **`3,033.91`** | **`2,613.10`** | **`1.161×`** | **`86.28`** | **`237.68`** | **Saves `420.8 µs/step` & `1.11 GiB` VRAM per 32 slots** |

> **Full-Model Weight-Eviction Subtlety**: In an isolated 24-layer DeltaNet microbenchmark, `B <= 2` stays resident inside the `96 MiB` L2 cache across consecutive replays (`70 µs` vs `421 µs` cold). During full 32-layer `Qwen3.5-9B` inference, streaming `3.92–7.62 GiB` of model weights evicts L2 every step, so both `FP32` and `FP8` recurrent pools operate at cold DRAM speed (`434 µs` at `B=1`), while at `B=16` full-model `MXFP4 + FP8 Pool` (`1,654.53 tok/s`) edges ahead of `MXFP4 + FP32 Pool` (`1,638.02 tok/s`) and cuts 32-tenant hybrid state memory to **`688.0 MiB`** (`vs 1,828 MiB`), enabling `200+` concurrent tenants on a single `48 GB` card.

---

## 3. Experiment 2: Real `32`-Layer `Qwen3.5-9B` Multi-Tenant `CUDA Graph` Scaling (`B = 1..32`)

| Batch `B` | `MXFP4 (3.92 GiB) + FP8 Pool` (`ms` / **`tok/s`**) | `MXFP4 (3.92 GiB) + FP32 Pool` (`ms` / **`tok/s`**) | `Pareto-SweetSpot (5.40 GiB) + FP8 Pool` (`ms` / **`tok/s`**) | `MXFP8 (7.62 GiB) + FP8 Pool` (`ms` / **`tok/s`**) |
| ---: | ---: | ---: | ---: | ---: |
| `1` | `7.406 ms` / **`135.03`** (`1.00×`) | `7.388 ms` / **`135.35`** (`1.00×`) | `8.592 ms` / **`116.39`** (`1.00×`) | `10.430 ms` / **`95.88`** (`1.00×`) |
| `2` | `7.776 ms` / **`257.21`** (`1.90×`) | `7.770 ms` / **`257.40`** (`1.90×`) | `8.963 ms` / **`223.15`** (`1.92×`) | `10.799 ms` / **`185.21`** (`1.93×`) |
| `4` | `8.059 ms` / **`496.33`** (`3.68×`) | `8.068 ms` / **`495.77`** (`3.66×`) | `9.275 ms` / **`431.26`** (`3.71×`) | `11.088 ms` / **`360.75`** (`3.76×`) |
| `8` | `8.597 ms` / **`930.55`** (`6.89×`) | `8.595 ms` / **`930.74`** (`6.88×`) | `9.862 ms` / **`811.22`** (`6.97×`) | `11.656 ms` / **`686.32`** (`7.16×`) |
| **`16`** | **`9.670 ms` / `1,654.53` (`12.25×`)** | `9.768 ms` / `1,638.02` (`12.10×`) | **`10.969 ms` / `1,458.64` (`12.53×`)** | **`12.766 ms` / `1,253.32` (`13.07×`)** |
| **`32`** | **`12.355 ms` / `2,590.11` (`19.18×`)** | **`12.031 ms` / `2,659.83` (`19.65×`)** | **`14.228 ms` / `2,249.16` (`19.32×`)** | **`16.682 ms` / `1,918.23` (`20.01×`)** |

---

## 4. Experiment 3 & 4: `0-ULP` Multi-Tenant Determinism Audit & `(B, MTP)` Scheduler Policy

### 4.1 Solo `B=1` vs Co-Scheduled `B=16` Heterogeneous Multi-Tenant `CUDA Graph` (`3.92 GiB` `MXFP4`)

| Multi-Tenant Execution Path (`B=1` Solo vs `B=16` Co-Batched w/ `50×` Outliers & `slot_id=-1` Dummy Rows) | Step-0 Max `248K`-Vocab Logit Diff | 32-Step Max Logit Diff | Greedy Token Equivalence (`4 × 32`) | Per-Prompt Parity (`code / sql / math / sys`) | Parked Idle Slot Zero-Bit Mutation |
| --- | ---: | ---: | ---: | :---: | :---: |
| Standard Non-Invariant Multi-Tenant Batching (`cuBLAS` + Padded `SDPA` + Dynamic Schedule) | `2.78125000` | `20.98437500` | `69/128` (`53.9%`) | `32/32, 2/32, 29/32, 6/32` | Yes |
| **`v1.0` 20th-Kernel Slot-Pool + `BLOCK_M=16` Cubin-Locked `mxf4nvf4` Engine** | **`0.00000000` (`0` ULP)** | **`0.00000000` (`0` ULP)** | **`128/128` (`100.0%`)** | **`32/32, 32/32, 32/32, 32/32`** | **Yes (`100%`)** |

### 4.2 Production Adaptive `(Batch B, Native MTP)` Operating Policy

- **`B = 1` (Single-Tenant Interactive Low-TPOT Regime)**: Activate **Zero-Clone Native `MTP-PMST` (`K_draft = 2..3`, `172.1–215.1 tok/s`, `4.7–5.8 ms/tok`)**, winning **`1.27×–1.59×`** over `B=1` `K=0` (`135.03 tok/s`) by filling unused rows of the `m16n8k64` Tensor-Core tile with draft tokens.
- **`B = 2..8` (Transitional Multi-Tenant Regime)**: `K=0` Slot-Pool Continuous Batching already reaches **`257.2 → 930.6 tok/s`** while keeping per-tenant TPOT under **`8.60 ms`** (`>116 tok/s/user`); optional shallow `K=1` MTP applies only when strict single-stream TPOT `< 6.5 ms` is required.
- **`B >= 16` (High-Throughput Multi-Tenant Regime)**: Throttle speculative drafting to **`K* = 0`** (`100%` of `m16n8k64` Tensor-Core rows carry real tenant tokens with zero rejected-draft wasted FLOPs), delivering **`1,654.5 → 2,590.1 tok/s` (`2,249.2 tok/s` in `5.40 GiB` Pareto)** with **`0-ULP` multi-tenant determinism**.

---

## 5. Reproducibility

```bash
# 1. Run all 54 mathematical, PTX, 0-ULP speculative & multi-tenant unit tests (Blackwell sm_120 & Ada sm_89)
python3 -m unittest discover -s tests -v

# 2. Run the full 32-layer Qwen3.5-9B v1.0 Multi-Tenant Continuous-Batching & 0-ULP Determinism Suite
python3 -m polykern.blackwell_mxfp_v10_study \
  --model-dir /path/to/Qwen3.5-9B \
  --output results/blackwell-mxfp-v10/blackwell_mxfp_v10.json
```
