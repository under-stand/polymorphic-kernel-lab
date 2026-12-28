# Polymorphic Kernel Lab v0.8: Blackwell `sm_120` 5th-Gen Block-Scaled Tensor Cores (`MXFP4` / `MXFP8`), `UE8M0` Deadband Rescue, `FlashInfer 0.7.6` `128K` Calibration & `215 tok/s` `Qwen3.5-9B` Engine

## 1. Executive Summary

`v0.8` advances `polymorphic-kernel-lab` to **17 handwritten zero-spill Triton kernel families** (`42/42` GPU unit tests passing with `0` register spills across both **`NVIDIA RTX PRO 5000 Blackwell` [`sm_120`, `Triton 3.9.0`, `CUDA 13.2`]** and **`NVIDIA RTX 5880 Ada` [`sm_89`, `Triton 3.2.0`]**), unlocking **native 5th-Generation Blackwell Block-Scaled Tensor Cores** via `tl.dot_scaled` verified at the PTX assembly level:

1. **Blackwell `sm_120` PTX Lowering Law & The Mixed `e4m3 × e2m1` Silent `BF16` Fallback Trap**:
   - Unlike datacenter `sm_100` (`tcgen05.mma` + `TMEM`), workstation/edge Blackwell `sm_120` executes 5th-Gen block-scaled Tensor Core math via warp-synchronous `mma.sync.aligned.*.block_scale` directly on registers.
   - Auditing emitted PTX assembly on `[128, 128, 128]` tiles reveals a critical compiler boundary in `Triton 3.9.0 / CUDA 13.2`:
     - **Homogeneous `MXFP8` (`e4m3 × e4m3`)**: emits `128 × mma.sync.aligned.m16n8k32.row.col.kind::mxf8f6f4.block_scale.scale_vec::1X.f32.e4m3.e4m3.f32.ue8m0` (`0` spills).
     - **Homogeneous `MXFP4` (`e2m1 × e2m1`)**: emits **`64 × mma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4.block_scale.scale_vec::2X.f32.e2m1.e2m1.f32.ue8m0`** (`0` spills, `168` regs at `128×128`, `40` regs at `16×128`, `4×` fewer MMA instructions than `BF16`).
     - **Mixed `e4m3 × e2m1` Trap**: silently decomposes to software dequantization + **`256 × mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32` with `16` register spills** (`50` spills when `rhs_k_pack=False`).
2. **16th & 17th Handwritten Triton Kernels (`triton_fused_hadamard32_mxfp_quantize` & `triton_mxfp_block_scaled_linear`)**:
   - **16th Kernel (`40 regs / 0 spills`)**: fuses zero-centered `(1 + w)` `RMSNorm` + orthonormal `32×32` Walsh-Hadamard gauge `H_32` + bit-exact IEEE-754 `UE8M0` exponent extraction + Dual-Exponent `{u_ceil - 1, u_ceil}` `MSE2` scale selection + 2-per-byte `E2M1` nibble packing (`4.13 µs` for `K=4096`).
   - **17th Kernel (`79–167 regs / 0 spills`)**: coalesces both packed weights `[K_packed, N]` and `UE8M0` scales `[K // 32, N]` along `N`, running **`5.98×–10.99×` faster** than iso-silicon software-emulated `E2M1 -> BF16` MMA (`24.77 µs` vs `272.1 µs` at `M=64`), **`5.331×` faster** than `RMSNorm + cuBLAS BF16` on `mlp.gate_up_proj [24576, 4096]` (`176.80 → 33.17 µs`, shrinking `192 MiB → 51.0 MiB < 96 MiB` L2!), and **`3.705×` faster** on `Qwen3.5-9B`'s `248,320 × 4,096` `lm_head` (`1,708.61 → 461.19 µs`, sustaining **`1,094.8 GB/s` cold GDDR7 bandwidth**).
3. **`FlashInfer 0.7.6` C++/CUDA Head-to-Head Calibration on `Blackwell sm_120` (`32K → 128K`)**:
   - At `128K` context (`B=2, M_tree=8, GQA 32:4, D=128`, `512 MiB` BF16 KV), our 11th Handwritten Paged-Tree `Ark-FP8` Single-Register Bitmask Kernel (`32.0 MiB < 96 MiB` L2, `cosine = 0.999589`) executes in **`92.36 µs` warm (`112.64 µs` cold)** — **`4.921×` faster than `FlashInfer 0.7.6 BatchPrefill(custom_mask)` (`454.46 µs`)**, **`19.88×` faster than `8× FlashInfer 0.7.6 Native FP8 Decode` (`1,835.70 µs`)**, and **`38.29×` faster than `8× FlashInfer 0.7.6 BF16 Decode` (`3,536.06 µs`)**.
4. **Full `32`-Layer `Qwen3.5-9B` `UE8M0` Deadband Rescue & `215.09 tok/s` `CUDA Graph` Engine**:
   - `H_32 + MSE2` nearly **doubles `{4.0, 6.0}` top-ring `E2M1` codebook utilization (`7.5% → 15.7%`)** on real `Qwen3.5-9B` weights and cuts 32-layer median logit KL divergence **`2.28×` (`0.08298 → 0.03641`)**, while `H32-MXFP8` reaches **`median KL = 0.00155` (`31/32` Top-1, `32/32 = 100%` Top-5)**.
   - End-to-end 32-layer `Qwen3.5-9B` `CUDA Graph` throughput on a single `RTX PRO 5000 Blackwell`:
     - **`BF16` (`15.60 GiB` linear weights)**: `64.49 tok/s` (`M=1`) → **`118.05 tok/s`** (`Zero-Clone MTP-PMST`, peak `125.68 tok/s`, `192/192` parity)
     - **`H32-MXFP8` (`7.80 GiB` linear weights)**: **`90.13 tok/s`** (`M=1`, `1.40×`) → **`159.10 tok/s`** (`Zero-Clone MTP-PMST`, **`2.467×`** over BF16 `M=1`, **peak `171.71 tok/s`**)
     - **`H32-MSE2-MXFP4` (`4.02 GiB` linear weights, `3.88×` compression)**: **`132.13 tok/s`** (`M=1`, **`2.049×`**) → **`188.06 tok/s`** (`Zero-Clone MTP-PMST`, **`2.916×`** over BF16 `M=1`, **peak `215.09 tok/s`**), while empirically demonstrating 4-bit batch/step-granularity non-associativity on near-tie logits.

---

## 2. Key Empirical Tables (`results/blackwell-mxfp-v08/blackwell_mxfp_v08.json`)

### A. Blackwell `sm_120` `[128, 128, 128]` PTX Lowering Audit (`Triton 3.9.0` / `CUDA 13.2`)

| Operand Formats | Registers | Spills | MMA Count | Emitted Hardware PTX Opcode | Native `block_scale`? |
| :--- | :---: | :---: | :---: | :--- | :---: |
| `e4m3 × e4m3` (`MXFP8`) | `255` | `0` | `128` | `mma.sync.aligned.m16n8k32.row.col.kind::mxf8f6f4.block_scale.scale_vec::1X.f32.e4m3.e4m3.f32.ue8m0` | **Yes** |
| `e4m3 × e2m1` (Mixed Trap) | `255` | **`16`** | `256` | `mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32` *(silent SW upcast!)* | **No (Fallback)** |
| `e2m1 × e2m1` (`MXFP4`) | **`168`** | **`0`** | **`64`** | `mma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4.block_scale.scale_vec::2X.f32.e2m1.e2m1.f32.ue8m0` | **Yes (`4×` denser)** |

### B. `Qwen3.5-9B` Operator Latency (`RMSNorm + Linear`, `NVIDIA RTX PRO 5000 Blackwell`)

| Operator `[N, K]` | `M` | `BF16` Cold / Warm (`µs`) | `H32-MXFP8` Cold / Warm (`µs`) | `H32-MXFP4` Cold / Warm (`µs`) | `MXFP4` vs `BF16` Warm | HW `block_scale` vs SW-Emu |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `attn_out [4096, 4096]` | `1` / `64` | `53.25 / 43.01` · `64.21 / 35.12` | `61.31 / 24.97` · `69.63 / 39.12` | `47.10 / 16.58` · `48.94 / 24.77` | **`2.595×`** / `1.418×` | **`6.067×` / `10.986×`** |
| `deltanet_qkvz [12288, 4096]` | `1` / `64` | `110.08 / 96.49` · `125.22 / 85.97` | `83.97 / 34.29` · `96.10 / 59.53` | `65.54 / 22.68` · `69.63 / 39.08` | **`4.255×`** / `2.200×` | **`5.060×` / `9.657×`** |
| `mlp_gate_up [24576, 4096]` | `1` / `64` | `193.54 / 176.80` · `216.06 / 200.91` | `124.93 / 68.61` · `121.04 / 97.67` | **`66.86 / 33.17`** · `73.66 / 51.21` | **`5.331×`** (`51M < 96M L2`) | **`3.779×` / `10.115×`** |
| `lm_head [248320, 4096]` | `1` / `8` | `1739.8 / 1708.6` · `1731.6 / 1672.1` | `928.3 / 881.3` · `937.0 / 889.4` | **`493.6 / 461.2`** · **`501.9 / 466.3`** | **`3.705×`** (`1,095 GB/s` cold) | **`2.153×` (`8.784×` @ `M=64`)** |

### C. `128K` Paged-Tree Verification vs C++/CUDA `FlashInfer 0.7.6` (`B=2, M_tree=8, GQA 32:4, D=128`)

| Context | `PyTorch 2.14 SDPA` | `8× FlashInfer 0.7.6 BF16` | `8× FlashInfer 0.7.6 FP8` | `FlashInfer 0.7.6 CustomMask` | **11th Triton `Ark-FP8` (`<96M` L2)** | Speedup vs `FI 0.7.6 CustomMask` |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `32K` | `1,716.0 µs` | `936.6 µs` | `242.7 µs` | `123.67 µs` | **`39.30 µs`** (`8 MiB`) | **`3.147×` warm (`23.8×` vs 8×Dec)** |
| `64K` | `3,418.2 µs` | `1,803.8 µs` | `917.4 µs` | `234.86 µs` | **`55.52 µs`** (`16 MiB`) | **`4.230×` warm (`32.5×` vs 8×Dec)** |
| `128K` | `6,821.7 µs` | `3,536.1 µs` | `1,835.7 µs` | `454.46 µs` | **`92.36 µs`** (`32 MiB`) | **`4.921×` warm / `4.218×` cold (`38.3×` vs 8×Dec)** |
