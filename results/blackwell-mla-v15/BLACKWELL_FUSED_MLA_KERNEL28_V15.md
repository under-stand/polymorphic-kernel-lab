# Blackwell & Ada `v1.5.0` Report: Kernel `#28` Fused Single-Pass Absorbed-MLA (`INT4+FP8`, `1.00×` Traffic) vs `FlashMLA-BF16` & `GQA`

**Hardware & Software Environment**
- **Primary Silicon (`Blackwell sm_120`)**: `NVIDIA RTX PRO 5000 Blackwell` (`96.0 MiB` L2, GDDR7), `PyTorch 2.11.0+cu128`, `Triton 3.6.0` — Full suite **`122/122 OK (0 skipped, 0 spills, 44.647s)`**, study elapsed `41.41s`, peak VRAM `19,598.9 MiB`.
- **Cross-Generation Silicon (`Ada sm_89`)**: `NVIDIA RTX 5880 Ada Generation` (`96.0 MiB` L2, GDDR6), `PyTorch 2.6.0+cu124`, `Triton 3.2.0` — Frontier `v1.5` suite **`12/12 OK (0 skipped, 0 spills, 11.074s)`**, study elapsed `7.08s`, peak VRAM `2,028.3 MiB`.
- **Local CPU**: **`122/122 OK (skipped=48, 0.292s)`**.
- **Real Model Weights**: `Qwen2.5-1.5B-Instruct` (`L14`) & `Qwen3.5-9B` (`L15` Full-Attn).
- **Persisted Raw Telemetry**: [`blackwell_mla_v15.json`](blackwell_mla_v15.json) | [`ada5880_mla_v15.json`](ada5880_mla_v15.json).

---

## Executive Summary

**Why `v1.4.0` `Kernel #27` (`pid_vd=4`) was slow, and how `Kernel #28` collapses traffic `4.814× → 1.000×`**:
- In `Kernel #27`, splitting `D_c=512` across `4` `pid_vd` CTAs forced every CTA to recompute `Q @ C^T` (`4 × 354 = 1,416 B/tok`) **and** reload its `128d` `C_packed` slice a second time for `P @ V` (`+288 B/tok = 1,704 B/tok`), turning `88.50 MiB` of physical `128K` KV into **`426.0 MiB` (`4.814×`)** of logical read traffic.
- **`Kernel #28`** (`absorbed_mla_int4_fp8_fused_singlepass_stage1_kernel`) views the **exact same `354 B/tok` `uint8` pool** as little-endian `int32` (`8` contiguous `INT4` dims/word), preloads `Q_nope` & `Q_rope` once outside the loop, holds packed `w0..w3` + `sc0..sc3` in registers across online softmax, and unpacks directly to `bf16` on-the-fly for both `Q@C^T` and `P@V` — **`1.000×` (`354 B/tok`, `88.50 MiB < 96.0 MiB` L2, `L2` cutoff `142,179` tokens vs `43,690` `FlashMLA-BF16` vs `24,576` `GQA-4`)**.

| Headline Metric (`128K`, `B=2, D_c=512, D_r=64`) | `Blackwell sm_120` (`Triton 3.6.0`) | `Ada RTX 5880 sm_89` (`Triton 3.2.0`) |
| --- | ---: | ---: |
| **`#28` vs `#27` (`H_q=16`, Cold / Warm CG)** | **`4.21× / 5.06×`** (`sk=32` CG **`5.17×`**) | **`4.69× / 5.22×`** |
| **`#28` vs `FlashMLA-BF16` (`H_q=16`, Cold / Warm CG)** | **`1.28× / 1.38×`** (`sk=32` CG **`1.41×`**) | **`1.35× / 1.27×`** |
| **`#28` vs `GQA-4 BF16` (`H_q=16`, Cold / Warm CG)** | **`1.27× / 1.51×`** (`sk=32` CG **`1.54×`**) | **`2.14× / 2.13×`** |
| **`#28` vs `Eager BF16-MLA` (`H_q=16`, Cold / Warm CG)** | **`3.37× / 3.96×`** | **`3.66× / 3.79×`** |
| **`#28` vs `FlashMLA-BF16` (`H_q=64`, Cold / Warm CG)** | **`1.19× / 1.17×`** | `0.93× / 0.90×` *(ALU unpack crossover)* |
| **`#28` vs `GQA-8 BF16` (`H_q=64`, `11.57×` smaller KV)** | **`1.04× / 1.03×`** | **`1.68× / 1.63×`** |
| **Output Cosine (`#28 vs BF16-Ref` / `#28 vs #27`)** | **`0.997030 / 0.999998`** | **`0.997030 / 0.999998`** |

---

## Compiler & Hardware Lowering Discovery: Why `BLOCK_T=64` Uses **80 Fewer Registers**

- **`num_warps=16` Hardware Cap**: On both `sm_120` and `sm_89`, `16` warps (`512` threads/CTA) hard-caps registers at `65,536 / 512 = 128 regs/thread`, causing `BLOCK_H=32, BLOCK_T=32` to spill (`34` spills on `sm_120`, `90` spills on `sm_89`). Keeping **`num_warps=8` (`256` threads/CTA = `255` regs/thread)** and defaulting `block_t=16` when `block_h=32` eliminates **100% of spills** on both GPUs.
- **`BLOCK_T=64` SMEM Staging Win (`H_q=16, num_warps=8`)**:
  - `Blackwell sm_120`: `BLOCK_T=32` takes **`248 regs / 0 spills / 53,248 B SMEM`** (`559.10 µs @ 128K`), whereas **`BLOCK_T=64` drops to `168 regs (-80 regs!) / 0 spills / 88,064 B SMEM` (`370.69 µs @ 128K`, `1.51×` faster!)**.
  - `Ada RTX 5880 sm_89`: `BLOCK_T=32` hits **`255 regs / 2 spills / 55,296 B SMEM`** (`512.00 µs`), whereas **`BLOCK_T=64` reaches `255 regs / 0 spills / 92,160 B SMEM` (`368.64 µs`, `1.39×` faster!)**.
- `FlashMLA-BF16` (`BLOCK_T=32, num_warps=8`): `sm_120` **`128 regs / 0 spills / 59,392 B SMEM`**, `sm_89` **`128 regs / 0 spills / 55,296 B SMEM`**. Stage 2 Split-K reducer: `32–36 regs / 0 spills` (`sm_120`), `40 regs / 0 spills` (`sm_89`).

---

## Suite 1 — `H_q=16` Apples-to-Apples 5-Way Absorbed-MLA (`8K / 32K / 128K`, Cold / Warm CG `µs`)

**Traffic Model (`128K, B=2, D_c=512, D_r=64`)**:
| Scheme | Phys. `B/tok` | Logical `B/tok` | Amp. | Pool `MiB` | Logical `MiB` | `≤96 MiB` L2? | `L2` Cutoff (toks) |
| --- | ---: | ---: | ---: | ---: | ---: | :---: | ---: |
| **`Kernel #28` (`Single-Pass INT4+FP8`)** | **`354`** | **`354`** | **`1.000×`** | **`88.50`** | **`88.50`** | **YES** | **`142,179`** |
| `Kernel #27` (`pid_vd=4 INT4+FP8`) | `354` | `1,704` | `4.814×` | `88.50` | `426.00` | YES | `142,179` |
| `FlashMLA-BF16` (`Single-Pass Triton`) | `1,152` | `1,152` | `1.000×` | `288.00` | `288.00` | NO | `43,690` |
| `Eager BF16-MLA` (excl. `[B,H,T]` logits) | `1,152` | `2,176` | `1.889×` | `288.00` | `544.00` | NO | `43,690` |
| `GQA-4 BF16 SDPA` | `2,048` | `2,048` | `1.000×` | `512.00` | `512.00` | NO | `24,576` |

**`Blackwell RTX PRO 5000 (sm_120)`**
| `seq_len` | `#28` Best (`bt, sk`) | `#27` (`sk=16`) | `FlashMLA-BF16` | `Eager MLA` | `GQA-4 SDPA` | `#28/#27` | `#28/FlashMLA` | `#28/GQA-4` | `cos` (`#28/Ref`) |
| ---: | --- | --- | --- | --- | --- | ---: | ---: | ---: | ---: |
| `8,192` | **`36.86 / 25.38`** (`64, 32`) | `110.59 / 105.09` | `51.20 / 25.12` | `88.06 / 64.29` | `45.06 / 27.17` | **`3.00× / 4.14×`** | **`1.39× / 0.99×`** | **`1.22× / 1.07×`** | `0.995378` |
| `32,768` | **`104.45 / 78.69`** (`64, 32`) | `399.36 / 388.38` | `141.31 / 74.59` | `342.02 / 215.90` | `131.07 / 123.46` | **`3.82× / 4.94×`** | **`1.35× / 0.95×`** | **`1.25× / 1.57×`** | `0.995529` |
| **`131,072`** | **`370.69 / 302.43`** (`64, 64`)* | `1,560.58 / 1,529.18` | `473.09 / 416.22` | `1,249.28 / 1,198.30` | `471.04 / 455.46` | **`4.21× / 5.06×`** | **`1.28× / 1.38×`** | **`1.27× / 1.51×`** | **`0.997030`** |

*\*Note: at `128K` on `sm_120`, `(bt=64, sk=32)` achieved **`372.74 µs` cold / `295.71 µs` warm CG** (`5.17×` vs `#27` CG, `1.41×` vs `FlashMLA-BF16` CG, `1.54×` vs `GQA-4` CG).*

**`Ada RTX 5880 (sm_89)`**
| `seq_len` | `#28` Best (`bt, sk`) | `#27` (`sk=16`) | `FlashMLA-BF16` | `Eager MLA` | `GQA-4 SDPA` | `#28/#27` | `#28/FlashMLA` | `#28/GQA-4` | `cos` (`#28/Ref`) |
| ---: | --- | --- | --- | --- | --- | ---: | ---: | ---: | ---: |
| `8,192` | **`40.96 / 34.50`** (`64, 32`) | `133.12 / 131.07` | `50.18 / 29.70` | `97.50 / 65.54` | `71.68 / 30.72` | **`3.25× / 3.80×`** | **`1.22× / 0.86×`** | **`1.75× / 0.89×`** | `0.995378` |
| `32,768` | **`116.06 / 97.25`** (`64, 32`) | `490.62 / 483.26` | `154.34 / 79.87` | `394.24 / 191.49` | `249.86 / 184.32` | **`4.23× / 4.97×`** | **`1.33× / 0.82×`** | **`2.15× / 1.90×`** | `0.995529` |
| **`131,072`** | **`368.64 / 324.45`** (`64, 32`) | `1,729.54 / 1,692.64` | `498.59 / 412.51` | `1,347.84 / 1,229.70` | `788.48 / 690.18` | **`4.69× / 5.22×`** | **`1.35× / 1.27×`** | **`2.14× / 2.13×`** | **`0.997030`** |

---

## Suite 2 — `H_q=64` Production MQA Scaling (`B=2, GQA-8 = 1,024 MiB` vs `#28 = 88.5 MiB`, `11.57×` smaller KV)

| Silicon | `seq_len` | `#28` (`bt=64, sk=64`) | `FlashMLA-BF16` | `GQA-8 BF16 SDPA` | `#28 / FlashMLA` | `#28 / GQA-8` |
| --- | ---: | --- | --- | --- | ---: | ---: |
| `Blackwell sm_120` | `8,192` | `77.82 / 62.18` | `98.30 / 58.11` | `73.73 / 33.57` | **`1.26×`** `/ 0.93×` | `0.95× / 0.54×` |
| `Blackwell sm_120` | `32,768` | `237.57 / 193.31` | `299.01 / 191.23` | `245.76 / 232.86` | **`1.26×`** `/ 0.99×` | **`1.03× / 1.20×`** |
| **`Blackwell sm_120`** | **`131,072`** | **`882.69 / 856.38`** | `1,048.58 / 1,002.40` | `919.55 / 885.15` | **`1.19× / 1.17×`** | **`1.04× / 1.03×`** |
| `Ada sm_89` | `8,192` | `83.97 / 70.34` | `93.18 / 61.44` | `130.05 / 34.82` | **`1.11×`** `/ 0.87×` | **`1.55×`** `/ 0.49×` |
| `Ada sm_89` | `32,768` | `239.26 / 211.62` | `242.69 / 173.06` | `449.54 / 354.94` | `1.01× / 0.82×` | **`1.88× / 1.68×`** |
| **`Ada sm_89`** | **`131,072`** | **`869.25 / 836.61`** | `810.24 / 749.57` | `1,464.42 / 1,367.68` | `0.93× / 0.90×` | **`1.68× / 1.63×`** |

---

## Suite 3 — Real-Weight SVD-Absorbed MLA Fidelity (`Blackwell sm_120`)

| Model / Layer | `seq_len` | `H_q / H_kv / D_h` | `rank_c` | SVD Energy | SVD `cos` vs GQA | **`#28` vs `FlashMLA-BF16`** | **`#28` vs `#27`** |
| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: |
| `Qwen2.5-1.5B-Instruct` `L14` | `433` | `12 / 2 / 128` | `256` | `0.999770` | `0.998373` | **`0.994824`** | **`0.999999`** |
| `Qwen3.5-9B` `L15` Full-Attn | `433` | `16 / 4 / 256` | `512` | `1.000000` | `1.000000` | **`0.992737`** | **`0.999999`** |

---

## Suite 4 — Clean Cross-Silicon Thin-MatMul Roofline Closure (`N=4096, K=1..64`)

| `K` | `Blackwell sm_120` (`cuBLAS` / `FMM` / **`#17 MXFP4`**) | `Ada sm_89` (`cuBLAS` / `FMM` / **`Triton W4A16`**) |
| ---: | --- | --- |
| `1` | `38.91` / `143.36 (0.271×)` / `40.96 (0.950×)` | `67.58` / `215.04 (0.314×)` / **`63.49 (1.065×)`** |
| `4` | `55.30` / `153.60 (0.360×)` / **`40.96 (1.350×)`** | `71.68` / `221.18 (0.324×)` / **`64.51 (1.111×)`** |
| `8` | `55.30` / `155.65 (0.355×)` / **`40.96 (1.350×)`** | `72.70` / `224.26 (0.324×)` / **`64.51 (1.127×)`** |
| `16` | `57.34` / `155.65 (0.368×)` / **`40.93 (1.401×)`** | `72.70` / `226.30 (0.321×)` / **`64.51 (1.127×)`** |
| `32` | `57.34` / `163.84 (0.350×)` / **`43.01 (1.333×)`** | `76.80` / `226.18 (0.340×)` / `103.42 (0.743×)`* |
| `64` | `47.10` / `147.46 (0.319×)` / **`45.02 (1.046×)`** | `77.82` / `230.50 (0.338×)` / `181.25 (0.429×)`* |

*\*Honest Ada diagnostic: `_ada_w4a16_thin_gemm_kernel` uses `BLOCK_M=16`, so `K=32/64` issued `2×/4×` sequential launches reading the weight matrix multiple times.*
