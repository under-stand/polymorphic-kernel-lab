# Polymorphic Kernel Lab v1.2: Conjectures `C9–C12`, Kernels `#24 & #25` & Live 3-Node Multi-GPU (`Blackwell + Ada 5880 + Ada L20`) Distributed Closure

## 1. Overview & Verification Summary

`v1.2.0` extends `polymorphic-kernel-lab` from single-GPU frontier physics to **cross-layer KV latent coding (`C9`)**, **Koopman–PMI spectral duality (`C10`)**, **zero-HBM deterministic host-offloaded conditional memory (`C11`)**, and a **live 3-node, 2-generation physical GPU cluster (`C12 & S6`)** combining `NVIDIA RTX PRO 5000 Blackwell (sm_120)`, `NVIDIA RTX 5880 Ada (sm_89)`, and `NVIDIA L20 Ada (sm_89)`.

| Verification Target | Software Stack | Tests | Spills |
| --- | --- | --- | --- |
| Local CPU CI | Python stdlib + NumPy | `82` (`29` CUDA-skipped) `OK` | — |
| `gpu-rtx-pro-02` (`RTX PRO 5000 Blackwell sm_120`) | PyTorch `2.11.0+cu128`, Triton `3.6.0` | **`82/82` (`0` skipped) `OK`** | **`0` across all `25` kernels** |
| `translate-models-5880.bj.sm` (`RTX 5880 Ada sm_89`) | PyTorch `2.6.0+cu124`, Triton `3.2.0` | **`14/14` `test_frontier_v12.py` `OK`** | **`0` on `#24` & `#25`** |

---

## 2. `C9` · Cross-Layer `2KB Token` Shared `INT4` KV Pool & Kernel `#24`

- **Source papers**: *The 2KB Token* (`arXiv:2612.40502`).
- **Kernel `#24`** (`cross_layer_2kb_int4_latent_decode_kernel`): `128 regs, 0 spills, 2,048 B smem`, zero-reshape even/odd nibble split (`Triton 3.2/3.6` portable).

### 2.1 Real-Model Cross-Layer Joint SVD Spectrum

| Model & KV Tensor | Total Dims (`L×D`) | `rank_95%` | `rank_99%` | Participation `p_eff` | `rel_err@r256` | `rel_err@r512` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `Qwen2.5-1.5B` `K_pre` (`28L`) | `7,168` | `388` | `625` | **`41.28`** | `0.3129` | `0.1557` |
| `Qwen2.5-1.5B` `K_post` (`28L`) | `7,168` | `389` | `629` | `48.90` | `0.3107` | `0.1575` |
| `Qwen2.5-1.5B` `V` (`28L`) | `7,168` | `343` | `603` | `131.50` | `0.2789` | `0.1397` |
| `Qwen3.5-9B` `K_rope_64d` (`8L`) | `2,048` | `208` | `395` | **`16.68`** | `0.1854` | `0.0395` |
| `Qwen3.5-9B` `K_nope_192d` (`8L`) | `6,144` | `289` | `461` | **`31.36`** | `0.2509` | `0.0622` |
| `Qwen3.5-9B` `V_256d` (`8L`) | `8,192` | `324` | `473` | `75.88` | `0.2922` | `0.0670` |

### 2.2 Frozen-Backbone `Qwen2.5-1.5B` Codec, KL & Verbatim Passkey Stress Test

- **`pre_rope_r512_int4`** (`288 B/tok`, **`99.56×` compression** vs `28 KiB/tok` BF16): `rel_frob_err = 0.0558`, **`cos = 0.9985`**, held-out `Mean KL = 0.4088`, `Top-5 = 87.5%`, `Top-1 = 37.5%` (vs `r256`: `144 B/tok, 199.11×`, `Top-1 = 50.0%, Top-5 = 87.5%, KL = 0.5157`).
- **Verbatim Passkey (`r=512 INT4`)**: `4-digit` code **`2/2`** (`BF16 2/2`), `12-hex UUID` **`2/2`** (`BF16 2/2`), `kv_rel_err = 0.0678`.
- **Honest Kernel `#24` Latency Diagnosis (`B=4, D_lat=4096`)**:

| `seq_len` | `2.25 KiB` Pool (`MiB`) | Full `28L` BF16 (`MiB`) | VRAM Reduction | `K#24` Cold / Warm CG (`µs`) | `1L` BF16 SDPA Cold / Warm CG (`µs`) | L2 Resident? |
| ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `8,192` | **`72.0`** | `1,792.0` | **`24.89×`** | `927.74 / 759.05` | `45.09 / 24.91` | **Yes (`<96 MiB`)** |
| `32,768` | `288.0` | `7,168.0` | `24.89×` | `3,623.94 / 3,032.90` | `133.12 / 122.66` | No |
| `65,536` | `576.0` | `14,336.0` | `24.89×` | `7,244.80 / 6,062.39` | `245.76 / 233.51` | No |

> **System Lesson**: Even though `2.25 KiB/tok` stays L2-resident at `B=4, L=8K` (`72 MiB < 96 MiB`) and shrinks `28L` KV memory **`24.89×`**, unpacking nibbles to `FP32` and reducing via scalar CUDA-Core `tl.sum` forfeits Tensor-Core throughput (`30×` slower than `BF16` SDPA per layer). Production `kvbits` kernels **must** pack dequantized tiles into `BF16/FP16` Tensor-Core `tl.dot` / `mma.sync` fragments.

---

## 3. `C10` · Koopman–PMI Spectral Duality

- **Source papers**: *Koopman Autoencoders* (`arXiv:2505.12809`) & *Spectral Ghost* (`arXiv:2601.20154`).

| Early-Exit Task | Method | Cosine | Rel Err | Top-1 | Top-5 | Mean KL |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| `Qwen2.5-1.5B` (`L14→L27`) | Raw Identity | `0.0410` | `16.4536` | `0.87%` | `1.45%` | `9.6906` |
| `Qwen2.5-1.5B` (`L14→L27`) | Orthogonal Procrustes | `0.1067` | `16.3878` | `2.33%` | `3.49%` | `8.1046` |
| `Qwen2.5-1.5B` (`L14→L27`) | Linear Ridge | `0.6731` | `0.8421` | `11.05%` | `29.94%` | `4.0340` |
| `Qwen2.5-1.5B` (`L14→L27`) | **`Koopman RFF-1024`** | **`0.7112`** | **`0.7647`** | **`13.37%`** | **`36.34%`** | **`3.7571`** |
| `Qwen3.5-9B` (`L15→L31`, `d=4096`) | Raw Identity | `0.3637` | `0.9553` | `2.26%` | `8.06%` | `5.9902` |
| `Qwen3.5-9B` (`L15→L31`, `d=4096`) | Orthogonal Procrustes | `0.5492` | `0.9254` | `6.77%` | `18.06%` | `10.4210` |
| `Qwen3.5-9B` (`L15→L31`, `d=4096`) | **`Linear Ridge`** | **`0.7624`** | **`0.6489`** | **`13.55%`** | **`30.65%`** | **`4.3763`** |
| `Qwen3.5-9B` (`L15→L31`, `d=4096`) | `Koopman RFF-1024` | `0.7569` | `0.6587` | `10.97%` | `27.42%` | `5.0040` |

- **Zero-Retrain Koopman Concept Erasure (`gpu_kernels`, rank-4)**: target domain probe drops **`10.42% → 0.00%`** while retaining **`26.69% / 29.39%` (`90.8%` retention)** across the other 5 domains.
- **Empirical PMI Operator (`Qwen2.5-1.5B` consecutive pairs)**: trivial constant ghost **`σ_0 = 1.000000`**, MP-recommended rank `18 / 64`, truncation drops whitening noise amplification **`÷1.81×` (`20.64 → 11.41`)**.
- **Boundary Finding**: Lifting `d=4096 → 5120` with limited sample count `N` induces RFF variance, allowing well-regularized `Linear Ridge` to edge `Koopman RFF-1024` on `Qwen3.5-9B`.

---

## 4. `C11` · `Engram` Conditional Memory & Kernel `#25`

- **Source paper**: *Engram* (`arXiv:2601.07372`).
- **Kernel `#25`** (`engram_multi_hash_gated_inject_kernel`): **`40 regs, 0 spills, 16 B smem`** even at `Qwen3.5-9B`'s `D = 4096`!
- **`4.0 GiB` Zero-HBM Pinned-Host Deterministic Async PCIe Prefetch (`0 MiB` persistent HBM table, `64 KiB` GPU staging)**:
  - GPU-resident 12L baseline (`4.0 GiB` HBM): `242.0 µs`
  - **Deterministic Layer-0 `Engram` Async H2D Prefetch**: `266.7 µs` (**`+24.8 µs` stall**)
  - Dynamic router-dependent sync `2 MiB` MoE fetch: `275.6 µs` (`+33.7 µs` stall — `Engram` hides **`26.51%`** more latency even inside a tiny `242 µs` compute proxy; CPU-side pinned gather inside the timed block motivates dedicated background gather workers or GPU-direct NVMe/CXL).
- **Iso-Parameter Training Sweep**: `val_loss_fact` drops monotonically **`14.71 → 3.43`** across `ρ = 0.0 → 0.9`, while **compositional reasoning `val_loss_comp` hits a clear U-shaped interior dip at `ρ = 0.30` (`13.20`)** vs `14.82` (`ρ = 0.0`) and `14.87` (`ρ = 0.70`), consistent with analytical optimum `ρ* = 0.38`.

---

## 5. `C12 & S6` · Live 3-Node Multi-GPU (`Blackwell PRO 5000 + Ada 5880 + Ada L20`) Results

### 5.1 Live Hardware & Network Asymmetry

- **Link `0→1` (`Blackwell PRO 5000 → Ada RTX 5880`)**: **`0.115 ms` RTT, `1,181.1 MB/s`**
- **Link `0→2` (`Blackwell PRO 5000 → Ada L20`)**: **`0.749 ms` RTT, `516.0 MB/s`** (`2.29×` slower wire!)
- **Unit `W4A16` MoE Compute**: `PRO 5000 = 0.6083 µs/tok` · `RTX 5880 = 0.8128 µs/tok` · `L20 = 0.8340 µs/tok`

### 5.2 Live 3-Node `Wide-EP + EPLB` (`E=96, R=6, 768` global tok/step)

| Regime | Rank Tokens `[PRO, 5880, L20]` | Wire MB/step `[R1, R2]` | P50 (`ms`) | P99 (`ms`) | Throughput (`tok/s`) | Key Diagnosis |
| --- | --- | --- | ---: | ---: | ---: | --- |
| `A_Uniform_BF16_NoEPLB` | `[2048, 2048, 2048]` | `[11.19, 11.19]` | `23.92` | `32.80` | `32,108.2` | Heavy `BF16` wire stalls all 3 GPUs |
| `B_Zipf_BF16_NoEPLB` | `[5205, 609, 330]` | `[3.33, 1.80]` | `7.50` | `8.84` | `102,351.1` | Skew keeps hot tokens local on fast `Rank 0` |
| `C_Zipf_TopoBlind_EPLB_BF16` | `[2048, 2048, 2048]` | `[11.19, 11.19]` | **`19.96`** | `22.86` | `38,481.4` | **Topology-blind EPLB backfires `2.66×`!** |
| **`D_Zipf_C12_TopoAware_EPLB_FP8_DBO`** | **`[2478, 2351, 1315]`** | **`[6.42, 3.59]`** | **`5.73`** | **`8.89`** | **`134,008.3`** | **`3.48×` vs blind EPLB, `4.17×` vs Uniform!** |

### 5.3 Live Heterogeneous `PD Disaggregation` (`Blackwell PRO 5000 Prefill → Live Wire → Ada Decode`)

| `seq_len` | Target GPU | KV Mode | Logical MiB | Wire (`ms`) | Live `K#24` 1L (`µs`) | Wire Speedup vs `BF16` |
| ---: | --- | --- | ---: | ---: | ---: | ---: |
| `4,096` | `Ada RTX 5880` | `BF16 / FP8 / C9-INT4` | `112 / 56 / 9.0` | `113.7 / 68.7 /` **`11.1`** | `434.09` | **`10.25×`** |
| `4,096` | `Ada L20` | `BF16 / FP8 / C9-INT4` | `112 / 56 / 9.0` | `192.1 / 107.4 /` **`13.1`** | `433.77` | **`14.71×`** |
| `16,384` | `Ada RTX 5880` | `BF16 / FP8 / C9-INT4` | `448 / 224 / 36.0` | `578.0 / 298.0 /` **`51.6`** | `1,667.18` | **`11.21×`** |
| `16,384` | `Ada L20` | `BF16 / FP8 / C9-INT4` | `448* / 224* / 36.0` | `763.8 / 361.9 /` **`60.0`** | `1,643.72` | **`12.74×`** |

*\*On `16K` `Ada L20`, `BF16/FP8` measured a `64 MiB` real wire payload scaled linearly to logical `448/224 MiB`; all other entries transmitted 100% full logical wire bytes.*
