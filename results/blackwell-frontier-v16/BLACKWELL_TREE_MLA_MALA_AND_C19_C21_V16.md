# `polymorphic-kernel-lab v1.6.0` — 30-Kernel Milestone (`#29` Single-Pass Bitmask Tree-MLA + `#30` Fused EBM `MALA`) & `C19–C21` Dual-Silicon Report

- **Release**: [`v1.6.0`](https://github.com/under-stand/polymorphic-kernel-lab/releases/tag/v1.6.0)
- **Primary Silicon (`Blackwell sm_120`)**: `NVIDIA RTX PRO 5000 Blackwell` (`96.0 MiB` L2, GDDR7, `PyTorch 2.11.0+cu128`, `Triton 3.6.0`) — **`136/136 OK (16.662s)`**, `0` skipped, `0` spills; benchmark elapsed `34.64s`, peak VRAM `17,341.3 MiB`.
- **Cross-Generation Silicon (`Ada sm_89`)**: `NVIDIA RTX 5880 Ada Generation` (`96.0 MiB` L2, GDDR6, `PyTorch 2.6.0+cu124`, `Triton 3.2.0`) — **`14/14 v1.6 OK (7.795s)`**, `0` skipped, `0` spills; benchmark elapsed `10.99s`, peak VRAM `2,035.6 MiB`.

---

## 1. Suite 1 — `Kernel #29`: Single-Pass Bitmask Tree-Verify Absorbed-MLA `INT4+FP8` (`354 B/tok`, `0` Spills)

`absorbed_mla_int4_fp8_tree_prefix_stage1_kernel` packs `R_Q = H_Q * M_tree` query rows (`row = h * M_tree + m`) into `[BLOCK_QH=16, 128]` Tensor-Core tiles so all `M_tree` speculative tree nodes read the `354 B/tok` historical prefix (`88.50 MiB < 96.0 MiB` L2 at `128K, B=2`) **strictly ONCE** (`4.0× / 8.0×` less prefix traffic than `M_tree × #28`; `13.02× / 26.03×` less than `M_tree × FlashMLA-BF16`). Stage 2 (`absorbed_mla_tree_splitk_suffix_reduce_kernel`) reduces Split-K prefix partials and merges the `M_tree`-token speculative tree suffix masked by a **`1-int32` ancestor bitmask** (`64 B` vs `256 B` dense 2D BF16 mask at `B=2, M=8`).

### `Blackwell RTX PRO 5000 (sm_120)` — `regs = 168 / 40, 0 spills, SMEM = 88,064 B`

| `T_prefix` | `M_tree` | `#29` Cold / CG (`µs`) | `M× #28` Cold / CG (`µs`) | `M× FlashMLA-BF16` Cold / CG (`µs`) | `#29 / M×#28` | `#29 / M×BF16` | `cos` vs Exact BF16 |
| ---: | ---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `8,192` | `4` | **`116.74 / 87.07`** | `212.99 / 171.39` | `223.23 / 163.55` | **`1.83× / 1.97×`** | **`1.91× / 1.88×`** | `0.995016` |
| `8,192` | `8` | **`163.84 / 127.81`** | `413.70 / 343.78` | `415.74 / 328.35` | **`2.53× / 2.69×`** | **`2.54× / 2.57×`** | `0.995020` |
| `32,768` | `4` | **`290.82 / 231.14`** | `378.88 / 318.46` | `423.94 / 303.71` | **`1.30× / 1.38×`** | **`1.46× / 1.31×`** | `0.995820` |
| `32,768` | `8` | **`464.90 / 380.22`** | `731.14 / 634.37` | `759.81 / 602.88` | **`1.57× / 1.67×`** | **`1.63× / 1.59×`** | `0.995838` |
| `131,072` | `4` | **`1,058.82 / 916.32`** | `1,308.67 / 1,197.02` | `1,757.18 / 1,678.11` | **`1.24× / 1.31×`** | **`1.66× / 1.83×`** | `0.997087` |
| `131,072` | `8` | **`1,730.56 / 1,659.17`** | `2,533.38 / 2,393.34` | `3,452.93 / 3,346.62` | **`1.46× / 1.44×`** | **`2.00× / 2.02×`** | `0.997087` |

### `Ada RTX 5880 (sm_89)` — `regs = 255 / 40, 0 spills, SMEM = 92,160 B`

| `T_prefix` | `M_tree` | `#29` Cold / CG (`µs`) | `M× #28` Cold / CG (`µs`) | `M× FlashMLA-BF16` Cold / CG (`µs`) | `#29 / M×#28` | `#29 / M×BF16` | `cos` vs Exact BF16 |
| ---: | ---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `8,192` | `4` | **`125.70 / 108.26`** | `227.49 / 202.75` | `207.87 / 167.55` | **`1.81× / 1.87×`** | **`1.65× / 1.55×`** | `0.995375` |
| `8,192` | `8` | **`177.15 / 157.70`** | `439.46 / 398.34` | `385.22 / 326.66` | **`2.48× / 2.53×`** | **`2.17× / 2.07×`** | `0.995359` |
| `32,768` | `4` | **`311.46 / 278.53`** | `412.67 / 374.78` | `424.64 / 305.79` | **`1.33× / 1.35×`** | **`1.36× / 1.10×`** | `0.996009` |
| `32,768` | `8` | **`502.14 / 457.57`** | `795.65 / 741.06` | `737.70 / 600.06` | **`1.59× / 1.62×`** | **`1.47× / 1.31×`** | `0.996012` |
| `131,072` | `4` | **`1,133.57 / 1,089.54`** | `1,377.28 / 1,287.17` | `1,739.74 / 1,642.43` | **`1.22× / 1.18×`** | **`1.54× / 1.51×`** | `0.997122` |
| `131,072` | `8` | **`1,688.13 / 1,688.58`** | `2,764.80 / 2,600.96` | `3,384.10 / 3,280.54` | **`1.64× / 1.54×`** | **`2.01× / 1.94×`** | `0.997124` |

---

## 2. Suite 2 — `Kernel #30`: Single-CTA Fused EBM `MALA` / `ULA` Langevin MCMC (`N=16,384, K=8, D=32`)

Computes exact GMM Boltzmann energy $E(x)$ and score $-\nabla E(x)$ in a single online log-sum-exp register pass (eliminating `[N, K, D]` HBM intermediates), fusing proposal drift + reverse energy/score + Metropolis-Hastings accept/reject.

| Silicon | `#30 MALA` Cold / CG (`µs`) | `#30 ULA` Cold / CG (`µs`) | PyTorch Eager `MALA` (`µs`) | `MALA` Speedup (Cold / CG) | `regs / spills` (`MALA`) | 32D Accept Rate |
| --- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`Blackwell sm_120`** | **`18.43 / 8.96`** | `14.34 / 7.42` | `290.82 / 195.14` | **`15.78× / 21.78×`** | `64 / 0` (`128 B` SMEM) | `0.8845` |
| **`Ada sm_89`** | **`21.12 / 14.24`** | `17.63 / 13.31` | `248.83 / 178.14` | **`11.78× / 12.51×`** | `61 / 0` (`128 B` SMEM) | `0.8845` |

- **Stationary Detailed-Balance Audit (`C19b`, bimodal $\sigma=1$, $\tau=0.65$)**: score analytic vs central-FD error **`2.75e-10`**; true marginal variance `1.0000`, **`ULA = 1.2010` (`20.1%` inflation bias)** vs **`MALA = 1.0103` (`1.03%` error, `19.5×` bias reduction, `acc = 0.9304`)**.

---

## 3. Suite 3 — `C19–C21` Theory & Real-Model Audits (`Qwen2.5-1.5B-Instruct` & `Qwen3.5-9B`)

1. **`C19a` Neural ODE & Real Residual Stiffness**:
   - Continuous Pontryagin adjoint (`RK4`, `80` steps) matches central FD to **`1.24e-10`** (`z_0` reverse reconstruction error **`9.10e-14`**) with **`1` saved activation tensor vs `80`**.
   - **Real `Qwen2.5-1.5B-Instruct` (28L)**: median interior step ratio `r_l = 0.3949`, boundary/interior stiffness **`30.58×`** (`L0 = 12.0785`, `L_last = 1.0281`).
   - **Real `Qwen3.5-9B` (32L)**: median interior step ratio `r_l = 0.3684`, boundary/interior stiffness **`21.59×`** (`L0 = 7.9529`, `L26 = 2.2284`).
2. **`C20a` Four Matrix Decompositions (`FP32` Least Squares)**:
   - At `κ = 10^4`: `Cholesky(A^T A)` error = **`0.6203`**, `LU` = **`0.7364`**, whereas **`QR = 1.16e-5`** (`53,500×` more accurate) and **`SVD = 2.76e-5`**.
   - At `κ = 10^5..10^8`: `Cholesky(A^T A)` fails (`chol_fp32_ok = false`), `LU` reaches `13.49`, while **`QR` (`1.74e-4` at `10^5`) & `SVD` (`3.08e-4`)** stay well-conditioned.
   - Real `Qwen3.5-9B` penultimate-layer sequence activation matrix (`[T, D]`): `κ = 14.00` (`σ_max = 722.01`, `σ_min = 51.56`).
3. **`C20b` Jonas & Kording Redundant-Circuit Ablation Paradox**:
   - Exact dual-ALU carry-XOR microprocessor circuit: `max_single_unit_drop = 0.0`, `same_pathway_pair_drop = 0.0`, **`cross_pathway_coalition_drop = 0.50`**, **`Shapley synergy = +0.50`**.
   - Honest real-model note (`Qwen2.5-1.5B-Instruct` `L14–L17` passkey probe): `tok(" 7392")["input_ids"][0]` decoded to the leading space token `" "`, yielding non-monotonic interference (`L15 = +1.5961`, `L17 = -1.1388`, joint `L14–17 = -0.7843`) rather than monotonic redundancy — confirming single-layer ablation alone can mislead on real LLMs.
4. **`C21a–d` Rademacher, Clever-Hans, `iWSP` & Bitter Lesson**:
   - Empirical Rademacher complexity: `linear = 0.1144`, `poly5 = 0.2038`, `lookup memorizer = 1.0000` (`100.0%` train-test pass, **`16.5%` OOD fuzz pass** vs MDL **`100.0%`**).
   - Zero-backprop **`iWSP`** explicitly compiled running-parity Transformer: **`1.0000` (`100.0%`)** OOD accuracy across `L = 8, 16, 32, 64` in **both NumPy `FP64` and PyTorch GPU `float64`** (`0` gradient steps).
   - Sutton's Bitter Lesson scaling curve (`cap = 0.72`): heuristic leads at `1×` compute (`0.5237` vs `0.3500`), general search/learning crosses over at **`C* = 67.81×`** and reaches **`0.9590`** at `10^6×`.
