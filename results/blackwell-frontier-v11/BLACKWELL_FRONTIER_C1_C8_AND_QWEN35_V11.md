# Polymorphic Kernel Lab v1.1: Frontier Mathematical Theories (`C1–C8`), Real `32`-Layer `Qwen3.5-9B` Scale-Up, `S6 EPLB` Calibration & 21st–23rd Zero-Spill Triton Kernels

Verified on **`NVIDIA RTX PRO 5000 Blackwell` (`sm_120`, `PyTorch 2.11.0+cu128`, `Triton 3.6.0`)** with **`68/68` unit tests passing (`0` spills across Kernels `#21, #22, #23`)**.

## Headline Empirical Results

| Track / Kernel | Real Model & Workload | Key Measured Result |
| --- | --- | --- |
| **Kernel #21** (`chunk_wy_bipolar_deltanet_fused_kernel`) | `S_5` $\mathsf{NC}^1$-complete composition (`T=24→160`) | **`126 regs, 0 spills, 33.6× e2e / 62.7× scan speedup`**; `Bipolar DeltaNet` ($\beta \in (0,2)$) reaches **`100.0%` zero-shot extrapolation** vs `Transformer 0.39%`, `SSD 0.78%`, `Unipolar 0%–3.1%` |
| **C1 Real Audit** (`Qwen3.5-9B`) | All `24` `Gated-DeltaNet` layers (`374,784` samples) | `beta_max = 0.999755`, **`beta > 1.0 = 0.0000%`**, `eig < 0 = 0.0`; explains group-theoretically why periodic Full-Attn (`L3..L31`) is mandatory |
| **Kernel #22** (`oblique_rls_state_scan_kernel`) | `Qwen3.5-9B` real high-$\kappa$ keys (`L30 κ=152,059`) | **`56 regs, 0 spills, 7.5× speedup, 8× less preconditioner memory`**; lifts `L30` Top-1 retrieval **`18.75% → 56.77%` (`3.03×`; `94.79%` on `3×` repeated keys)** zero-retrain |
| **C3 Real Audit** (`Qwen3.5-9B`) | `128` backbone matrices, equal `4.764 GiB` budget | `C3 Fisher×Δδ²/ΔB` lowers Mean KL vs BF16 by **`16.6%`** over `v0.9` Kurtosis (`0.03514 → 0.02932`) and lifts Top-1 **`90.43% → 93.04%`** |
| **C4 Real CoT** (`Qwen2.5-1.5B-Instruct`) | `12` paired multi-step arithmetic chains × `6` rollouts | Step-2 slip raises Doob residual **`0.3472 → 0.6389` (`+84%, AUROC=0.8403`, 2-step lead)**; unsigned global `max` fails (`AUROC=0.4479`), motivating signed drop $\max(0, V_{t-1}-V_t)$ |
| **C5 Real Geometry** (`Qwen3.5-9B ↔ Qwen2.5-1.5B`) | `48` bilingual sentences across `6` domains | `Q2.5 L27 ↔ Q3.5 L31`: `CKA = 0.9783`, `AIRM Null/Matched = 3.165×`; zero-retrain stitching reaches **`cos = 0.9143`, Top-3 = `91.67%`**, and RBF beats Procrustes on `DeltaNet L30` (`25.0% → 41.67%`) |
| **C6** (`FORS` Discrete Block Draft) | `Qwen3.5-9B` + `15`-Tensor `MTP` (`KL=0.0`) | `L=4`: 2-pass `FORS` lifts accepted tokens `2.000 → 2.333 (+16.7%)`; at `L=6`, 1-pass parallel (`0.833 tok/pass`) beats serial AR (`0.476 tok/pass`) **`1.75×`** |
| **Kernel #23** (`ttt_titans_nested_fast_weight_fused_kernel`) | `B=8, H=16, T=512, D=64` + rule-shift noise sweep | **`40 regs, 0 spills`** (`BV=8`), `6.56e-7` `torch.autograd.grad` parity, **`43.85×` speedup** (`27,281 → 622 µs`), **`2,048 → 0.0 MiB` intermediate HBM**; Titans (`μ=0.80`) beats GD at `σ=0.50` (`-10.5%` settled MSE) |
| **C8** (`Twisted SMC` Feynman-Kac) | `Qwen2.5-1.5B-Instruct` 4-digit sum `= 24` (`N=16`) | Sat%: `4.69%` (rejection) → `41.25%` (myopic) → **`100.00%` (SMC)**; posterior KL **`1.25034 → 0.30033` (`÷4.16×`)**, `ESS/N = 0.8476`, `logZ RMSE = 0.2549` |
| **S6 EPLB** (`W4A16` MoE Pre-Calibration) | `EP=8, E=256, R=16`, Zipf `s=1.15` (`γ=59.31`) | Hottest rank **`5,052.4 → 1,043.4 µs` (`4.842×`)**, barrier bubble **`4,123.0 → 8.2 µs` (`-99.8%`)**, solver overhead **`471.1 µs`** |

## Persisted Telemetry Artifacts
- `blackwell_frontier_c1_c5_v11.json` — Exp. 11 (`C1–C5` controlled verification & Kernels `#21, #22` microbenchmarks)
- `blackwell_qwen35_c1_c8_v11.json` — Exp. 12 (`Qwen3.5-9B` `C1–C3, C6`, Kernel `#23` `C7`, `Qwen2.5-1.5B` `C4, C8`)
- `blackwell_c5_s6_v11.json` — Real cross-family `C5` (`Qwen3.5-9B ↔ Qwen2.5-1.5B`) & `S6` `EPLB` Blackwell calibration
