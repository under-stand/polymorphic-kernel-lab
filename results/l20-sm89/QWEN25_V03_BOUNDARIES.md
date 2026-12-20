# Real `Qwen2.5-1.5B-Instruct` (`v0.3`) Study: Sharpening Tax (`PTGS` `100%` `pass@16`), `LeJEPA / SIGReg` Spectral Paradox, and the Nonlinear Ceiling of Zero-Training Early-Exit

* **Model**: `Qwen2.5-1.5B-Instruct` (`28` layers, `d_model = 1536`, `151,936` vocab, `BF16`)
* **Hardware**: `NVIDIA L20` (`Ada sm_89`, `PyTorch 2.11+cu130`)
* **Raw Telemetry**: [`qwen25_v03_l20.json`](qwen25_v03_l20.json)

## 1. Mitigating the Post-Training Sharpening Tax via `PTGS` Entropy-Adaptive Tempering

Across `8` multi-step algebra and combinatorics problems (`16` parallel rollouts/problem = `128` trajectories per policy, verified against exact integer ground truth):

| Sampling Policy (`Qwen2.5-1.5B-Instruct`) | `pass@1` | `pass@2` | `pass@4` | `pass@8` | **`pass@16`** | Distinct Answers / Problem |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `over_sharpened_tau0p15` ($\tau = 0.15$) | **`39.06%`** | `53.65%` | `63.94%` | `68.74%` | `75.00%` (`6/8`) | `3.62` (Mode-collapsed) |
| `high_temp_exploratory_tau1p10` ($\tau = 1.10$) | `28.12%` (`-10.9pp`) | `42.19%` | `54.73%` | `65.35%` | `75.00%` (`6/8`) | `8.88` (Arithmetic slips) |
| **`ptgs_entropy_adaptive` ($\tau_t \in [0.18, 1.00]$)** | **`35.16%`** | `47.71%` | `62.11%` | **`78.25%` (`+9.5pp`)** | **`100.00%` (`8/8`, `+25.0pp`)** | **`6.75` (Targeted branching)** |

* **Diagnosis**: Heavy mode sharpening ($\tau = 0.15$) maximizes single-shot `pass@1` (`39.06%`) but pays a **`25.0` percentage-point Sharpening Tax** at `pass@16` (`75.0%` ceiling — `2/8` problems permanently unsolved across all 16 rollouts). Uniformly raising temperature ($\tau = 1.10$) injects arithmetic/syntax noise into deterministic steps (`pass@1` drops to `28.12%`). Gating temperature dynamically by token Shannon entropy $H(p_t)$ (`PTGS`) keeps deterministic arithmetic steps cold ($\tau \approx 0.18$) while opening exploration ($\tau \approx 1.0$) specifically at uncertain reasoning pivots — overtaking sharpened decoding at `pass@8` (`78.25%`) and solving **`100%` (`8/8`) at `pass@16`**.

## 2. Empirical Resolution of the `LeJEPA / SIGReg` Isotropic Gaussian Paradox

Auditing `902` non-BOS corpus tokens and `24` lexically distinct semantic paraphrase pairs (`48` sentences) across `Qwen2.5-1.5B` layers `14, 22, 28`:

| Layer | `d_eff` (With BOS Sink) | `d_eff` (No BOS) | Raw Anisotropic (`SIGReg` / `Acc@1`) | Full-Span ZCA Whitened (`SIGReg` / `Acc@1`) | Truncated `64-D` Subspace Isotropy (`SIGReg` / `Acc@1`) |
| :---: | ---: | ---: | :---: | :---: | :---: |
| **Layer 14** | **`1.00`** | `90.32` | `0.01195` / `87.50%` | `0.01290` / **`91.67%`** | `0.00049` / `83.33%` |
| **Layer 22** | **`1.01`** | `69.31` | `0.01553` / `79.17%` | `0.01300` / **`83.33%`** | `0.00049` / `66.67%` |
| **Layer 28** | `11.79` | **`11.76`** | `0.03874` / `54.17%` | `0.01317` / **`83.33%` (`+29.2pp`)** | `0.00104` / `62.50%` |

* **Two Competing Forces Explained**:
  1. **Why Isotropic Regularization Helps Linear Readout (`+29.2pp` at Layer 28)**: At Layer 28, next-token prediction squeezes representations into a narrow **`11.76`-dimensional anisotropic cone** (`Acc@1` collapses from `87.5%` at Layer 14 to `54.17%` at Layer 28; and at Layers 14/22, a single BOS Attention-Sink token collapses `d_eff` to **`1.00`**!). Equalizing dominant rogue variance directions restores Layer 28 retrieval to **`83.33%`**.
  2. **Why Pure $\mathcal{N}(0, I_d)$ Fights With JEPA Invariance**: Unlike toy synthetic clusters, real LLM semantics spread across a long power-law spectrum (`d_eff = 90.32` at Layer 14, with top-64 PCs capturing only `56.9%` of variance — so hard truncation to `64-D` drops `Acc@1` from `91.67% -> 83.33%`), while forcing unregularized unit variance on true zero-information noise axes ($d > \text{rank}$) amplifies noise and contradicts JEPA's core principle of eliminating unpredictable nuisance variables.

## 3. Honest Architectural Boundary: Orthogonal `Plato-Spec` vs. Untied Nonlinear MLP Depth

Testing zero-training early-exit self-speculative decoding ($\gamma = 4$, prefix KV reuse + parallel suffix verification, `4/4` bit-exact lossless output at `L_draft = 24`):

| Draft Exit Layer (`L_draft / 28`) | Naive Early-Exit Acceptance $\alpha$ | Unconstrained Closed-Form Linear Ridge ($1536^2$) $\alpha$ | **Unit-Sphere Orthogonal `Plato-Spec` ($R \in O(1536)$) $\alpha$** | Wall-Clock Ratio vs. 28L Greedy |
| :---: | ---: | ---: | ---: | ---: |
| `16 / 28` (`57%`) | `1.27%` | `4.78%` | **`6.28%` (`4.94x` vs Naive)** | `0.420x` |
| `20 / 28` (`71%`) | `6.67%` | `7.68%` | **`11.74%` (`1.76x` vs Naive)** | `0.409x` |
| `22 / 28` (`79%`) | `17.70%` | `11.62%` (Overfit!) | **`21.10%` (`1.82x` vs Linear)** | `0.478x` |
| `24 / 28` (`86%`, `4/4` Bit-Exact) | `25.18%` | `18.45%` (Overfit!) | **`30.83%` (`1.925` tok/cycle)** | `0.533x` (`< 75%` break-even) |

* **Positive Geometric Result**: Restricting the alignment map to the orthogonal group $O(1536)$ on unweighted unit-RMS spheres (multiplying by Layer 28's channel gain $\gamma_{28}$ *after* rotation) beats unconstrained `1536 x 1536` linear ridge regression at **every single depth** (`+67.1%` relative acceptance at Layer 24) and beats naive early-exit across all depths.
* **Crisp Negative Systems Verdict**: Whereas `2`-layer lookahead coarse **KV-block routing (`PLASD v0.2`)** achieved **`100%` (5/5) recall and `1.694x` wall-clock speedup**, exact `151,936`-vocab token `argmax` cannot bypass the nonlinear SwiGLU MLP fact synthesis occurring in Layers `24..27` (`30.83% < ~75%` speculative break-even). This establishes from first principles why zero-overhead self-speculation (`Floodgates`) requires **weight-tied Looped Transformers**, while untied Pre-Norm LLMs require **nonlinear trained draft layers (`EAGLE`)** or an auxiliary `0.5B` draft model.
