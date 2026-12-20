# Real `Qwen2.5-1.5B-Instruct` + NVIDIA L20 (`sm_89`) Study: Procrustes-Lookahead Async Sparse Decode (`PLASD`)

* **Model**: `Qwen2.5-1.5B-Instruct` (`28` layers, `H_q = 12, H_kv = 2` (`GQA 6:1`), `D = 128`, `d_model = 1536`, `BF16`, zero retraining / zero gradient updates)
* **Hardware**: `NVIDIA L20` (`Ada sm_89`, `92` SMs, `96.0 MiB` L2 Cache, PCIe Gen4 x16 measured `24.33 GB/s` pinned H2D)
* **Raw Telemetry**: [`qwen25_plasd_l20.json`](qwen25_plasd_l20.json)

## 1. Mathematical & Empirical Discoveries on Real Weights

### Discovery 1 — The Marchenko-Pastur Nullspace Collapse in `Plato's Key` & Identity-Gauge Ridge Fix
When fitting a closed-form `1536 x 1536` Orthogonal Procrustes map (`R = U V^T` from `SVD(X_c^T Y_c)`) on small general-prose calibration samples (`N_eff << d = 1536`, containing **zero** country/capital prompts):
* **Unregularized Full-Rank SVD (`lambda = 0`)**: Thermal background fluctuations across the `(d - N_eff)` uncalibrated dimensions create random Marchenko-Pastur singular vectors (`U_null V_null^T`), scrambling rare entity coordinates! Transplanting donor country states from `Layer 6 -> Layer 18` into `"Fact: The capital city of Germany is"` collapses from `"Berlin"` to the high-frequency prior `"Washington"` on `7/10` countries (**only `2/10` accuracy**), and degrades mean 2-layer lookahead query cosine (`0.9349 -> 0.9254`).
* **Identity-Gauge Ridge Orthogonal Procrustes (`C_lambda = X_c^T Y_c + lambda I_d`)**: Adding an isotropic identity prior *before* SVD keeps $R^* = U V^\top \in O(d)$ **strictly orthogonal ($R^{*\top} R^* = I_d$)** while pinning all uncalibrated nullspace directions to the Transformer residual stream's privileged identity basis $I_{\text{null}}$:
  * **Cross-Depth Factual Entity Transplant (`Layer 6 -> Layer 18`)** jumps from **`2/10` (`20%`) to `10/10` (`100%`)** (`Paris, Tokyo, Rome, Madrid, Beijing, Cairo, Moscow, Bangkok, London, Athens`).
  * **2-Layer Lookahead Query Cosine (`l-2 -> l`)** rises to **`0.9523`** across the model (reaching **`0.980–0.994`** in layers `22..26`, and lifting the post-embedding `Layer 0 -> Layer 2` jump from `0.6635 -> 0.8808` with Rank-256).
  * **Transitive Chaining (`Layer 8 -> 14 -> 20` vs. Direct `8 -> 20`)**: **`0.7192` vs. `0.7187` (`100.07%` retention)**, confirming Hazy Research's transitive chaining property on `Qwen2.5-1.5B`.

### Discovery 2 — Zero-Training `8,192`-Token Multi-Depth Passkey Retrieval via Triton 3.6 (`12.5%` KV Budget)
Across `5` vault passkeys planted at `10%, 30%, 50%, 70%, 90%` of an `8,192`-token context (`16` active `64`-token blocks = `1,024` tokens = `12.5%` KV budget, executed through our handwritten Triton 3.6 `sm_89` Tensor-Core kernel with `top1_exact_match = True` vs. native HuggingFace):

| KV Policy (`12.5%` Budget = `1,024 / 8,192` Tokens) | 5-Depth Passkey Recall (`10%..90%`) | Oracle Block Overlap | Held-Out `8K` Logit KL vs. Dense | Failure Mode / Behavior |
| --- | :---: | :---: | :---: | --- |
| `full_dense` (`100%` KV = `8,192` tokens) | **`5 / 5` (`100%`)** | — | `0.00000` | Gold reference (`PPL = 76.22`) |
| `streaming_sink_window` (`1` sink + `15` window) | `1 / 5` (`20%`) | — | `0.08069` | **Cross-entity contamination**: outputs `90%` window code `624731` for `30%/50%/70%` vaults! |
| `msa2_oracle_same_layer` (sync current-layer block-max) | **`5 / 5` (`100%`)** | `100%` | **`0.01671`** (`4.8x` lower KL) | Exact recall, but cannot overlap PCIe H2D DMA |
| **`plasd_procrustes_la2` (2-Layer Lookahead + Triton 3.6)** | **`5 / 5` (`100%`)** | **`78.84%`** | **`0.02845`** (`2.8x` lower KL) | **Zero-training `100%` passkey recall + enables 2-layer async PCIe prefetch!** |

### Discovery 3 — Dual-Stream Pinned-Host PCIe Gen4 H2D Overlap (`81.46%` Stall Hidden, `74x` KV VRAM Cut)
Offloading a `64K` (`L = 65,536, B = 2`) KV cache across all `28` layers (`3.50 GiB` dense KV) to CPU Page-Locked Pinned Memory while keeping only **3 rotating compacted staging buffers (`48 MiB` total GPU VRAM = `74x` GPU KV memory reduction)** and streaming `448.0 MiB/token` over PCIe Gen4 x16 (`24.33 GB/s`):

| Workload (`28` Layers `Qwen2.5-1.5B` + Triton 3.6) | H2D Volume / Step | All-GPU Resident (`ms`) | Sync PCIe Offload (`ms`) | **`PLASD` 2-Layer Async Dual-Stream (`ms`)** | **PCIe Stall Hidden** | **End-to-End Speedup** |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `B = 1, L = 32,768` (`M = 4,096`) | `112.0 MiB` | `18.275` | `23.988` | **`21.829`** | `37.80%` | `1.10x` |
| `B = 1, L = 65,536` (`M = 8,192`) | `224.0 MiB` | `18.241` | `28.222` | **`21.715`** | **`65.19%`** | **`1.30x`** |
| **`B = 2, L = 65,536` (`M = 8,192`)** | **`448.0 MiB`** | `19.089` | `38.401` | **`22.669`** | **`81.46%`** | **`1.694x`** |
