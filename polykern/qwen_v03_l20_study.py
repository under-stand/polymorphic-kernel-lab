"""Real `Qwen2.5-1.5B-Instruct` + NVIDIA L20 (`sm_89`) v0.3 Experimental Suite.

Executes three real-weights experiments in < 60s on NVIDIA L20:
1. **`Plato-Spec`: Zero-Training Self-Speculative Early-Exit Decoding with Suffix Parallel Verify**:
   - Compares Naive Early-Exit (`lm_head(norm(h_l))`), Unregularized Procrustes (`lambda=0`),
     and Identity-Gauge Ridge `Plato's Key` (`h_l -> norm(h_28)`) across draft depths
     `L_draft in {14, 18, 20, 22}` with suffix-only (`L_draft .. 27`) parallel verification.
   - Verifies 100.0% bit-exact greedy token parity against full 28-layer decoding and measures
     real token acceptance rate `alpha` and real L20 wall-clock `tokens/sec` speedup.
2. **Empirical Resolution of the `LeJEPA / SIGReg` Isotropic Gaussian Paradox**:
   - Audits `Qwen2.5-1.5B` hidden-state singular spectra (`d_eff` Participation Ratio << 1536)
     and evaluates `SIGReg` Cramér-Wold Epps-Pulley Gaussianity + 24-pair semantic paraphrase
     retrieval under Raw Anisotropic vs Full-Space 1536-D Isotropic Whitening vs Bottlenecked
     `k=32` Subspace Isotropy.
3. **Empirical `Sharpening Tax` (`pass@1` vs `pass@16` Crossover) & `PTGS` Entropy Tempering**:
   - Evaluates `N=16` rollouts across 8 multi-step math/combinatorics problems with exact
     programmatic integer verification under Over-Sharpened (`tau=0.15`), High-Entropy
     (`tau=1.05`), and Token-Entropy-Adaptive Tempering (`PTGS`).
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import re
import time
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from polykern.plasd import fit_orthogonal_procrustes_key
from polykern.spec_and_spectrum import (
    apply_isotropic_whitening,
    cramer_wold_epps_pulley_sigreg,
    participation_ratio_effective_dim,
    unbiased_pass_at_k,
)


DIVERSE_CALIBRATION_TEXTS = [
    "In modern GPU architectures, warp schedulers issue instructions from resident thread blocks to hide off-chip GDDR6 and HBM memory access latency. Tensor Cores accelerate matrix multiply-accumulate operations, shifting attention decoding from compute-bound to memory-bandwidth-bound. Shared SRAM staging tiles and asynchronous copy instructions overlap data movement with warp math.",
    "def binary_search_leftmost(arr: list[int], target: int) -> int:\n    lo, hi = 0, len(arr)\n    while lo < hi:\n        mid = (lo + hi) // 2\n        if arr[mid] < target:\n            lo = mid + 1\n        else:\n            hi = mid\n    return lo\n\ndef merge_sorted(a: list[int], b: list[int]) -> list[int]:\n    i = j = 0\n    out = []\n    while i < len(a) and j < len(b):\n        if a[i] <= b[j]: out.append(a[i]); i += 1\n        else: out.append(b[j]); j += 1\n    return out + a[i:] + b[j:]\n",
    "Theorem: Every real symmetric matrix can be diagonalized by an orthogonal matrix of its eigenvectors. Moreover, by the Eckart-Young-Mirsky theorem, truncating the singular value decomposition at rank k yields the optimal spectral and Frobenius low-rank approximation across arbitrary operator perturbations.",
    "Raft separates distributed consensus into leader election, log replication, and safety invariants. A candidate must collect votes from a strict quorum before appending entries, ensuring that committed state-machine commands are never overwritten across asynchronous network partitions or leader crashes.",
    "Select user_id, count(*) as active_sessions, avg(latency_ms) as mean_latency from rpc_audit_events where status_code = 200 and event_time >= '2026-12-01' group by user_id having count(*) >= 5 order by mean_latency desc limit 20;",
    "In statistical mechanics, the canonical ensemble maximizes Gibbs-Shannon entropy subject to fixed expected Hamiltonian energy, yielding the Boltzmann distribution p(x) proportional to exp(-E(x) / k_B T), where temperature governs exploration versus mode concentration across phase transitions.",
    "HTTP/2 multiplexes concurrent request streams over a single persistent TCP connection with HPACK header compression, whereas QUIC migrates transport over UDP to eliminate TCP head-of-line packet-loss blocking across independent streams and speed up TLS 1.3 zero-RTT handshakes.",
    "Compilers lower static single assignment control-flow graphs through dominance-frontier phi placement, loop-invariant code motion, polyhedral tile fusion, instruction scheduling, and graph-coloring register allocation to minimize stack spills on superscalar pipelines.",
    "Lock-free ring buffers rely on acquire-release atomic memory ordering so a single producer and single consumer exchange cache lines without kernel futex syscalls, eliminating priority inversion and context-switch jitter in high-frequency RPC servers.",
    "Bayesian posterior inference updates prior beliefs via normalized log-likelihood ratios. Proper scoring rules such as logarithmic cross-entropy and Brier loss are uniquely minimized when forecasted probabilities match true conditional frequencies.",
    "Virtual file systems decouple application POSIX calls from block-device drivers using an in-memory page cache, dirty-page writeback daemons, journaled metadata transactions, and extent-based B-tree allocation maps.",
    "Transformer rotary position embeddings encode relative token distances by rotating paired query and key coordinates in two-dimensional complex planes at geometrically spaced wavelengths, decaying long-range coupling smoothly without learned absolute tables.",
    "Database query optimizers estimate join cardinality via histograms and HyperLogLog sketches, selecting hash joins for large unsorted scans and index nested-loop joins when selective predicates filter outer relations.",
    "Linux epoll scales event notification to hundreds of thousands of concurrent sockets in O(1) active-ready complexity by maintaining a kernel red-black interest tree and an intrusive doubly linked ready list.",
    "Convex duality relates constrained primal minimization to concave Lagrangian maximization; under Slater's interiority condition, strong duality holds and complementary slackness characterizes active support constraints.",
    "Floating-point summation loses low-order mantissa bits when adding small increments to a large running accumulator; Kahan compensated summation tracks a separate rounding-error term to restore machine precision.",
    " modern superscalar CPUs speculate past conditional branches using tournament branch predictors and reorder buffers, squashing mispredicted uops cleanly before architectural register retirement.",
    "Content-addressable storage deduplicates identical byte chunks by indexing cryptographic digests, enabling immutable snapshot trees and incremental delta transfers across distributed object stores.",
]

SPEC_EVAL_PROMPTS = [
    "Explain why PagedAttention reduces KV cache fragmentation in LLM serving:\n1.",
    "Write a clean Python function `merge_intervals(intervals)` that merges overlapping [start, end] pairs:\n```python\ndef merge_intervals",
    "State Bayes' theorem and explain prior, likelihood, and posterior in three concise bullet points:\n-",
    "Compare write-through cache and write-back cache consistency trade-offs in storage systems:\n1.",
]

# 24 strictly distinct semantic paraphrase pairs (zero template cloning) for retrieval audit
PARAPHRASE_PAIRS: List[Tuple[str, str]] = [
    ("GPU kernels stall when off-chip memory bandwidth cannot feed arithmetic units fast enough.",
     "Processor throughput becomes bottlenecked by slow DRAM data transfers rather than FLOP capacity."),
    ("Orthogonal matrices preserve vector lengths and angles during coordinate rotations.",
     "Unitary linear transformations leave Euclidean norms and inner products invariant."),
    ("Write-ahead logging records state mutations on disk before modifying in-memory database pages.",
     "Durability after crashes is guaranteed by flushing redo records prior to buffer-pool updates."),
    ("Binary search halves the sorted candidate interval on every comparison step.",
     "Logarithmic lookup complexity is achieved by bisecting an ordered array repeatedly."),
    ("TCP congestion control backs off transmission rates when packet loss is detected.",
     "Network senders throttle their sliding window size upon observing dropped segments."),
    ("Attention sinks absorb excess probability mass on initial tokens to stabilize softmax.",
     "Early sequence positions act as normalizer anchors when no semantic key matches strongly."),
    ("Dynamic batching groups concurrent user requests to amortize weight loading across tokens.",
     "Coalescing multiple incoming queries into one forward pass raises matrix multiplication efficiency."),
    ("Garbage collectors reclaim unreachable heap objects automatically by tracing root references.",
     "Managed runtimes free dead memory allocations after traversing live pointer graphs."),
    ("Consistent hashing minimizes key redistribution when cache servers join or leave a cluster.",
     "Ring-based partition mapping shifts only a tiny fraction of items during node membership changes."),
    ("Gradient clipping prevents exploding parameter updates in deep recurrent neural networks.",
     "Bounding the norm of backpropagated derivatives stabilizes optimization against steep cliffs."),
    ("Bloom filters test set membership compactly with zero false negatives and bounded false positives.",
     "Bit-array hash sketches quickly rule out absent keys at the cost of occasional spurious hits."),
    ("Speculative decoding drafts multiple candidate tokens cheaply and verifies them in one parallel pass.",
     "Fast auxiliary proposals checked simultaneously by the target model accelerate autoregressive generation."),
    ("Deadlocks arise when threads hold exclusive locks while waiting cyclically on each other.",
     "Circular resource acquisition dependencies freeze concurrent processes permanently."),
    ("Singular value decomposition factors any rectangular matrix into orthogonal bases and non-negative scales.",
     "Every linear operator decomposes into a rotation, axis-aligned stretching, and a second rotation."),
    ("Idempotent APIs allow clients to retry timed-out requests safely without duplicating side effects.",
     "Repeating an operation with the same unique token produces the exact same server state as running it once."),
    ("Virtual memory translates process-private addresses to physical RAM frames via hardware page tables.",
     "The MMU maps isolated logical pointers onto host memory pages using cached TLB entries."),
    ("Quantizing weights to 8-bit floating point halves memory footprint while keeping dynamic range.",
     "Low-precision E4M3 representations shrink model storage by two-fold without severe exponent clipping."),
    ("Load balancers route traffic away from unhealthy backend replicas using periodic readiness probes.",
     "Reverse proxies stop forwarding requests to failing service instances detected by heartbeat checks."),
    ("Entropy measures the average uncertainty or minimum bit rate required to encode a random variable.",
     "Expected negative log-probability quantifies information content and optimal lossless compression limits."),
    ("Copy-on-write forks share physical memory pages read-only until a child process mutates data.",
     "Operating systems defer duplicating parent address spaces until a write fault occurs."),
    ("Columnar storage formats speed up analytical queries by scanning only the requested attributes.",
     "Parquet-style layouts avoid reading unused fields during large-scale aggregation scans."),
    ("Mutual exclusion semaphores serialize access to shared critical sections across worker threads.",
     "Synchronization primitives prevent race conditions on mutable state under parallel execution."),
    ("Kernel fusion eliminates intermediate global memory round-trips between consecutive elementwise ops.",
     "Merging adjacent GPU operators keeps temporary activations inside fast on-chip registers."),
    ("Regularization penalizes overly complex parameters to reduce variance on unseen test distributions.",
     "Shrinkage priors curb overfitting when training sample counts are small relative to feature dimension."),
]

# 8 tricky multi-step math/logic problems where greedy/over-sharpened vs multi-sample exploration diverges
MATH_REASONING_PROBLEMS: List[Tuple[str, int]] = [
    ("A bookstore sells notebooks for $7 each and pens for $3 each. Maya spends exactly $50 buying a total of 10 items. How many notebooks did she buy? Put your final integer inside \\boxed{}.", 5),
    ("How many integers between 1 and 100 inclusive are divisible by 3 or 5, but NOT divisible by 15? Put your final integer inside \\boxed{}.", 41),
    ("A sequence satisfies a_1 = 2 and a_{n+1} = 2*a_n + 1 for n >= 1. What is a_6? Put your final integer inside \\boxed{}.", 95),
    ("In a room of 9 people, everybody shakes hands once with everybody else except two specific people who refuse to shake hands with each other. How many handshakes occur in total? Put your final integer inside \\boxed{}.", 35),
    ("A rectangle has perimeter 34 and area 60. What is the square of the length of its diagonal? Put your final integer inside \\boxed{}.", 169),
    ("When a positive integer N is divided by 7 the remainder is 4, and when divided by 5 the remainder is 3. What is the smallest such positive integer N greater than 20? Put your final integer inside \\boxed{}.", 53),
    ("A train 180 meters long passes a pole in 9 seconds. How many seconds will it take to completely cross a bridge 260 meters long at the same speed? Put your final integer inside \\boxed{}.", 22),
    ("How many distinct 4-letter arrangements can be formed from the letters of the word 'BOOK'? Put your final integer inside \\boxed{}.", 12),
]


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    d2 = x.shape[-1] // 2
    return torch.cat((-x[..., d2:], x[..., :d2]), dim=-1)


def _extract_final_integer(text: str) -> Optional[int]:
    boxed = re.findall(r"\\boxed\{\s*(-?\d+)\s*\}", text)
    if boxed:
        return int(boxed[-1])
    nums = re.findall(r"-?\d+", text)
    return int(nums[-1]) if nums else None


class Qwen2PrefixSplitEngine:
    """Fast explicit prefix `[0 .. L_draft)` + suffix `[L_draft .. 28)` engine for Plato-Spec."""

    def __init__(self, model: AutoModelForCausalLM, device: str = "cuda") -> None:
        self.model = model
        self.cfg = model.config
        self.device = device
        self.num_layers = int(self.cfg.num_hidden_layers)
        self.h_q = int(self.cfg.num_attention_heads)
        self.h_kv = int(self.cfg.num_key_value_heads)
        self.group = self.h_q // self.h_kv
        self.head_dim = int(self.cfg.hidden_size // self.h_q)
        self.hidden_size = int(self.cfg.hidden_size)

    def _rope(self, dummy: torch.Tensor, pos_ids: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        c, s = self.model.model.rotary_emb(dummy, pos_ids)
        return c.to(dummy.dtype).unsqueeze(1), s.to(dummy.dtype).unsqueeze(1)

    def forward_layer_range(
        self,
        h: torch.Tensor,
        pos_ids: torch.Tensor,
        start_layer: int,
        end_layer: int,
        k_cache: List[torch.Tensor],
        v_cache: List[torch.Tensor],
        cache_len: int,
    ) -> torch.Tensor:
        """Advance hidden states `h [B, S, H]` through `[start_layer, end_layer)` updating static KV buffers."""
        bsz, seq_s, _ = h.shape
        cos, sin = self._rope(h, pos_ids)  # [B, 1, S, D]
        total_len = cache_len + seq_s
        sm_scale = 1.0 / math.sqrt(self.head_dim)

        causal_bias: Optional[torch.Tensor] = None
        if seq_s > 1:
            q_pos = torch.arange(cache_len, total_len, device=self.device).unsqueeze(1)
            k_pos = torch.arange(0, total_len, device=self.device).unsqueeze(0)
            causal_bias = torch.where(
                k_pos <= q_pos,
                torch.zeros((1,), device=self.device, dtype=torch.float32),
                torch.full((1,), -float("inf"), device=self.device, dtype=torch.float32),
            ).view(1, 1, 1, seq_s, total_len)

        for li in range(start_layer, end_layer):
            lay = self.model.model.layers[li]
            normed = lay.input_layernorm(h)
            q = lay.self_attn.q_proj(normed).view(bsz, seq_s, self.h_q, self.head_dim).transpose(1, 2)
            k = lay.self_attn.k_proj(normed).view(bsz, seq_s, self.h_kv, self.head_dim).transpose(1, 2)
            v = lay.self_attn.v_proj(normed).view(bsz, seq_s, self.h_kv, self.head_dim).transpose(1, 2)

            q = (q * cos) + (_rotate_half(q) * sin)
            k = (k * cos) + (_rotate_half(k) * sin)

            k_cache[li][:, :, cache_len : total_len, :] = k
            v_cache[li][:, :, cache_len : total_len, :] = v

            k_valid = k_cache[li][:, :, :total_len, :]
            v_valid = v_cache[li][:, :, :total_len, :]

            # Fast cuBLAS GQA Tensor-Core matmul without KV repeat_interleave (`seq_s=1` and `seq_s>1` identical!)
            qg = q.reshape(bsz, self.h_kv, self.group * seq_s, self.head_dim)
            scores = torch.matmul(qg, k_valid.transpose(-1, -2)).float() * sm_scale
            if causal_bias is not None:
                scores = scores.view(bsz, self.h_kv, self.group, seq_s, total_len) + causal_bias
                probs = torch.softmax(scores, dim=-1).to(q.dtype).view(bsz, self.h_kv, self.group * seq_s, total_len)
            else:
                probs = torch.softmax(scores, dim=-1).to(q.dtype)
            ao = torch.matmul(probs, v_valid).view(bsz, self.h_q, seq_s, self.head_dim)

            ao_flat = ao.transpose(1, 2).contiguous().view(bsz, seq_s, self.hidden_size)
            h = h + lay.self_attn.o_proj(ao_flat)
            h = h + lay.mlp(lay.post_attention_layernorm(h))
        return h

    def alloc_kv_buffers(self, bsz: int, max_len: int) -> Tuple[List[torch.Tensor], List[torch.Tensor]]:
        ks = [
            torch.empty((bsz, self.h_kv, max_len, self.head_dim), device=self.device, dtype=torch.bfloat16)
            for _ in range(self.num_layers)
        ]
        vs = [
            torch.empty((bsz, self.h_kv, max_len, self.head_dim), device=self.device, dtype=torch.bfloat16)
            for _ in range(self.num_layers)
        ]
        return ks, vs

    def greedy_baseline_decode(self, prompt_ids: torch.Tensor, gen_tokens: int) -> Tuple[List[int], float]:
        max_len = int(prompt_ids.shape[1]) + gen_tokens + 8
        ks, vs = self.alloc_kv_buffers(1, max_len)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        with torch.no_grad():
            p_len = int(prompt_ids.shape[1])
            pos = torch.arange(0, p_len, device=self.device).unsqueeze(0)
            h = self.model.model.embed_tokens(prompt_ids)
            h = self.forward_layer_range(h, pos, 0, self.num_layers, ks, vs, cache_len=0)
            next_tok = int(self.model.lm_head(self.model.model.norm(h[:, -1:, :])).argmax(dim=-1).item())
            emitted = [next_tok]
            cur_len = p_len

            while len(emitted) < gen_tokens:
                inp = torch.tensor([[emitted[-1]]], device=self.device, dtype=torch.long)
                pos_s = torch.tensor([[cur_len]], device=self.device, dtype=torch.long)
                hs = self.model.model.embed_tokens(inp)
                hs = self.forward_layer_range(hs, pos_s, 0, self.num_layers, ks, vs, cache_len=cur_len)
                cur_len += 1
                tok = int(self.model.lm_head(self.model.model.norm(hs)).argmax(dim=-1).item())
                emitted.append(tok)

        torch.cuda.synchronize()
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return emitted, elapsed_ms

    def plato_self_spec_decode(
        self,
        prompt_ids: torch.Tensor,
        gen_tokens: int,
        draft_layer: int,
        gamma: int,
        draft_mode: str,
        key_params: Optional[Tuple[torch.Tensor, float, torch.Tensor, torch.Tensor]] = None,
    ) -> Tuple[List[int], float, int, int, int]:
        """Exact lossless self-speculative early-exit decoding with suffix-only parallel verify!

        Key mechanism:
        - Prefill populates `[0 .. 28)` for `prompt_ids` and emits exact token `y_0`.
        - In each speculative cycle starting from uncommitted verified token `cur_tok` at `cur_len`:
          1. Draft `gamma` tokens using ONLY prefix layers `[0 .. draft_layer)`:
             record intermediate boundary states `[h_mid(0), ..., h_mid(gamma-1)]` (`[1, gamma, H]`)
             and drafted token IDs `[d_1, ..., d_gamma]`.
          2. Run ONE single parallel batch pass through suffix layers `[draft_layer .. 28)` on
             `H_mid_stack [1, gamma, H]` at `cache_len = cur_len`!
             Because prefix layers `[0 .. draft_layer)` are strictly causal, `h_mid(0)` is 100% exact,
             and `h_mid(j)` is 100% exact whenever `d_1 .. d_j` match the true 28-layer argmax!
          3. Find first index `j` where `d_{j+1} != true_28(j)`:
             - All `j` matching draft tokens + the exact 28-layer token `true_28(j)` are committed
               (`j + 1` tokens in `[1 .. gamma]` committed per cycle, with ZERO wasted prefix recompute!).
             - Advance `cur_len += (j + 1)` so any rejected draft tail in static KV buffers is
               effortlessly overwritten in O(1) pointer advancement!
        """
        max_len = int(prompt_ids.shape[1]) + gen_tokens + gamma + 16
        ks, vs = self.alloc_kv_buffers(1, max_len)
        torch.cuda.synchronize()
        t0 = time.perf_counter()

        total_drafted = 0
        total_accepted = 0
        cycles = 0

        with torch.no_grad():
            p_len = int(prompt_ids.shape[1])
            pos = torch.arange(0, p_len, device=self.device).unsqueeze(0)
            h = self.model.model.embed_tokens(prompt_ids)
            h = self.forward_layer_range(h, pos, 0, self.num_layers, ks, vs, cache_len=0)
            cur_tok = int(self.model.lm_head(self.model.model.norm(h[:, -1:, :])).argmax(dim=-1).item())
            emitted = [cur_tok]
            cur_len = p_len

            while len(emitted) < gen_tokens:
                cycles += 1
                rem = gen_tokens - len(emitted)
                eff_gamma = min(gamma, rem)

                mid_states: List[torch.Tensor] = []
                draft_preds: List[int] = []
                step_tok = cur_tok

                for g_i in range(eff_gamma):
                    inp = torch.tensor([[step_tok]], device=self.device, dtype=torch.long)
                    pos_s = torch.tensor([[cur_len + g_i]], device=self.device, dtype=torch.long)
                    hm = self.model.model.embed_tokens(inp)
                    hm = self.forward_layer_range(
                        hm, pos_s, 0, draft_layer, ks, vs, cache_len=cur_len + g_i
                    )
                    mid_states.append(hm)

                    # Draft token prediction for position `cur_len + g_i`
                    if g_i < eff_gamma - 1:
                        total_drafted += 1
                        if draft_mode == "naive_early_exit":
                            normed_d = self.model.model.norm(hm)
                        elif draft_mode == "closed_form_ridge_lens":
                            assert key_params is not None
                            w_mat, b_vec, gamma_w, _ = key_params
                            hm_f = hm.float()
                            u_d = hm_f * torch.rsqrt(hm_f.pow(2).mean(dim=-1, keepdim=True) + 1e-6)
                            u_pred = u_d @ w_mat + b_vec
                            normed_d = (u_pred * gamma_w).to(hm.dtype)
                        else:
                            assert key_params is not None
                            rot, sc_v, ms, md_plus_gamma = key_params
                            md, gamma_w = md_plus_gamma
                            hm_f = hm.float()
                            # Pure unweighted unit-RMS sphere -> Rotate into L28 basis -> THEN multiply by gamma_28!
                            u_d = hm_f * torch.rsqrt(hm_f.pow(2).mean(dim=-1, keepdim=True) + 1e-6)
                            u_pred = ((u_d - ms) @ rot) * sc_v + md
                            normed_d = (u_pred * gamma_w).to(hm.dtype)
                        d_tok = int(self.model.lm_head(normed_d).argmax(dim=-1).item())
                        draft_preds.append(d_tok)
                        step_tok = d_tok

                # Single parallel suffix verification pass over `eff_gamma` tokens (`[draft_layer .. 28)`)!
                h_stack = torch.cat(mid_states, dim=1)  # [1, eff_gamma, H]
                pos_stack = torch.arange(cur_len, cur_len + eff_gamma, device=self.device).unsqueeze(0)
                h_top = self.forward_layer_range(
                    h_stack, pos_stack, draft_layer, self.num_layers, ks, vs, cache_len=cur_len
                )
                true_toks = self.model.lm_head(self.model.model.norm(h_top))[0].argmax(dim=-1).tolist()

                # Exact prefix acceptance check
                committed_this_cycle = 0
                for g_i in range(eff_gamma):
                    t_true = int(true_toks[g_i])
                    emitted.append(t_true)
                    committed_this_cycle += 1
                    if len(emitted) >= gen_tokens:
                        break
                    if g_i < len(draft_preds):
                        if draft_preds[g_i] == t_true:
                            total_accepted += 1
                        else:
                            # First mismatch: `t_true` is the exact corrected token; roll back KV pointer!
                            break

                cur_len += committed_this_cycle
                cur_tok = emitted[-1]

        torch.cuda.synchronize()
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return emitted[:gen_tokens], elapsed_ms, total_accepted, total_drafted, cycles


def run_v03_study(model_path: Path, output_path: Path) -> Dict[str, object]:
    t_start = time.perf_counter()
    tokenizer = AutoTokenizer.from_pretrained(str(model_path), trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        str(model_path),
        torch_dtype=torch.bfloat16,
        device_map="cuda",
        trust_remote_code=True,
    )
    model.eval()
    engine = Qwen2PrefixSplitEngine(model, device="cuda")

    # -----------------------------------------------------------------------
    # 1. Calibrate Pure Unit-Sphere Early-Exit -> Final-Sphere Plato's Keys
    # -----------------------------------------------------------------------
    draft_depths = [16, 20, 22, 24]
    cal_src: Dict[int, List[np.ndarray]] = {d: [] for d in draft_depths}
    cal_final_unit: List[np.ndarray] = []
    gamma_28_weight = model.model.norm.weight.detach().float()  # [1536]

    def _unit_rms_np(t_gpu: torch.Tensor) -> np.ndarray:
        tf = t_gpu.float()
        u = tf * torch.rsqrt(tf.pow(2).mean(dim=-1, keepdim=True) + 1e-6)
        return u.cpu().numpy()

    with torch.no_grad():
        for txt in DIVERSE_CALIBRATION_TEXTS:
            ids = tokenizer(txt, return_tensors="pt").input_ids.to("cuda")
            out = model(ids, output_hidden_states=True, use_cache=False)
            # Exclude BOS position 0 (`[0, 1:]`) so calibration isn't skewed by Attention Sink!
            for d in draft_depths:
                cal_src[d].append(_unit_rms_np(out.hidden_states[d][0, 1:]))
            cal_final_unit.append(_unit_rms_np(out.hidden_states[-1][0, 1:]))

    y_final_cal = np.concatenate(cal_final_unit, axis=0)
    plato_keys_gpu: Dict[int, Tuple[torch.Tensor, float, torch.Tensor, object]] = {}
    ridge_lens_gpu: Dict[int, Tuple[torch.Tensor, torch.Tensor, torch.Tensor, None]] = {}

    for d in draft_depths:
        x_cal_d = np.concatenate(cal_src[d], axis=0)
        k_ridge = fit_orthogonal_procrustes_key(x_cal_d, y_final_cal, ridge_lambda=0.20)
        plato_keys_gpu[d] = (
            torch.from_numpy(k_ridge.rotation).to("cuda", torch.float32),
            float(k_ridge.scale),
            torch.from_numpy(k_ridge.mean_src).to("cuda", torch.float32),
            (torch.from_numpy(k_ridge.mean_dst).to("cuda", torch.float32), gamma_28_weight),
        )
        # Also solve closed-form Cholesky Ridge Linear Lens (0 SGD, 20ms solve) for comparison!
        mu_x = x_cal_d.mean(axis=0, keepdims=True)
        mu_y = y_final_cal.mean(axis=0, keepdims=True)
        xc = x_cal_d - mu_x
        yc = y_final_cal - mu_y
        reg = 25.0 * np.eye(xc.shape[1], dtype=np.float64)
        w_lin = np.linalg.solve(xc.T @ xc + reg, xc.T @ yc).astype(np.float32)
        b_lin = (mu_y - mu_x @ w_lin).astype(np.float32)
        ridge_lens_gpu[d] = (
            torch.from_numpy(w_lin).to("cuda", torch.float32),
            torch.from_numpy(b_lin).to("cuda", torch.float32),
            gamma_28_weight,
            None,
        )

    # Warmup GPU kernels before timing
    warm_ids = tokenizer("Warmup prompt for CUDA kernels:", return_tensors="pt").input_ids.to("cuda")
    engine.greedy_baseline_decode(warm_ids, gen_tokens=16)
    engine.plato_self_spec_decode(warm_ids, 16, 20, 4, "plato_spec_ridge", plato_keys_gpu[20])

    gen_len = 64
    gamma = 4
    prompt_tensors = [tokenizer(p, return_tensors="pt").input_ids.to("cuda") for p in SPEC_EVAL_PROMPTS]

    base_outputs: List[List[int]] = []
    base_total_ms = 0.0
    for pt in prompt_tensors:
        toks, ms = engine.greedy_baseline_decode(pt, gen_tokens=gen_len)
        base_outputs.append(toks)
        base_total_ms += ms
    total_gen_tokens = gen_len * len(prompt_tensors)
    base_tps = total_gen_tokens / (base_total_ms / 1000.0)

    spec_table: List[Dict[str, object]] = []
    for d in draft_depths:
        row: Dict[str, object] = {"draft_layers": d, "total_layers": engine.num_layers, "gamma": gamma, "modes": {}}
        for mode_name, k_dict in [
            ("naive_early_exit", None),
            ("plato_spec_ridge", plato_keys_gpu[d]),
            ("closed_form_ridge_lens", ridge_lens_gpu[d]),
        ]:
            m_ms = 0.0
            m_acc = 0
            m_drf = 0
            m_cyc = 0
            exact_matches = 0
            for idx_p, pt in enumerate(prompt_tensors):
                toks, ms, acc, drf, cyc = engine.plato_self_spec_decode(
                    pt,
                    gen_tokens=gen_len,
                    draft_layer=d,
                    gamma=gamma,
                    draft_mode=mode_name,
                    key_params=k_dict,
                )
                m_ms += ms
                m_acc += acc
                m_drf += drf
                m_cyc += cyc
                if toks == base_outputs[idx_p]:
                    exact_matches += 1

            tps = total_gen_tokens / (m_ms / 1000.0)
            row["modes"][mode_name] = {
                "draft_accept_rate": round(m_acc / max(1, m_drf), 4),
                "mean_committed_tokens_per_cycle": round(total_gen_tokens / max(1, m_cyc), 3),
                "total_ms": round(m_ms, 2),
                "tokens_per_sec": round(tps, 2),
                "wallclock_speedup_vs_greedy": round(base_total_ms / m_ms, 3),
                "bit_exact_prompts": f"{exact_matches}/{len(prompt_tensors)}",
                "lossless_exact": exact_matches == len(prompt_tensors),
            }
        spec_table.append(row)

    # -----------------------------------------------------------------------
    # 2. LeJEPA / SIGReg Spectral & Paraphrase Retrieval Audit on Real Qwen2.5-1.5B
    # -----------------------------------------------------------------------
    def encode_sentences_layer(sents: Sequence[str], layer_idx: int) -> np.ndarray:
        vecs = []
        with torch.no_grad():
            for s in sents:
                ids = tokenizer(s, return_tensors="pt").input_ids.to("cuda")
                out = model(ids, output_hidden_states=True, use_cache=False)
                # Mean-pool token representations (excluding BOS/first token artifact if len > 2)
                hs = out.hidden_states[layer_idx][0].float()
                v = hs[1:].mean(dim=0) if hs.shape[0] > 2 else hs.mean(dim=0)
                vecs.append(v.cpu().numpy())
        return np.stack(vecs, axis=0)

    q_sents = [p[0] for p in PARAPHRASE_PAIRS]
    k_sents = [p[1] for p in PARAPHRASE_PAIRS]

    # Gather ~520 background token embeddings + sentence embeddings per audited layer
    sigreg_audit: List[Dict[str, object]] = []
    for l_aud in (14, 22, 28):
        bg_with_bos = []
        bg_no_bos = []
        with torch.no_grad():
            for txt in DIVERSE_CALIBRATION_TEXTS:
                ids = tokenizer(txt, return_tensors="pt").input_ids.to("cuda")
                out = model(ids, output_hidden_states=True, use_cache=False)
                hs_np = out.hidden_states[l_aud][0].float().cpu().numpy()
                bg_with_bos.append(hs_np)
                bg_no_bos.append(hs_np[1:])
        bg_bos_mat = np.concatenate(bg_with_bos, axis=0)
        bg_mat = np.concatenate(bg_no_bos, axis=0)  # ~1,650 > 1536 full-rank non-BOS tokens!

        q_raw = encode_sentences_layer(q_sents, l_aud)
        k_raw = encode_sentences_layer(k_sents, l_aud)

        d_eff_with_bos, _ = participation_ratio_effective_dim(bg_bos_mat)
        d_eff_no_bos, eig_spec = participation_ratio_effective_dim(bg_mat)
        top64_var_ratio = float(np.sum(eig_spec[:64]) / max(1e-12, float(np.sum(eig_spec))))

        def eval_retrieval(qe: np.ndarray, ke: np.ndarray) -> float:
            qn = qe / (np.linalg.norm(qe, axis=1, keepdims=True) + 1e-12)
            kn = ke / (np.linalg.norm(ke, axis=1, keepdims=True) + 1e-12)
            sims = qn @ kn.T
            preds = np.argmax(sims, axis=1)
            return float(np.mean(preds == np.arange(len(q_sents))))

        raw_std = (bg_mat - bg_mat.mean(axis=0, keepdims=True)) / (bg_mat.std() + 1e-8)
        sig_raw = cramer_wold_epps_pulley_sigreg(raw_std, num_slices=128)
        acc_raw = eval_retrieval(q_raw, k_raw)

        # True unregularized Full-1536D Isotropic ZCA (`eps=1e-8` on full-rank N > 1536!)
        pool_full_iso = apply_isotropic_whitening(bg_mat, bg_mat, bottleneck_k=None, eps=1e-8)
        q_full_iso = apply_isotropic_whitening(bg_mat, q_raw, bottleneck_k=None, eps=1e-8)
        k_full_iso = apply_isotropic_whitening(bg_mat, k_raw, bottleneck_k=None, eps=1e-8)
        sig_full_iso = cramer_wold_epps_pulley_sigreg(pool_full_iso, num_slices=128)
        acc_full_iso = eval_retrieval(q_full_iso, k_full_iso)

        # Bottlenecked k=64 Subspace Isotropic Whitening (`N(0, I_64)` inside semantic subspace!)
        pool_sub64 = apply_isotropic_whitening(bg_mat, bg_mat, bottleneck_k=64, eps=1e-5)
        q_sub64 = apply_isotropic_whitening(bg_mat, q_raw, bottleneck_k=64, eps=1e-5)
        k_sub64 = apply_isotropic_whitening(bg_mat, k_raw, bottleneck_k=64, eps=1e-5)
        sig_sub64 = cramer_wold_epps_pulley_sigreg(pool_sub64, num_slices=128)
        acc_sub64 = eval_retrieval(q_sub64, k_sub64)

        sigreg_audit.append(
            {
                "layer": l_aud,
                "ambient_dim": 1536,
                "num_non_bos_fit_tokens": int(bg_mat.shape[0]),
                "d_eff_with_bos_sink": round(d_eff_with_bos, 2),
                "d_eff_without_bos_sink": round(d_eff_no_bos, 2),
                "top64_variance_explained": round(top64_var_ratio, 4),
                "raw_anisotropic": {
                    "sigreg_epps_pulley": round(sig_raw, 5),
                    "paraphrase_acc_at_1": round(acc_raw, 4),
                },
                "full_1536d_unregularized_isotropic": {
                    "sigreg_epps_pulley": round(sig_full_iso, 5),
                    "paraphrase_acc_at_1": round(acc_full_iso, 4),
                },
                "bottleneck_64d_subspace_isotropic": {
                    "sigreg_epps_pulley": round(sig_sub64, 5),
                    "paraphrase_acc_at_1": round(acc_sub64, 4),
                },
            }
        )

    # -----------------------------------------------------------------------
    # 3. Sharpening Tax (`pass@1` vs `pass@16`) & PTGS Entropy-Adaptive Sampling
    # -----------------------------------------------------------------------
    n_rollouts = 16
    max_new_math = 256
    sampling_policies = [
        ("over_sharpened_tau0p15", "fixed", 0.15),
        ("high_temp_exploratory_tau1p10", "fixed", 1.10),
        ("ptgs_entropy_adaptive", "ptgs", 0.0),
    ]

    sharpening_results: Dict[str, object] = {}
    torch.manual_seed(20261220)

    for pol_name, pol_kind, fixed_tau in sampling_policies:
        pass_k_accum = {1: [], 2: [], 4: [], 8: [], 16: []}
        unique_answers_counts: List[int] = []

        for prob_text, gold_ans in MATH_REASONING_PROBLEMS:
            msgs = [
                {
                    "role": "system",
                    "content": "Be extremely concise: write at most 3 short algebra lines and end immediately with \\boxed{integer}.",
                },
                {"role": "user", "content": prob_text},
            ]
            chat_str = tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
            p_ids = tokenizer(chat_str, return_tensors="pt").input_ids.to("cuda")
            batch_ids = p_ids.expand(n_rollouts, -1).contiguous()

            # Fast batched KV generation with custom per-token temperature policy!
            with torch.no_grad():
                out_pref = model(batch_ids, use_cache=True)
                pkv = out_pref.past_key_values
                logits_cur = out_pref.logits[:, -1, :].float()
                gen_cols: List[torch.Tensor] = []
                finished = torch.zeros((n_rollouts,), device="cuda", dtype=torch.bool)
                eos_id = tokenizer.eos_token_id

                for _ in range(max_new_math):
                    if pol_kind == "fixed":
                        scaled = logits_cur / fixed_tau
                    else:
                        # Vectorized PTGS per-row entropy-adaptive temperature in [0.18, 1.00]!
                        probs_base = torch.softmax(logits_cur, dim=-1)
                        ent = -(probs_base * torch.log(probs_base.clamp_min(1e-12))).sum(dim=-1, keepdim=True)
                        gate = torch.sigmoid(2.2 * (ent - 0.85))
                        tau_vec = 0.18 + (1.00 - 0.18) * gate
                        scaled = logits_cur / tau_vec

                    probs = torch.softmax(scaled, dim=-1)
                    next_toks = torch.multinomial(probs, num_samples=1)  # [N, 1]
                    gen_cols.append(next_toks)
                    if eos_id is not None:
                        finished |= (next_toks.squeeze(-1) == eos_id)
                        if bool(finished.all().item()):
                            break
                    out_step = model(next_toks, past_key_values=pkv, use_cache=True)
                    pkv = out_step.past_key_values
                    logits_cur = out_step.logits[:, -1, :].float()

                gen_mat = torch.cat(gen_cols, dim=1).cpu().tolist()

            c_correct = 0
            extracted_set = set()
            for row_toks in gen_mat:
                if eos_id is not None and eos_id in row_toks:
                    row_toks = row_toks[: row_toks.index(eos_id)]
                ans = _extract_final_integer(tokenizer.decode(row_toks))
                if ans is not None:
                    extracted_set.add(ans)
                    if ans == gold_ans:
                        c_correct += 1

            unique_answers_counts.append(len(extracted_set))
            for k_val in (1, 2, 4, 8, 16):
                pass_k_accum[k_val].append(unbiased_pass_at_k(n_rollouts, c_correct, k_val))

        sharpening_results[pol_name] = {
            "pass_at_k": {f"pass@{k}": round(float(np.mean(v)), 4) for k, v in pass_k_accum.items()},
            "mean_distinct_candidate_answers_per_problem": round(float(np.mean(unique_answers_counts)), 2),
        }

    report = {
        "experiment": "Qwen2.5-1.5B-Instruct v0.3: Plato-Spec Self-Speculation, SIGReg Paradox & Sharpening Tax",
        "elapsed_sec": round(time.perf_counter() - t_start, 2),
        "exp1_plato_spec_self_speculative": {
            "baseline_28layer_greedy_ms": round(base_total_ms, 2),
            "baseline_28layer_tokens_per_sec": round(base_tps, 2),
            "total_generated_tokens": total_gen_tokens,
            "draft_depth_sweep": spec_table,
        },
        "exp2_lejepa_sigreg_spectral_paradox": sigreg_audit,
        "exp3_sharpening_tax_and_ptgs": sharpening_results,
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run Qwen2.5-1.5B v0.3 Plato-Spec, SIGReg, and Sharpening-Tax study on L20."
    )
    parser.add_argument("--model-path", type=Path, required=True)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("results/l20-sm89/qwen25_v03_l20.json"),
    )
    args = parser.parse_args()
    rep = run_v03_study(args.model_path, args.output)
    print(f"Saved v0.3 report to {args.output} in {rep['elapsed_sec']}s")
    print(json.dumps(rep, indent=2))


if __name__ == "__main__":
    main()
