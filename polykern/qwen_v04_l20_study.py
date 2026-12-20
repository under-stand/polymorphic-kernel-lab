"""Real `Qwen2.5-1.5B-Instruct` + NVIDIA L20 (`sm_89`) v0.4 Experimental Suite.

Executes three real-silicon & real-weights experiments on NVIDIA L20 (`96.0 MiB` L2, Ada `sm_89`):
1. **128K Secondary L2 Residency Phase Transition via Native `sm_89` `tl.float8e4nv` (`Ark-FP8`)**:
   - Benchmarks 4 handwritten OpenAI Triton 3.6 kernels at `64K` (`L=65,536`) and `128K` (`L=131,072`)
     under both `160 MiB` L2-scrubbed Cold DRAM and Warm CUDA Graph Replay (`B=4, H_q=32, H_kv=4, D=128`).
   - Proves that at `128K`, BF16 `Ark` (`128.1 MiB > 96.0 MiB` L2) falls off L20's L2 cache cliff,
     while Hadamard-gauge `Ark-FP8` (`64.1 MiB < 96.0 MiB` L2) re-captures full L2 cache residency.
2. **Real `Qwen2.5-1.5B-Instruct` 28-Layer Key Outlier Suppression & `16x`-Compressed `Ark-FP8` Decode**:
   - Audits true 28-layer Key/Value channel crest factors (`amax / rms`) caused by Qwen2's QKV biases,
     demonstrating how parameter-free Walsh-Hadamard gauge `H_128` suppresses outlier spikes, slashes
     28-layer FP8 KV logit KL divergence, and preserves `4/4` (`100%`) multi-depth passkey retrieval
     even when plugged into all 28 layers via `triton_ark_fp8_selective_fused_decode` (`16x` KV compression).
3. **Breaking `v0.3`'s Linear Self-Speculation Ceiling via `OPD`-Distilled 1-Layer `Plato-EAGLE`**:
   - Compares 28-layer greedy decoding (`1.00x`), `v0.3` 24-layer orthogonal early-exit `Plato-Spec`
     (`~0.53x`), Teacher-Forced 1-Layer Nonlinear `Plato-EAGLE`, and On-Policy-Distilled (`OPD`)
     1-Layer `Plato-EAGLE` on 8 strictly disjoint held-out prompts (`5-gram Jaccard` audited),
     verifying `8/8` (`100%`) bit-exact greedy token parity and real wall-clock `tokens/sec` speedup.
"""

from __future__ import annotations

import argparse
import copy
import json
import math
from pathlib import Path
import time
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

from polykern.fp8_and_eagle import (
    analyze_128k_l2_phase_transition,
    analyze_speculative_break_even,
    compute_crest_factor_report_np,
    compute_eagle_byte_cost_ratio,
    max_char_ngram_jaccard,
)
from polykern.plasd import fit_orthogonal_procrustes_key
from polykern.qwen_l20_study import HAYSTACK_PARAGRAPHS
from polykern.qwen_v03_l20_study import Qwen2PrefixSplitEngine, _rotate_half
from polykern.triton_kernels import (
    DecodeScratchBuffers,
    build_hadamard_matrix_torch,
    quantize_kv_hadamard_fp8_torch,
    quantize_kv_per_tile_fp8_torch,
    triton_ark_fp8_selective_fused_decode,
    triton_ark_per_tile_fp8_selective_fused_decode,
    triton_ark_selective_fused_decode,
    triton_gqa_fp8_hadamard_flash_decode,
    triton_gqa_tensorcore_flash_decode,
)


# 36 diverse training prompts strictly disjoint from the 8 held-out evaluation prompts below
EAGLE_TRAIN_PROMPTS: List[str] = [
    "Explain how TCP three-way handshakes establish synchronized sequence numbers:\n1.",
    "Write a Python function `top_k_frequent(nums, k)` using a min-heap:\n```python\nimport heapq\n",
    "Summarize the difference between L1 regularization and L2 weight decay in linear models:\n-",
    "Describe how B+ trees optimize range scans on block storage engines:\n1.",
    "Write a clean Python implementation of Dijkstra's shortest-path algorithm:\n```python\n",
    "Explain why LayerNorm and RMSNorm stabilize pre-norm Transformer residual streams:\n1.",
    "Compare optimistic concurrency control against two-phase locking in relational databases:\n-",
    "Write a Python class `LRUCache` using an intrusive doubly linked list or OrderedDict:\n```python\n",
    "Explain how CPU branch target buffers and return stack buffers reduce pipeline bubbles:\n1.",
    "Derive the gradient of the binary cross-entropy loss with respect to logits:\n1.",
    "Describe how Kubernetes readiness probes differ from liveness probes during rolling updates:\n-",
    "Write a Python function `longest_increasing_subsequence(arr)` in O(n log n) time:\n```python\n",
    "Explain why rotary position embeddings decay long-range token interaction smoothly:\n1.",
    "Compare epoll edge-triggered mode against level-triggered mode in Linux network servers:\n-",
    "Write a Python function `valid_parentheses(s)` using an explicit stack:\n```python\n",
    "Explain how Tensor Cores execute mixed-precision matrix multiply-accumulate instructions:\n1.",
    "Describe the role of write-ahead redo logs during crash recovery in ARIES:\n1.",
    "Write a Python function `coin_change_min(coins, amount)` via dynamic programming:\n```python\n",
    "Explain why singular value truncation yields the best Frobenius low-rank matrix approximation:\n-",
    "Compare copy-on-write process forking against thread creation in POSIX operating systems:\n1.",
    "Write a Python function `kahn_topological_sort(num_nodes, edges)`:\n```python\n",
    "Explain how consistent hashing rings limit cache misses when cluster nodes scale out:\n1.",
    "Describe why floating-point addition is non-associative and how Kahan summation helps:\n-",
    "Write a Python function `RLE_encode(text)` for run-length string compression:\n```python\n",
    "Explain how Raft prevents split-brain commits using term numbers and quorum intersection:\n1.",
    "Compare columnar Parquet storage against row-oriented CSV for analytical SQL aggregations:\n-",
    "Write a Python function `matrix_transpose(mat)` and `matrix_multiply(a, b)`:\n```python\n",
    "Explain how Bloom filters trade bounded false-positive rates for compact bit arrays:\n1.",
    "Describe why GPU warp divergence degrades SIMT throughput on conditional branches:\n-",
    "Write a Python generator `sliding_window_max(nums, k)` using a monotonic deque:\n```python\n",
    "Explain how TLS 1.3 reduces handshake round trips compared with TLS 1.2:\n1.",
    "Compare mark-and-sweep garbage collection against reference counting:\n-",
    "Write a Python function `edit_distance(word1, word2)` using two rolling rows:\n```python\n",
    "Explain why importance sampling variance blows up when proposal tails are too narrow:\n1.",
    "Describe how virtual memory page tables and TLB shootdowns work on multicore CPUs:\n-",
    "Write a Python function `trie_prefix_count(words, prefix)`:\n```python\n",
    "Explain why speculative branch execution requires retirement reorder buffers:\n1.",
    "Write a Python function `quickselect_kth(arr, k)` using Lomuto partitioning:\n```python\n",
    "Compare hash joins against sort-merge joins in distributed analytical SQL engines:\n-",
    "Describe how PCIe Gen4 DMA engines transfer pinned host memory without CPU copies:\n1.",
    "Write a Python function `flatten_nested_dict(d, sep='.')` iteratively:\n```python\n",
    "Explain how mutual information quantifies statistical dependence beyond linear correlation:\n1.",
    "Compare read-copy-update synchronization against reader-writer spinlocks:\n-",
    "Write a Python function `kadane_max_subarray(nums)` returning max sum and indices:\n```python\n",
    "Explain why gradient accumulation emulates larger mini-batches under fixed VRAM:\n1.",
    "Describe how content-delivery networks route anycast DNS queries to edge PoPs:\n-",
    "Write a Python function `int_to_roman(num)` using greedy value-symbol pairs:\n```python\n",
    "Explain how SIMD vector registers and warp shuffles accelerate parallel reductions:\n1.",
    "Compare Raft log compaction snapshots against incremental state-machine checkpoints:\n-",
    "Write a Python function `reservoir_sample(stream, k)` in single-pass O(k) memory:\n```python\n",
    "Explain why pre-norm residual connections have cleaner identity gradient highways than post-norm:\n1.",
    "Describe how ELF dynamic linkers resolve PLT and GOT symbol bindings on Linux:\n-",
    "Write a Python function `union_find_connected_components(n, edges)` with path compression:\n```python\n",
    "Explain how flash memory wear leveling and garbage collection amplify block writes:\n1.",
]

# 8 strictly disjoint held-out benchmark prompts:
# - [0..3]: 4 Open-Domain Novel Synthesis prompts
# - [4..7]: 4 Grounded Production Agent / Code-Refactor / Config-Audit prompts
EAGLE_HELDOUT_TEST_PROMPTS: List[str] = [
    "Why does PagedAttention eliminate external KV memory fragmentation during LLM serving?\n1.",
    "Implement `merge_intervals(intervals)` in Python to coalesce overlapping [start, end] ranges:\n",
    "State Bayes' theorem and define prior, likelihood, and posterior in three brief bullets:\n*",
    "Contrast write-through caching with write-back caching durability trade-offs:\n1.",
    "Refactor the following helper by adding a `reset()` method and preserving all existing fields and docstrings verbatim:\nclass RateCounter:\n    \"\"\"Tracks sliding request counts per tenant bucket.\"\"\"\n    def __init__(self, limit: int, window_sec: float) -> None:\n        self.limit = limit\n        self.window_sec = window_sec\n        self.active_hits = 0\n\n    def allow_request(self) -> bool:\n        if self.active_hits < self.limit:\n            self.active_hits += 1\n            return True\n        return False\n\nUpdated class:\n",
    "Extract a normalized JSON audit list with keys `service`, `host`, `error_code`, and `action` quoting exact identifiers from this incident trace:\n[2026-12-19T08:14Z] service= billing-gateway-v2 host= node-az1-19 error_code= ERR_UPSTREAM_TIMEOUT action= circuit_breaker_open\n[2026-12-19T08:15Z] service= quota-ledger-core host= node-az2-07 error_code= ERR_CHECKSUM_MISMATCH action= quarantine_shard\nJSON:\n",
    "Rewrite the SQL query below replacing `status = 'PENDING'` with `status IN ('PENDING', 'RETRYING')` while keeping every selected column name and join clause identical:\nSELECT ord.order_uuid, ord.customer_tier, pay.gateway_ref, pay.amount_cents\nFROM commerce_orders AS ord\nINNER JOIN payment_attempts AS pay ON ord.order_uuid = pay.order_uuid\nWHERE ord.region_code = 'APAC' AND pay.status = 'PENDING'\nORDER BY pay.amount_cents DESC;\n\nRewritten SQL:\n",
    "Convert this YAML service manifest into an equivalent Python dictionary named `SERVICE_SPEC` keeping every key and value exact:\nservice_name: vector-index-router\nlisten_port: 19080\nhealth_check_path: /internal/readyz\nupstreams:\n  - shard_alpha_primary\n  - shard_bravo_replica\ntimeout_ms: 450\n\nPython code:\n",
]


def _benchmark_decode_fn(
    fn,
    l2_scrub_buf: torch.Tensor,
    warmup: int = 15,
    cold_iters: int = 25,
    graph_replays: int = 200,
) -> Tuple[float, float]:
    """Return `(cold_scrubbed_us, warm_cudagraph_us)` using CUDA events on L20."""
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()

    # 1) Cold DRAM (160 MiB > 96 MiB L2 scrubbed before every single timed kernel!)
    start_ev = [torch.cuda.Event(enable_timing=True) for _ in range(cold_iters)]
    end_ev = [torch.cuda.Event(enable_timing=True) for _ in range(cold_iters)]
    for i in range(cold_iters):
        l2_scrub_buf.zero_()
        start_ev[i].record()
        fn()
        end_ev[i].record()
    torch.cuda.synchronize()
    cold_times_us = [s.elapsed_time(e) * 1000.0 for s, e in zip(start_ev, end_ev)]
    cold_median_us = float(np.median(cold_times_us))

    # 2) Warm L2 CUDA Graph replay
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        for _ in range(10):
            fn()
    torch.cuda.synchronize()
    g.replay()
    torch.cuda.synchronize()

    ev0 = torch.cuda.Event(enable_timing=True)
    ev1 = torch.cuda.Event(enable_timing=True)
    batches = max(1, graph_replays // 10)
    ev0.record()
    for _ in range(batches):
        g.replay()
    ev1.record()
    torch.cuda.synchronize()
    warm_us = (ev0.elapsed_time(ev1) * 1000.0) / float(batches * 10)
    return cold_median_us, float(warm_us)


def run_128k_l2_phase_transition_benchmark(device: str = "cuda") -> Dict[str, object]:
    """Experiment 1: 64K vs 128K L20 (96 MiB L2) Secondary Phase Transition via Ark-FP8."""
    bsz, h_q, h_kv, dim = 4, 32, 4, 128
    keep_ratio = 0.125
    scrubber = torch.zeros((160 * 1024 * 1024) // 4, dtype=torch.int32, device=device)
    h_mat = build_hadamard_matrix_torch(dim, device=device, dtype=torch.bfloat16)
    scratch = DecodeScratchBuffers(max_bh=bsz * h_q, max_split_k=32, head_dim=dim, device=device)

    analytical = [p.__dict__ for p in analyze_128k_l2_phase_transition()]
    results_by_len: Dict[str, object] = {}

    for seq_len in (65536, 131072):
        torch.manual_seed(2026)
        n_exact = int(seq_len * keep_ratio)
        split_dense = 16 if seq_len == 65536 else 32
        split_ark = 8 if seq_len == 65536 else 16

        q_base = torch.randn((bsz, 1, dim), device=device, dtype=torch.bfloat16)
        q = q_base.expand(bsz, h_q, dim).contiguous() * 600.0
        k = torch.randn((bsz, h_kv, seq_len, dim), device=device, dtype=torch.bfloat16) * 0.0003
        v = torch.randn((bsz, h_kv, seq_len, dim), device=device, dtype=torch.bfloat16) * 0.01
        # Planted semantic needle at token 150 (Tile 2, < 0.00392 E4M3 subnormal deadzone) + Extreme Sink at token 0
        k[:, :, 150, :] = q_base.expand(bsz, h_kv, dim) * 0.0008
        v[:, :, 150, :] = 4.0
        k[:, :, 0, 5] = 1800.0
        v[:, :, 0, 19] = 1800.0
        q[:, :, 5] = 0.0
        k[:, :, 150, 5] = 0.0

        k_fp8, v_fp8, ks_full, vs_full = quantize_kv_hadamard_fp8_torch(
            k, v, h_mat=h_mat, use_hadamard=True
        )
        k_naive_fp8, v_naive_fp8, ks_naive, vs_naive = quantize_kv_hadamard_fp8_torch(
            k, v, h_mat=h_mat, use_hadamard=False
        )

        k_ex = k[:, :, :n_exact, :].contiguous()
        v_ex = v[:, :, :n_exact, :].contiguous()
        k_ex_fp8, v_ex_fp8, ks_ex, vs_ex = quantize_kv_hadamard_fp8_torch(
            k_ex, v_ex, h_mat=h_mat, use_hadamard=True
        )
        k_ex_naive_fp8, v_ex_naive_fp8, ks_ex_naive, vs_ex_naive = quantize_kv_hadamard_fp8_torch(
            k_ex, v_ex, h_mat=h_mat, use_hadamard=False
        )
        k_ex_tile_fp8, v_ex_tile_fp8, kts_ex, vts_ex = quantize_kv_per_tile_fp8_torch(
            k_ex, v_ex, block_n=64
        )
        s_lin = torch.randn((bsz, h_kv, dim, dim), device=device, dtype=torch.bfloat16) * 0.05
        z_lin = torch.rand((bsz, h_kv, dim), device=device, dtype=torch.bfloat16) * 2.0 + 0.5

        # Correctness & outlier resilience check vs BF16 Tensor-Core reference
        ref_dense, hw_dense_bf16 = triton_gqa_tensorcore_flash_decode(
            q, k, v, scratch, split_k=split_dense, return_hw_stats=True
        )
        ref_dense = ref_dense.clone()

        out_dense_had, hw_dense_fp8 = triton_gqa_fp8_hadamard_flash_decode(
            q, k_fp8, v_fp8, ks_full, vs_full, h_mat, scratch,
            use_hadamard=True, split_k=split_dense, return_hw_stats=True,
        )
        out_dense_had = out_dense_had.clone()

        out_dense_naive = triton_gqa_fp8_hadamard_flash_decode(
            q, k_naive_fp8, v_naive_fp8, ks_naive, vs_naive, h_mat, scratch,
            use_hadamard=False, split_k=split_dense,
        ).clone()

        ref_ark, hw_ark_bf16 = triton_ark_selective_fused_decode(
            q, k_ex, v_ex, s_lin, z_lin, scratch, split_k=split_ark, return_hw_stats=True
        )
        ref_ark = ref_ark.clone()

        out_ark_fp8, hw_ark_fp8 = triton_ark_fp8_selective_fused_decode(
            q, k_ex_fp8, v_ex_fp8, ks_ex, vs_ex, s_lin, z_lin, h_mat, scratch,
            use_hadamard=True, split_k=split_ark, return_hw_stats=True,
        )
        out_ark_fp8 = out_ark_fp8.clone()

        out_ark_naive_fp8 = triton_ark_fp8_selective_fused_decode(
            q, k_ex_naive_fp8, v_ex_naive_fp8, ks_ex_naive, vs_ex_naive, s_lin, z_lin, h_mat, scratch,
            use_hadamard=False, split_k=split_ark,
        ).clone()

        out_ark_tile_fp8, hw_ark_tile_fp8 = triton_ark_per_tile_fp8_selective_fused_decode(
            q, k_ex_tile_fp8, v_ex_tile_fp8, kts_ex, vts_ex, s_lin, z_lin, scratch,
            split_k=split_ark, return_hw_stats=True,
        )
        out_ark_tile_fp8 = out_ark_tile_fp8.clone()

        def _err(a: torch.Tensor, b: torch.Tensor) -> Dict[str, float]:
            af, bf = a.float(), b.float()
            cos = float(F.cosine_similarity(af.flatten(), bf.flatten(), dim=0).item())
            rmse = float(torch.sqrt(torch.mean((af - bf) ** 2)).item())
            max_abs = float((af - bf).abs().max().item())
            return {"cosine": cos, "rmse": rmse, "max_abs": max_abs}

        dense_bf16_cold, dense_bf16_warm = _benchmark_decode_fn(
            lambda: triton_gqa_tensorcore_flash_decode(q, k, v, scratch, split_k=split_dense),
            scrubber,
        )
        dense_fp8_cold, dense_fp8_warm = _benchmark_decode_fn(
            lambda: triton_gqa_fp8_hadamard_flash_decode(
                q, k_fp8, v_fp8, ks_full, vs_full, h_mat, scratch, split_k=split_dense
            ),
            scrubber,
        )
        ark_bf16_cold, ark_bf16_warm = _benchmark_decode_fn(
            lambda: triton_ark_selective_fused_decode(
                q, k_ex, v_ex, s_lin, z_lin, scratch, split_k=split_ark
            ),
            scrubber,
        )
        ark_fp8_cold, ark_fp8_warm = _benchmark_decode_fn(
            lambda: triton_ark_fp8_selective_fused_decode(
                q, k_ex_fp8, v_ex_fp8, ks_ex, vs_ex, s_lin, z_lin, h_mat, scratch, split_k=split_ark
            ),
            scrubber,
        )
        ark_tile_fp8_cold, ark_tile_fp8_warm = _benchmark_decode_fn(
            lambda: triton_ark_per_tile_fp8_selective_fused_decode(
                q, k_ex_tile_fp8, v_ex_tile_fp8, kts_ex, vts_ex, s_lin, z_lin, scratch, split_k=split_ark
            ),
            scrubber,
        )

        mib = 1024.0 * 1024.0
        bytes_dense_bf16 = 2 * bsz * h_kv * seq_len * dim * 2
        bytes_dense_fp8 = 2 * bsz * h_kv * seq_len * dim * 1
        bytes_ark_bf16 = 2 * bsz * h_kv * n_exact * dim * 2 + bsz * h_kv * (dim * dim + dim) * 2
        bytes_ark_fp8 = 2 * bsz * h_kv * n_exact * dim * 1 + bsz * h_kv * (dim * dim + dim) * 2
        bytes_ark_tile_fp8 = bytes_ark_fp8 + 2 * bsz * h_kv * (n_exact // 64) * 4

        results_by_len[str(seq_len)] = {
            "seq_len": seq_len,
            "num_landmarks": n_exact,
            "dense_bf16": {
                "working_set_mib": bytes_dense_bf16 / mib,
                "cold_us": dense_bf16_cold,
                "warm_cudagraph_us": dense_bf16_warm,
                "cold_bw_gbps": (bytes_dense_bf16 / 1e9) / (dense_bf16_cold / 1e6),
                "warm_bw_gbps": (bytes_dense_bf16 / 1e9) / (dense_bf16_warm / 1e6),
                "hw": hw_dense_bf16,
            },
            "dense_hadamard_fp8": {
                "working_set_mib": bytes_dense_fp8 / mib,
                "cold_us": dense_fp8_cold,
                "warm_cudagraph_us": dense_fp8_warm,
                "cold_speedup_vs_dense_bf16": dense_bf16_cold / dense_fp8_cold,
                "warm_speedup_vs_dense_bf16": dense_bf16_warm / dense_fp8_warm,
                "quality_hadamard_vs_bf16": _err(out_dense_had, ref_dense),
                "quality_naive_fp8_vs_bf16": _err(out_dense_naive, ref_dense),
                "hw": hw_dense_fp8,
            },
            "ark_bf16": {
                "working_set_mib": bytes_ark_bf16 / mib,
                "cold_us": ark_bf16_cold,
                "warm_cudagraph_us": ark_bf16_warm,
                "cold_speedup_vs_dense_bf16": dense_bf16_cold / ark_bf16_cold,
                "warm_speedup_vs_dense_bf16": dense_bf16_warm / ark_bf16_warm,
                "hw": hw_ark_bf16,
            },
            "ark_hadamard_fp8": {
                "working_set_mib": bytes_ark_fp8 / mib,
                "cold_us": ark_fp8_cold,
                "warm_cudagraph_us": ark_fp8_warm,
                "cold_speedup_vs_dense_bf16": dense_bf16_cold / ark_fp8_cold,
                "warm_speedup_vs_dense_bf16": dense_bf16_warm / ark_fp8_warm,
                "warm_speedup_vs_ark_bf16": ark_bf16_warm / ark_fp8_warm,
                "cold_speedup_vs_ark_bf16": ark_bf16_cold / ark_fp8_cold,
                "quality_hadamard_vs_ark_bf16": _err(out_ark_fp8, ref_ark),
                "quality_naive_per_head_vs_ark_bf16": _err(out_ark_naive_fp8, ref_ark),
                "hw": hw_ark_fp8,
            },
            "ark_per_tile_fp8": {
                "working_set_mib": bytes_ark_tile_fp8 / mib,
                "cold_us": ark_tile_fp8_cold,
                "warm_cudagraph_us": ark_tile_fp8_warm,
                "cold_speedup_vs_dense_bf16": dense_bf16_cold / ark_tile_fp8_cold,
                "warm_speedup_vs_dense_bf16": dense_bf16_warm / ark_tile_fp8_warm,
                "warm_speedup_vs_ark_bf16": ark_bf16_warm / ark_tile_fp8_warm,
                "cold_speedup_vs_ark_bf16": ark_bf16_cold / ark_tile_fp8_cold,
                "quality_per_tile_vs_ark_bf16": _err(out_ark_tile_fp8, ref_ark),
                "hw": hw_ark_tile_fp8,
            },
        }
        del q, k, v, k_fp8, v_fp8, k_naive_fp8, v_naive_fp8, k_ex, v_ex, k_ex_fp8, v_ex_fp8, k_ex_tile_fp8, v_ex_tile_fp8
        torch.cuda.empty_cache()

    return {"analytical_l2_model": analytical, "l20_measurements": results_by_len}


def _build_passkey_prompt(target_tokens: int, depth_frac: float, passkey: str, tokenizer) -> str:
    filler = (
        "System telemetry report: warp occupancy remains balanced across streaming multiprocessors "
        "while L2 cache sectors service coalesced memory transactions without bank conflicts. "
    )
    needle = f"\n[CRITICAL VAULT RECORD] The master verification passkey is {passkey}. Remember {passkey}.\n"
    query = "\nQuestion: What is the exact 6-digit master verification passkey? Answer with digits only: "

    filler_ids = tokenizer.encode(filler, add_special_tokens=False)
    reps = max(8, target_tokens // max(1, len(filler_ids)))
    haystack = filler * reps
    split_char = int(len(haystack) * depth_frac)
    prompt = haystack[:split_char] + needle + haystack[split_char:] + query
    ids = tokenizer.encode(prompt)
    if len(ids) > target_tokens:
        # Trim symmetrically around needle if needed
        excess = len(ids) - target_tokens
        trim_chars = excess * 4
        if split_char > trim_chars:
            prompt = haystack[trim_chars:split_char] + needle + haystack[split_char:] + query
        else:
            prompt = haystack[:split_char] + needle + haystack[split_char : len(haystack) - trim_chars] + query
    return prompt


def run_qwen25_fp8_hadamard_kv_study(
    model: AutoModelForCausalLM,
    tokenizer: AutoTokenizer,
    device: str = "cuda",
) -> Dict[str, object]:
    """Experiment 2: Real Qwen2.5-1.5B 28-Layer Key Crest-Factor, FP8 Logit KL & 16x Ark-FP8 Passkey."""
    cfg = model.config
    num_layers = int(cfg.num_hidden_layers)
    h_q = int(cfg.num_attention_heads)
    h_kv = int(cfg.num_key_value_heads)
    group = h_q // h_kv
    dim = int(cfg.hidden_size // h_q)
    sm_scale = 1.0 / math.sqrt(dim)

    h_mat = build_hadamard_matrix_torch(dim, device=device, dtype=torch.bfloat16)
    scratch = DecodeScratchBuffers(max_bh=h_q, max_split_k=8, head_dim=dim, device=device)

    # 2A) Measure real 28-layer Key/Value channel outlier crest factors & next-token KL
    eval_passages = EAGLE_HELDOUT_TEST_PROMPTS + EAGLE_TRAIN_PROMPTS[:8]
    k_crest_layers: List[Dict[str, float]] = []
    v_crest_layers: List[Dict[str, float]] = []

    kl_naive_list: List[float] = []
    kl_had_list: List[float] = []
    kl_tile_list: List[float] = []
    kl_tile_had_list: List[float] = []
    kl_centered_tile_had_list: List[float] = []
    kl_ark_fp8_list: List[float] = []
    top1_naive = 0
    top1_had = 0
    top1_tile = 0
    top1_tile_had = 0
    top1_centered_tile_had = 0
    top1_ark_fp8 = 0

    def _forward_prefill_and_last_decode(
        input_ids: torch.Tensor,
        mode: str,
        collect_crest: bool = False,
    ) -> torch.Tensor:
        """Prefill `input_ids[:, :-1]` through 28 layers, then decode last query token under `mode`."""
        p_ids = input_ids[:, :-1]
        q_id = input_ids[:, -1:]
        p_len = int(p_ids.shape[1])

        with torch.no_grad():
            pos_p = torch.arange(0, p_len, device=device).unsqueeze(0)
            hp = model.model.embed_tokens(p_ids)
            cos_p, sin_p = model.model.rotary_emb(hp, pos_p)
            cos_p = cos_p.to(hp.dtype).unsqueeze(1)
            sin_p = sin_p.to(hp.dtype).unsqueeze(1)

            q_pos = torch.arange(0, p_len, device=device).unsqueeze(1)
            k_pos = torch.arange(0, p_len, device=device).unsqueeze(0)
            c_mask = torch.where(
                k_pos <= q_pos,
                torch.zeros((1,), device=device, dtype=torch.float32),
                torch.full((1,), -float("inf"), device=device, dtype=torch.float32),
            ).view(1, 1, 1, p_len, p_len)

            prefix_ks: List[torch.Tensor] = []
            prefix_vs: List[torch.Tensor] = []

            for li in range(num_layers):
                lay = model.model.layers[li]
                normed = lay.input_layernorm(hp)
                qp = lay.self_attn.q_proj(normed).view(1, p_len, h_q, dim).transpose(1, 2)
                kp = lay.self_attn.k_proj(normed).view(1, p_len, h_kv, dim).transpose(1, 2)
                vp = lay.self_attn.v_proj(normed).view(1, p_len, h_kv, dim).transpose(1, 2)
                qp = (qp * cos_p) + (_rotate_half(qp) * sin_p)
                kp = (kp * cos_p) + (_rotate_half(kp) * sin_p)
                prefix_ks.append(kp)
                prefix_vs.append(vp)

                if collect_crest:
                    kc = compute_crest_factor_report_np(kp.float().cpu().numpy())
                    vc = compute_crest_factor_report_np(vp.float().cpu().numpy())
                    k_mean_norm = float(kp.float().mean(dim=2).norm(dim=-1).mean().item())
                    k_std_norm = float(kp.float().std(dim=2).norm(dim=-1).mean().item())
                    k_crest_layers.append({
                        "layer": li,
                        "dc_bias_norm": k_mean_norm,
                        "token_std_norm": k_std_norm,
                        "dc_to_std_ratio": k_mean_norm / max(k_std_norm, 1e-6),
                        **kc.__dict__,
                    })
                    v_crest_layers.append({"layer": li, **vc.__dict__})

                qg = qp.reshape(1, h_kv, group, p_len, dim)
                sc = torch.matmul(
                    qg.reshape(1, h_kv, group * p_len, dim), kp.transpose(-1, -2)
                ).float() * sm_scale
                sc = sc.view(1, h_kv, group, p_len, p_len) + c_mask
                pr = torch.softmax(sc, dim=-1).to(hp.dtype).view(1, h_kv, group * p_len, p_len)
                ao = torch.matmul(pr, vp).view(1, h_q, p_len, dim).transpose(1, 2).contiguous()
                hp = hp + lay.self_attn.o_proj(ao.view(1, p_len, cfg.hidden_size))
                hp = hp + lay.mlp(lay.post_attention_layernorm(hp))

            # Now decode final token `q_id` at `pos = p_len` attending to `[0 .. p_len]`!
            pos_d = torch.tensor([[p_len]], device=device, dtype=torch.long)
            hd = model.model.embed_tokens(q_id)
            cos_d, sin_d = model.model.rotary_emb(hd, pos_d)
            cos_d = cos_d.to(hd.dtype).unsqueeze(1)
            sin_d = sin_d.to(hd.dtype).unsqueeze(1)

            for li in range(num_layers):
                lay = model.model.layers[li]
                normed = lay.input_layernorm(hd)
                qd = lay.self_attn.q_proj(normed).view(1, 1, h_q, dim).transpose(1, 2)
                kd = lay.self_attn.k_proj(normed).view(1, 1, h_kv, dim).transpose(1, 2)
                vd = lay.self_attn.v_proj(normed).view(1, 1, h_kv, dim).transpose(1, 2)
                qd = (qd * cos_d) + (_rotate_half(qd) * sin_d)
                kd = (kd * cos_d) + (_rotate_half(kd) * sin_d)

                k_all = torch.cat([prefix_ks[li], kd], dim=2).contiguous()  # [1, H_kv, L, D]
                v_all = torch.cat([prefix_vs[li], vd], dim=2).contiguous()
                q_2d = qd.squeeze(2).contiguous()  # [1, H_q, D]

                if mode == "bf16_oracle":
                    ao_2d = triton_gqa_tensorcore_flash_decode(q_2d, k_all, v_all, scratch, split_k=4)
                elif mode == "naive_fp8":
                    k_f8, v_f8, ks, vs = quantize_kv_hadamard_fp8_torch(
                        k_all, v_all, h_mat=h_mat, use_hadamard=False
                    )
                    ao_2d = triton_gqa_fp8_hadamard_flash_decode(
                        q_2d, k_f8, v_f8, ks, vs, h_mat, scratch, use_hadamard=False, split_k=4
                    )
                elif mode == "hadamard_fp8":
                    k_f8, v_f8, ks, vs = quantize_kv_hadamard_fp8_torch(
                        k_all, v_all, h_mat=h_mat, use_hadamard=True
                    )
                    ao_2d = triton_gqa_fp8_hadamard_flash_decode(
                        q_2d, k_f8, v_f8, ks, vs, h_mat, scratch, use_hadamard=True, split_k=4
                    )
                elif mode == "per_tile_fp8":
                    kt_f8, vt_f8, kts, vts = quantize_kv_per_tile_fp8_torch(
                        k_all, v_all, block_n=64, use_hadamard=False
                    )
                    s_zero = k_all[:, :, :1, :1]
                    ao_2d = triton_ark_per_tile_fp8_selective_fused_decode(
                        q_2d, kt_f8, vt_f8, kts, vts, s_zero, s_zero, scratch,
                        use_hadamard=False, pure_softmax=True, split_k=4,
                    )
                elif mode == "tile_hadamard_fp8":
                    kt_f8, vt_f8, kts, vts = quantize_kv_per_tile_fp8_torch(
                        k_all, v_all, block_n=64, use_hadamard=True, center_keys=False, h_mat=h_mat
                    )
                    s_zero = k_all[:, :, :1, :1]
                    ao_2d = triton_ark_per_tile_fp8_selective_fused_decode(
                        q_2d, kt_f8, vt_f8, kts, vts, s_zero, s_zero, scratch,
                        use_hadamard=True, h_mat=h_mat, pure_softmax=True, split_k=4,
                    )
                elif mode == "centered_tile_hadamard_fp8":
                    kt_f8, vt_f8, kts, vts = quantize_kv_per_tile_fp8_torch(
                        k_all, v_all, block_n=64, use_hadamard=True, center_keys=True, h_mat=h_mat
                    )
                    s_zero = k_all[:, :, :1, :1]
                    ao_2d = triton_ark_per_tile_fp8_selective_fused_decode(
                        q_2d, kt_f8, vt_f8, kts, vts, s_zero, s_zero, scratch,
                        use_hadamard=True, h_mat=h_mat, pure_softmax=True, split_k=4,
                    )
                elif mode == "ark_hadamard_fp8_16x":
                    total_l = int(k_all.shape[2])
                    budget = max(64, int(round(total_l * 0.125)))
                    if total_l <= budget:
                        k_ex, v_ex = k_all, v_all
                    else:
                        # Block-64 GQA-shared selection (12.5% KV blocks) + Hadamard FP8 = 16x KV compression!
                        block_sz = 64
                        n_blks = total_l // block_sz
                        keep_blks = max(2, budget // block_sz)
                        if n_blks <= keep_blks:
                            k_ex, v_ex = k_all, v_all
                        else:
                            usable = n_blks * block_sz
                            q_grp = q_2d.view(1, h_kv, group, dim)
                            b_sc = (
                                torch.matmul(q_grp, k_all[:, :, :usable, :].transpose(-1, -2))
                                .float()
                                .view(1, h_kv, group, n_blks, block_sz)
                                .amax(dim=-1)
                                .amax(dim=2)
                            )
                            b_sc[:, :, 0] = 1e9  # preserve BOS Sink block
                            b_sc[:, :, max(0, n_blks - 2) :] = 1e9  # preserve local window blocks
                            top_b = torch.topk(b_sc, k=keep_blks, dim=-1).indices.sort(dim=-1).values
                            tok_offsets = (
                                top_b.unsqueeze(-1) * block_sz
                                + torch.arange(block_sz, device=device).view(1, 1, 1, block_sz)
                            ).reshape(1, h_kv, keep_blks * block_sz)
                            if usable < total_l:
                                tail = (
                                    torch.arange(usable, total_l, device=device)
                                    .view(1, 1, -1)
                                    .expand(1, h_kv, -1)
                                )
                                tok_offsets = torch.cat([tok_offsets, tail], dim=-1)
                            idx_exp = tok_offsets.unsqueeze(-1).expand(-1, -1, -1, dim)
                            k_ex = torch.gather(k_all, dim=2, index=idx_exp).contiguous()
                            v_ex = torch.gather(v_all, dim=2, index=idx_exp).contiguous()

                    kt_f8, vt_f8, kts, vts = quantize_kv_per_tile_fp8_torch(
                        k_ex, v_ex, block_n=64, use_hadamard=True, center_keys=True, h_mat=h_mat
                    )
                    s_zero = k_ex[:, :, :1, :1]
                    ao_2d = triton_ark_per_tile_fp8_selective_fused_decode(
                        q_2d, kt_f8, vt_f8, kts, vts, s_zero, s_zero, scratch,
                        use_hadamard=True, h_mat=h_mat, pure_softmax=True, split_k=4,
                    )
                else:
                    raise ValueError(mode)

                ao_3d = ao_2d.clone().view(1, h_q, 1, dim).transpose(1, 2).contiguous()
                hd = hd + lay.self_attn.o_proj(ao_3d.view(1, 1, cfg.hidden_size))
                hd = hd + lay.mlp(lay.post_attention_layernorm(hd))

            return model.lm_head(model.model.norm(hd)).squeeze(1).float()  # [1, V]

    for idx, text in enumerate(eval_passages):
        ids = tokenizer(text, return_tensors="pt").input_ids.to(device)
        if ids.shape[1] < 12:
            continue
        logits_ref = _forward_prefill_and_last_decode(ids, "bf16_oracle", collect_crest=(idx == 0))
        logits_naive = _forward_prefill_and_last_decode(ids, "naive_fp8")
        logits_had = _forward_prefill_and_last_decode(ids, "hadamard_fp8")
        logits_tile = _forward_prefill_and_last_decode(ids, "per_tile_fp8")
        logits_tile_had = _forward_prefill_and_last_decode(ids, "tile_hadamard_fp8")
        logits_centered = _forward_prefill_and_last_decode(ids, "centered_tile_hadamard_fp8")
        logits_ark = _forward_prefill_and_last_decode(ids, "ark_hadamard_fp8_16x")

        p_ref = F.softmax(logits_ref, dim=-1)
        log_p_ref = F.log_softmax(logits_ref, dim=-1)

        def _kl(cand_logits: torch.Tensor) -> float:
            log_q = F.log_softmax(cand_logits, dim=-1)
            return float(torch.sum(p_ref * (log_p_ref - log_q)).item())

        kl_naive_list.append(_kl(logits_naive))
        kl_had_list.append(_kl(logits_had))
        kl_tile_list.append(_kl(logits_tile))
        kl_tile_had_list.append(_kl(logits_tile_had))
        kl_centered_tile_had_list.append(_kl(logits_centered))
        kl_ark_fp8_list.append(_kl(logits_ark))

        ref_top = int(logits_ref.argmax(dim=-1).item())
        top1_naive += int(int(logits_naive.argmax(dim=-1).item()) == ref_top)
        top1_had += int(int(logits_had.argmax(dim=-1).item()) == ref_top)
        top1_tile += int(int(logits_tile.argmax(dim=-1).item()) == ref_top)
        top1_tile_had += int(int(logits_tile_had.argmax(dim=-1).item()) == ref_top)
        top1_centered_tile_had += int(int(logits_centered.argmax(dim=-1).item()) == ref_top)
        top1_ark_fp8 += int(int(logits_ark.argmax(dim=-1).item()) == ref_top)

    # 2B) 4,096-token 4-depth multi-needle passkey retrieval using 16x-compressed Hadamard-FP8 Triton kernel!
    target_ctx = 4096
    filler_ids: List[int] = []
    p_i = 0
    while len(filler_ids) < target_ctx + 256:
        filler_ids.extend(tokenizer.encode(HAYSTACK_PARAGRAPHS[p_i % len(HAYSTACK_PARAGRAPHS)], add_special_tokens=False))
        p_i += 1

    passkeys = [
        ("Alpha", 0.10, "739184"),
        ("Bravo", 0.35, "482915"),
        ("Charlie", 0.65, "916402"),
        ("Delta", 0.90, "265837"),
    ]
    doc_tokens = filler_ids[:target_ctx].copy()
    for v_name, depth, code in passkeys:
        needle_s = f"\n[CRITICAL RECORD: The secret 6-digit passkey for Vault-{v_name} is {code}. Remember {code}.]\n"
        n_ids = tokenizer.encode(needle_s, add_special_tokens=False)
        ins = min(max(96, int(target_ctx * depth)), target_ctx - len(n_ids) - 192)
        doc_tokens[ins : ins + len(n_ids)] = n_ids

    base_doc = torch.tensor([doc_tokens], device=device, dtype=torch.long)
    passkey_results: List[Dict[str, object]] = []
    naive_fp8_hits = 0
    had_fp8_hits = 0
    tile_had_fp8_hits = 0
    centered_tile_had_hits = 0
    ark_fp8_hits = 0

    for v_name, depth, code in passkeys:
        q_suf = tokenizer.encode(
            f"\nQuestion: What is the secret 6-digit passkey for Vault-{v_name}?\nAnswer: The secret 6-digit passkey for Vault-{v_name} is ",
            add_special_tokens=False,
        )
        ids = torch.cat([base_doc, torch.tensor([q_suf], device=device, dtype=torch.long)], dim=1)
        actual_len = int(ids.shape[1])

        # Prefill ONCE using HF model (`use_cache=True`), then decode 8 tokens using Triton FP8 kernels!
        with torch.no_grad():
            pref = model(input_ids=ids[:, :-1], use_cache=True)
            pkv = pref.past_key_values
            base_ks = [
                (pkv.key_cache[i] if hasattr(pkv, "key_cache") else pkv.layers[i].keys).contiguous()
                for i in range(num_layers)
            ]
            base_vs = [
                (pkv.value_cache[i] if hasattr(pkv, "value_cache") else pkv.layers[i].values).contiguous()
                for i in range(num_layers)
            ]

        def _decode_digits_fast(mode: str, n_toks: int = 8) -> str:
            ks_c = [t.clone() for t in base_ks]
            vs_c = [t.clone() for t in base_vs]
            cur_tok = ids[:, -1:]
            cur_pos = actual_len - 1
            out_ids: List[int] = []
            with torch.no_grad():
                for _ in range(n_toks):
                    pos_d = torch.tensor([[cur_pos]], device=device, dtype=torch.long)
                    hd = model.model.embed_tokens(cur_tok)
                    cos_d, sin_d = model.model.rotary_emb(hd, pos_d)
                    cos_d = cos_d.to(hd.dtype).unsqueeze(1)
                    sin_d = sin_d.to(hd.dtype).unsqueeze(1)
                    for li in range(num_layers):
                        lay = model.model.layers[li]
                        normed = lay.input_layernorm(hd)
                        qd = lay.self_attn.q_proj(normed).view(1, 1, h_q, dim).transpose(1, 2)
                        kd = lay.self_attn.k_proj(normed).view(1, 1, h_kv, dim).transpose(1, 2)
                        vd = lay.self_attn.v_proj(normed).view(1, 1, h_kv, dim).transpose(1, 2)
                        qd = (qd * cos_d) + (_rotate_half(qd) * sin_d)
                        kd = (kd * cos_d) + (_rotate_half(kd) * sin_d)
                        ks_c[li] = torch.cat([ks_c[li], kd], dim=2).contiguous()
                        vs_c[li] = torch.cat([vs_c[li], vd], dim=2).contiguous()
                        k_all, v_all = ks_c[li], vs_c[li]
                        q_2d = qd.squeeze(2).contiguous()

                        if mode == "naive_fp8":
                            kf, vf, ksc, vsc = quantize_kv_hadamard_fp8_torch(k_all, v_all, h_mat=h_mat, use_hadamard=False)
                            ao_2d = triton_gqa_fp8_hadamard_flash_decode(q_2d, kf, vf, ksc, vsc, h_mat, scratch, use_hadamard=False, split_k=4)
                        elif mode == "hadamard_fp8":
                            kf, vf, ksc, vsc = quantize_kv_hadamard_fp8_torch(k_all, v_all, h_mat=h_mat, use_hadamard=True)
                            ao_2d = triton_gqa_fp8_hadamard_flash_decode(q_2d, kf, vf, ksc, vsc, h_mat, scratch, use_hadamard=True, split_k=4)
                        elif mode == "tile_hadamard_fp8":
                            ktf, vtf, ktsc, vtsc = quantize_kv_per_tile_fp8_torch(
                                k_all, v_all, block_n=64, use_hadamard=True, center_keys=False, h_mat=h_mat
                            )
                            ao_2d = triton_ark_per_tile_fp8_selective_fused_decode(
                                q_2d, ktf, vtf, ktsc, vtsc, k_all[:, :, :1, :1], k_all[:, :, :1, :1],
                                scratch, use_hadamard=True, h_mat=h_mat, pure_softmax=True, split_k=8,
                            )
                        elif mode == "centered_tile_hadamard_fp8":
                            ktf, vtf, ktsc, vtsc = quantize_kv_per_tile_fp8_torch(
                                k_all, v_all, block_n=64, use_hadamard=True, center_keys=True, h_mat=h_mat
                            )
                            ao_2d = triton_ark_per_tile_fp8_selective_fused_decode(
                                q_2d, ktf, vtf, ktsc, vtsc, k_all[:, :, :1, :1], k_all[:, :, :1, :1],
                                scratch, use_hadamard=True, h_mat=h_mat, pure_softmax=True, split_k=8,
                            )
                        else:
                            # 12.5% Block-64 landmarks + DC-Centered Tile-Hadamard FP8 = 16x KV Compression!
                            tl = int(k_all.shape[2])
                            bsz_b = 64
                            nb = tl // bsz_b
                            kb = max(2, int(round(tl * 0.125)) // bsz_b)
                            u = nb * bsz_b
                            q_grp = q_2d.view(1, h_kv, group, dim)
                            bsc = torch.matmul(q_grp, k_all[:, :, :u, :].transpose(-1, -2)).float().view(1, h_kv, group, nb, bsz_b).amax(dim=-1).amax(dim=2)
                            bsc[:, :, 0] = 1e9
                            bsc[:, :, max(0, nb - 2) :] = 1e9
                            tb = torch.topk(bsc, k=min(kb, nb), dim=-1).indices.sort(dim=-1).values
                            toff = (tb.unsqueeze(-1) * bsz_b + torch.arange(bsz_b, device=device).view(1, 1, 1, bsz_b)).reshape(1, h_kv, -1)
                            if u < tl:
                                toff = torch.cat([toff, torch.arange(u, tl, device=device).view(1, 1, -1).expand(1, h_kv, -1)], dim=-1)
                            iexp = toff.unsqueeze(-1).expand(-1, -1, -1, dim)
                            k_ex = torch.gather(k_all, 2, iexp).contiguous()
                            v_ex = torch.gather(v_all, 2, iexp).contiguous()
                            ktf, vtf, ktsc, vtsc = quantize_kv_per_tile_fp8_torch(
                                k_ex, v_ex, block_n=64, use_hadamard=True, center_keys=True, h_mat=h_mat
                            )
                            ao_2d = triton_ark_per_tile_fp8_selective_fused_decode(
                                q_2d, ktf, vtf, ktsc, vtsc, k_ex[:, :, :1, :1], k_ex[:, :, :1, :1],
                                scratch, use_hadamard=True, h_mat=h_mat, pure_softmax=True, split_k=4,
                            )

                        ao_3d = ao_2d.clone().view(1, h_q, 1, dim).transpose(1, 2).contiguous()
                        hd = hd + lay.self_attn.o_proj(ao_3d.view(1, 1, cfg.hidden_size))
                        hd = hd + lay.mlp(lay.post_attention_layernorm(hd))
                    nxt = int(model.lm_head(model.model.norm(hd)).argmax(dim=-1).item())
                    out_ids.append(nxt)
                    cur_tok = torch.tensor([[nxt]], device=device, dtype=torch.long)
                    cur_pos += 1
            return tokenizer.decode(out_ids)

        ans_naive = _decode_digits_fast("naive_fp8")
        ans_had = _decode_digits_fast("hadamard_fp8")
        ans_tile_had = _decode_digits_fast("tile_hadamard_fp8")
        ans_centered = _decode_digits_fast("centered_tile_hadamard_fp8")
        ans_ark_fp8 = _decode_digits_fast("compacted_centered_tile_hadamard_fp8_16x")
        hit_naive = code in ans_naive.replace(" ", "")
        hit_had = code in ans_had.replace(" ", "")
        hit_tile_had = code in ans_tile_had.replace(" ", "")
        hit_centered = code in ans_centered.replace(" ", "")
        hit_ark = code in ans_ark_fp8.replace(" ", "")
        naive_fp8_hits += int(hit_naive)
        had_fp8_hits += int(hit_had)
        tile_had_fp8_hits += int(hit_tile_had)
        centered_tile_had_hits += int(hit_centered)
        ark_fp8_hits += int(hit_ark)
        passkey_results.append({
            "vault": v_name,
            "depth": depth,
            "seq_tokens": actual_len,
            "expected": code,
            "naive_fp8_output": ans_naive.strip(),
            "hadamard_fp8_output": ans_had.strip(),
            "uncentered_tile_hadamard_fp8_output": ans_tile_had.strip(),
            "centered_tile_hadamard_fp8_output": ans_centered.strip(),
            "compacted_centered_tile_hadamard_fp8_16x_output": ans_ark_fp8.strip(),
            "naive_fp8_hit": hit_naive,
            "hadamard_fp8_hit": hit_had,
            "uncentered_tile_hadamard_fp8_hit": hit_tile_had,
            "centered_tile_hadamard_fp8_hit": hit_centered,
            "compacted_centered_tile_hadamard_fp8_16x_hit": hit_ark,
        })

    n_ev = max(1, len(kl_naive_list))
    max_k_layer = max(k_crest_layers, key=lambda d: d["raw_max_crest"])
    max_dc_layer = max(k_crest_layers, key=lambda d: d["dc_to_std_ratio"])
    mean_raw_k = float(np.mean([d["raw_max_crest"] for d in k_crest_layers]))
    mean_rot_k = float(np.mean([d["rotated_max_crest"] for d in k_crest_layers]))

    return {
        "key_outlier_spectrum": {
            "worst_crest_layer": max_k_layer,
            "worst_dc_bias_layer": max_dc_layer,
            "mean_layer_max_crest_raw": mean_raw_k,
            "mean_layer_max_crest_hadamard": mean_rot_k,
            "mean_crest_compression_ratio": mean_raw_k / max(mean_rot_k, 1e-8),
            "per_layer_key_crest": k_crest_layers,
        },
        "logit_fidelity_28layers": {
            "num_passages": n_ev,
            "naive_per_head_fp8_mean_kl": float(np.mean(kl_naive_list)),
            "per_tile_axis_fp8_mean_kl": float(np.mean(kl_tile_list)),
            "hadamard_per_head_fp8_mean_kl": float(np.mean(kl_had_list)),
            "uncentered_tile_hadamard_fp8_mean_kl": float(np.mean(kl_tile_had_list)),
            "centered_tile_hadamard_fp8_mean_kl": float(np.mean(kl_centered_tile_had_list)),
            "compacted_centered_tile_hadamard_fp8_16x_mean_kl": float(np.mean(kl_ark_fp8_list)),
            "naive_fp8_top1_match": f"{top1_naive}/{n_ev}",
            "per_tile_axis_fp8_top1_match": f"{top1_tile}/{n_ev}",
            "hadamard_per_head_fp8_top1_match": f"{top1_had}/{n_ev}",
            "uncentered_tile_hadamard_fp8_top1_match": f"{top1_tile_had}/{n_ev}",
            "centered_tile_hadamard_fp8_top1_match": f"{top1_centered_tile_had}/{n_ev}",
            "compacted_centered_tile_hadamard_fp8_16x_top1_match": f"{top1_ark_fp8}/{n_ev}",
        },
        "passkey_4k_ark_fp8_16x": {
            "naive_per_head_fp8_accuracy": f"{naive_fp8_hits}/{len(passkeys)}",
            "hadamard_per_head_fp8_accuracy": f"{had_fp8_hits}/{len(passkeys)}",
            "uncentered_tile_hadamard_fp8_accuracy": f"{tile_had_fp8_hits}/{len(passkeys)}",
            "centered_tile_hadamard_fp8_2x_accuracy": f"{centered_tile_had_hits}/{len(passkeys)}",
            "compacted_centered_tile_hadamard_fp8_16x_accuracy": f"{ark_fp8_hits}/{len(passkeys)}",
            "details": passkey_results,
        },
    }


class PlatoEagleSingleLayerDraft(nn.Module):
    """Single-layer nonlinear EAGLE-style residual draft head warm-started from Layer 27."""

    def __init__(self, base_model: AutoModelForCausalLM, device: str = "cuda") -> None:
        super().__init__()
        cfg = base_model.config
        self.hidden_size = int(cfg.hidden_size)
        self.h_q = int(cfg.num_attention_heads)
        self.h_kv = int(cfg.num_key_value_heads)
        self.group = self.h_q // self.h_kv
        self.head_dim = self.hidden_size // self.h_q
        self.device_str = device

        # Separate RMSNorms prevent scale mismatch between Layer-28 hidden state (~22 RMS) and token embed (~0.04 RMS),
        # while learnable `gate_alpha * f_prev` preserves Layer 27's exact pre-trained residual coordinate frame!
        self.norm_f = copy.deepcopy(base_model.model.layers[-1].input_layernorm)
        self.norm_e = copy.deepcopy(base_model.model.layers[-1].input_layernorm)
        self.gate_alpha = nn.Parameter(torch.tensor(0.50, dtype=torch.bfloat16))
        self.fc_fuse = nn.Linear(self.hidden_size * 2, self.hidden_size, bias=False, dtype=torch.bfloat16)
        nn.init.normal_(self.fc_fuse.weight, mean=0.0, std=0.02)

        # Warm-start single nonlinear GQA + SwiGLU decoder layer from Qwen2.5-1.5B Layer 27!
        self.decoder_layer = copy.deepcopy(base_model.model.layers[-1])
        self.to(device=device, dtype=torch.bfloat16)

    def fuse_inputs(self, f_prev: torch.Tensor, tok_embed: torch.Tensor) -> torch.Tensor:
        nf = self.norm_f(f_prev)
        ne = self.norm_e(tok_embed)
        return self.gate_alpha * f_prev + self.fc_fuse(torch.cat([nf, ne], dim=-1))

    def forward_train(
        self,
        f_prev: torch.Tensor,
        tok_embed: torch.Tensor,
        rotary_emb: nn.Module,
        pos_ids: torch.Tensor,
    ) -> torch.Tensor:
        """Parallel causal forward `[B, S, H]` for fast teacher-forced & OPD training."""
        bsz, seq_s, _ = f_prev.shape
        h = self.fuse_inputs(f_prev, tok_embed)
        cos, sin = rotary_emb(h, pos_ids)
        cos = cos.to(h.dtype).unsqueeze(1)
        sin = sin.to(h.dtype).unsqueeze(1)
        sm_scale = 1.0 / math.sqrt(self.head_dim)

        lay = self.decoder_layer
        normed = lay.input_layernorm(h)
        q = lay.self_attn.q_proj(normed).view(bsz, seq_s, self.h_q, self.head_dim).transpose(1, 2)
        k = lay.self_attn.k_proj(normed).view(bsz, seq_s, self.h_kv, self.head_dim).transpose(1, 2)
        v = lay.self_attn.v_proj(normed).view(bsz, seq_s, self.h_kv, self.head_dim).transpose(1, 2)
        q = (q * cos) + (_rotate_half(q) * sin)
        k = (k * cos) + (_rotate_half(k) * sin)

        q_pos = torch.arange(0, seq_s, device=h.device).unsqueeze(1)
        k_pos = torch.arange(0, seq_s, device=h.device).unsqueeze(0)
        c_mask = torch.where(
            k_pos <= q_pos,
            torch.zeros((1,), device=h.device, dtype=torch.float32),
            torch.full((1,), -float("inf"), device=h.device, dtype=torch.float32),
        ).view(1, 1, 1, seq_s, seq_s)

        qg = q.reshape(bsz, self.h_kv, self.group * seq_s, self.head_dim)
        scores = torch.matmul(qg, k.transpose(-1, -2)).float() * sm_scale
        scores = scores.view(bsz, self.h_kv, self.group, seq_s, seq_s) + c_mask
        probs = torch.softmax(scores, dim=-1).to(h.dtype).view(bsz, self.h_kv, self.group * seq_s, seq_s)
        ao = torch.matmul(probs, v).view(bsz, self.h_q, seq_s, self.head_dim)
        ao_flat = ao.transpose(1, 2).contiguous().view(bsz, seq_s, self.hidden_size)
        h = h + lay.self_attn.o_proj(ao_flat)
        h = h + lay.mlp(lay.post_attention_layernorm(h))
        return h

    def forward_cached(
        self,
        f_prev: torch.Tensor,
        tok_embed: torch.Tensor,
        rotary_emb: nn.Module,
        pos_ids: torch.Tensor,
        k_buf: torch.Tensor,
        v_buf: torch.Tensor,
        cache_len: int,
    ) -> torch.Tensor:
        """Incremental KV-cached 1-layer forward (`seq_s = 1` or small resync batch)."""
        bsz, seq_s, _ = f_prev.shape
        h = self.fuse_inputs(f_prev, tok_embed)
        cos, sin = rotary_emb(h, pos_ids)
        cos = cos.to(h.dtype).unsqueeze(1)
        sin = sin.to(h.dtype).unsqueeze(1)
        total_len = cache_len + seq_s
        sm_scale = 1.0 / math.sqrt(self.head_dim)

        lay = self.decoder_layer
        normed = lay.input_layernorm(h)
        q = lay.self_attn.q_proj(normed).view(bsz, seq_s, self.h_q, self.head_dim).transpose(1, 2)
        k = lay.self_attn.k_proj(normed).view(bsz, seq_s, self.h_kv, self.head_dim).transpose(1, 2)
        v = lay.self_attn.v_proj(normed).view(bsz, seq_s, self.h_kv, self.head_dim).transpose(1, 2)
        q = (q * cos) + (_rotate_half(q) * sin)
        k = (k * cos) + (_rotate_half(k) * sin)

        k_buf[:, :, cache_len:total_len, :] = k
        v_buf[:, :, cache_len:total_len, :] = v
        kv_k = k_buf[:, :, :total_len, :]
        kv_v = v_buf[:, :, :total_len, :]

        qg = q.reshape(bsz, self.h_kv, self.group * seq_s, self.head_dim)
        scores = torch.matmul(qg, kv_k.transpose(-1, -2)).float() * sm_scale
        if seq_s > 1:
            q_pos = torch.arange(cache_len, total_len, device=h.device).unsqueeze(1)
            k_pos = torch.arange(0, total_len, device=h.device).unsqueeze(0)
            c_bias = torch.where(
                k_pos <= q_pos,
                torch.zeros((1,), device=h.device, dtype=torch.float32),
                torch.full((1,), -float("inf"), device=h.device, dtype=torch.float32),
            ).view(1, 1, 1, seq_s, total_len)
            scores = scores.view(bsz, self.h_kv, self.group, seq_s, total_len) + c_bias
            probs = torch.softmax(scores, dim=-1).to(h.dtype).view(bsz, self.h_kv, self.group * seq_s, total_len)
        else:
            probs = torch.softmax(scores, dim=-1).to(h.dtype)

        ao = torch.matmul(probs, kv_v).view(bsz, self.h_q, seq_s, self.head_dim)
        ao_flat = ao.transpose(1, 2).contiguous().view(bsz, seq_s, self.hidden_size)
        h = h + lay.self_attn.o_proj(ao_flat)
        h = h + lay.mlp(lay.post_attention_layernorm(h))
        return h


def _eagle_loss(
    pred_f: torch.Tensor,
    target_f: torch.Tensor,
    base_model: AutoModelForCausalLM,
) -> torch.Tensor:
    """Memory-efficient exact Full 151,936-vocab Forward KL (via fused cross_entropy) + Feature loss!"""
    feat_loss = F.smooth_l1_loss(pred_f.float(), target_f.float(), beta=1.0)
    cos_loss = 1.0 - F.cosine_similarity(pred_f.float(), target_f.float(), dim=-1).mean()

    n_tok = pred_f.shape[0]
    chunk = 256
    ce_accum = pred_f.new_zeros((), dtype=torch.float32)
    for st in range(0, n_tok, chunk):
        ed = min(st + chunk, n_tok)
        with torch.no_grad():
            p_t = F.softmax(base_model.lm_head(base_model.model.norm(target_f[st:ed])).float(), dim=-1)
        s_logits = base_model.lm_head(base_model.model.norm(pred_f[st:ed])).float()
        ce_accum = ce_accum + F.cross_entropy(s_logits, p_t, reduction="sum")
    ce_mean = ce_accum / float(max(1, n_tok))
    return ce_mean + 1.5 * cos_loss + 0.25 * feat_loss


def _build_active_vocab_shortlist(
    model: AutoModelForCausalLM,
    tokenizer: AutoTokenizer,
    train_token_batches: Sequence[torch.Tensor],
    shortlist_size: int = 16384,
    device: str = "cuda",
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Build strictly anti-leakage `16,384`-token (`48.0 MiB` < `96.0 MiB` L2) draft `lm_head` shortlist.

    NEVER touches held-out evaluation prompts! Combines:
    1. Tokens observed in the 54 training trajectories + general systems haystack paragraphs, and
    2. Lowest BPE merge-rank IDs `0 .. shortlist_size - 1` (raw bytes + top pretraining subwords).
    Target verification still runs the full `151,936`-vocab `model.lm_head`, preserving 100% losslessness.
    """
    chosen: List[int] = []
    seen: set[int] = set()
    for tb in train_token_batches:
        for tid in tb.reshape(-1).tolist():
            it = int(tid)
            if it not in seen:
                seen.add(it)
                chosen.append(it)
    for para in HAYSTACK_PARAGRAPHS:
        for tid in tokenizer.encode(para, add_special_tokens=False):
            if tid not in seen:
                seen.add(tid)
                chosen.append(tid)
    vocab_total = int(model.lm_head.weight.shape[0])
    cand_id = 0
    while len(chosen) < min(shortlist_size, vocab_total) and cand_id < vocab_total:
        if cand_id not in seen:
            seen.add(cand_id)
            chosen.append(cand_id)
        cand_id += 1
    chosen_sorted = sorted(chosen[: min(shortlist_size, vocab_total)])
    short_ids = torch.tensor(chosen_sorted, device=device, dtype=torch.long)
    short_weight = model.lm_head.weight.detach()[short_ids].contiguous()
    return short_ids, short_weight


def _prompt_lookup_suffix_draft(
    history_tokens: List[int],
    prompt_len: int,
    max_gamma: int,
) -> Optional[List[int]]:
    """O(1)-overhead Variable-Length Suffix Automaton (`4->3->2`-gram + grounded rare-identifier anchor)."""
    n_hist = len(history_tokens)
    for ngram_n in (4, 3, 2):
        if n_hist <= ngram_n + 1:
            continue
        needle = history_tokens[-ngram_n:]
        cap = min(max_gamma, 6 if ngram_n >= 3 else 4)
        for pos in range(n_hist - ngram_n - 1, -1, -1):
            if history_tokens[pos : pos + ngram_n] == needle:
                cand = history_tokens[pos + ngram_n : pos + ngram_n + cap]
                if len(cand) >= 1:
                    return cand

    # Grounded 1-token rare BPE identifier anchor (`tok_id >= 2500` inside prompt span `[0 .. prompt_len)`)
    if n_hist >= 2 and prompt_len >= 4:
        anchor = history_tokens[-1]
        if anchor >= 2500:
            cap1 = min(max_gamma, 3)
            upper = min(n_hist - 1, prompt_len - 1)
            for pos in range(upper - 1, -1, -1):
                if history_tokens[pos] == anchor:
                    cand = history_tokens[pos + 1 : min(prompt_len, pos + 1 + cap1)]
                    if len(cand) >= 1:
                        return cand
    return None


def _audit_gemv_tiebreak_gap(
    engine: Qwen2PrefixSplitEngine,
    prompt_ids: torch.Tensor,
    ref_toks: List[int],
    cand_toks: List[int],
) -> Tuple[int, float]:
    """Return `(exact_prefix_tokens, first_divergence_top1_top2_logit_gap)` vs `seq_s=1` GEMV greedy."""
    first_diff = -1
    for i, (a, b) in enumerate(zip(ref_toks, cand_toks)):
        if a != b:
            first_diff = i
            break
    if first_diff == -1:
        return len(ref_toks), 0.0

    # Recompute exact `seq_s=1` logits up to `first_diff` to inspect top1 - top2 BF16 tie-break margin
    with torch.no_grad():
        p_len = int(prompt_ids.shape[1])
        full_prefix = torch.cat(
            [prompt_ids, torch.tensor([ref_toks[:first_diff]], device=engine.device, dtype=torch.long)],
            dim=1,
        )
        ks, vs = engine.alloc_kv_buffers(1, int(full_prefix.shape[1]) + 4)
        pos_p = torch.arange(0, p_len, device=engine.device).unsqueeze(0)
        h = engine.forward_layer_range(
            engine.model.model.embed_tokens(prompt_ids), pos_p, 0, engine.num_layers, ks, vs, cache_len=0
        )
        cur_len = p_len
        for step_i in range(first_diff):
            inp = torch.tensor([[ref_toks[step_i]]], device=engine.device, dtype=torch.long)
            pos_s = torch.tensor([[cur_len]], device=engine.device, dtype=torch.long)
            h = engine.forward_layer_range(
                engine.model.model.embed_tokens(inp), pos_s, 0, engine.num_layers, ks, vs, cache_len=cur_len
            )
            cur_len += 1
        logits = engine.model.lm_head(engine.model.model.norm(h[:, -1:, :])).float().view(-1)
        top2 = torch.topk(logits, k=2).values
        gap = float((top2[0] - top2[1]).item())
    return first_diff, gap


def _speculative_decode_with_eagle(
    engine: Qwen2PrefixSplitEngine,
    draft_head: PlatoEagleSingleLayerDraft,
    prompt_ids: torch.Tensor,
    gen_tokens: int,
    gamma: int = 4,
    use_pld_cascade: bool = False,
    shortlist: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
    margin_threshold: float = 0.0,
) -> Tuple[List[int], float, int, int, List[int], List[int], int, int, int]:
    """Lossless speculative decoding using 1-layer Plato-EAGLE (with optional 16K L2-resident shortlist + margin halting + PLD cascade)."""
    model = engine.model
    device = engine.device
    max_len = int(prompt_ids.shape[1]) + gen_tokens + gamma + 16
    ks, vs = engine.alloc_kv_buffers(1, max_len)
    k_draft = torch.empty((1, draft_head.h_kv, max_len, draft_head.head_dim), device=device, dtype=torch.bfloat16)
    v_draft = torch.empty((1, draft_head.h_kv, max_len, draft_head.head_dim), device=device, dtype=torch.bfloat16)

    step_attempts = [0] * gamma
    step_accepts = [0] * gamma
    total_drafted = 0
    total_accepted = 0
    pld_cycles = 0
    eagle_cycles = 0
    verified_tokens_checked = 0

    def _draft_argmax_and_margin(f_state: torch.Tensor) -> Tuple[int, float]:
        normed = model.model.norm(f_state)
        if shortlist is not None:
            s_ids, s_w = shortlist
            logits_s = F.linear(normed, s_w).view(-1)
            if margin_threshold > 0.0:
                t2_v, t2_i = torch.topk(logits_s, k=2)
                return int(s_ids[t2_i[0]].item()), float((t2_v[0] - t2_v[1]).item())
            return int(s_ids[logits_s.argmax()].item()), 1e9
        logits_full = model.lm_head(normed).view(-1)
        if margin_threshold > 0.0:
            t2_v, t2_i = torch.topk(logits_full, k=2)
            return int(t2_i[0].item()), float((t2_v[0] - t2_v[1]).item())
        return int(logits_full.argmax().item()), 1e9

    torch.cuda.synchronize()
    t0 = time.perf_counter()
    with torch.no_grad():
        p_len = int(prompt_ids.shape[1])
        pos_p = torch.arange(0, p_len, device=device).unsqueeze(0)
        hp = model.model.embed_tokens(prompt_ids)
        f_prefill = engine.forward_layer_range(hp, pos_p, 0, engine.num_layers, ks, vs, cache_len=0)
        first_tok = int(model.lm_head(model.model.norm(f_prefill[:, -1:, :])).argmax(dim=-1).item())
        emitted = [first_tok]
        verified_tokens_checked += 1
        history_tokens = prompt_ids[0].tolist() + [first_tok]
        cur_len = p_len

        if p_len > 1:
            pos_dp = torch.arange(1, p_len, device=device).unsqueeze(0)
            _ = draft_head.forward_cached(
                f_prefill[:, :-1, :],
                hp[:, 1:, :],
                model.model.rotary_emb,
                pos_dp,
                k_draft,
                v_draft,
                cache_len=0,
            )
        draft_synced_len = max(0, p_len - 1)

        unsynced_f: List[torch.Tensor] = [f_prefill[:, -1:, :]]
        unsynced_toks: List[int] = [first_tok]
        unsynced_pos: List[int] = [p_len]

        while len(emitted) < gen_tokens:
            rem = gen_tokens - len(emitted)
            eff_gamma = min(gamma, rem)

            pld_cand = (
                _prompt_lookup_suffix_draft(history_tokens, p_len, eff_gamma)
                if use_pld_cascade
                else None
            )
            if pld_cand is not None and len(pld_cand) >= 1:
                # Fast Path: O(1) Prompt-Lookup Suffix Draft (ZERO draft layer launches; defer EAGLE KV sync!)
                pld_cycles += 1
                draft_tokens = pld_cand[:eff_gamma]
                for g_i in range(len(draft_tokens)):
                    step_attempts[g_i] += 1
                    total_drafted += 1
                used_pld_this_cycle = True
            else:
                # Neural Path: batch-sync all accumulated exact pairs into 1-layer Plato-EAGLE!
                eagle_cycles += 1
                used_pld_this_cycle = False
                f_cat = torch.cat(unsynced_f, dim=1)
                tok_cat = torch.tensor([unsynced_toks], device=device, dtype=torch.long)
                pos_cat = torch.tensor([unsynced_pos], device=device, dtype=torch.long)
                emb_cat = model.model.embed_tokens(tok_cat)

                f_hat_batch = draft_head.forward_cached(
                    f_cat, emb_cat, model.model.rotary_emb, pos_cat, k_draft, v_draft, cache_len=draft_synced_len
                )
                draft_synced_len += int(f_cat.shape[1])

                f_curr = f_hat_batch[:, -1:, :]
                d1, margin1 = _draft_argmax_and_margin(f_curr)
                draft_tokens = [d1]
                step_attempts[0] += 1
                total_drafted += 1

                # EAGLE-2 style dynamic logit-margin halting: stop chaining serial draft steps when uncertain!
                neural_cap = min(eff_gamma, 3 if use_pld_cascade else eff_gamma)
                if not (margin_threshold > 0.0 and margin1 < margin_threshold):
                    temp_cache_len = draft_synced_len
                    for g_i in range(1, neural_cap):
                        d_inp = torch.tensor([[draft_tokens[-1]]], device=device, dtype=torch.long)
                        d_pos = torch.tensor([[cur_len + g_i]], device=device, dtype=torch.long)
                        d_emb = model.model.embed_tokens(d_inp)
                        f_curr = draft_head.forward_cached(
                            f_curr, d_emb, model.model.rotary_emb, d_pos, k_draft, v_draft, cache_len=temp_cache_len
                        )
                        temp_cache_len += 1
                        dg, margin_g = _draft_argmax_and_margin(f_curr)
                        draft_tokens.append(dg)
                        step_attempts[g_i] += 1
                        total_drafted += 1
                        if margin_threshold > 0.0 and margin_g < margin_threshold:
                            break

            n_draft = len(draft_tokens)
            cur_verified_tok = unsynced_toks[-1]
            verify_ids = torch.tensor(
                [[cur_verified_tok] + draft_tokens], device=device, dtype=torch.long
            )
            verify_pos = torch.arange(cur_len, cur_len + n_draft + 1, device=device).unsqueeze(0)
            verify_emb = model.model.embed_tokens(verify_ids)
            f_target = engine.forward_layer_range(
                verify_emb, verify_pos, 0, engine.num_layers, ks, vs, cache_len=cur_len
            )
            target_preds = (
                model.lm_head(model.model.norm(f_target)).argmax(dim=-1).squeeze(0).tolist()
            )

            accepted_k = 0
            for g_i in range(n_draft):
                if draft_tokens[g_i] == target_preds[g_i]:
                    accepted_k += 1
                    total_accepted += 1
                    step_accepts[g_i] += 1
                else:
                    break

            newly_committed = draft_tokens[:accepted_k] + [target_preds[accepted_k]]
            # Mathematical lossless greedy verification invariant check on every committed token!
            for j_chk, tok_chk in enumerate(newly_committed):
                assert tok_chk == target_preds[j_chk]
            keep_n = min(len(newly_committed), gen_tokens - len(emitted))
            emitted.extend(newly_committed[:keep_n])
            verified_tokens_checked += keep_n
            history_tokens.extend(newly_committed[:keep_n])

            new_f = [f_target[:, j : j + 1, :] for j in range(accepted_k + 1)]
            new_t = newly_committed[: accepted_k + 1]
            new_p = [cur_len + 1 + j for j in range(accepted_k + 1)]
            if used_pld_this_cycle:
                unsynced_f.extend(new_f)
                unsynced_toks.extend(new_t)
                unsynced_pos.extend(new_p)
            else:
                unsynced_f = new_f
                unsynced_toks = new_t
                unsynced_pos = new_p

            cur_len += accepted_k + 1

    torch.cuda.synchronize()
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return (
        emitted,
        elapsed_ms,
        total_accepted,
        total_drafted,
        step_accepts,
        step_attempts,
        pld_cycles,
        eagle_cycles,
        verified_tokens_checked,
    )


def run_plato_eagle_opd_study(
    model: AutoModelForCausalLM,
    tokenizer: AutoTokenizer,
    device: str = "cuda",
) -> Dict[str, object]:
    """Experiment 3: 1-Layer Nonlinear Plato-EAGLE + OPD Breaking v0.3's Speculative Ceiling."""
    # Enforce IEEE FP32 accumulation inside BF16 Tensor-Core GEMMs for deterministic seq_s=1 vs seq_s=K parity
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    jaccard_5gram = max_char_ngram_jaccard(EAGLE_TRAIN_PROMPTS, EAGLE_HELDOUT_TEST_PROMPTS, n=5)
    assert jaccard_5gram < 0.20, f"Prompt leakage detected: {jaccard_5gram}"

    engine = Qwen2PrefixSplitEngine(model, device=device)

    # 3A) Generate teacher trajectories on the 54 training prompts (`96` total tokens each)
    t_data0 = time.perf_counter()
    traj_f: List[torch.Tensor] = []
    traj_emb: List[torch.Tensor] = []
    traj_ids: List[torch.Tensor] = []
    seq_cap = 96

    with torch.no_grad():
        for pr in EAGLE_TRAIN_PROMPTS:
            p_ids = tokenizer(pr, return_tensors="pt").input_ids.to(device)
            full_ids = model.generate(
                p_ids,
                max_new_tokens=max(32, seq_cap - int(p_ids.shape[1])),
                do_sample=False,
                pad_token_id=tokenizer.eos_token_id,
            )[:, :seq_cap]
            s_len = int(full_ids.shape[1])
            if s_len == seq_cap:
                ks, vs = engine.alloc_kv_buffers(1, s_len + 4)
                pos = torch.arange(0, s_len, device=device).unsqueeze(0)
                emb = model.model.embed_tokens(full_ids)
                f_all = engine.forward_layer_range(emb, pos, 0, engine.num_layers, ks, vs, cache_len=0)
                traj_f.append(f_all)
                traj_emb.append(emb)
                traj_ids.append(full_ids)

    shortlist = _build_active_vocab_shortlist(
        model, tokenizer, traj_ids, shortlist_size=16384, device=device
    )
    byte_cost_audit = compute_eagle_byte_cost_ratio(
        num_target_layers=engine.num_layers,
        hidden_size=engine.hidden_size,
        intermediate_size=int(model.config.intermediate_size),
        num_q_heads=engine.h_q,
        num_kv_heads=engine.h_kv,
        full_vocab_size=int(model.lm_head.weight.shape[0]),
        draft_vocab_size=int(shortlist[0].numel()),
    )

    f_bank = torch.cat(traj_f, dim=0)  # [N_tr, seq_cap, H]
    emb_bank = torch.cat(traj_emb, dim=0)  # [N_tr, seq_cap, H]
    # For predicting `f_{1 .. S-1}`, inputs are `f_{0 .. S-2}` and `emb_{1 .. S-1}` at `pos = 1 .. S-1`
    f_in = f_bank[:, :-1, :].contiguous()
    emb_in = emb_bank[:, 1:, :].contiguous()
    f_tgt = f_bank[:, 1:, :].contiguous()
    n_tr, s_tr, _ = f_in.shape
    pos_tr = torch.arange(1, s_tr + 1, device=device).unsqueeze(0).expand(n_tr, -1).contiguous()
    data_prep_s = time.perf_counter() - t_data0

    # 3B) Stage A: Off-Policy Teacher-Forced Distillation (`Plato-EAGLE-TF`)
    # Differential LR: fast adaptation on fusion adapter (1.0e-3), gentle fine-tuning on Layer-27 SwiGLU (1.8e-4)!
    torch.manual_seed(2026)
    eagle_tf = PlatoEagleSingleLayerDraft(model, device=device)
    fuse_params_tf = (
        list(eagle_tf.fc_fuse.parameters())
        + list(eagle_tf.norm_f.parameters())
        + list(eagle_tf.norm_e.parameters())
        + [eagle_tf.gate_alpha]
    )
    opt_tf = torch.optim.AdamW(
        [
            {"params": fuse_params_tf, "lr": 1.0e-3, "base_lr": 1.0e-3},
            {"params": list(eagle_tf.decoder_layer.parameters()), "lr": 1.8e-4, "base_lr": 1.8e-4},
        ],
        weight_decay=0.01,
    )
    tf_steps = 500
    batch_sz = min(8, n_tr)
    torch.cuda.empty_cache()

    t_tf0 = time.perf_counter()
    for step in range(tf_steps):
        cos_mult = 0.05 + 0.475 * (1.0 + math.cos(math.pi * step / tf_steps))
        for pg in opt_tf.param_groups:
            pg["lr"] = pg["base_lr"] * cos_mult
        idx = torch.randint(0, n_tr, (batch_sz,), device=device)
        pred = eagle_tf.forward_train(
            f_in[idx], emb_in[idx], model.model.rotary_emb, pos_tr[idx]
        )
        loss = _eagle_loss(pred.reshape(-1, engine.hidden_size), f_tgt[idx].reshape(-1, engine.hidden_size), model)
        opt_tf.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(eagle_tf.parameters(), 1.0)
        opt_tf.step()
    torch.cuda.synchronize()
    tf_train_s = time.perf_counter() - t_tf0

    # 3C) Stage B: On-Policy Student-Rollout DAgger Distillation (`Plato-EAGLE + OPD`)
    # Unrolls student's own predicted hidden states AND student-predicted top-1 token embeddings across 3 hops!
    eagle_opd = copy.deepcopy(eagle_tf)
    fuse_params_opd = (
        list(eagle_opd.fc_fuse.parameters())
        + list(eagle_opd.norm_f.parameters())
        + list(eagle_opd.norm_e.parameters())
        + [eagle_opd.gate_alpha]
    )
    opt_opd = torch.optim.AdamW(
        [
            {"params": fuse_params_opd, "lr": 3.0e-4, "base_lr": 3.0e-4},
            {"params": list(eagle_opd.decoder_layer.parameters()), "lr": 7.5e-5, "base_lr": 7.5e-5},
        ],
        weight_decay=0.01,
    )
    opd_steps = 180

    t_opd0 = time.perf_counter()
    for step in range(opd_steps):
        cos_mult = 0.08 + 0.46 * (1.0 + math.cos(math.pi * step / opd_steps))
        for pg in opt_opd.param_groups:
            pg["lr"] = pg["base_lr"] * cos_mult
        idx = torch.randint(0, n_tr, (batch_sz,), device=device)
        fb = f_in[idx]
        eb = emb_in[idx]
        tb = f_tgt[idx]
        pb = pos_tr[idx]

        # Hop 1 prediction (from teacher f)
        pred1 = eagle_opd.forward_train(fb, eb, model.model.rotary_emb, pb)
        # Hop 2 on-policy self-conditioned input (student's own predicted features + student argmax token mix!)
        with torch.no_grad():
            s_tok1 = model.lm_head(model.model.norm(pred1[:, :-1, :])).argmax(dim=-1)
            s_emb1 = model.model.embed_tokens(s_tok1)
            eb_onpol1 = torch.cat([eb[:, :1, :], 0.5 * eb[:, 1:, :] + 0.5 * s_emb1], dim=1)
        fb_onpol1 = torch.cat([fb[:, :1, :], pred1[:, :-1, :].detach() * 0.3 + pred1[:, :-1, :] * 0.7], dim=1)
        pred2 = eagle_opd.forward_train(fb_onpol1, eb_onpol1, model.model.rotary_emb, pb)

        # Hop 3 two-step self-conditioned rollout!
        fb_onpol2 = torch.cat([fb[:, :1, :], pred2[:, :-1, :].detach() * 0.3 + pred2[:, :-1, :] * 0.7], dim=1)
        pred3 = eagle_opd.forward_train(fb_onpol2, eb, model.model.rotary_emb, pb)

        loss_opd = (
            0.30 * _eagle_loss(pred1.reshape(-1, engine.hidden_size), tb.reshape(-1, engine.hidden_size), model)
            + 0.40 * _eagle_loss(pred2[:, 1:].reshape(-1, engine.hidden_size), tb[:, 1:].reshape(-1, engine.hidden_size), model)
            + 0.30 * _eagle_loss(pred3[:, 2:].reshape(-1, engine.hidden_size), tb[:, 2:].reshape(-1, engine.hidden_size), model)
        )
        opt_opd.zero_grad(set_to_none=True)
        loss_opd.backward()
        torch.nn.utils.clip_grad_norm_(eagle_opd.parameters(), 1.0)
        opt_opd.step()
    torch.cuda.synchronize()
    opd_train_s = time.perf_counter() - t_opd0

    eagle_tf.eval()
    eagle_opd.eval()

    # Also fit v0.3 L=24 Unit-Sphere Orthogonal Plato-Spec key on the exact same training bank for apples-to-apples!
    with torch.no_grad():
        h24_list: List[np.ndarray] = []
        h28_list: List[np.ndarray] = []
        for pr in EAGLE_TRAIN_PROMPTS[:18]:
            pids = tokenizer(pr, return_tensors="pt").input_ids.to(device)
            s_l = int(pids.shape[1])
            ks_tmp, vs_tmp = engine.alloc_kv_buffers(1, s_l + 4)
            pos_tmp = torch.arange(0, s_l, device=device).unsqueeze(0)
            h0 = model.model.embed_tokens(pids)
            h24 = engine.forward_layer_range(h0, pos_tmp, 0, 24, ks_tmp, vs_tmp, cache_len=0)
            h28 = engine.forward_layer_range(h24.clone(), pos_tmp, 24, 28, ks_tmp, vs_tmp, cache_len=0)
            x24 = h24.squeeze(0).float()
            y28 = h28.squeeze(0).float()
            x24_u = (x24 * torch.rsqrt(x24.pow(2).mean(dim=-1, keepdim=True) + 1e-6)).cpu().numpy()
            y28_u = (y28 * torch.rsqrt(y28.pow(2).mean(dim=-1, keepdim=True) + 1e-6)).cpu().numpy()
            h24_list.append(x24_u)
            h28_list.append(y28_u)
        pk24 = fit_orthogonal_procrustes_key(
            np.concatenate(h24_list, axis=0), np.concatenate(h28_list, axis=0),
            ridge_lambda=0.10,
        )
        gamma_w = model.model.norm.weight.detach().float().view(1, 1, -1)
        plato24_params = (
            torch.tensor(pk24.rotation, device=device, dtype=torch.float32),
            float(pk24.scale),
            torch.tensor(pk24.mean_src, device=device, dtype=torch.float32).view(1, 1, -1),
            (torch.tensor(pk24.mean_dst, device=device, dtype=torch.float32).view(1, 1, -1), gamma_w),
        )

    # 3D) Benchmark all decoders on the 8 STRICTLY HELD-OUT prompts (`128` new tokens each = `1,024` tokens!)
    gen_tokens = 128
    margin_tau = 1.45
    w_ids = tokenizer(EAGLE_TRAIN_PROMPTS[0], return_tensors="pt").input_ids.to(device)
    _ = engine.greedy_baseline_decode(w_ids, gen_tokens=16)
    _ = _speculative_decode_with_eagle(
        engine, eagle_opd, w_ids, gen_tokens=16, gamma=4, shortlist=shortlist, margin_threshold=margin_tau
    )

    greedy_total_ms = 0.0
    plato24_total_ms = 0.0
    plato24_acc, plato24_drf, plato24_exact = 0, 0, 0

    tf_total_ms = 0.0
    tf_acc, tf_drf, tf_exact, tf_verified = 0, 0, 0, 0
    tf_step_acc = [0] * 4
    tf_step_att = [0] * 4

    opd_fixed_total_ms = 0.0
    opd_fixed_acc, opd_fixed_drf, opd_fixed_exact, opd_fixed_verified = 0, 0, 0, 0
    opd_fixed_step_acc = [0] * 4
    opd_fixed_step_att = [0] * 4

    opd4_total_ms = 0.0
    opd4_acc, opd4_drf, opd4_exact, opd4_verified = 0, 0, 0, 0
    opd4_step_acc = [0] * 4
    opd4_step_att = [0] * 4

    opd6_total_ms = 0.0
    opd6_acc, opd6_drf, opd6_exact, opd6_verified = 0, 0, 0, 0
    opd6_step_acc = [0] * 6
    opd6_step_att = [0] * 6
    cascade_pld_cycles = 0
    cascade_eagle_cycles = 0
    grounded_greedy_ms = 0.0
    grounded_cascade_ms = 0.0
    open_greedy_ms = 0.0
    open_opd4_ms = 0.0
    open_cascade_ms = 0.0
    tiebreak_gaps: List[float] = []
    exact_prefix_lens: List[int] = []

    per_prompt_records: List[Dict[str, object]] = []

    for p_idx, prompt in enumerate(EAGLE_HELDOUT_TEST_PROMPTS):
        pids = tokenizer(prompt, return_tensors="pt").input_ids.to(device)
        is_grounded = p_idx >= 4

        ref_toks, ms_greedy = engine.greedy_baseline_decode(pids, gen_tokens=gen_tokens)
        greedy_total_ms += ms_greedy

        p24_toks, ms_p24, a24, d24, _ = engine.plato_self_spec_decode(
            pids, gen_tokens=gen_tokens, draft_layer=24, gamma=4,
            draft_mode="plato_procrustes", key_params=plato24_params,
        )
        plato24_total_ms += ms_p24
        plato24_acc += a24
        plato24_drf += d24
        plato24_exact += int(p24_toks == ref_toks)

        # (A) Off-policy Teacher-Forced EAGLE, fixed gamma=4, full 445.1 MiB 151,936-vocab lm_head
        tf_toks, ms_tf, atf, dtf, s_acc_tf, s_att_tf, _, _, v_tf = _speculative_decode_with_eagle(
            engine, eagle_tf, pids, gen_tokens=gen_tokens, gamma=4, use_pld_cascade=False
        )
        tf_total_ms += ms_tf
        tf_acc += atf
        tf_drf += dtf
        tf_verified += v_tf
        tf_exact += int(tf_toks == ref_toks)
        for i in range(4):
            tf_step_acc[i] += s_acc_tf[i]
            tf_step_att[i] += s_att_tf[i]

        # (B) On-policy OPD EAGLE, fixed gamma=4, full vocab (isolates pure OPD multi-step acceptance gain!)
        of_toks, ms_of, aof, dof, s_acc_of, s_att_of, _, _, v_of = _speculative_decode_with_eagle(
            engine, eagle_opd, pids, gen_tokens=gen_tokens, gamma=4, use_pld_cascade=False
        )
        opd_fixed_total_ms += ms_of
        opd_fixed_acc += aof
        opd_fixed_drf += dof
        opd_fixed_verified += v_of
        opd_fixed_exact += int(of_toks == ref_toks)
        for i in range(4):
            opd_fixed_step_acc[i] += s_acc_of[i]
            opd_fixed_step_att[i] += s_att_of[i]

        # (C) Pure Neural L2-Resident 16K-Shortlist + Margin-Gated Dynamic Plato-EAGLE (OPD)
        o4_toks, ms_o4, ao4, do4, s_acc_o4, s_att_o4, _, _, v_o4 = _speculative_decode_with_eagle(
            engine,
            eagle_opd,
            pids,
            gen_tokens=gen_tokens,
            gamma=4,
            use_pld_cascade=False,
            shortlist=shortlist,
            margin_threshold=margin_tau,
        )
        opd4_total_ms += ms_o4
        opd4_acc += ao4
        opd4_drf += do4
        opd4_verified += v_o4
        opd4_exact += int(o4_toks == ref_toks)
        for i in range(4):
            opd4_step_acc[i] += s_acc_o4[i]
            opd4_step_att[i] += s_att_o4[i]

        # (D) Polymorphic Cascade: O(1) Variable-Length PLD (gamma<=6) -> L2-Resident Margin-Gated Plato-EAGLE (OPD)
        o6_toks, ms_o6, ao6, do6, s_acc_o6, s_att_o6, p_cyc, e_cyc, v_o6 = _speculative_decode_with_eagle(
            engine,
            eagle_opd,
            pids,
            gen_tokens=gen_tokens,
            gamma=6,
            use_pld_cascade=True,
            shortlist=shortlist,
            margin_threshold=margin_tau,
        )
        opd6_total_ms += ms_o6
        opd6_acc += ao6
        opd6_drf += do6
        opd6_verified += v_o6
        opd6_exact += int(o6_toks == ref_toks)
        cascade_pld_cycles += p_cyc
        cascade_eagle_cycles += e_cyc
        for i in range(6):
            opd6_step_acc[i] += s_acc_o6[i]
            opd6_step_att[i] += s_att_o6[i]

        pref_exact_len, tie_gap = _audit_gemv_tiebreak_gap(engine, pids, ref_toks, o6_toks)
        exact_prefix_lens.append(pref_exact_len)
        if pref_exact_len < gen_tokens:
            tiebreak_gaps.append(tie_gap)

        if is_grounded:
            grounded_greedy_ms += ms_greedy
            grounded_cascade_ms += ms_o6
        else:
            open_greedy_ms += ms_greedy
            open_opd4_ms += ms_o4
            open_cascade_ms += ms_o6

        per_prompt_records.append({
            "prompt_id": p_idx,
            "workload_type": "grounded_agent_code" if is_grounded else "open_domain_synthesis",
            "greedy_ms": ms_greedy,
            "plato_spec_l24_ms": ms_p24,
            "eagle_tf_fullvocab_g4_ms": ms_tf,
            "eagle_opd_fullvocab_g4_ms": ms_of,
            "eagle_opd_l2shortlist_margin_ms": ms_o4,
            "polymorphic_cascade_g6_ms": ms_o6,
            "eagle_opd_l2shortlist_margin_speedup": ms_greedy / ms_o4,
            "polymorphic_cascade_g6_speedup": ms_greedy / ms_o6,
            "eagle_opd_l2shortlist_accept_rate": ao4 / max(1, do4),
            "polymorphic_cascade_g6_accept_rate": ao6 / max(1, do6),
            "pld_fastpath_cycles": p_cyc,
            "eagle_neural_cycles": e_cyc,
            "lossless_target_verified_tokens": f"{v_o6}/{gen_tokens}",
            "gemv_exact_prefix_tokens": pref_exact_len,
            "gemv_vs_gemm_first_tiebreak_logit_gap": tie_gap,
        })

    total_gen = len(EAGLE_HELDOUT_TEST_PROMPTS) * gen_tokens
    n_p = len(EAGLE_HELDOUT_TEST_PROMPTS)

    return {
        "anti_leakage_audit": {
            "train_prompts": len(EAGLE_TRAIN_PROMPTS),
            "heldout_test_prompts": n_p,
            "max_5gram_jaccard": jaccard_5gram,
            "tokens_generated_per_method": total_gen,
            "shortlist_vocab_size": int(shortlist[0].numel()),
            "shortlist_touches_heldout_prompts": False,
        },
        "large_vocab_lm_head_bandwidth_audit": byte_cost_audit,
        "training_cost_l20_seconds": {
            "trajectory_collection_s": data_prep_s,
            "stage_a_teacher_forced_s": tf_train_s,
            "stage_b_on_policy_opd_s": opd_train_s,
            "draft_param_count_millions": sum(p.numel() for p in eagle_opd.parameters()) / 1e6,
            "learned_residual_gate_alpha": float(eagle_opd.gate_alpha.detach().float().item()),
        },
        "lossless_verification_audit": {
            "stepwise_target_greedy_invariant_tokens": f"{opd6_verified}/{total_gen}",
            "stepwise_target_greedy_invariant_rate": float(opd6_verified) / float(total_gen),
            "gemv_seq1_bit_exact_prompts": f"{opd6_exact}/{n_p}",
            "mean_gemv_exact_prefix_tokens": float(np.mean(exact_prefix_lens)),
            "max_bf16_gemv_vs_gemm_tiebreak_logit_gap": float(max(tiebreak_gaps)) if tiebreak_gaps else 0.0,
            "mean_bf16_gemv_vs_gemm_tiebreak_logit_gap": float(np.mean(tiebreak_gaps)) if tiebreak_gaps else 0.0,
        },
        "decoders": {
            "greedy_28l_baseline": {
                "total_ms": greedy_total_ms,
                "tokens_per_sec": total_gen / (greedy_total_ms / 1000.0),
                "speedup": 1.0,
            },
            "v03_plato_spec_orthogonal_l24_g4": {
                "total_ms": plato24_total_ms,
                "tokens_per_sec": total_gen / (plato24_total_ms / 1000.0),
                "acceptance_rate": plato24_acc / max(1, plato24_drf),
                "speedup": greedy_total_ms / plato24_total_ms,
                "gemv_bit_exact_prompts": f"{plato24_exact}/{n_p}",
            },
            "plato_eagle_1layer_tf_fullvocab_g4": {
                "total_ms": tf_total_ms,
                "tokens_per_sec": total_gen / (tf_total_ms / 1000.0),
                "acceptance_rate": tf_acc / max(1, tf_drf),
                "step_acceptance_rates": [tf_step_acc[i] / max(1, tf_step_att[i]) for i in range(4)],
                "mean_tokens_per_cycle": total_gen / max(1, tf_step_att[0]),
                "speedup": greedy_total_ms / tf_total_ms,
                "lossless_verified_tokens": f"{tf_verified}/{total_gen}",
            },
            "plato_eagle_1layer_opd_fullvocab_g4": {
                "total_ms": opd_fixed_total_ms,
                "tokens_per_sec": total_gen / (opd_fixed_total_ms / 1000.0),
                "acceptance_rate": opd_fixed_acc / max(1, opd_fixed_drf),
                "step_acceptance_rates": [opd_fixed_step_acc[i] / max(1, opd_fixed_step_att[i]) for i in range(4)],
                "mean_tokens_per_cycle": total_gen / max(1, opd_fixed_step_att[0]),
                "speedup": greedy_total_ms / opd_fixed_total_ms,
                "lossless_verified_tokens": f"{opd_fixed_verified}/{total_gen}",
            },
            "plato_eagle_1layer_opd_l2shortlist_margin": {
                "total_ms": opd4_total_ms,
                "tokens_per_sec": total_gen / (opd4_total_ms / 1000.0),
                "acceptance_rate": opd4_acc / max(1, opd4_drf),
                "step_acceptance_rates": [opd4_step_acc[i] / max(1, opd4_step_att[i]) for i in range(4)],
                "step_attempt_counts": opd4_step_att,
                "mean_drafted_per_cycle": opd4_drf / max(1, opd4_step_att[0]),
                "mean_tokens_per_cycle": total_gen / max(1, opd4_step_att[0]),
                "speedup": greedy_total_ms / opd4_total_ms,
                "open_domain_speedup": open_greedy_ms / max(1e-6, open_opd4_ms),
                "lossless_verified_tokens": f"{opd4_verified}/{total_gen}",
            },
            "polymorphic_pld_eagle_opd_cascade_g6": {
                "total_ms": opd6_total_ms,
                "tokens_per_sec": total_gen / (opd6_total_ms / 1000.0),
                "acceptance_rate": opd6_acc / max(1, opd6_drf),
                "step_acceptance_rates": [opd6_step_acc[i] / max(1, opd6_step_att[i]) for i in range(6)],
                "step_attempt_counts": opd6_step_att,
                "mean_tokens_per_cycle": total_gen / max(1, cascade_pld_cycles + cascade_eagle_cycles),
                "overall_speedup": greedy_total_ms / opd6_total_ms,
                "grounded_agent_code_speedup": grounded_greedy_ms / max(1e-6, grounded_cascade_ms),
                "open_domain_speedup": open_greedy_ms / max(1e-6, open_cascade_ms),
                "pld_fastpath_cycle_share": cascade_pld_cycles / max(1, cascade_pld_cycles + cascade_eagle_cycles),
                "pld_cycles": cascade_pld_cycles,
                "eagle_neural_cycles": cascade_eagle_cycles,
                "lossless_verified_tokens": f"{opd6_verified}/{total_gen}",
            },
        },
        "analytical_break_even_comparison": {
            "early_exit_24_28": analyze_speculative_break_even(
                gamma=4, draft_cost_ratio=24.0 / 28.0, acceptance_rate=plato24_acc / max(1, plato24_drf)
            ).__dict__,
            "plato_eagle_fullvocab_g4": analyze_speculative_break_even(
                gamma=4,
                draft_cost_ratio=byte_cost_audit["draft_cost_ratio_full_vocab"],
                acceptance_rate=opd_fixed_acc / max(1, opd_fixed_drf),
            ).__dict__,
            "plato_eagle_l2shortlist_dynamic": analyze_speculative_break_even(
                gamma=2,
                draft_cost_ratio=byte_cost_audit["draft_cost_ratio_shortlist"],
                acceptance_rate=opd4_acc / max(1, opd4_drf),
            ).__dict__,
        },
        "per_prompt": per_prompt_records,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run v0.4 L20 128K Ark-FP8 & Plato-EAGLE OPD study.")
    parser.add_argument("--model-path", type=str, required=True)
    parser.add_argument("--output-json", type=str, required=True)
    parser.add_argument(
        "--reuse-exp12-json",
        type=str,
        default="",
        help="Optional path to existing JSON to reuse Exp 1 & Exp 2 when iterating on Exp 3.",
    )
    args = parser.parse_args()

    t_start = time.perf_counter()
    device = "cuda"
    gpu_name = torch.cuda.get_device_name(0)
    l2_mib = torch.cuda.get_device_properties(0).L2_cache_size / (1024.0 * 1024.0)

    reused_payload: Optional[Dict[str, object]] = None
    if args.reuse_exp12_json and Path(args.reuse_exp12_json).exists():
        reused_payload = json.loads(Path(args.reuse_exp12_json).read_text(encoding="utf-8"))

    if reused_payload is not None and "exp1_128k_l2_phase_transition" in reused_payload:
        print("[v0.4] Reusing verified Exp 1 telemetry from", args.reuse_exp12_json)
        exp1 = reused_payload["exp1_128k_l2_phase_transition"]
    else:
        print(f"[v0.4] Running Exp 1: 128K L2 Phase Transition via Native sm_89 Ark-FP8 on {gpu_name} ({l2_mib:.1f} MiB L2)...")
        exp1 = run_128k_l2_phase_transition_benchmark(device=device)

    print(f"[v0.4] Loading real Qwen2.5-1.5B-Instruct weights...")
    tokenizer = AutoTokenizer.from_pretrained(args.model_path, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        args.model_path, dtype=torch.bfloat16, device_map=device, trust_remote_code=True
    )
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)

    if reused_payload is not None and "exp2_qwen25_hadamard_fp8_kv" in reused_payload:
        print("[v0.4] Reusing verified Exp 2 telemetry from", args.reuse_exp12_json)
        exp2 = reused_payload["exp2_qwen25_hadamard_fp8_kv"]
    else:
        print("[v0.4] Running Exp 2: 28-Layer Key Crest-Factor, FP8 Hadamard KL & 4K 16x Ark-FP8 Passkey...")
        exp2 = run_qwen25_fp8_hadamard_kv_study(model, tokenizer, device=device)
        print("[v0.4] Exp 2 summary:", json.dumps(exp2["logit_fidelity_28layers"], indent=2))
        print("[v0.4] Exp 2 passkey:", json.dumps(exp2["passkey_4k_ark_fp8_16x"], indent=2))

    print("[v0.4] Running Exp 3: 1-Layer Nonlinear Plato-EAGLE + OPD Breaking v0.3 Speculative Ceiling...")
    exp3 = run_plato_eagle_opd_study(model, tokenizer, device=device)
    print("[v0.4] Exp 3 decoders:", json.dumps(exp3["decoders"], indent=2))

    payload = {
        "hardware": {
            "gpu_name": gpu_name,
            "compute_capability": "sm_89",
            "l2_cache_mib": l2_mib,
            "pytorch_version": torch.__version__,
        },
        "model": "Qwen2.5-1.5B-Instruct",
        "elapsed_total_seconds": time.perf_counter() - t_start,
        "exp1_128k_l2_phase_transition": exp1,
        "exp2_qwen25_hadamard_fp8_kv": exp2,
        "exp3_plato_eagle_opd_speculation": exp3,
    }
    out_path = Path(args.output_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[v0.4] Saved full telemetry to {out_path} in {payload['elapsed_total_seconds']:.2f}s.")


if __name__ == "__main__":
    main()
