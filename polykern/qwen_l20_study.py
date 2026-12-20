"""Real `Qwen2.5-1.5B-Instruct` + NVIDIA L20 (`sm_89`) PLASD experimental suite.

Executes three real-weights + real-silicon experiments without any gradient training:
1. **28-Layer `Plato's Key` Geometric Audit & Cross-Depth Factual State Transplant**:
   - Measures 2-layer lookahead query cosine alignment & top-block overlap across all
     layers `l = 2..27` of `Qwen2.5-1.5B-Instruct` (Raw `h_{l-2}` vs Rank-256 Plato's Key
     vs Full Rank-1536 Orthogonal Procrustes Key, plus `l-4 -> l-2 -> l` chaining).
   - Evaluates cross-depth factual entity transplant (`Layer 9 -> Layer 19`, e.g. swapping
     donor country representation into `"The capital city of Germany is"`): compares raw
     unaligned hidden-state transplant vs closed-form Orthogonal Procrustes transplant
     fitted strictly on unrelated general prose.
2. **8,192-Token Multi-Depth Needle-in-a-Haystack Passkey Retrieval & Held-Out PPL**:
   - Compares Full Dense (100% KV), StreamingLLM Sink+Window (12.5% KV), Naive Unaligned
     2-Layer Lookahead (12.5% KV), PLASD Procrustes 2-Layer Lookahead + Triton 3.6
     Compacted Kernel (12.5% KV), and Oracle Same-Layer MSA2 Block-Max (12.5% KV) across
     5 needle depths (`10%, 30%, 50%, 70%, 90%`) and held-out long-context perplexity.
3. **Real Dual-Stream Pinned-Host PCIe Gen4 H2D DMA + 28-Layer Compute Overlap on L20**:
   - Measures synchronous pinned-host KV gather/DMA stall vs 2-layer Procrustes-Lookahead
     asynchronous `prefetch_stream` DMA overlapped behind `Qwen2.5-1.5B` layer compute.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import time
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from polykern.plasd import (
    analyze_dual_stream_lookahead_timeline,
    average_row_cosine,
    chain_procrustes_keys,
    fit_orthogonal_procrustes_key,
     ProcrustesKey,
)
from polykern.triton_kernels import (
    DecodeScratchBuffers,
    triton_gqa_tensorcore_flash_decode,
)


CALIBRATION_ESSAYS = [
    (
        "Modern GPU memory hierarchies balance high-bandwidth off-chip DRAM against fast on-chip "
        "SRAM caches and warp register files. When arithmetic units scale faster than pin bandwidth, "
        "kernel fusion and data layout compaction determine real wall-clock throughput. "
    ) * 14,
    (
        "Distributed consensus algorithms distinguish safety invariants from liveness guarantees. "
        "Idempotent state machines paired with monotonic fencing tokens prevent split-brain writes "
        "even when asynchronous network links drop acknowledgments or reorder packets. "
    ) * 14,
    (
        "Thermodynamic integration and symplectic Verlet integrators conserve phase-space volume "
        "across long Hamiltonian trajectories, avoiding secular energy drift in molecular dynamics "
        "and accelerated momentum optimization landscapes. "
    ) * 14,
]

TEST_ESSAY = (
    "Compiler intermediate representations trade high-level algebraic structure against low-level "
    "hardware specificity. Static ahead-of-time schedules struggle when online request distributions "
    "shift between short interactive bursts and multi-turn long-context reasoning traces. "
    "Continual specialization resolves this tension by hot-swapping verified kernels in-process. "
) * 18

HAYSTACK_PARAGRAPHS = [
    "In computer architecture, cache associativity reduces conflict misses while maintaining bounded tag lookup latency. ",
    "Numerical linear algebra relies on orthogonal transformations because unitary matrices preserve Euclidean norms and condition numbers. ",
    "Packet-switched fabrics employ credit-based flow control and virtual output queues to eliminate head-of-line blocking under bursty loads. ",
    "Operating system schedulers separate admission control from time-slice preemption so memory working sets do not thrash swap devices. ",
    "Information theory bounds lossless compression via Shannon entropy while rate-distortion theory characterizes optimal lossy quantization. ",
    "Database storage engines combine write-ahead redo logs with immutable LSM-tree compaction or B-link page latching for crash recovery. ",
]


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    d2 = x.shape[-1] // 2
    return torch.cat((-x[..., d2:], x[..., :d2]), dim=-1)


class Qwen2ExactLayerRunner:
    """Bit-faithful explicit layer-by-layer runner for Qwen2.5 models with RoPE & Triton hooks."""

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
        self.rope_theta = float(getattr(self.cfg, "rope_theta", 1000000.0))

        inv_freq = 1.0 / (
            self.rope_theta
            ** (torch.arange(0, self.head_dim, 2, device=device, dtype=torch.float32) / self.head_dim)
        )
        self.inv_freq = inv_freq
        self.scratch = DecodeScratchBuffers(
            max_bh=16 * self.h_q,
            max_split_k=32,
            head_dim=self.head_dim,
            device=device,
            out_dtype=torch.bfloat16,
        )

    def rope_cos_sin(self, positions: torch.Tensor, dtype: torch.dtype) -> Tuple[torch.Tensor, torch.Tensor]:
        # Use model's native rotary_emb when present for bit-exact HF parity
        if hasattr(self.model, "model") and hasattr(self.model.model, "rotary_emb"):
            dummy = torch.empty((positions.shape[0], positions.shape[1], self.head_dim), device=self.device, dtype=dtype)
            res = self.model.model.rotary_emb(dummy, positions)
            if isinstance(res, tuple) and len(res) == 2 and res[0].shape[-1] == self.head_dim:
                c, s = res
                if c.ndim == 3:
                    return c.to(dtype).unsqueeze(1), s.to(dtype).unsqueeze(1)
        freqs = torch.einsum("bs,d->bsd", positions.float(), self.inv_freq)
        emb = torch.cat((freqs, freqs), dim=-1)  # [B, S, D]
        return emb.cos().to(dtype).unsqueeze(1), emb.sin().to(dtype).unsqueeze(1)

    def project_qkv_single_step(
        self,
        layer_idx: int,
        h_step: torch.Tensor,
        pos_id: int,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Project single token `h_step [B, 1, H]` -> RoPE'd `q [B, H_q, D]`, `k, v [B, H_kv, 1, D]`."""
        layer = self.model.model.layers[layer_idx]
        bsz = h_step.shape[0]
        normed = layer.input_layernorm(h_step)
        q = layer.self_attn.q_proj(normed).view(bsz, 1, self.h_q, self.head_dim).transpose(1, 2)
        k = layer.self_attn.k_proj(normed).view(bsz, 1, self.h_kv, self.head_dim).transpose(1, 2)
        v = layer.self_attn.v_proj(normed).view(bsz, 1, self.h_kv, self.head_dim).transpose(1, 2)

        pos = torch.full((bsz, 1), pos_id, device=self.device, dtype=torch.long)
        cos, sin = self.rope_cos_sin(pos, q.dtype)  # [B, 1, 1, D]
        q_rope = (q * cos) + (_rotate_half(q) * sin)
        k_rope = (k * cos) + (_rotate_half(k) * sin)
        return q_rope.squeeze(2).contiguous(), k_rope.contiguous(), v.contiguous()

    def project_query_only(self, layer_idx: int, h_vec: torch.Tensor, pos_id: int) -> torch.Tensor:
        """Project candidate hidden vector `[B, 1, H]` into Layer `layer_idx`'s RoPE'd Q `[B, H_q, D]`."""
        layer = self.model.model.layers[layer_idx]
        bsz = h_vec.shape[0]
        normed = layer.input_layernorm(h_vec)
        q = layer.self_attn.q_proj(normed).view(bsz, 1, self.h_q, self.head_dim).transpose(1, 2)
        pos = torch.full((bsz, 1), pos_id, device=self.device, dtype=torch.long)
        cos, sin = self.rope_cos_sin(pos, q.dtype)
        q_rope = (q * cos) + (_rotate_half(q) * sin)
        return q_rope.squeeze(2).contiguous()

    def build_prefill_kv_cache(
        self,
        input_ids: torch.Tensor,
    ) -> Tuple[List[torch.Tensor], List[torch.Tensor], torch.Tensor]:
        """Run exact HF prefill (`use_cache=True`) and extract `[B, H_kv, L, D]` KV tensors + last hidden."""
        with torch.no_grad():
            out = self.model(
                input_ids=input_ids,
                use_cache=True,
                output_hidden_states=False,
            )
        pkv = out.past_key_values
        k_list: List[torch.Tensor] = []
        v_list: List[torch.Tensor] = []
        # Support both DynamicCache (`key_cache` / `layers`) and legacy tuple `(k, v)`
        if hasattr(pkv, "key_cache") and hasattr(pkv, "value_cache"):
            for l_idx in range(self.num_layers):
                k_list.append(pkv.key_cache[l_idx].contiguous())
                v_list.append(pkv.value_cache[l_idx].contiguous())
        elif hasattr(pkv, "layers"):
            for l_idx in range(self.num_layers):
                k_list.append(pkv.layers[l_idx].keys.contiguous())
                v_list.append(pkv.layers[l_idx].values.contiguous())
        else:
            for l_idx in range(self.num_layers):
                k_list.append(pkv[l_idx][0].contiguous())
                v_list.append(pkv[l_idx][1].contiguous())
        return k_list, v_list, out.logits[:, -1, :].float()

    @staticmethod
    def select_blocks_gpu(
        q_rope: torch.Tensor,
        k_cache: torch.Tensor,
        block_size: int,
        top_blocks: int,
        sink_blocks: int = 1,
        window_blocks: int = 3,
    ) -> torch.Tensor:
        """MSA2 Shared-KV block scorer on GPU: returns `[B, H_kv, K_eff]` sorted block indices."""
        bsz, h_q, dim = q_rope.shape
        _, h_kv, seq_len, _ = k_cache.shape
        group = h_q // h_kv
        num_blocks = seq_len // block_size
        k_eff = min(max(1, top_blocks), num_blocks)
        if k_eff >= num_blocks:
            base = torch.arange(num_blocks, device=q_rope.device, dtype=torch.long)
            return base.view(1, 1, num_blocks).expand(bsz, h_kv, num_blocks).contiguous()

        usable_len = num_blocks * block_size
        k_blk = k_cache[:, :, :usable_len, :].view(bsz, h_kv, num_blocks, block_size, dim)
        qg = q_rope.view(bsz, h_kv, group, dim)
        # Fast BF16 Tensor-Core block scoring: [B, H_kv, G, D] x [B, H_kv, D, NB*BS]
        k_flat = k_blk.reshape(bsz, h_kv, usable_len, dim)
        scores = torch.matmul(qg, k_flat.transpose(-1, -2)).float() / math.sqrt(dim)
        blk_scores = scores.view(bsz, h_kv, group, num_blocks, block_size).amax(dim=-1).amax(dim=2)

        blk_scores[:, :, : min(sink_blocks, num_blocks)] = 1e9
        if window_blocks > 0:
            blk_scores[:, :, max(0, num_blocks - window_blocks) :] = 1e9

        _, top_idx = torch.topk(blk_scores, k=k_eff, dim=-1)
        top_sorted, _ = torch.sort(top_idx, dim=-1)
        return top_sorted

    def decode_one_token_custom(
        self,
        token_id: torch.Tensor,
        pos_id: int,
        k_caches: List[torch.Tensor],
        v_caches: List[torch.Tensor],
        policy: str = "full_dense",
        block_size: int = 64,
        top_blocks: int = 16,
        procrustes_gpu: Optional[Dict[int, Tuple[torch.Tensor, float, torch.Tensor, torch.Tensor]]] = None,
    ) -> Tuple[torch.Tensor, Dict[int, torch.Tensor]]:
        """Run 1 decode step through all 28 Qwen2.5 layers using our Triton 3.6 kernel!"""
        bsz = token_id.shape[0]
        with torch.no_grad():
            h = self.model.model.embed_tokens(token_id)  # [B, 1, H]
            prefetched_blocks: Dict[int, torch.Tensor] = {}
            selected_record: Dict[int, torch.Tensor] = {}

            for l_idx in range(self.num_layers):
                # 1) Lookahead trigger at start of layer `l_idx` for target `l_target = l_idx + 2`
                l_target = l_idx + 2
                if policy in ("plasd_procrustes_la2", "naive_unaligned_la2") and l_target < self.num_layers:
                    if policy == "plasd_procrustes_la2" and procrustes_gpu and l_target in procrustes_gpu:
                        rot, scale, mu_s, mu_d = procrustes_gpu[l_target]
                        h_pred = ((h.float() - mu_s) @ rot) * scale + mu_d
                        h_for_q = h_pred.to(h.dtype)
                    else:
                        h_for_q = h
                    q_pred = self.project_query_only(l_target, h_for_q, pos_id)
                    prefetched_blocks[l_target] = self.select_blocks_gpu(
                        q_pred, k_caches[l_target], block_size=block_size, top_blocks=top_blocks
                    )

                # 2) Exact QKV projection + append new token to KV cache for layer `l_idx`
                q_rope, k_new, v_new = self.project_qkv_single_step(l_idx, h, pos_id)
                k_full = torch.cat([k_caches[l_idx], k_new], dim=2)
                v_full = torch.cat([v_caches[l_idx], v_new], dim=2)
                k_caches[l_idx] = k_full
                v_caches[l_idx] = v_full

                seq_total = k_full.shape[2]
                num_full_blocks = (seq_total - 1) // block_size

                if policy == "full_dense" or num_full_blocks <= top_blocks:
                    k_act, v_act = k_full, v_full
                else:
                    if policy == "streaming_sink_window":
                        sink_n = 1
                        win_n = top_blocks - sink_n
                        idx_1d = torch.cat(
                            [
                                torch.arange(0, sink_n, device=self.device),
                                torch.arange(num_full_blocks - win_n, num_full_blocks, device=self.device),
                            ]
                        )
                        blk_idx = idx_1d.view(1, 1, -1).expand(bsz, self.h_kv, -1)
                    elif policy == "msa2_oracle_same_layer":
                        blk_idx = self.select_blocks_gpu(
                            q_rope,
                            k_full[:, :, : num_full_blocks * block_size, :],
                            block_size=block_size,
                            top_blocks=top_blocks,
                        )
                    else:
                        # Layers 0 & 1 bootstrap synchronously; layers 2..27 use 2-layer lookahead!
                        if l_idx in prefetched_blocks:
                            blk_idx = prefetched_blocks[l_idx]
                        else:
                            blk_idx = self.select_blocks_gpu(
                                q_rope,
                                k_full[:, :, : num_full_blocks * block_size, :],
                                block_size=block_size,
                                top_blocks=top_blocks,
                            )

                    selected_record[l_idx] = blk_idx
                    # Gather compacted blocks + always include trailing partial/current tail tokens!
                    k_blks = k_full[:, :, : num_full_blocks * block_size, :].view(
                        bsz, self.h_kv, num_full_blocks, block_size, self.head_dim
                    )
                    v_blks = v_full[:, :, : num_full_blocks * block_size, :].view(
                        bsz, self.h_kv, num_full_blocks, block_size, self.head_dim
                    )
                    g_idx = blk_idx.unsqueeze(-1).unsqueeze(-1).expand(
                        bsz, self.h_kv, blk_idx.shape[2], block_size, self.head_dim
                    )
                    k_sel = torch.gather(k_blks, 2, g_idx).reshape(bsz, self.h_kv, -1, self.head_dim)
                    v_sel = torch.gather(v_blks, 2, g_idx).reshape(bsz, self.h_kv, -1, self.head_dim)
                    tail_start = num_full_blocks * block_size
                    k_act = torch.cat([k_sel, k_full[:, :, tail_start:, :]], dim=2).contiguous()
                    v_act = torch.cat([v_sel, v_full[:, :, tail_start:, :]], dim=2).contiguous()

                # 3) Execute real Triton 3.6 GQA Tensor-Core FlashDecoding kernel on `sm_89`!
                split_k = 4 if k_act.shape[2] <= 2048 else 8
                attn_out = triton_gqa_tensorcore_flash_decode(
                    q_rope, k_act, v_act, self.scratch, block_n=64, split_k=split_k
                )
                layer = self.model.model.layers[l_idx]
                attn_proj = layer.self_attn.o_proj(attn_out.reshape(bsz, 1, self.hidden_size))
                h = h + attn_proj
                h = h + layer.mlp(layer.post_attention_layernorm(h))

            logits = self.model.lm_head(self.model.model.norm(h))[:, -1, :].float()
            return logits, selected_record


def run_qwen25_plasd_study(model_path: Path, output_path: Path) -> Dict[str, object]:
    t_start = time.perf_counter()
    tokenizer = AutoTokenizer.from_pretrained(str(model_path), trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        str(model_path),
        torch_dtype=torch.bfloat16,
        device_map="cuda",
        trust_remote_code=True,
    )
    model.eval()
    runner = Qwen2ExactLayerRunner(model, device="cuda")

    # Sanity Gate: verify our explicit Triton-backed 28-layer runner matches native HF logits!
    verify_ids = tokenizer("The quick brown fox jumps over the lazy", return_tensors="pt").input_ids.to("cuda")
    with torch.no_grad():
        hf_full_logits = model(verify_ids).logits[:, -1, :].float()
    kc, vc, _ = runner.build_prefill_kv_cache(verify_ids[:, :-1])
    triton_step_logits, _ = runner.decode_one_token_custom(
        verify_ids[:, -1:], pos_id=int(verify_ids.shape[1] - 1), k_caches=kc, v_caches=vc, policy="full_dense"
    )
    runner_max_logit_diff = float((hf_full_logits - triton_step_logits).abs().max().item())
    runner_top1_exact = bool(int(hf_full_logits.argmax().item()) == int(triton_step_logits.argmax().item()))
    if not runner_top1_exact:
        raise RuntimeError(f"LayerRunner top-1 mismatch! max_diff={runner_max_logit_diff}")

    # -----------------------------------------------------------------------
    # Experiment 1A: 28-Layer Plato's Key Lookahead Alignment & Chaining
    # -----------------------------------------------------------------------
    cal_states_per_layer: List[List[np.ndarray]] = [[] for _ in range(runner.num_layers)]
    with torch.no_grad():
        for essay in CALIBRATION_ESSAYS:
            ids = tokenizer(essay, return_tensors="pt", truncation=True, max_length=320).input_ids.to("cuda")
            out = model(ids, output_hidden_states=True, use_cache=False)
            # out.hidden_states[l] is input to layer `l` (0..27)
            for l_idx in range(runner.num_layers):
                cal_states_per_layer[l_idx].append(out.hidden_states[l_idx][0].float().cpu().numpy())

    cal_mat = [np.concatenate(chunks, axis=0) for chunks in cal_states_per_layer]

    with torch.no_grad():
        test_ids = tokenizer(TEST_ESSAY, return_tensors="pt", truncation=True, max_length=384).input_ids.to("cuda")
        test_out = model(test_ids, output_hidden_states=True, use_cache=False)
        test_mat = [test_out.hidden_states[l_idx][0].float().cpu().numpy() for l_idx in range(runner.num_layers)]

    procrustes_keys_la2: Dict[int, ProcrustesKey] = {}
    procrustes_gpu_la2: Dict[int, Tuple[torch.Tensor, float, torch.Tensor, torch.Tensor]] = {}
    layer_alignment_curve: List[Dict[str, object]] = []

    for l_dst in range(2, runner.num_layers):
        l_src = l_dst - 2
        key_unreg = fit_orthogonal_procrustes_key(cal_mat[l_src], cal_mat[l_dst], rank=None, ridge_lambda=0.0)
        key_ridge = fit_orthogonal_procrustes_key(cal_mat[l_src], cal_mat[l_dst], rank=None, ridge_lambda=0.20)
        key_r256 = fit_orthogonal_procrustes_key(cal_mat[l_src], cal_mat[l_dst], rank=256, ridge_lambda=0.0)
        procrustes_keys_la2[l_dst] = key_ridge
        procrustes_gpu_la2[l_dst] = (
            torch.from_numpy(key_ridge.rotation).to(device="cuda", dtype=torch.float32),
            float(key_ridge.scale),
            torch.from_numpy(key_ridge.mean_src).to(device="cuda", dtype=torch.float32),
            torch.from_numpy(key_ridge.mean_dst).to(device="cuda", dtype=torch.float32),
        )

        x_t = test_mat[l_src]
        y_t = test_mat[l_dst]
        y_hat_unreg = key_unreg.transform(x_t)
        y_hat_ridge = key_ridge.transform(x_t)
        y_hat_r256 = key_r256.transform(x_t)

        # Also measure true Query-projection cosine (`RMSNorm_l(h) @ W_Q^(l)`)!
        with torch.no_grad():
            layer_mod = model.model.layers[l_dst]
            yt_gpu = torch.from_numpy(y_t).to(device="cuda", dtype=torch.bfloat16)
            xt_gpu = torch.from_numpy(x_t).to(device="cuda", dtype=torch.bfloat16)
            yunreg_gpu = torch.from_numpy(y_hat_unreg).to(device="cuda", dtype=torch.bfloat16)
            yridge_gpu = torch.from_numpy(y_hat_ridge).to(device="cuda", dtype=torch.bfloat16)
            yr256_gpu = torch.from_numpy(y_hat_r256).to(device="cuda", dtype=torch.bfloat16)

            q_true = layer_mod.self_attn.q_proj(layer_mod.input_layernorm(yt_gpu)).float().cpu().numpy()
            q_raw = layer_mod.self_attn.q_proj(layer_mod.input_layernorm(xt_gpu)).float().cpu().numpy()
            q_unreg = layer_mod.self_attn.q_proj(layer_mod.input_layernorm(yunreg_gpu)).float().cpu().numpy()
            q_ridge = layer_mod.self_attn.q_proj(layer_mod.input_layernorm(yridge_gpu)).float().cpu().numpy()
            q_r256 = layer_mod.self_attn.q_proj(layer_mod.input_layernorm(yr256_gpu)).float().cpu().numpy()

        layer_alignment_curve.append(
            {
                "src_layer": l_src,
                "dst_layer": l_dst,
                "scale": round(key_ridge.scale, 4),
                "raw_hidden_cos": round(average_row_cosine(x_t, y_t), 4),
                "plato_unreg_hidden_cos": round(average_row_cosine(y_hat_unreg, y_t), 4),
                "plato_r256_hidden_cos": round(average_row_cosine(y_hat_r256, y_t), 4),
                "plato_ridge_hidden_cos": round(average_row_cosine(y_hat_ridge, y_t), 4),
                "raw_qproj_cos": round(average_row_cosine(q_raw, q_true), 4),
                "plato_unreg_qproj_cos": round(average_row_cosine(q_unreg, q_true), 4),
                "plato_r256_qproj_cos": round(average_row_cosine(q_r256, q_true), 4),
                "plato_ridge_qproj_cos": round(average_row_cosine(q_ridge, q_true), 4),
            }
        )

    # Test transitive chaining across a large 8-layer jump: Layer 8 -> Layer 14 -> Layer 20 vs direct 8 -> 20
    key_8_14 = fit_orthogonal_procrustes_key(cal_mat[8], cal_mat[14])
    key_14_20 = fit_orthogonal_procrustes_key(cal_mat[14], cal_mat[20])
    key_8_20_direct = fit_orthogonal_procrustes_key(cal_mat[8], cal_mat[20])
    cos_8_20_raw = average_row_cosine(test_mat[8], test_mat[20])
    cos_8_20_direct = average_row_cosine(key_8_20_direct.transform(test_mat[8]), test_mat[20])
    cos_8_20_chained = average_row_cosine(
        chain_procrustes_keys(key_8_14, key_14_20).transform(test_mat[8]), test_mat[20]
    )

    # -----------------------------------------------------------------------
    # Experiment 1B: Cross-Depth Factual Entity Hidden-State Transplant (Plato's Key)
    # -----------------------------------------------------------------------
    # Transplant subject hidden state from Donor Layer `l_donor=6` into Recipient Layer `l_recip=18`!
    # At a 12-layer depth gap, raw hidden states differ in norm & rotation; Plato's Key fitted ONLY
    # on general prose essays (0 capital prompts!) aligns `Layer 6 -> Layer 18`.
    l_donor, l_recip = 6, 18
    key_6_18_unreg = fit_orthogonal_procrustes_key(cal_mat[l_donor], cal_mat[l_recip], ridge_lambda=0.0)
    key_6_18_ridge = fit_orthogonal_procrustes_key(cal_mat[l_donor], cal_mat[l_recip], ridge_lambda=0.25)
    rot_6_18_unreg = torch.from_numpy(key_6_18_unreg.rotation).to("cuda", torch.float32)
    rot_6_18_ridge = torch.from_numpy(key_6_18_ridge.rotation).to("cuda", torch.float32)
    mu6 = torch.from_numpy(key_6_18_ridge.mean_src).to("cuda", torch.float32)
    mu18 = torch.from_numpy(key_6_18_ridge.mean_dst).to("cuda", torch.float32)
    sc_6_18_unreg = float(key_6_18_unreg.scale)
    sc_6_18_ridge = float(key_6_18_ridge.scale)

    factual_pairs = [
        ("France", "Paris"),
        ("Japan", "Tokyo"),
        ("Italy", "Rome"),
        ("Spain", "Madrid"),
        ("China", "Beijing"),
        ("Egypt", "Cairo"),
        ("Russia", "Moscow"),
        ("Thailand", "Bangkok"),
        ("England", "London"),
        ("Greece", "Athens"),
    ]
    recip_prompt = "Fact: The capital city of Germany is"
    recip_ids = tokenizer(recip_prompt, return_tensors="pt").input_ids.to("cuda")
    # Locate token index of " Germany" (the token right before " is")
    germany_pos = int(recip_ids.shape[1] - 2)

    def run_partial_from_layer(h_init: torch.Tensor, start_layer: int) -> str:
        bsz_p, seq_p, _ = h_init.shape
        pos_ids = torch.arange(seq_p, device="cuda").unsqueeze(0)
        # Causal mask for prefill length seq_p
        causal = torch.triu(
            torch.full((seq_p, seq_p), -float("inf"), device="cuda", dtype=torch.float32), diagonal=1
        )
        h_cur = h_init
        with torch.no_grad():
            cos_p, sin_p = runner.rope_cos_sin(pos_ids, h_cur.dtype)
            for li in range(start_layer, runner.num_layers):
                lay = model.model.layers[li]
                normed = lay.input_layernorm(h_cur)
                qp = lay.self_attn.q_proj(normed).view(bsz_p, seq_p, runner.h_q, runner.head_dim).transpose(1, 2)
                kp = lay.self_attn.k_proj(normed).view(bsz_p, seq_p, runner.h_kv, runner.head_dim).transpose(1, 2)
                vp = lay.self_attn.v_proj(normed).view(bsz_p, seq_p, runner.h_kv, runner.head_dim).transpose(1, 2)
                qp = (qp * cos_p) + (_rotate_half(qp) * sin_p)
                kp = (kp * cos_p) + (_rotate_half(kp) * sin_p)
                kp_rep = kp.repeat_interleave(runner.group, dim=1)
                vp_rep = vp.repeat_interleave(runner.group, dim=1)
                sc = torch.matmul(qp.float(), kp_rep.float().transpose(-1, -2)) / math.sqrt(runner.head_dim)
                sc = sc + causal.view(1, 1, seq_p, seq_p)
                pr = torch.softmax(sc, dim=-1).to(h_cur.dtype)
                ao = torch.matmul(pr, vp_rep).transpose(1, 2).contiguous().view(bsz_p, seq_p, runner.hidden_size)
                h_cur = h_cur + lay.self_attn.o_proj(ao)
                h_cur = h_cur + lay.mlp(lay.post_attention_layernorm(h_cur))
            logits_last = model.lm_head(model.model.norm(h_cur))[0, -1]
            top_toks = torch.topk(logits_last, k=3).indices.tolist()
            return tokenizer.decode([top_toks[0]]).strip()

    with torch.no_grad():
        recip_out = model(recip_ids, output_hidden_states=True, use_cache=False)
        recip_h18_base = recip_out.hidden_states[l_recip].clone()
        baseline_pred = run_partial_from_layer(recip_h18_base, l_recip)

    raw_swap_hits = 0
    plato_unreg_hits = 0
    plato_ridge_hits = 0
    same_layer_hits = 0
    transplant_cases: List[Dict[str, object]] = []

    for country, expected_cap in factual_pairs:
        donor_prompt = f"Fact: The capital city of {country} is"
        d_ids = tokenizer(donor_prompt, return_tensors="pt").input_ids.to("cuda")
        c_pos = int(d_ids.shape[1] - 2)
        with torch.no_grad():
            d_out = model(d_ids, output_hidden_states=True, use_cache=False)
            d_vec_l6 = d_out.hidden_states[l_donor][0, c_pos : c_pos + 1, :]
            d_vec_l18 = d_out.hidden_states[l_recip][0, c_pos : c_pos + 1, :]

            # 1) Same-layer oracle swap (L18 -> L18)
            h_same = recip_h18_base.clone()
            h_same[0, germany_pos : germany_pos + 1, :] = d_vec_l18
            pred_same = run_partial_from_layer(h_same, l_recip)

            # 2) Raw cross-depth unaligned swap (L6 -> L18)
            h_raw = recip_h18_base.clone()
            h_raw[0, germany_pos : germany_pos + 1, :] = d_vec_l6
            pred_raw = run_partial_from_layer(h_raw, l_recip)

            # 3) Unregularized Plato's Key (N_eff << d nullspace scrambling hazard!)
            d_unreg = (((d_vec_l6.float() - mu6) @ rot_6_18_unreg) * sc_6_18_unreg + mu18).to(recip_h18_base.dtype)
            h_unreg = recip_h18_base.clone()
            h_unreg[0, germany_pos : germany_pos + 1, :] = d_unreg
            pred_unreg = run_partial_from_layer(h_unreg, l_recip)

            # 4) Identity-Gauge Ridge Plato's Key (R in O(d), pins nullspace to residual identity!)
            d_ridge = (((d_vec_l6.float() - mu6) @ rot_6_18_ridge) * sc_6_18_ridge + mu18).to(recip_h18_base.dtype)
            h_ridge = recip_h18_base.clone()
            h_ridge[0, germany_pos : germany_pos + 1, :] = d_ridge
            pred_ridge = run_partial_from_layer(h_ridge, l_recip)

        ok_same = expected_cap.lower().startswith(pred_same.lower()[:3]) and len(pred_same) >= 2
        ok_raw = expected_cap.lower().startswith(pred_raw.lower()[:3]) and len(pred_raw) >= 2
        ok_unreg = expected_cap.lower().startswith(pred_unreg.lower()[:3]) and len(pred_unreg) >= 2
        ok_ridge = expected_cap.lower().startswith(pred_ridge.lower()[:3]) and len(pred_ridge) >= 2
        same_layer_hits += int(ok_same)
        raw_swap_hits += int(ok_raw)
        plato_unreg_hits += int(ok_unreg)
        plato_ridge_hits += int(ok_ridge)
        transplant_cases.append(
            {
                "donor_country": country,
                "expected_capital": expected_cap,
                "same_layer_l18_pred": pred_same,
                "raw_cross_l6_to_l18_pred": pred_raw,
                "plato_unreg_l6_to_l18_pred": pred_unreg,
                "plato_ridge_l6_to_l18_pred": pred_ridge,
                "plato_ridge_hit": ok_ridge,
            }
        )

    # -----------------------------------------------------------------------
    # Experiment 2: 8,192-Token Multi-Depth Passkey Retrieval & Held-Out PPL
    # -----------------------------------------------------------------------
    target_ctx_tokens = 8192
    block_size = 64
    top_blocks = 16  # 16 * 64 = 1,024 tokens = 12.5% active KV budget!

    filler_ids: List[int] = []
    idx_p = 0
    while len(filler_ids) < target_ctx_tokens + 512:
        chunk = tokenizer.encode(HAYSTACK_PARAGRAPHS[idx_p % len(HAYSTACK_PARAGRAPHS)], add_special_tokens=False)
        filler_ids.extend(chunk)
        idx_p += 1

    vault_specs = [
        ("Alpha", 0.10, "739184"),
        ("Bravo", 0.30, "482915"),
        ("Charlie", 0.50, "916427"),
        ("Delta", 0.70, "358209"),
        ("Echo", 0.90, "624731"),
    ]

    # Insert all 5 vault needles at 10%, 30%, 50%, 70%, 90% of an 8,192-token document!
    doc_tokens = filler_ids[:target_ctx_tokens].copy()
    for v_name, depth_frac, code in vault_specs:
        needle_str = f"\n[CRITICAL RECORD: The secret 6-digit passkey for Vault-{v_name} is {code}. Remember {code}.]\n"
        n_ids = tokenizer.encode(needle_str, add_special_tokens=False)
        ins_pos = min(max(96, int(target_ctx_tokens * depth_frac)), target_ctx_tokens - len(n_ids) - 256)
        doc_tokens[ins_pos : ins_pos + len(n_ids)] = n_ids

    base_doc_tensor = torch.tensor([doc_tokens], device="cuda", dtype=torch.long)

    policies = [
        "full_dense",
        "streaming_sink_window",
        "naive_unaligned_la2",
        "plasd_procrustes_la2",
        "msa2_oracle_same_layer",
    ]
    passkey_results: Dict[str, Dict[str, object]] = {
        p: {"hits": 0, "total": len(vault_specs), "details": [], "block_overlap_vs_oracle": []}
        for p in policies
    }

    for v_name, depth_frac, expected_code in vault_specs:
        q_suffix = tokenizer.encode(
            f"\nQuestion: What is the secret 6-digit passkey for Vault-{v_name}?\nAnswer: The secret 6-digit passkey for Vault-{v_name} is ",
            add_special_tokens=False,
        )
        full_prompt_ids = torch.cat(
            [base_doc_tensor, torch.tensor([q_suffix], device="cuda", dtype=torch.long)], dim=1
        )
        k_pref, v_pref, first_logits = runner.build_prefill_kv_cache(full_prompt_ids[:, :-1])

        oracle_blocks_first_step: Dict[int, set] = {}

        # Run oracle first so we can measure exact top-block hit overlap for LA2 policies!
        ordered_policies = [
            "full_dense",
            "msa2_oracle_same_layer",
            "streaming_sink_window",
            "naive_unaligned_la2",
            "plasd_procrustes_la2",
        ]
        for pol in ordered_policies:
            kc = [t.clone() for t in k_pref]
            vc = [t.clone() for t in v_pref]
            cur_tok = full_prompt_ids[:, -1:]
            cur_pos = int(full_prompt_ids.shape[1] - 1)
            gen_ids: List[int] = []

            for step_i in range(8):
                logits_step, sel_rec = runner.decode_one_token_custom(
                    cur_tok,
                    pos_id=cur_pos,
                    k_caches=kc,
                    v_caches=vc,
                    policy=pol,
                    block_size=block_size,
                    top_blocks=top_blocks,
                    procrustes_gpu=procrustes_gpu_la2,
                )
                if step_i == 0:
                    if pol == "msa2_oracle_same_layer":
                        for lk, b_t in sel_rec.items():
                            oracle_blocks_first_step[lk] = set(b_t[0, 0].tolist()) | set(b_t[0, 1].tolist())
                    elif pol in ("naive_unaligned_la2", "plasd_procrustes_la2") and oracle_blocks_first_step:
                        overlaps = []
                        for lk, b_t in sel_rec.items():
                            if lk >= 2 and lk in oracle_blocks_first_step:
                                cand_set = set(b_t[0, 0].tolist()) | set(b_t[0, 1].tolist())
                                ref_set = oracle_blocks_first_step[lk]
                                overlaps.append(len(cand_set & ref_set) / max(1, len(ref_set)))
                        if overlaps:
                            passkey_results[pol]["block_overlap_vs_oracle"].append(float(np.mean(overlaps)))

                next_id = int(logits_step.argmax(dim=-1).item())
                gen_ids.append(next_id)
                cur_tok = torch.tensor([[next_id]], device="cuda", dtype=torch.long)
                cur_pos += 1

            gen_text = tokenizer.decode(gen_ids).strip()
            hit = expected_code in gen_text.replace(" ", "")
            passkey_results[pol]["hits"] += int(hit)
            passkey_results[pol]["details"].append(
                {"vault": v_name, "depth": depth_frac, "expected": expected_code, "generated": gen_text, "hit": hit}
            )
        del k_pref, v_pref
        torch.cuda.empty_cache()

    # Teacher-forced long-context Perplexity & Logit KL over 64 continuation tokens at L ~ 8,192
    eval_tail_tokens = tokenizer.encode(TEST_ESSAY, add_special_tokens=False)[:65]
    ppl_prefix = torch.tensor([filler_ids[:8128]], device="cuda", dtype=torch.long)
    k_ppl_base, v_ppl_base, _ = runner.build_prefill_kv_cache(ppl_prefix)

    dense_logprobs_ref: List[torch.Tensor] = []
    ppl_summary: Dict[str, Dict[str, float]] = {}

    for pol in ["full_dense", "streaming_sink_window", "naive_unaligned_la2", "plasd_procrustes_la2", "msa2_oracle_same_layer"]:
        kc = [t.clone() for t in k_ppl_base]
        vc = [t.clone() for t in v_ppl_base]
        nll_sum = 0.0
        kl_sum = 0.0
        n_eval = len(eval_tail_tokens) - 1
        base_pos = int(ppl_prefix.shape[1])

        for idx_t in range(n_eval):
            inp_tok = torch.tensor([[eval_tail_tokens[idx_t]]], device="cuda", dtype=torch.long)
            tgt_id = eval_tail_tokens[idx_t + 1]
            logits_s, _ = runner.decode_one_token_custom(
                inp_tok,
                pos_id=base_pos + idx_t,
                k_caches=kc,
                v_caches=vc,
                policy=pol,
                block_size=block_size,
                top_blocks=top_blocks,
                procrustes_gpu=procrustes_gpu_la2,
            )
            log_p = torch.log_softmax(logits_s[0], dim=-1)
            nll_sum += float(-log_p[tgt_id].item())
            if pol == "full_dense":
                dense_logprobs_ref.append(log_p.detach())
            else:
                p_ref = dense_logprobs_ref[idx_t].exp()
                kl_step = float(torch.sum(p_ref * (dense_logprobs_ref[idx_t] - log_p)).item())
                kl_sum += max(0.0, kl_step)

        ppl_summary[pol] = {
            "perplexity": round(math.exp(nll_sum / n_eval), 4),
            "mean_logit_kl_vs_dense": round(kl_sum / n_eval, 5),
        }
    del k_ppl_base, v_ppl_base
    torch.cuda.empty_cache()

    # -----------------------------------------------------------------------
    # Experiment 3: Real Dual-Stream Pinned-Host PCIe Gen4 H2D DMA + 28-Layer Compute Overlap
    # -----------------------------------------------------------------------
    # Benchmark real 28-layer Qwen2.5-1.5B decode with 64K offloaded KV (12.5% = 8,192 tokens
    # selected per layer across B=4, H_kv=2, D=128 -> 16 MiB K + 16 MiB V = 32 MiB H2D DMA / layer?
    # Note: for B=4, H_kv=2, M=8192, D=128, BF16: 4 * 2 * 8192 * 128 * 2 * 2B = 32 MiB/layer;
    # for B=1, M=8192 (64K context single-agent!), 1 * 2 * 8192 * 128 * 2 * 2B = 8.0 MiB/layer!)
    pcie_benchmarks: List[Dict[str, object]] = []
    for b_bench, l_bench in [(1, 32768), (1, 65536), (2, 65536)]:
        m_bench = l_bench // 8  # 12.5% compacted active KV tokens
        # Pinned CPU Host staging buffers (3 rotating slots for double/triple-buffered lookahead!)
        host_k_slots = [
            torch.randn((b_bench, runner.h_kv, m_bench, runner.head_dim), dtype=torch.bfloat16, pin_memory=True)
            for _ in range(3)
        ]
        host_v_slots = [
            torch.randn((b_bench, runner.h_kv, m_bench, runner.head_dim), dtype=torch.bfloat16, pin_memory=True)
            for _ in range(3)
        ]
        gpu_k_slots = [
            torch.empty((b_bench, runner.h_kv, m_bench, runner.head_dim), device="cuda", dtype=torch.bfloat16)
            for _ in range(3)
        ]
        gpu_v_slots = [
            torch.empty((b_bench, runner.h_kv, m_bench, runner.head_dim), device="cuda", dtype=torch.bfloat16)
            for _ in range(3)
        ]
        h_bench = torch.randn((b_bench, 1, runner.hidden_size), device="cuda", dtype=torch.bfloat16)

        prefetch_stream = torch.cuda.Stream()
        compute_stream = torch.cuda.current_stream()
        dma_events = [torch.cuda.Event() for _ in range(runner.num_layers)]
        slot_free_events = [torch.cuda.Event() for _ in range(3)]

        def run_gpu_resident_28layers() -> torch.Tensor:
            hc = h_bench
            for li in range(runner.num_layers):
                qr, _, _ = runner.project_qkv_single_step(li, hc, l_bench)
                ao = triton_gqa_tensorcore_flash_decode(
                    qr, gpu_k_slots[li % 3], gpu_v_slots[li % 3], runner.scratch, block_n=64, split_k=8
                )
                lay = model.model.layers[li]
                hc = hc + lay.self_attn.o_proj(ao.reshape(b_bench, 1, runner.hidden_size))
                hc = hc + lay.mlp(lay.post_attention_layernorm(hc))
            return hc

        def run_sync_pcie_offload_28layers() -> torch.Tensor:
            hc = h_bench
            for li in range(runner.num_layers):
                slot = li % 3
                qr, _, _ = runner.project_qkv_single_step(li, hc, l_bench)
                # Synchronous same-stream H2D DMA after layer `li` scores its blocks!
                gpu_k_slots[slot].copy_(host_k_slots[slot], non_blocking=False)
                gpu_v_slots[slot].copy_(host_v_slots[slot], non_blocking=False)
                ao = triton_gqa_tensorcore_flash_decode(
                    qr, gpu_k_slots[slot], gpu_v_slots[slot], runner.scratch, block_n=64, split_k=8
                )
                lay = model.model.layers[li]
                hc = hc + lay.self_attn.o_proj(ao.reshape(b_bench, 1, runner.hidden_size))
                hc = hc + lay.mlp(lay.post_attention_layernorm(hc))
            return hc

        def run_plasd_async_dual_stream_28layers() -> torch.Tensor:
            hc = h_bench
            # Bootstrap layers 0 and 1 on prefetch_stream
            with torch.cuda.stream(prefetch_stream):
                for lb in (0, 1):
                    gpu_k_slots[lb].copy_(host_k_slots[lb], non_blocking=True)
                    gpu_v_slots[lb].copy_(host_v_slots[lb], non_blocking=True)
                    dma_events[lb].record(prefetch_stream)

            for li in range(runner.num_layers):
                slot = li % 3
                # Trigger 2-layer lookahead Procrustes rotation + async H2D DMA for `li + 2`!
                target = li + 2
                if target < runner.num_layers:
                    t_slot = target % 3
                    rot, sc_v, ms, md = procrustes_gpu_la2[target]
                    _ = ((hc.float() - ms) @ rot) * sc_v + md
                    with torch.cuda.stream(prefetch_stream):
                        if target >= 3:
                            prefetch_stream.wait_event(slot_free_events[t_slot])
                        gpu_k_slots[t_slot].copy_(host_k_slots[t_slot], non_blocking=True)
                        gpu_v_slots[t_slot].copy_(host_v_slots[t_slot], non_blocking=True)
                        dma_events[target].record(prefetch_stream)

                qr, _, _ = runner.project_qkv_single_step(li, hc, l_bench)
                compute_stream.wait_event(dma_events[li])
                ao = triton_gqa_tensorcore_flash_decode(
                    qr, gpu_k_slots[slot], gpu_v_slots[slot], runner.scratch, block_n=64, split_k=8
                )
                slot_free_events[slot].record(compute_stream)
                lay = model.model.layers[li]
                hc = hc + lay.self_attn.o_proj(ao.reshape(b_bench, 1, runner.hidden_size))
                hc = hc + lay.mlp(lay.post_attention_layernorm(hc))
            return hc

        def bench_ms(fn, warmup: int = 3, iters: int = 10) -> float:
            with torch.no_grad():
                for _ in range(warmup):
                    fn()
                torch.cuda.synchronize()
                evs_s = [torch.cuda.Event(enable_timing=True) for _ in range(iters)]
                evs_e = [torch.cuda.Event(enable_timing=True) for _ in range(iters)]
                for i in range(iters):
                    evs_s[i].record()
                    fn()
                    evs_e[i].record()
                torch.cuda.synchronize()
                vals = sorted(s.elapsed_time(e) for s, e in zip(evs_s, evs_e))
                return float(vals[len(vals) // 2])

        gpu_only_ms = bench_ms(run_gpu_resident_28layers)
        sync_offload_ms = bench_ms(run_sync_pcie_offload_28layers)
        async_plasd_ms = bench_ms(run_plasd_async_dual_stream_28layers)

        exposed_sync_dma_ms = max(1e-6, sync_offload_ms - gpu_only_ms)
        exposed_async_dma_ms = max(0.0, async_plasd_ms - gpu_only_ms)
        hidden_pct = (1.0 - min(1.0, exposed_async_dma_ms / exposed_sync_dma_ms)) * 100.0
        bytes_per_step = runner.num_layers * b_bench * runner.h_kv * m_bench * runner.head_dim * 2 * 2

        pcie_benchmarks.append(
            {
                "batch_size": b_bench,
                "seq_len": l_bench,
                "active_compacted_tokens": m_bench,
                "total_28layer_h2d_mib": round(bytes_per_step / (1024 ** 2), 1),
                "gpu_resident_compute_ms": round(gpu_only_ms, 3),
                "sync_pcie_offload_ms": round(sync_offload_ms, 3),
                "plasd_2layer_async_ms": round(async_plasd_ms, 3),
                "pcie_dma_stall_hidden_pct": round(hidden_pct, 2),
                "speedup_vs_sync_offload": round(sync_offload_ms / async_plasd_ms, 3),
                "effective_pcie_h2d_gbs": round((bytes_per_step / 1e9) / (exposed_sync_dma_ms / 1e3), 2),
            }
        )
        del host_k_slots, host_v_slots, gpu_k_slots, gpu_v_slots
        torch.cuda.empty_cache()

    mean_raw_qcos = float(np.mean([r["raw_qproj_cos"] for r in layer_alignment_curve]))
    mean_unreg_qcos = float(np.mean([r["plato_unreg_qproj_cos"] for r in layer_alignment_curve]))
    mean_r256_qcos = float(np.mean([r["plato_r256_qproj_cos"] for r in layer_alignment_curve]))
    mean_ridge_qcos = float(np.mean([r["plato_ridge_qproj_cos"] for r in layer_alignment_curve]))

    report = {
        "experiment": "Qwen2.5-1.5B-Instruct + NVIDIA L20 (sm_89) PLASD Study",
        "elapsed_sec": round(time.perf_counter() - t_start, 2),
        "model": {
            "name": "Qwen2.5-1.5B-Instruct",
            "num_layers": runner.num_layers,
            "num_q_heads": runner.h_q,
            "num_kv_heads": runner.h_kv,
            "gqa_ratio": runner.group,
            "head_dim": runner.head_dim,
            "hidden_size": runner.hidden_size,
            "runner_vs_hf_max_logit_diff": round(runner_max_logit_diff, 5),
            "runner_top1_exact_match": runner_top1_exact,
        },
        "exp1_platos_key_geometry": {
            "mean_2layer_lookahead_qproj_cos": {
                "raw_unaligned": round(mean_raw_qcos, 4),
                "plato_unreg_full1536": round(mean_unreg_qcos, 4),
                "plato_rank256": round(mean_r256_qcos, 4),
                "plato_ridge_full1536": round(mean_ridge_qcos, 4),
            },
            "chaining_8_14_20": {
                "raw_8_to_20_cos": round(cos_8_20_raw, 4),
                "direct_8_to_20_cos": round(cos_8_20_direct, 4),
                "chained_8_14_20_cos": round(cos_8_20_chained, 4),
                "chaining_retention_ratio": round(cos_8_20_chained / max(cos_8_20_direct, 1e-9), 4),
            },
            "cross_depth_factual_transplant_l6_to_l18": {
                "recipient_prompt": recip_prompt,
                "baseline_prediction": baseline_pred,
                "total_pairs": len(factual_pairs),
                "same_layer_l18_oracle_hits": same_layer_hits,
                "raw_unaligned_l6_to_l18_hits": raw_swap_hits,
                "plato_unreg_l6_to_l18_hits": plato_unreg_hits,
                "plato_ridge_l6_to_l18_hits": plato_ridge_hits,
                "cases": transplant_cases,
            },
            "per_layer_curve": layer_alignment_curve,
        },
        "exp2_8k_passkey_and_perplexity": {
            "context_tokens": target_ctx_tokens,
            "active_kv_budget_ratio": 0.125,
            "block_size": block_size,
            "top_blocks": top_blocks,
            "passkey_summary": {
                pol: {
                    "hits": passkey_results[pol]["hits"],
                    "total": passkey_results[pol]["total"],
                    "accuracy": round(passkey_results[pol]["hits"] / passkey_results[pol]["total"], 3),
                    "mean_oracle_block_overlap": (
                        round(float(np.mean(passkey_results[pol]["block_overlap_vs_oracle"])), 4)
                        if passkey_results[pol]["block_overlap_vs_oracle"]
                        else None
                    ),
                    "details": passkey_results[pol]["details"],
                }
                for pol in policies
            },
            "perplexity_8k": ppl_summary,
        },
        "exp3_dual_stream_pcie_async_overlap": pcie_benchmarks,
    }

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run Qwen2.5-1.5B-Instruct PLASD experiments on NVIDIA L20."
    )
    parser.add_argument("--model-path", type=Path, required=True)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("results/l20-sm89/qwen25_plasd_l20.json"),
    )
    args = parser.parse_args()
    rep = run_qwen25_plasd_study(args.model_path, args.output)
    print(f"Saved Qwen2.5-1.5B PLASD report to {args.output} in {rep['elapsed_sec']}s")
    print(
        json.dumps(
            {
                "model_sanity": rep["model"],
                "qproj_cos": rep["exp1_platos_key_geometry"]["mean_2layer_lookahead_qproj_cos"],
                "chaining": rep["exp1_platos_key_geometry"]["chaining_8_14_20"],
                "transplant_l6_l18": {
                    k: v
                    for k, v in rep["exp1_platos_key_geometry"][
                        "cross_depth_factual_transplant_l6_to_l18"
                    ].items()
                    if k != "cases"
                },
                "passkey_8k": {
                    k: {
                        "hits": v["hits"],
                        "accuracy": v["accuracy"],
                        "oracle_overlap": v["mean_oracle_block_overlap"],
                    }
                    for k, v in rep["exp2_8k_passkey_and_perplexity"]["passkey_summary"].items()
                },
                "ppl_8k": rep["exp2_8k_passkey_and_perplexity"]["perplexity_8k"],
                "pcie_overlap": rep["exp3_dual_stream_pcie_async_overlap"],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
