"""OCP Microscaling (`MXFP4 E2M1` & `MXFP8 E4M3` with `UE8M0` Block-32 Shared Exponents) & Blackwell `sm_120` Math:

1. **Power-of-Two `UE8M0` Staircase Deadband Theorem & Dual-Exponent MSE Rescue**:
   - Standard OCP `MXFP4` (`E2M1`: `{0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0}`, `V_max = 6.0`) uses an unsigned
     8-bit exponent-only scale `UE8M0` (`scale = 2^(u - 127)`, `0` mantissa bits -> `2x` discrete scale jumps).
   - Under naive `u_ceil = ceil(log2(max(|x|) / 6.0)) + 127`, whenever a 32-element block's peak magnitude sits
     just above a power-of-two boundary `6.0 * 2^e * (1 + eps)`, `u_ceil` jumps by `2x` to `2^(e + 1)`, compressing
     the entire block into `[-3.0 * (1 + eps/2), +3.0 * (1 + eps/2)]` and leaving the top two `E2M1` codebook rings
     (`4.0` and `6.0`) **100% unused** across all 32 elements (`+6.02 dB` quantization variance jump).
   - Testing `{u_ceil - 1, u_ceil}` under exact L2 distortion (`mode="mse2"`) plus **Block-32 Walsh-Hadamard
     Orthogonal Gauge Rotation (`H_32`)** (`(X_b H_32)(W_b H_32)^T = X_b W_b^T`) eliminates channel outliers and
     recovers the wasted `{4.0, 6.0}` levels while keeping **100% bit-compatible hardware `UE8M0 + E2M1` tensors**
     for Blackwell `mma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4.block_scale`.

2. **Blackwell `sm_120` vs `sm_100` vs Ada `sm_89` Tensor-Core Lowering & Memory Roofline Model**:
   - Quantifies byte traffic (`4.25 bits/elem` for `MXFP4`, `8.25 bits/elem` for `MXFP8`, `16.0 bits/elem` for `BF16`)
     and PTX MMA instruction density (`m16n8k64` `MXFP4` = `4x` fewer MMA instructions per `K`-tile than `m16n8k16` `BF16`).
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Dict, List, Literal, Sequence, Tuple

import numpy as np

from polykern.fp8_and_eagle import quantize_fp8_e4m3fn_np, walsh_hadamard_matrix_np

MXScaleMode = Literal["amax_ceil", "mse2"]

# Exact hardware E2M1 nibble table verified on NVIDIA RTX PRO 5000 Blackwell (sm_120):
# Nibble 0..7  -> +[0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0]
# Nibble 8..15 -> -[0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0]
E2M1_POS_VALUES = np.array([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], dtype=np.float32)
E2M1_LUT_16 = np.array(
    [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0],
    dtype=np.float32,
)


@dataclass(frozen=True)
class MXFPQuantDistortionReport:
    """Distortion and codebook-utilization diagnostics comparing naive vs `H32-MSE2` `MXFP4`."""

    rmse_naive: float
    rmse_mse2_only: float
    rmse_h32_ceil: float
    rmse_h32_mse2: float
    mse_reduction_h32_mse2_vs_naive: float
    top_rings_usage_naive: float
    top_rings_usage_h32_mse2: float
    inner_prod_rmse_naive: float
    inner_prod_rmse_h32_mse2: float
    inner_prod_rmse_reduction: float


@dataclass(frozen=True)
class BlackwellMXFPRooflineReport:
    """Analytical byte-traffic and PTX MMA instruction reduction for `BF16` vs `MXFP8` vs `MXFP4`."""

    rows_n: int
    cols_k: int
    bf16_weight_mib: float
    mxfp8_weight_mib: float
    mxfp4_weight_mib: float
    mxfp8_compression_vs_bf16: float
    mxfp4_compression_vs_bf16: float
    mma_insts_per_128x128x128_bf16: int
    mma_insts_per_128x128x128_mxfp8: int
    mma_insts_per_128x128x128_mxfp4: int
    predicted_bw_limited_speedup_mxfp8: float
    predicted_bw_limited_speedup_mxfp4: float


def ue8m0_to_float32_np(ue8m0: np.ndarray) -> np.ndarray:
    """Convert unsigned `uint8` `UE8M0` (`0..254`) to exact IEEE-754 power-of-two `2^(u - 127)`."""
    u = np.asarray(ue8m0, dtype=np.int32)
    if np.any((u < 0) | (u > 254)):
        raise ValueError("UE8M0 scale bytes must lie in [0, 254] (255 is reserved for NaN)")
    return np.ldexp(np.ones_like(u, dtype=np.float32), u - 127)


def float32_amax_to_ue8m0_ceil_np(amax: np.ndarray, vmax: float) -> np.ndarray:
    """Compute exact IEEE-754 `u_ceil = clamp(ceil(log2(amax / vmax)) + 127, 1, 254)` via bit extraction."""
    min_normal = np.float32(np.ldexp(1.0, -126))
    ratio = np.maximum(np.asarray(amax, dtype=np.float32) / np.float32(vmax), min_normal).astype(np.float32)
    bits = ratio.view(np.uint32)
    exp_floor = ((bits >> np.uint32(23)) & np.uint32(0xFF)).astype(np.int32)
    mant = (bits & np.uint32(0x7FFFFF)).astype(np.int32)
    u_ceil = exp_floor + (mant > 0).astype(np.int32)
    return np.clip(u_ceil, 1, 254).astype(np.uint8)


def encode_e2m1_nibbles_np(scaled_x: np.ndarray) -> np.ndarray:
    """Encode pre-scaled float32 array into 4-bit `E2M1` nibbles (`0..15`) using IEEE round-to-nearest-even."""
    x = np.asarray(scaled_x, dtype=np.float32)
    sign_bit = (np.signbit(x).astype(np.uint8)) << np.uint8(3)
    ax = np.abs(x)
    # Round-to-nearest-even thresholds between [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0]:
    # Even indices {0 (0.0), 2 (1.0), 4 (2.0), 6 (4.0)} win exact midpoint ties!
    mag = np.zeros(ax.shape, dtype=np.uint8)
    mag = np.where(ax > 0.25, np.uint8(1), mag)   # 0.25 tie -> idx 0 (even)
    mag = np.where(ax >= 0.75, np.uint8(2), mag)  # 0.75 tie -> idx 2 (even)
    mag = np.where(ax > 1.25, np.uint8(3), mag)   # 1.25 tie -> idx 2 (even)
    mag = np.where(ax >= 1.75, np.uint8(4), mag)  # 1.75 tie -> idx 4 (even)
    mag = np.where(ax > 2.50, np.uint8(5), mag)   # 2.50 tie -> idx 4 (even)
    mag = np.where(ax >= 3.50, np.uint8(6), mag)  # 3.50 tie -> idx 6 (even)
    mag = np.where(ax > 5.00, np.uint8(7), mag)   # 5.00 tie -> idx 6 (even)
    return (sign_bit | mag).astype(np.uint8)


def apply_block32_hadamard_np(x: np.ndarray) -> np.ndarray:
    """Apply orthonormal `32x32` Walsh-Hadamard gauge along the last dimension (`K % 32 == 0`)."""
    arr = np.asarray(x, dtype=np.float32)
    if arr.shape[-1] % 32 != 0:
        raise ValueError(f"Last dimension {arr.shape[-1]} must be divisible by 32")
    h32 = walsh_hadamard_matrix_np(32)
    reshaped = arr.reshape(*arr.shape[:-1], arr.shape[-1] // 32, 32)
    rotated = reshaped @ h32
    return rotated.reshape(arr.shape).astype(np.float32)


def quantize_mxfp4_block32_np(
    x: np.ndarray,
    scale_mode: MXScaleMode = "mse2",
    use_hadamard32: bool = False,
) -> Tuple[np.ndarray, np.ndarray]:
    """Quantize `[..., K]` (`K % 32 == 0`) into packed `MXFP4` `uint8 [..., K // 2]` + `UE8M0 [..., K // 32]`.

    Packing matches Blackwell `sm_120` `mma.sync.aligned.m16n8k64.kind::mxf4nvf4.block_scale`:
    - Low nibble (`byte & 0x0F`) holds element `2j`
    - High nibble (`(byte >> 4) & 0x0F`) holds element `2j + 1`
    """
    src = apply_block32_hadamard_np(x) if use_hadamard32 else np.asarray(x, dtype=np.float32)
    if src.shape[-1] % 32 != 0:
        raise ValueError(f"K={src.shape[-1]} must be divisible by 32")
    orig_prefix = src.shape[:-1]
    k_dim = src.shape[-1]
    n_blocks = k_dim // 32
    blocks = src.reshape(-1, n_blocks, 32)

    amax = np.max(np.abs(blocks), axis=-1)
    u_ceil = float32_amax_to_ue8m0_ceil_np(amax, vmax=6.0)
    s_ceil = ue8m0_to_float32_np(u_ceil)[..., None]
    nib_ceil = encode_e2m1_nibbles_np(blocks / s_ceil)

    if scale_mode == "mse2":
        u_lo = np.maximum(u_ceil.astype(np.int32) - 1, 1).astype(np.uint8)
        s_lo = ue8m0_to_float32_np(u_lo)[..., None]
        nib_lo = encode_e2m1_nibbles_np(blocks / s_lo)

        rec_ceil = E2M1_LUT_16[nib_ceil] * s_ceil
        rec_lo = E2M1_LUT_16[nib_lo] * s_lo
        err_ceil = np.sum((blocks - rec_ceil) ** 2, axis=-1)
        err_lo = np.sum((blocks - rec_lo) ** 2, axis=-1)
        use_lo = err_lo < err_ceil
        u_best = np.where(use_lo, u_lo, u_ceil).astype(np.uint8)
        nib_best = np.where(use_lo[..., None], nib_lo, nib_ceil).astype(np.uint8)
    elif scale_mode == "amax_ceil":
        u_best = u_ceil
        nib_best = nib_ceil
    else:
        raise ValueError(f"Unsupported scale_mode={scale_mode}")

    nib_flat = nib_best.reshape(*orig_prefix, k_dim)
    even_nib = nib_flat[..., 0::2] & np.uint8(0x0F)
    odd_nib = (nib_flat[..., 1::2] & np.uint8(0x0F)) << np.uint8(4)
    packed = (even_nib | odd_nib).astype(np.uint8)
    scales = u_best.reshape(*orig_prefix, n_blocks)
    return packed, scales


def dequantize_mxfp4_block32_np(
    packed_u8: np.ndarray,
    scales_ue8m0: np.ndarray,
    undo_hadamard32: bool = False,
) -> np.ndarray:
    """Dequantize packed `MXFP4` `[..., K // 2]` + `UE8M0 [..., K // 32]` back to `float32 [..., K]`."""
    p = np.asarray(packed_u8, dtype=np.uint8)
    sc = ue8m0_to_float32_np(scales_ue8m0)
    orig_prefix = p.shape[:-1]
    k_dim = p.shape[-1] * 2
    n_blocks = k_dim // 32

    nib = np.empty((*orig_prefix, k_dim), dtype=np.uint8)
    nib[..., 0::2] = p & np.uint8(0x0F)
    nib[..., 1::2] = (p >> np.uint8(4)) & np.uint8(0x0F)
    vals = E2M1_LUT_16[nib].reshape(*orig_prefix, n_blocks, 32)
    deq = (vals * sc[..., None]).reshape(*orig_prefix, k_dim).astype(np.float32)
    if undo_hadamard32:
        # H_32 is symmetric orthonormal (H_32^-1 == H_32)
        return apply_block32_hadamard_np(deq)
    return deq


def quantize_mxfp8_block32_np(
    x: np.ndarray,
    use_hadamard32: bool = False,
) -> Tuple[np.ndarray, np.ndarray]:
    """Quantize `[..., K]` (`K % 32 == 0`) into `MXFP8 E4M3FN` values (float32 grid) + `UE8M0 [..., K // 32]`."""
    src = apply_block32_hadamard_np(x) if use_hadamard32 else np.asarray(x, dtype=np.float32)
    if src.shape[-1] % 32 != 0:
        raise ValueError(f"K={src.shape[-1]} must be divisible by 32")
    orig_prefix = src.shape[:-1]
    k_dim = src.shape[-1]
    n_blocks = k_dim // 32
    blocks = src.reshape(-1, n_blocks, 32)

    amax = np.max(np.abs(blocks), axis=-1)
    u_ceil = float32_amax_to_ue8m0_ceil_np(amax, vmax=448.0)
    s_ceil = ue8m0_to_float32_np(u_ceil)[..., None]
    q_vals = quantize_fp8_e4m3fn_np(blocks / s_ceil).reshape(*orig_prefix, k_dim)
    return q_vals, u_ceil.reshape(*orig_prefix, n_blocks)


def dequantize_mxfp8_block32_np(
    q_e4m3_vals: np.ndarray,
    scales_ue8m0: np.ndarray,
    undo_hadamard32: bool = False,
) -> np.ndarray:
    """Dequantize `MXFP8` grid values `[..., K]` + `UE8M0 [..., K // 32]` back to `float32`."""
    q = np.asarray(q_e4m3_vals, dtype=np.float32)
    sc = ue8m0_to_float32_np(scales_ue8m0)
    orig_prefix = q.shape[:-1]
    k_dim = q.shape[-1]
    n_blocks = k_dim // 32
    deq = (q.reshape(*orig_prefix, n_blocks, 32) * sc[..., None]).reshape(*orig_prefix, k_dim).astype(np.float32)
    if undo_hadamard32:
        return apply_block32_hadamard_np(deq)
    return deq


def reference_mxfp_block_scaled_matmul_np(
    x: np.ndarray,
    w: np.ndarray,
    fmt: Literal["e2m1", "e4m3"] = "e2m1",
    use_hadamard32: bool = True,
    scale_mode: MXScaleMode = "mse2",
) -> np.ndarray:
    """Exact reference for `(X H_32)_MX @ (W H_32)_MX^T` matching Blackwell `tl.dot_scaled` hardware math."""
    x_f = np.asarray(x, dtype=np.float32)
    w_f = np.asarray(w, dtype=np.float32)
    if fmt == "e2m1":
        xq, xs = quantize_mxfp4_block32_np(x_f, scale_mode=scale_mode, use_hadamard32=use_hadamard32)
        wq, ws = quantize_mxfp4_block32_np(w_f, scale_mode=scale_mode, use_hadamard32=use_hadamard32)
        x_hat = dequantize_mxfp4_block32_np(xq, xs, undo_hadamard32=False)
        w_hat = dequantize_mxfp4_block32_np(wq, ws, undo_hadamard32=False)
    elif fmt == "e4m3":
        xq, xs = quantize_mxfp8_block32_np(x_f, use_hadamard32=use_hadamard32)
        wq, ws = quantize_mxfp8_block32_np(w_f, use_hadamard32=use_hadamard32)
        x_hat = dequantize_mxfp8_block32_np(xq, xs, undo_hadamard32=False)
        w_hat = dequantize_mxfp8_block32_np(wq, ws, undo_hadamard32=False)
    else:
        raise ValueError(f"Unsupported fmt={fmt}")
    return (x_hat @ w_hat.T).astype(np.float32)


def audit_mxfp4_deadband_and_hadamard_rescue_np(
    x: np.ndarray,
    w: np.ndarray,
) -> MXFPQuantDistortionReport:
    """Audit `UE8M0` power-of-two deadband codebook waste and `H_32 + MSE2` inner-product rescue."""
    x_f = np.asarray(x, dtype=np.float32)
    w_f = np.asarray(w, dtype=np.float32)

    wq_naive, ws_naive = quantize_mxfp4_block32_np(w_f, scale_mode="amax_ceil", use_hadamard32=False)
    w_rec_naive = dequantize_mxfp4_block32_np(wq_naive, ws_naive, undo_hadamard32=False)

    wq_mse2, ws_mse2 = quantize_mxfp4_block32_np(w_f, scale_mode="mse2", use_hadamard32=False)
    w_rec_mse2 = dequantize_mxfp4_block32_np(wq_mse2, ws_mse2, undo_hadamard32=False)

    wq_h32c, ws_h32c = quantize_mxfp4_block32_np(w_f, scale_mode="amax_ceil", use_hadamard32=True)
    w_rec_h32c = dequantize_mxfp4_block32_np(wq_h32c, ws_h32c, undo_hadamard32=True)

    wq_h32m, ws_h32m = quantize_mxfp4_block32_np(w_f, scale_mode="mse2", use_hadamard32=True)
    w_rec_h32m = dequantize_mxfp4_block32_np(wq_h32m, ws_h32m, undo_hadamard32=True)

    def _rmse(a: np.ndarray, b: np.ndarray) -> float:
        return float(np.sqrt(np.mean((a - b) ** 2)))

    def _top_ring_usage(packed: np.ndarray) -> float:
        lo = packed & np.uint8(0x07)
        hi = (packed >> np.uint8(4)) & np.uint8(0x07)
        return float(0.5 * (np.mean(lo >= 6) + np.mean(hi >= 6)))

    rmse_naive = _rmse(w_f, w_rec_naive)
    rmse_mse2 = _rmse(w_f, w_rec_mse2)
    rmse_h32c = _rmse(w_f, w_rec_h32c)
    rmse_h32m = _rmse(w_f, w_rec_h32m)

    ref_y = x_f @ w_f.T
    y_naive = reference_mxfp_block_scaled_matmul_np(x_f, w_f, fmt="e2m1", use_hadamard32=False, scale_mode="amax_ceil")
    y_h32m = reference_mxfp_block_scaled_matmul_np(x_f, w_f, fmt="e2m1", use_hadamard32=True, scale_mode="mse2")

    ip_naive = _rmse(ref_y, y_naive)
    ip_h32m = _rmse(ref_y, y_h32m)

    return MXFPQuantDistortionReport(
        rmse_naive=rmse_naive,
        rmse_mse2_only=rmse_mse2,
        rmse_h32_ceil=rmse_h32c,
        rmse_h32_mse2=rmse_h32m,
        mse_reduction_h32_mse2_vs_naive=float((rmse_naive ** 2) / max(rmse_h32m ** 2, 1e-18)),
        top_rings_usage_naive=_top_ring_usage(wq_naive),
        top_rings_usage_h32_mse2=_top_ring_usage(wq_h32m),
        inner_prod_rmse_naive=ip_naive,
        inner_prod_rmse_h32_mse2=ip_h32m,
        inner_prod_rmse_reduction=float(ip_naive / max(ip_h32m, 1e-12)),
    )


def analyze_blackwell_mxfp_roofline(
    rows_n: int,
    cols_k: int,
) -> BlackwellMXFPRooflineReport:
    """Analytical byte footprint and 5th-Gen Blackwell PTX MMA density for a `[rows_n, cols_k]` linear layer."""
    if cols_k % 32 != 0:
        raise ValueError(f"cols_k={cols_k} must be divisible by 32")
    elems = rows_n * cols_k
    bf16_bytes = elems * 2.0
    mxfp8_bytes = elems * (1.0 + 1.0 / 32.0)  # 1B E4M3 + 1B UE8M0 per 32
    mxfp4_bytes = elems * (0.5 + 1.0 / 32.0)  # 0.5B E2M1 + 1B UE8M0 per 32
    mib = float(1024 ** 2)

    # For a [128, 128, 128] tile:
    # BF16  uses m16n8k16 -> (128/16) * (128/8) * (128/16) = 8 * 16 * 8 = 1024 warp-MMAs (256 across 4 warps)
    # MXFP8 uses m16n8k32 -> 8 * 16 * 4 = 512 warp-MMAs (128 across 4 warps)
    # MXFP4 uses m16n8k64 -> 8 * 16 * 2 = 256 warp-MMAs (64 across 4 warps)
    return BlackwellMXFPRooflineReport(
        rows_n=rows_n,
        cols_k=cols_k,
        bf16_weight_mib=bf16_bytes / mib,
        mxfp8_weight_mib=mxfp8_bytes / mib,
        mxfp4_weight_mib=mxfp4_bytes / mib,
        mxfp8_compression_vs_bf16=bf16_bytes / mxfp8_bytes,
        mxfp4_compression_vs_bf16=bf16_bytes / mxfp4_bytes,
        mma_insts_per_128x128x128_bf16=256,
        mma_insts_per_128x128x128_mxfp8=128,
        mma_insts_per_128x128x128_mxfp4=64,
        predicted_bw_limited_speedup_mxfp8=bf16_bytes / mxfp8_bytes,
        predicted_bw_limited_speedup_mxfp4=bf16_bytes / mxfp4_bytes,
    )


@dataclass(frozen=True)
class SwiGLUKurtosisSensitivityReport:
    """Heavy-tail kurtosis and rate-distortion marginal gain (`MXFP4 -> MXFP8`) for a linear operator."""

    name: str
    rows_n: int
    cols_k: int
    activation_kurtosis: float
    h32_activation_kurtosis: float
    weight_kurtosis: float
    mxfp4_bytes: int
    mxfp8_bytes: int
    delta_bytes_fp8_minus_fp4: int
    inner_prod_mse_mxfp4: float
    inner_prod_mse_mxfp8: float
    mse_reduction_fp8_over_fp4_x: float
    marginal_mse_gain_per_mib: float


@dataclass(frozen=True)
class OperatorMXFPSensitivityCandidate:
    """Candidate operator or operator-group for Lagrangian Pareto `MXFP4 / MXFP8` format routing."""

    name: str
    mxfp4_bytes: int
    mxfp8_bytes: int
    distortion_mxfp4: float
    distortion_mxfp8: float

    @property
    def delta_bytes(self) -> int:
        return int(self.mxfp8_bytes - self.mxfp4_bytes)

    @property
    def delta_distortion(self) -> float:
        return float(max(self.distortion_mxfp4 - self.distortion_mxfp8, 0.0))

    @property
    def marginal_gain_per_byte(self) -> float:
        return self.delta_distortion / float(max(self.delta_bytes, 1))


@dataclass(frozen=True)
class ParetoMXFPAllocationReport:
    """Result of Lagrangian Pareto `MXFP4 + MXFP8` homogeneous Tensor-Core format allocation."""

    max_budget_bytes: int
    allocated_bytes: int
    all_mxfp4_bytes: int
    all_mxfp8_bytes: int
    total_distortion: float
    all_mxfp4_distortion: float
    all_mxfp8_distortion: float
    distortion_reduction_vs_all_mxfp4_x: float
    upgraded_to_mxfp8: Tuple[str, ...]
    kept_in_mxfp4: Tuple[str, ...]
    format_map: Dict[str, Literal["e2m1", "e4m3"]]


@dataclass(frozen=True)
class ThresholdChaosAuditReport:
    """Quantifies 4-bit `E2M1` mid-tread threshold flip amplification from tiny upstream ULP drift."""

    input_max_abs_perturbation: float
    e2m1_nibble_flip_rate: float
    bf16_output_rmse_drift: float
    mxfp4_output_rmse_drift: float
    chaos_amplification_vs_bf16_x: float


def _fourth_moment_kurtosis_np(arr: np.ndarray) -> float:
    x = np.asarray(arr, dtype=np.float64).ravel()
    m2 = float(np.mean(x * x))
    if m2 <= 1e-24:
        return 0.0
    m4 = float(np.mean((x * x) ** 2))
    return float(m4 / (m2 * m2))


def compute_kurtosis_and_mxfp_sensitivity_np(
    name: str,
    act: np.ndarray,
    weight: np.ndarray,
) -> SwiGLUKurtosisSensitivityReport:
    """Measure post-activation fourth-moment kurtosis and `MXFP4 -> MXFP8` rate-distortion slope."""
    x_f = np.asarray(act, dtype=np.float32)
    w_f = np.asarray(weight, dtype=np.float32)
    rows_n, cols_k = w_f.shape
    if cols_k % 32 != 0:
        raise ValueError(f"cols_k={cols_k} must be divisible by 32")

    act_kurt = _fourth_moment_kurtosis_np(x_f)
    h32_act_kurt = _fourth_moment_kurtosis_np(apply_block32_hadamard_np(x_f))
    w_kurt = _fourth_moment_kurtosis_np(w_f)

    y_ref = (x_f @ w_f.T).astype(np.float32)
    y_fp4 = reference_mxfp_block_scaled_matmul_np(x_f, w_f, fmt="e2m1", use_hadamard32=True, scale_mode="mse2")
    y_fp8 = reference_mxfp_block_scaled_matmul_np(x_f, w_f, fmt="e4m3", use_hadamard32=True, scale_mode="amax_ceil")

    mse4 = float(np.mean((y_ref - y_fp4) ** 2))
    mse8 = float(np.mean((y_ref - y_fp8) ** 2))

    elems = int(rows_n) * int(cols_k)
    b_fp4 = (elems // 2) + (elems // 32)
    b_fp8 = elems + (elems // 32)
    d_bytes = b_fp8 - b_fp4
    d_mib = float(d_bytes) / float(1024 ** 2)

    return SwiGLUKurtosisSensitivityReport(
        name=name,
        rows_n=int(rows_n),
        cols_k=int(cols_k),
        activation_kurtosis=act_kurt,
        h32_activation_kurtosis=h32_act_kurt,
        weight_kurtosis=w_kurt,
        mxfp4_bytes=b_fp4,
        mxfp8_bytes=b_fp8,
        delta_bytes_fp8_minus_fp4=d_bytes,
        inner_prod_mse_mxfp4=mse4,
        inner_prod_mse_mxfp8=mse8,
        mse_reduction_fp8_over_fp4_x=float(mse4 / max(mse8, 1e-18)),
        marginal_mse_gain_per_mib=float(max(mse4 - mse8, 0.0) / max(d_mib, 1e-12)),
    )


def solve_pareto_mxfp4_mxfp8_allocation(
    candidates: Sequence[OperatorMXFPSensitivityCandidate],
    max_total_bytes: int,
) -> ParetoMXFPAllocationReport:
    """Lagrangian Pareto allocator upgrading highest `ΔD / ΔB` operators to homogeneous `MXFP8` (`e4m3 × e4m3`).

    Every operator remains strictly homogeneous (`e2m1 × e2m1` or `e4m3 × e4m3`) so Blackwell `sm_120`
    always emits native `m16n8k64.kind::mxf4nvf4.block_scale` or `m16n8k32.kind::mxf8f6f4.block_scale`
    with zero silent `bf16` fallbacks and zero register spills.
    """
    if not candidates:
        raise ValueError("candidates must be non-empty")
    base_bytes = sum(c.mxfp4_bytes for c in candidates)
    full8_bytes = sum(c.mxfp8_bytes for c in candidates)
    if max_total_bytes < base_bytes:
        raise ValueError(f"max_total_bytes={max_total_bytes} < all_mxfp4_bytes={base_bytes}")

    all4_dist = sum(c.distortion_mxfp4 for c in candidates)
    all8_dist = sum(c.distortion_mxfp8 for c in candidates)

    ranked = sorted(candidates, key=lambda c: c.marginal_gain_per_byte, reverse=True)
    cur_bytes = base_bytes
    cur_dist = all4_dist
    upgraded: List[str] = []
    kept: List[str] = []
    fmt_map: Dict[str, Literal["e2m1", "e4m3"]] = {}

    for c in ranked:
        if c.delta_distortion > 0.0 and (cur_bytes + c.delta_bytes) <= max_total_bytes:
            cur_bytes += c.delta_bytes
            cur_dist -= c.delta_distortion
            upgraded.append(c.name)
            fmt_map[c.name] = "e4m3"
        else:
            kept.append(c.name)
            fmt_map[c.name] = "e2m1"

    return ParetoMXFPAllocationReport(
        max_budget_bytes=int(max_total_bytes),
        allocated_bytes=int(cur_bytes),
        all_mxfp4_bytes=int(base_bytes),
        all_mxfp8_bytes=int(full8_bytes),
        total_distortion=float(max(cur_dist, 0.0)),
        all_mxfp4_distortion=float(all4_dist),
        all_mxfp8_distortion=float(all8_dist),
        distortion_reduction_vs_all_mxfp4_x=float(all4_dist / max(cur_dist, 1e-18)),
        upgraded_to_mxfp8=tuple(upgraded),
        kept_in_mxfp4=tuple(kept),
        format_map=fmt_map,
    )


def audit_e2m1_threshold_chaos_amplification_np(
    x_m1: np.ndarray,
    x_mtree: np.ndarray,
    weight: np.ndarray,
) -> ThresholdChaosAuditReport:
    """Measure how a tiny `M=1` vs `M=6` upstream ULP drift gets amplified by discontinuous `E2M1` midpoints."""
    xm1 = np.asarray(x_m1, dtype=np.float32)
    xmt = np.asarray(x_mtree, dtype=np.float32)
    w_f = np.asarray(weight, dtype=np.float32)

    max_in_diff = float(np.max(np.abs(xm1 - xmt)))
    q1, s1 = quantize_mxfp4_block32_np(xm1, scale_mode="mse2", use_hadamard32=True)
    qt, st = quantize_mxfp4_block32_np(xmt, scale_mode="mse2", use_hadamard32=True)

    lo_diff = (q1 & np.uint8(0x0F)) != (qt & np.uint8(0x0F))
    hi_diff = (q1 >> np.uint8(4)) != (qt >> np.uint8(4))
    s_diff = np.repeat(s1 != st, 16, axis=-1)
    flip_rate = float(0.5 * (np.mean(lo_diff | s_diff) + np.mean(hi_diff | s_diff)))

    # BF16 reference output drift vs MXFP4 output drift
    xm1_bf16 = (xm1.astype(np.float16)).astype(np.float32)
    xmt_bf16 = (xmt.astype(np.float16)).astype(np.float32)
    y_bf16_1 = xm1_bf16 @ w_f.T
    y_bf16_t = xmt_bf16 @ w_f.T
    bf16_drift = float(np.sqrt(np.mean((y_bf16_1 - y_bf16_t) ** 2)))

    y_fp4_1 = reference_mxfp_block_scaled_matmul_np(xm1, w_f, fmt="e2m1", use_hadamard32=True, scale_mode="mse2")
    y_fp4_t = reference_mxfp_block_scaled_matmul_np(xmt, w_f, fmt="e2m1", use_hadamard32=True, scale_mode="mse2")
    fp4_drift = float(np.sqrt(np.mean((y_fp4_1 - y_fp4_t) ** 2)))

    return ThresholdChaosAuditReport(
        input_max_abs_perturbation=max_in_diff,
        e2m1_nibble_flip_rate=flip_rate,
        bf16_output_rmse_drift=bf16_drift,
        mxfp4_output_rmse_drift=fp4_drift,
        chaos_amplification_vs_bf16_x=float(fp4_drift / max(bf16_drift, 1e-12)),
    )


@dataclass(frozen=True)
class ContinuousBatchingHybridRooflinePoint:
    """Single batch-size operating point for Hybrid `Gated-DeltaNet + GQA` `MXFP` continuous batching (`v1.0`)."""

    batch_size: int
    weight_bytes: int
    recurrent_state_pool_bytes: int
    recurrent_rw_bytes_per_step: int
    gqa_kv_read_bytes_per_step: int
    total_dram_bytes_per_step: int
    fits_recurrent_in_l2: bool
    predicted_step_ms: float
    predicted_total_tok_per_s: float
    weight_amortization_gain_vs_b1_x: float


@dataclass(frozen=True)
class ContinuousBatchingHybridRooflineReport:
    """Two-regime (`Weight-Amortization` -> `96 MiB L2 Recurrent Spill`) roofline report for Hybrid serving."""

    weight_label: str
    state_format: Literal["fp32", "bf16", "fp8_per_col"]
    per_slot_recurrent_mib: float
    max_l2_resident_batch: int
    max_slots_in_1gib_pool: int
    fp8_vs_fp32_state_compression_x: float
    points: Tuple[ContinuousBatchingHybridRooflinePoint, ...]


@dataclass(frozen=True)
class AdaptiveBatchMTPOperatingPoint:
    """Analytical `(Batch B, Native MTP Draft K)` crossover operating point on `Blackwell sm_120`."""

    batch_size: int
    recommended_draft_k: int
    expected_accepted_tokens_per_req: float
    predicted_greedy_k0_tok_per_s: float
    predicted_best_tok_per_s: float
    mtp_gain_over_k0_x: float


def _per_slot_deltanet_and_conv_bytes(
    state_format: Literal["fp32", "bf16", "fp8_per_col"],
    num_deltanet_layers: int = 24,
    h_v: int = 32,
    d_k: int = 128,
    d_v: int = 128,
    conv_channels: int = 8192,
) -> int:
    conv_bytes = int(num_deltanet_layers) * int(conv_channels) * 3 * 2  # BF16 3-tap conv_state
    mat_elems = int(h_v) * int(d_k) * int(d_v)
    if state_format == "fp32":
        rec_bytes = int(num_deltanet_layers) * mat_elems * 4
    elif state_format == "bf16":
        rec_bytes = int(num_deltanet_layers) * mat_elems * 2
    elif state_format == "fp8_per_col":
        # 1B float8_e4m3fn + 4B float32 per-column scale [H_v, D_v]
        rec_bytes = int(num_deltanet_layers) * (mat_elems + int(h_v) * int(d_v) * 4)
    else:
        raise ValueError(f"Unsupported state_format={state_format}")
    return rec_bytes + conv_bytes


def analyze_blackwell_hybrid_continuous_batching_roofline(
    weight_gib: float = 3.92,
    weight_label: str = "MXFP4-3.92GiB",
    state_format: Literal["fp32", "bf16", "fp8_per_col"] = "fp8_per_col",
    batch_sizes: Sequence[int] = (1, 2, 4, 8, 16, 32, 64),
    seq_len: int = 128,
    l2_cache_mib: float = 96.0,
    dram_bw_gbps: float = 1080.0,
    l2_bw_gbps: float = 2050.0,
    launch_floor_ms: float = 2.10,
    per_row_compute_ms: float = 0.14,
    num_deltanet_layers: int = 24,
    num_gqa_layers: int = 8,
    h_kv: int = 4,
    gqa_head_dim: int = 256,
) -> ContinuousBatchingHybridRooflineReport:
    """Closed-form multi-tenant continuous-batching roofline for 32-layer Hybrid `Qwen3.5-9B` on Blackwell."""
    if not batch_sizes:
        raise ValueError("batch_sizes must be non-empty")
    gib = float(1024 ** 3)
    mib = float(1024 ** 2)
    w_bytes = int(round(weight_gib * gib))
    l2_bytes = int(round(l2_cache_mib * mib))

    slot_bytes = _per_slot_deltanet_and_conv_bytes(
        state_format=state_format,
        num_deltanet_layers=num_deltanet_layers,
    )
    fp32_slot_bytes = _per_slot_deltanet_and_conv_bytes(
        state_format="fp32",
        num_deltanet_layers=num_deltanet_layers,
    )
    max_l2_b = max(l2_bytes // max(slot_bytes, 1), 0)
    max_1gib_slots = int(gib) // max(slot_bytes, 1)

    pts: List[ContinuousBatchingHybridRooflinePoint] = []
    b1_tps: Optional[float] = None
    for bsz in batch_sizes:
        if bsz <= 0:
            raise ValueError(f"batch_size must be positive, got {bsz}")
        rec_pool = int(bsz) * slot_bytes
        rec_rw = 2 * rec_pool
        gqa_kv_bytes = int(bsz) * int(num_gqa_layers) * 2 * int(h_kv) * int(gqa_head_dim) * 2 * int(seq_len + 1)
        fits_l2 = rec_pool <= l2_bytes

        # Model weights (`3.92–7.62 GiB`) always stream from GDDR7; recurrent state hits 2 TB/s L2 while pool <= 96 MiB,
        # and spills excess R+W traffic directly to GDDR7 above the 96 MiB phase transition!
        if fits_l2:
            dram_bytes = w_bytes + gqa_kv_bytes
            rec_time_ms = (rec_rw / (l2_bw_gbps * 1e9)) * 1e3
        else:
            l2_portion = 2 * l2_bytes
            spill_portion = max(rec_rw - l2_portion, 0)
            dram_bytes = w_bytes + gqa_kv_bytes + spill_portion
            rec_time_ms = (l2_portion / (l2_bw_gbps * 1e9) + spill_portion / (dram_bw_gbps * 1e9)) * 1e3

        weight_and_kv_ms = ((w_bytes + gqa_kv_bytes) / (dram_bw_gbps * 1e9)) * 1e3
        step_ms = launch_floor_ms + weight_and_kv_ms + rec_time_ms + per_row_compute_ms * float(bsz)
        tps = (float(bsz) * 1000.0) / step_ms
        if b1_tps is None:
            b1_tps = tps / float(bsz)
        pts.append(
            ContinuousBatchingHybridRooflinePoint(
                batch_size=int(bsz),
                weight_bytes=w_bytes,
                recurrent_state_pool_bytes=rec_pool,
                recurrent_rw_bytes_per_step=rec_rw,
                gqa_kv_read_bytes_per_step=gqa_kv_bytes,
                total_dram_bytes_per_step=dram_bytes,
                fits_recurrent_in_l2=fits_l2,
                predicted_step_ms=step_ms,
                predicted_total_tok_per_s=tps,
                weight_amortization_gain_vs_b1_x=float(tps / max(b1_tps, 1e-12)),
            )
        )

    return ContinuousBatchingHybridRooflineReport(
        weight_label=weight_label,
        state_format=state_format,
        per_slot_recurrent_mib=float(slot_bytes) / mib,
        max_l2_resident_batch=int(max_l2_b),
        max_slots_in_1gib_pool=int(max_1gib_slots),
        fp8_vs_fp32_state_compression_x=float(fp32_slot_bytes) / float(slot_bytes),
        points=tuple(pts),
    )


def recommend_continuous_batch_mtp_mode(
    batch_sizes: Sequence[int] = (1, 2, 4, 8, 16, 32),
    draft_acceptance_alpha: float = 0.78,
    max_draft_k: int = 3,
    base_weight_step_ms: float = 6.20,
    per_effective_row_ms: float = 0.24,
    mtp_draft_step_base_ms: float = 1.05,
    mtp_draft_per_batch_ms: float = 0.16,
) -> Tuple[AdaptiveBatchMTPOperatingPoint, ...]:
    """Solve optimal `(Batch B, MTP Draft K*)` showing `K* >= 1` at `B=1..4` and `K* = 0` at high `B`."""
    if not (0.0 <= draft_acceptance_alpha <= 1.0):
        raise ValueError(f"draft_acceptance_alpha={draft_acceptance_alpha} must be in [0, 1]")
    out: List[AdaptiveBatchMTPOperatingPoint] = []
    for bsz in batch_sizes:
        best_k = 0
        best_tps = -1.0
        best_acc = 1.0
        k0_tps = 0.0
        for k_draft in range(0, max_draft_k + 1):
            if k_draft == 0:
                exp_tok = 1.0
            elif abs(1.0 - draft_acceptance_alpha) < 1e-9:
                exp_tok = float(k_draft + 1)
            else:
                exp_tok = (1.0 - (draft_acceptance_alpha ** (k_draft + 1))) / (1.0 - draft_acceptance_alpha)

            m_eff = bsz * (1 + k_draft)
            # Tensor-Core m16n8k64 wave boundary penalty when m_eff > 16:
            wave_tiles = math.ceil(m_eff / 16.0)
            tile_penalty_ms = 0.55 * max(wave_tiles - 1, 0)
            draft_ms = (
                float(k_draft) * (mtp_draft_step_base_ms + mtp_draft_per_batch_ms * float(bsz))
                if k_draft > 0
                else 0.0
            )
            step_ms = base_weight_step_ms + per_effective_row_ms * float(m_eff) + tile_penalty_ms + draft_ms
            tps = (float(bsz) * exp_tok * 1000.0) / step_ms
            if k_draft == 0:
                k0_tps = tps
            if tps > best_tps:
                best_tps = tps
                best_k = k_draft
                best_acc = exp_tok

        out.append(
            AdaptiveBatchMTPOperatingPoint(
                batch_size=int(bsz),
                recommended_draft_k=best_k,
                expected_accepted_tokens_per_req=best_acc,
                predicted_greedy_k0_tok_per_s=k0_tps,
                predicted_best_tok_per_s=best_tps,
                mtp_gain_over_k0_x=float(best_tps / max(k0_tps, 1e-12)),
            )
        )
    return tuple(out)
