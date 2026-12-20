"""Polymorphic Kernel Lab: Selective-Softmax Triton Kernels & Persistent Hot-Reload Harness."""

from polykern.math_ref import (
    AnalyticalBandwidthReport,
    analyze_attention_memory_traffic,
    elu_plus_one,
    reference_ark_selective_decode_np,
    reference_dense_decode_np,
    tile_activation_rate,
)
from polykern.plasd import (
    DualStreamOverlapReport,
    ProcrustesKey,
    analyze_dual_stream_lookahead_timeline,
    chain_procrustes_keys,
    fit_orthogonal_procrustes_key,
    select_shared_kv_blocks_np,
)
from polykern.spec_and_spectrum import (
    SelfSpecAnalyticalMetrics,
    analyze_self_speculative_speedup,
    apply_isotropic_whitening,
    cramer_wold_epps_pulley_sigreg,
    participation_ratio_effective_dim,
    ptgs_entropy_adaptive_temperature,
    unbiased_pass_at_k,
)

__all__ = [
    "AnalyticalBandwidthReport",
    "DualStreamOverlapReport",
    "ProcrustesKey",
    "analyze_attention_memory_traffic",
    "analyze_dual_stream_lookahead_timeline",
    "chain_procrustes_keys",
    "elu_plus_one",
    "fit_orthogonal_procrustes_key",
    "reference_ark_selective_decode_np",
    "reference_dense_decode_np",
    "select_shared_kv_blocks_np",
    "tile_activation_rate",
]
