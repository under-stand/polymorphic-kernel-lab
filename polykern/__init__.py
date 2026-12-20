"""Polymorphic Kernel Lab: Selective-Softmax Triton Kernels & Persistent Hot-Reload Harness."""

from polykern.fp8_and_eagle import (
    CrestFactorReport,
    L2PhaseTransitionPoint,
    SpeculativeBreakEvenReport,
    analyze_128k_l2_phase_transition,
    analyze_speculative_break_even,
    compute_crest_factor_report_np,
    fast_walsh_hadamard_np,
    max_char_ngram_jaccard,
    quantize_fp8_e4m3fn_np,
    reference_hadamard_ark_fp8_decode_np,
    walsh_hadamard_matrix_np,
)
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
    "CrestFactorReport",
    "DualStreamOverlapReport",
    "L2PhaseTransitionPoint",
    "ProcrustesKey",
    "SpeculativeBreakEvenReport",
    "analyze_128k_l2_phase_transition",
    "analyze_attention_memory_traffic",
    "analyze_dual_stream_lookahead_timeline",
    "analyze_speculative_break_even",
    "chain_procrustes_keys",
    "compute_crest_factor_report_np",
    "elu_plus_one",
    "fast_walsh_hadamard_np",
    "fit_orthogonal_procrustes_key",
    "max_char_ngram_jaccard",
    "quantize_fp8_e4m3fn_np",
    "reference_ark_selective_decode_np",
    "reference_dense_decode_np",
    "reference_hadamard_ark_fp8_decode_np",
    "select_shared_kv_blocks_np",
    "tile_activation_rate",
    "walsh_hadamard_matrix_np",
]
