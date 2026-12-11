"""Deterministic multi-annulus shard reducer with exact 5-mode numerical parity."""

from .contracts import (
    FIXED_SCALE_DIGITS,
    ParityComparisonResult,
    ReductionSummary,
    ShardPartialSum,
)
from .service import (
    RibbonShardReducer,
    compare_reduction_summaries,
    empty_partial_sum,
    finalize_partial_sum,
    merge_partial_sums,
    reduce_annulus_shard,
)

__all__ = [
    "FIXED_SCALE_DIGITS",
    "ParityComparisonResult",
    "ReductionSummary",
    "RibbonShardReducer",
    "ShardPartialSum",
    "compare_reduction_summaries",
    "empty_partial_sum",
    "finalize_partial_sum",
    "merge_partial_sums",
    "reduce_annulus_shard",
]
