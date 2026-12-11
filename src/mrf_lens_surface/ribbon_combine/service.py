"""Deterministic fixed-point shard reducer guaranteeing 5-mode numerical parity."""

from __future__ import annotations

import math
from typing import Iterable, Sequence

from mrf_lens_surface.fluid_norm.contracts import NormalizedAnnulusSample

from .contracts import (
    FIXED_SCALE_DIGITS, ParityComparisonResult, ReductionSummary, ShardPartialSum,
)

_SCALE_INT = 10**FIXED_SCALE_DIGITS
_SCALE_FLOAT = float(_SCALE_INT)


def _scale_exact(value: float) -> int:
    return int(round(value * _SCALE_FLOAT))


def empty_partial_sum(*, calibration_version: int, feature_dim: int = 5, shard_id: str = "empty") -> ShardPartialSum:
    """Create the additive identity element for fixed-point shard merging."""
    zeros = tuple(0 for _ in range(feature_dim))
    return ShardPartialSum(shard_id, calibration_version, feature_dim, 0, 0, 0, zeros, 0, zeros, 0, 0, 0)


def reduce_annulus_shard(
    samples: Sequence[NormalizedAnnulusSample], *, weights: Sequence[float], bias: float,
    calibration_version: int | None = None, shard_id: str = "shard",
) -> ShardPartialSum:
    """Reduce a shard of normalized samples into exact fixed-point sufficient statistics."""
    dim = len(weights)
    if dim == 0:
        raise ValueError("weights must be non-empty")
    if not samples:
        return empty_partial_sum(calibration_version=calibration_version or 0, feature_dim=dim, shard_id=shard_id)

    inferred_ver = calibration_version if calibration_version is not None else samples[0].calibration_version
    ordered = sorted(samples, key=lambda item: item.canonical_key)
    w_tuple = tuple(float(w) for w in weights)
    b_val = float(bias)

    active_count = 0
    masked_count = 0
    weight_sum = 0
    feat_sums = [0] * dim
    target_sum = 0
    grad_w_sums = [0] * dim
    grad_b_sum = 0
    sq_err_sum = 0
    pv_sum = 0

    for sample in ordered:
        if sample.calibration_version != inferred_ver:
            raise ValueError(f"calibration version mismatch in shard '{shard_id}': expected {inferred_ver}, got {sample.calibration_version}")
        if len(sample.features) != dim:
            raise ValueError(f"sample feature dim {len(sample.features)} != {dim}")
        if not sample.active or sample.effective_weight <= 0.0 or not math.isfinite(sample.effective_weight):
            masked_count += 1
            continue

        active_count += 1
        aw = float(sample.effective_weight)
        feats = sample.features
        pred = math.fsum(w_tuple[j] * feats[j] for j in range(dim)) + b_val
        residual = pred - sample.target_removal_nm

        weight_sum += _scale_exact(aw)
        target_sum += _scale_exact(aw * sample.target_removal_nm)
        pv_sum += _scale_exact(aw * sample.pv_error_nm)
        grad_b_sum += _scale_exact(aw * residual)
        sq_err_sum += _scale_exact(aw * residual * residual)
        for j in range(dim):
            feat_sums[j] += _scale_exact(aw * feats[j])
            grad_w_sums[j] += _scale_exact(aw * residual * feats[j])

    return ShardPartialSum(
        shard_id, inferred_ver, dim, active_count, masked_count,
        weight_sum, tuple(feat_sums), target_sum, tuple(grad_w_sums),
        grad_b_sum, sq_err_sum, pv_sum,
    )


def merge_partial_sums(partials: Iterable[ShardPartialSum], *, merged_id: str = "merged") -> ShardPartialSum:
    """Combine multiple shard partial sums via exact associative integer addition."""
    items = list(partials)
    if not items:
        raise ValueError("cannot merge an empty iterable of ShardPartialSum")

    ver, dim = items[0].calibration_version, items[0].feature_dim
    active_count = masked_count = weight_sum = target_sum = grad_b_sum = sq_err_sum = pv_sum = 0
    feat_sums = [0] * dim
    grad_w_sums = [0] * dim

    for item in items:
        if item.calibration_version != ver:
            raise ValueError(f"cannot merge partial sums across calibration versions {ver} and {item.calibration_version}")
        if item.feature_dim != dim:
            raise ValueError(f"cannot merge partial sums with dims {dim} and {item.feature_dim}")
        active_count += item.active_count
        masked_count += item.masked_count
        weight_sum += item.weight_sum_scaled
        target_sum += item.target_sum_scaled
        grad_b_sum += item.grad_bias_scaled
        sq_err_sum += item.sq_error_scaled
        pv_sum += item.pv_weighted_sum_scaled
        for j in range(dim):
            feat_sums[j] += item.feature_sums_scaled[j]
            grad_w_sums[j] += item.grad_weights_scaled[j]

    return ShardPartialSum(
        merged_id, ver, dim, active_count, masked_count,
        weight_sum, tuple(feat_sums), target_sum, tuple(grad_w_sums),
        grad_b_sum, sq_err_sum, pv_sum,
    )


def finalize_partial_sum(partial: ShardPartialSum) -> ReductionSummary:
    """Convert exact fixed-point accumulators into normalized means and gradients."""
    dim = partial.feature_dim
    if partial.active_count == 0 or partial.weight_sum_scaled <= 0:
        zeros = tuple(0.0 for _ in range(dim))
        return ReductionSummary(partial.calibration_version, 0, partial.masked_count, 0.0, zeros, 0.0, 0.0, zeros, 0.0, 0.0, 0.0)

    w_tot = float(partial.weight_sum_scaled)
    feat_means = tuple(v / w_tot for v in partial.feature_sums_scaled)
    target_mean = partial.target_sum_scaled / w_tot
    pv_mean = partial.pv_weighted_sum_scaled / w_tot
    grad_w = tuple(v / w_tot for v in partial.grad_weights_scaled)
    grad_b = partial.grad_bias_scaled / w_tot
    mse = max(0.0, partial.sq_error_scaled / w_tot)
    return ReductionSummary(
        partial.calibration_version, partial.active_count, partial.masked_count,
        w_tot / _SCALE_FLOAT, feat_means, target_mean, pv_mean, grad_w, grad_b, mse, math.sqrt(mse),
    )


def compare_reduction_summaries(
    reference: ReductionSummary, candidate: ReductionSummary,
    *, reference_mode: str = "full_aperture", candidate_mode: str = "micro_batch", tolerance: float = 1e-12,
) -> ParityComparisonResult:
    """Measure element-wise maximum absolute deviation between two reduction summaries."""
    diffs = {
        "total_effective_weight": abs(reference.total_effective_weight - candidate.total_effective_weight),
        "weighted_target_mean": abs(reference.weighted_target_mean - candidate.weighted_target_mean),
        "weighted_pv_mean_nm": abs(reference.weighted_pv_mean_nm - candidate.weighted_pv_mean_nm),
        "grad_bias": abs(reference.grad_bias - candidate.grad_bias),
        "weighted_mse_nm2": abs(reference.weighted_mse_nm2 - candidate.weighted_mse_nm2),
        "weighted_rmse_nm": abs(reference.weighted_rmse_nm - candidate.weighted_rmse_nm),
        "weighted_feature_means": max((abs(a - b) for a, b in zip(reference.weighted_feature_means, candidate.weighted_feature_means)), default=0.0)
        if len(reference.weighted_feature_means) == len(candidate.weighted_feature_means) else float("inf"),
        "grad_weights": max((abs(a - b) for a, b in zip(reference.grad_weights, candidate.grad_weights)), default=0.0)
        if len(reference.grad_weights) == len(candidate.grad_weights) else float("inf"),
    }
    max_diff = max(diffs.values(), default=0.0)
    ok = max_diff <= tolerance and reference.active_count == candidate.active_count
    return ParityComparisonResult(reference_mode, candidate_mode, max_diff, ok, tolerance, diffs)


class RibbonShardReducer:
    """High-level reducer supporting 5 execution layouts with identical numeric outputs."""

    def reduce_single_stream(self, samples: Sequence[NormalizedAnnulusSample], *, weights: Sequence[float], bias: float, calibration_version: int) -> ReductionSummary:
        acc = empty_partial_sum(calibration_version=calibration_version, feature_dim=len(weights), shard_id="single")
        for idx, sample in enumerate(samples):
            part = reduce_annulus_shard((sample,), weights=weights, bias=bias, calibration_version=calibration_version, shard_id=f"single_{idx}")
            acc = merge_partial_sums((acc, part), merged_id="single")
        return finalize_partial_sum(acc)

    def reduce_micro_batches(self, samples: Sequence[NormalizedAnnulusSample], *, micro_batch_size: int, weights: Sequence[float], bias: float, calibration_version: int) -> ReductionSummary:
        if micro_batch_size <= 0:
            raise ValueError("micro_batch_size must be positive")
        partials = [
            reduce_annulus_shard(samples[s : s + micro_batch_size], weights=weights, bias=bias, calibration_version=calibration_version, shard_id=f"micro_{idx}")
            for idx, s in enumerate(range(0, len(samples), micro_batch_size))
        ]
        if not partials:
            return finalize_partial_sum(empty_partial_sum(calibration_version=calibration_version, feature_dim=len(weights)))
        return finalize_partial_sum(merge_partial_sums(partials, merged_id="micro_merged"))

    def reduce_annulus_sharded(self, samples: Sequence[NormalizedAnnulusSample], *, weights: Sequence[float], bias: float, calibration_version: int) -> tuple[ReductionSummary, dict[str, ShardPartialSum]]:
        by_zone: dict[str, list[NormalizedAnnulusSample]] = {}
        for sample in samples:
            by_zone.setdefault(sample.annulus_zone, []).append(sample)
        zone_partials = {
            zone: reduce_annulus_shard(by_zone[zone], weights=weights, bias=bias, calibration_version=calibration_version, shard_id=f"zone:{zone}")
            for zone in sorted(by_zone)
        }
        if not zone_partials:
            return finalize_partial_sum(empty_partial_sum(calibration_version=calibration_version, feature_dim=len(weights))), {}
        return finalize_partial_sum(merge_partial_sums(zone_partials.values(), merged_id="zone_merged")), zone_partials
