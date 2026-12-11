"""Contracts for exact fixed-point multi-annulus shard reduction."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

FIXED_SCALE_DIGITS = 12


@dataclass(frozen=True)
class ShardPartialSum:
    """Associative, commutative fixed-point sufficient statistics for one or more shards."""

    shard_id: str
    calibration_version: int
    feature_dim: int
    active_count: int
    masked_count: int
    weight_sum_scaled: int
    feature_sums_scaled: tuple[int, ...]
    target_sum_scaled: int
    grad_weights_scaled: tuple[int, ...]
    grad_bias_scaled: int
    sq_error_scaled: int
    pv_weighted_sum_scaled: int

    def to_serializable(self) -> dict[str, Any]:
        return {
            "shard_id": self.shard_id, "calibration_version": self.calibration_version,
            "feature_dim": self.feature_dim, "active_count": self.active_count,
            "masked_count": self.masked_count, "weight_sum_scaled": str(self.weight_sum_scaled),
            "feature_sums_scaled": [str(v) for v in self.feature_sums_scaled],
            "target_sum_scaled": str(self.target_sum_scaled),
            "grad_weights_scaled": [str(v) for v in self.grad_weights_scaled],
            "grad_bias_scaled": str(self.grad_bias_scaled),
            "sq_error_scaled": str(self.sq_error_scaled),
            "pv_weighted_sum_scaled": str(self.pv_weighted_sum_scaled),
        }

    @classmethod
    def from_serializable(cls, payload: dict[str, Any]) -> ShardPartialSum:
        return cls(
            shard_id=str(payload["shard_id"]), calibration_version=int(payload["calibration_version"]),
            feature_dim=int(payload["feature_dim"]), active_count=int(payload["active_count"]),
            masked_count=int(payload["masked_count"]), weight_sum_scaled=int(payload["weight_sum_scaled"]),
            feature_sums_scaled=tuple(int(v) for v in payload["feature_sums_scaled"]),
            target_sum_scaled=int(payload["target_sum_scaled"]),
            grad_weights_scaled=tuple(int(v) for v in payload["grad_weights_scaled"]),
            grad_bias_scaled=int(payload["grad_bias_scaled"]),
            sq_error_scaled=int(payload["sq_error_scaled"]),
            pv_weighted_sum_scaled=int(payload["pv_weighted_sum_scaled"]),
        )


@dataclass(frozen=True)
class ReductionSummary:
    """Finalized weighted means, loss, and exact gradients across merged shards."""

    calibration_version: int
    active_count: int
    masked_count: int
    total_effective_weight: float
    weighted_feature_means: tuple[float, ...]
    weighted_target_mean: float
    weighted_pv_mean_nm: float
    grad_weights: tuple[float, ...]
    grad_bias: float
    weighted_mse_nm2: float
    weighted_rmse_nm: float

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["weighted_feature_means"] = list(self.weighted_feature_means)
        data["grad_weights"] = list(self.grad_weights)
        return data


@dataclass(frozen=True)
class ParityComparisonResult:
    """Max absolute deviation across two reduction modes."""

    reference_mode: str
    candidate_mode: str
    max_abs_diff: float
    within_tolerance: bool
    tolerance: float
    field_diffs: dict[str, float]
