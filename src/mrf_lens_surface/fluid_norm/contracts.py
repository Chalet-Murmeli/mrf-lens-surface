"""Contracts for shift-invariant MRF process feature normalization."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

from mrf_lens_surface.ring_capture.contracts import FEATURE_FIELDS

DEFAULT_SENTINELS: tuple[float, ...] = (-9999.0, 99999.0, -99999.0)


@dataclass(frozen=True)
class FeatureBasisSpec:
    """Ordered process feature basis used across normalization and reduction."""

    feature_names: tuple[str, ...] = FEATURE_FIELDS
    nonnegative_indices: tuple[int, ...] = (0, 1, 2, 3, 4)

    @property
    def dim(self) -> int:
        return len(self.feature_names)


@dataclass(frozen=True)
class FluidNormConfig:
    """Configuration for sentinel isolation, variance floor, and feature clamping."""

    variance_floor: float = 1e-12
    sentinel_values: tuple[float, ...] = DEFAULT_SENTINELS
    sentinel_abs_tol: float = 1e-6
    normalized_clip: float = 25.0
    basis: FeatureBasisSpec = FeatureBasisSpec()


@dataclass(frozen=True)
class NormalizedAnnulusSample:
    """Normalized annular scan ready for deterministic reduction and sentry scoring."""

    canonical_key: str
    lens_serial: str
    annulus_zone: str
    scan_ts: float
    calibration_version: int
    features: tuple[float, ...]
    pv_error_nm: float
    target_removal_nm: float
    effective_weight: float
    active: bool
    sentinel_repaired: bool = False
    repaired_channels: tuple[int, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["features"] = list(self.features)
        data["repaired_channels"] = list(self.repaired_channels)
        return data


@dataclass(frozen=True)
class NormalizationReport:
    """Diagnostic telemetry emitted alongside normalized annular samples."""

    calibration_version: int
    total_slots: int
    active_slots: int
    masked_slots: int
    sentinel_repairs: int
    target_dropouts: int
    zero_variance_channels: tuple[int, ...]
