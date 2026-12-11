"""Contracts for pre/post-polishing surface figure reconciliation and lens hold."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

STANDARD_ANNULUS_ZONES: tuple[str, ...] = ("Z01_CENTER", "Z02_MID", "Z03_OUTER", "Z04_MARGIN")
OUTER_ANNULUS_ZONES: tuple[str, ...] = ("Z03_OUTER", "Z04_MARGIN")

# Lens release decisions
DECISION_RELEASE = "RELEASE"
DECISION_LOCAL_RELEASE = "LOCAL_RELEASE"
DECISION_HOLD = "HOLD"

# System-adjudicated usable aperture scopes
SCOPE_FULL = "FULL"
SCOPE_LOCAL = "LOCAL"
SCOPE_NONE = "NONE"


@dataclass(frozen=True)
class LensHoldPolicy:
    """Thresholds deciding whether a polished aspheric lens is released or held."""

    max_pv_hold_nm: float = 180.0
    max_rmse_hold_nm: float = 45.0
    hold_quarantine_count: int = 1
    max_flagged_ratio: float = 0.25
    parity_tolerance: float = 1e-12
    required_zones: tuple[str, ...] = STANDARD_ANNULUS_ZONES
    outer_zones: tuple[str, ...] = OUTER_ANNULUS_ZONES


@dataclass(frozen=True)
class ZoneDriftMetric:
    """Per-annulus pre/post residual RMS and PV error drift."""

    annulus_zone: str
    active_samples: int
    total_weight: float
    pre_rmse_nm: float
    post_rmse_nm: float
    rmse_improvement_nm: float
    mean_pv_error_nm: float
    max_pv_error_nm: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class LensReconcileReport:
    """Reconciliation report and HOLD/LOCAL_RELEASE/RELEASE verdict for one aspheric lens."""

    lens_serial: str
    calibration_version: int
    checkpoint_step: int
    active_samples: int
    masked_samples: int
    pre_rmse_nm: float
    post_rmse_nm: float
    rmse_improvement_nm: float
    mean_pv_error_nm: float
    max_pv_error_nm: float
    parity_max_diff: float
    quarantined_count: int
    downweighted_count: int
    flagged_ratio: float
    decision: str
    hold_reasons: tuple[str, ...]
    zone_metrics: tuple[ZoneDriftMetric, ...]
    measured_zones: tuple[str, ...] = ()
    missing_zones: tuple[str, ...] = ()
    missing_outer_zones: tuple[str, ...] = ()
    usable_zones: tuple[str, ...] = ()
    release_scope: str = SCOPE_FULL
    full_release_allowed: bool = True
    pv_over_limit: bool = False
    figure_degraded: bool = False

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["hold_reasons"] = list(self.hold_reasons)
        data["zone_metrics"] = [z.to_dict() for z in self.zone_metrics]
        data["measured_zones"] = list(self.measured_zones)
        data["missing_zones"] = list(self.missing_zones)
        data["missing_outer_zones"] = list(self.missing_outer_zones)
        data["usable_zones"] = list(self.usable_zones)
        return data


@dataclass(frozen=True)
class ModelUpdateGate:
    """Batch-level gate deciding whether scan results may rewrite the online dwell model."""

    blocked: bool
    blocking_lenses: tuple[str, ...]
    reasons: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "blocked": self.blocked,
            "blocking_lenses": list(self.blocking_lenses),
            "reasons": list(self.reasons),
        }


@dataclass(frozen=True)
class StoreReconcileSummary:
    """Active calibration, checkpoint, and held-lens summary queried from SQLite WAL."""

    active_calibration_version: int | None
    checkpoint_step: int
    checkpoint_id: int | None
    total_active_flags: int
    quarantined_lenses: tuple[str, ...]
    downweighted_lenses: tuple[str, ...]
    lens_decisions: dict[str, str]
    model_calibration_version: int | None = None
    held_lenses: tuple[str, ...] = ()
    locally_released_lenses: tuple[str, ...] = ()
    persisted_decision_count: int = 0

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["quarantined_lenses"] = list(self.quarantined_lenses)
        data["downweighted_lenses"] = list(self.downweighted_lenses)
        data["held_lenses"] = list(self.held_lenses)
        data["locally_released_lenses"] = list(self.locally_released_lenses)
        return data
