"""Contracts for pre/post-polishing surface figure reconciliation and lens hold."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any


@dataclass(frozen=True)
class LensHoldPolicy:
    """Thresholds deciding whether a polished aspheric lens is released or held."""

    max_pv_hold_nm: float = 180.0
    max_rmse_hold_nm: float = 45.0
    hold_quarantine_count: int = 1
    max_flagged_ratio: float = 0.25
    parity_tolerance: float = 1e-12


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
    """Reconciliation report and HOLD/RELEASE verdict for one aspheric lens."""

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

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["hold_reasons"] = list(self.hold_reasons)
        data["zone_metrics"] = [z.to_dict() for z in self.zone_metrics]
        return data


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

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["quarantined_lenses"] = list(self.quarantined_lenses)
        data["downweighted_lenses"] = list(self.downweighted_lenses)
        return data
