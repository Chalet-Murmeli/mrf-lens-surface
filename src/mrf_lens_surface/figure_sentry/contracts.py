"""Contracts for mid-spatial-frequency ripple and outlier annulus arbitration."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any


@dataclass(frozen=True)
class FigureSentryConfig:
    """Thresholds controlling MAD-based ripple detection and weight attenuation."""

    downweight_sigma: float = 3.0
    quarantine_sigma: float = 5.5
    hard_pv_ceiling_nm: float = 450.0
    hard_removal_ceiling_nm: float = 350.0
    min_mad_nm: float = 2.5
    min_downweight_factor: float = 0.15


@dataclass(frozen=True)
class AnnulusVerdict:
    """Per-sample arbitration decision produced by figure_sentry."""

    canonical_key: str
    lens_serial: str
    annulus_zone: str
    scan_ts: float
    action: str
    severity: float
    weight_multiplier: float
    reason: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class SentryAuditReport:
    """Batch-level arbitration summary from figure_sentry."""

    calibration_version: int
    evaluated_count: int
    accepted_count: int
    downweighted_count: int
    quarantined_count: int
    pv_median_nm: float
    pv_robust_sigma_nm: float
    removal_median_nm: float
    removal_robust_sigma_nm: float
    verdicts: tuple[AnnulusVerdict, ...]

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data.pop("verdicts", None)
        data["flagged_verdicts"] = [v.to_dict() for v in self.verdicts if v.action != "accept"]
        return data
