"""Data contracts for MRF annular polishing zone scan capture."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

FEATURE_FIELDS: tuple[str, ...] = (
    "wheel_rpm", "coil_current_a", "ribbon_height_mm", "immersion_depth_um", "dwell_ms",
)


@dataclass(frozen=True)
class AnnulusScanSample:
    """Single interferometric annular-zone dwell & removal measurement."""

    lens_serial: str
    annulus_zone: str
    wheel_rpm: float
    coil_current_a: float
    ribbon_height_mm: float
    immersion_depth_um: float
    dwell_ms: float
    pv_error_nm: float
    rms_removal_nm: float
    aperture_weight: float
    masked_edge: bool
    scan_ts: float

    def feature_tuple(self) -> tuple[float, ...]:
        return (self.wheel_rpm, self.coil_current_a, self.ribbon_height_mm, self.immersion_depth_um, self.dwell_ms)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class WindowCutoffConfig:
    """Configuration governing temporal cutoff and micro-batch slicing."""

    cutoff_ts: float | None = None
    micro_batch_size: int = 16
    min_aperture_weight: float = 0.0
    sort_canonically: bool = True


@dataclass(frozen=True)
class CapturedSlot:
    """Scan record annotated with deterministic coordinate key and active mask."""

    canonical_key: str
    sample: AnnulusScanSample
    effective_weight: float
    active: bool
    mask_reason: str = ""


@dataclass(frozen=True)
class CaptureBatchStats:
    """Summary counts produced during annular capture and window filtering."""

    total_received: int
    active_count: int
    masked_count: int
    cutoff_dropped: int
    total_effective_weight: float
    zone_counts: dict[str, int] = field(default_factory=dict)


@dataclass(frozen=True)
class CapturedMicroBatch:
    """Indexed micro-batch of captured annular slots ready for normalization."""

    batch_index: int
    slots: tuple[CapturedSlot, ...]
    active_slots: tuple[CapturedSlot, ...]
    stats: CaptureBatchStats
