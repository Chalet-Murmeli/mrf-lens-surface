"""Persistence contracts for MRF fluid calibration versions and checkpoints."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any


class CalibrationVersionError(RuntimeError):
    """Raised on optimistic version mismatch or missing calibration version."""


class CommitConflictError(RuntimeError):
    """Raised when an existing batch_id is replayed with a different payload digest."""


@dataclass(frozen=True)
class FluidCalibrationSnapshot:
    """Versioned shift-invariant fluid normalization statistics persisted in SQLite."""

    version: int
    created_ts: float
    active: bool
    rolled_back: bool
    anchor_offsets: tuple[float, ...]
    means: tuple[float, ...]
    stds: tuple[float, ...]
    variance_floor: float
    note: str = ""

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["anchor_offsets"] = list(self.anchor_offsets)
        data["means"] = list(self.means)
        data["stds"] = list(self.stds)
        return data


@dataclass(frozen=True)
class SurfaceCheckpoint:
    """Version-pinned removal-rate linear model weights saved after a scan batch."""

    checkpoint_id: int
    calibration_version: int
    step: int
    weights: tuple[float, ...]
    bias: float
    grad_norm: float
    effective_weight: float
    active: bool
    created_ts: float
    batch_id: str

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["weights"] = list(self.weights)
        return data


@dataclass(frozen=True)
class ScanCommitReceipt:
    """Idempotent commit journal entry linking batch_id to its checkpoint."""

    commit_key: str
    batch_id: str
    payload_hash: str
    calibration_version: int
    checkpoint_id: int
    accepted_count: int
    masked_count: int
    cutoff_dropped: int
    created_ts: float
    deduplicated: bool = False

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class FlaggedAnnulusRecord:
    """Persisted record of an anomalous annulus zone quarantined or down-weighted."""

    flag_id: int
    batch_id: str
    calibration_version: int
    lens_serial: str
    annulus_zone: str
    scan_ts: float
    action: str
    severity: float
    reason: str
    active: bool

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class RollbackReceipt:
    """Audit receipt returned after atomic rollback to an earlier calibration version."""

    target_version: int
    previous_active_version: int
    deactivated_calibrations: int
    deactivated_checkpoints: int
    deactivated_flags: int
    restored_checkpoint_id: int | None
    reason: str
