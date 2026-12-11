"""Contracts for dwell-time removal-rate weight updates and residual predictions."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

from mrf_lens_surface.polish_ckpt.contracts import ScanCommitReceipt, SurfaceCheckpoint


@dataclass(frozen=True)
class DwellUpdateConfig:
    """Hyperparameters for gradient clipping, regularization, and LR decay."""

    base_lr: float = 0.08
    decay_rate: float = 0.15
    min_lr: float = 0.005
    max_grad_norm: float = 5.0
    l2_lambda: float = 1e-4
    feature_dim: int = 5


@dataclass(frozen=True)
class DwellModelState:
    """In-memory view of the linear MRF removal-rate model parameters."""

    calibration_version: int
    step: int
    weights: tuple[float, ...]
    bias: float

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["weights"] = list(self.weights)
        return data


@dataclass(frozen=True)
class DwellUpdateOutcome:
    """Result of one deterministic dwell-sensitivity parameter update."""

    previous_state: DwellModelState
    updated_state: DwellModelState
    raw_grad_norm: float
    clipped_grad_norm: float
    was_clipped: bool
    effective_lr: float
    checkpoint: SurfaceCheckpoint | None = None
    commit_receipt: ScanCommitReceipt | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "previous_state": self.previous_state.to_dict(),
            "updated_state": self.updated_state.to_dict(),
            "raw_grad_norm": self.raw_grad_norm,
            "clipped_grad_norm": self.clipped_grad_norm,
            "was_clipped": self.was_clipped,
            "effective_lr": self.effective_lr,
            "checkpoint": self.checkpoint.to_dict() if self.checkpoint else None,
            "commit_receipt": self.commit_receipt.to_dict() if self.commit_receipt else None,
        }


@dataclass(frozen=True)
class SurfacePrediction:
    """Per-annulus predicted vs measured RMS removal and signed residual error."""

    canonical_key: str
    lens_serial: str
    annulus_zone: str
    predicted_removal_nm: float
    measured_removal_nm: float
    residual_nm: float
    effective_weight: float
