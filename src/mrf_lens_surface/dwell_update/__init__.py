"""Dwell-time sensitivity weight updates, L2 gradient clipping, and step-size decay."""

from .contracts import (
    DwellModelState,
    DwellUpdateConfig,
    DwellUpdateOutcome,
    SurfacePrediction,
)
from .service import (
    DwellUpdaterService,
    clip_gradient_vector,
    compute_decayed_step_size,
    predict_annulus_removal,
    predict_batch_residuals,
)

__all__ = [
    "DwellModelState",
    "DwellUpdateConfig",
    "DwellUpdateOutcome",
    "DwellUpdaterService",
    "SurfacePrediction",
    "clip_gradient_vector",
    "compute_decayed_step_size",
    "predict_annulus_removal",
    "predict_batch_residuals",
]
