"""Aspheric optical lens MRF annular-zone micro-batch aggregation and surface modeling."""

from .dwell_update import DwellModelState, DwellUpdateConfig, DwellUpdaterService
from .figure_sentry import FigureSentryConfig, FigureSentryService
from .fluid_norm import FluidNormConfig, FluidNormalizerService
from .optics_replay import (
    generate_aspheric_scan_dataset,
    run_bounded_memory_benchmark,
    run_calibration_rollback_replay,
    run_five_mode_parity_fuzz,
)
from .polish_ckpt import PolishCheckpointStore
from .ribbon_combine import RibbonShardReducer
from .ring_capture import AnnulusScanSample, WindowCutoffConfig, capture_annulus_stream
from .surface_diff import LensHoldPolicy, SurfaceDiffService

__all__ = [
    "AnnulusScanSample",
    "DwellModelState",
    "DwellUpdateConfig",
    "DwellUpdaterService",
    "FigureSentryConfig",
    "FigureSentryService",
    "FluidNormConfig",
    "FluidNormalizerService",
    "LensHoldPolicy",
    "PolishCheckpointStore",
    "RibbonShardReducer",
    "SurfaceDiffService",
    "WindowCutoffConfig",
    "capture_annulus_stream",
    "generate_aspheric_scan_dataset",
    "run_bounded_memory_benchmark",
    "run_calibration_rollback_replay",
    "run_five_mode_parity_fuzz",
]
