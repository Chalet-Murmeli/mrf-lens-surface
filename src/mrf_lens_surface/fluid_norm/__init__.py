"""Shift-invariant MRF fluid feature normalization with sentinel isolation and version pinning."""

from .contracts import (
    DEFAULT_SENTINELS,
    FeatureBasisSpec,
    FluidNormConfig,
    NormalizationReport,
    NormalizedAnnulusSample,
)
from .service import (
    FluidNormalizerService,
    fit_shifted_channel_stats,
    is_interferometer_sentinel,
)

__all__ = [
    "DEFAULT_SENTINELS",
    "FeatureBasisSpec",
    "FluidNormConfig",
    "FluidNormalizerService",
    "NormalizationReport",
    "NormalizedAnnulusSample",
    "fit_shifted_channel_stats",
    "is_interferometer_sentinel",
]
