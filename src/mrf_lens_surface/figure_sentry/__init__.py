"""Mid-spatial-frequency ripple and outlier annulus quarantine/down-weight arbitration."""

from .contracts import (
    AnnulusVerdict,
    FigureSentryConfig,
    SentryAuditReport,
)
from .service import (
    FigureSentryService,
    compute_median_mad,
    evaluate_ripple_verdicts,
)

__all__ = [
    "AnnulusVerdict",
    "FigureSentryConfig",
    "FigureSentryService",
    "SentryAuditReport",
    "compute_median_mad",
    "evaluate_ripple_verdicts",
]
