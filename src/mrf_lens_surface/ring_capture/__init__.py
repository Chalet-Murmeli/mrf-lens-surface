"""Annular scan micro-batching, aperture-edge masking, and scan-window cutoff."""

from .contracts import (
    FEATURE_FIELDS,
    AnnulusScanSample,
    CaptureBatchStats,
    CapturedMicroBatch,
    CapturedSlot,
    WindowCutoffConfig,
)
from .service import (
    build_canonical_slot_key,
    capture_annulus_stream,
    compute_payload_digest,
    group_by_annulus_zone,
    parse_scan_records,
    partition_micro_batches,
)

__all__ = [
    "FEATURE_FIELDS",
    "AnnulusScanSample",
    "CaptureBatchStats",
    "CapturedMicroBatch",
    "CapturedSlot",
    "WindowCutoffConfig",
    "build_canonical_slot_key",
    "capture_annulus_stream",
    "compute_payload_digest",
    "group_by_annulus_zone",
    "parse_scan_records",
    "partition_micro_batches",
]
