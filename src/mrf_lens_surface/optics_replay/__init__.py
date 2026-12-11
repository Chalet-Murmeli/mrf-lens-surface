"""5-mode parity fuzzer, calibration rollback replay, and bounded-memory benchmark."""

from .contracts import (
    BoundedMemoryBenchResult,
    FiveModeParityReport,
    RollbackReplayReport,
)
from .service import (
    generate_aspheric_scan_dataset,
    run_bounded_memory_benchmark,
    run_calibration_rollback_replay,
    run_five_mode_parity_fuzz,
)

__all__ = [
    "BoundedMemoryBenchResult",
    "FiveModeParityReport",
    "RollbackReplayReport",
    "generate_aspheric_scan_dataset",
    "run_bounded_memory_benchmark",
    "run_calibration_rollback_replay",
    "run_five_mode_parity_fuzz",
]
