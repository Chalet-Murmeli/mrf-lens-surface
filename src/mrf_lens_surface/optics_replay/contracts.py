"""Contracts for parity fuzzing, rollback replay, and bounded-memory benchmarking."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any


@dataclass(frozen=True)
class FiveModeParityReport:
    """Outcome of comparing 5 reduction modes plus masked-edge invariance."""

    sample_count: int
    active_count: int
    masked_count: int
    micro_batch_size: int
    tolerance: float
    all_passed: bool
    mode_max_diffs: dict[str, float]
    masked_padding_diff: float
    weight_update_max_diff: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class RollbackReplayReport:
    """Verification receipt for concurrent calibration-rollback dirty-state isolation."""

    initial_version: int
    upgraded_version: int
    restored_version: int
    optimistic_lock_rejected: bool
    rolled_back_version_rejected: bool
    dirty_checkpoints_isolated: int
    dirty_flags_isolated: int
    post_rollback_commit_ok: bool
    idempotent_replay_deduplicated: bool
    all_passed: bool

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class BoundedMemoryBenchResult:
    """Throughput and tracemalloc peak memory metrics for streaming micro-batch reduction."""

    items: int
    batches: int
    micro_batch_size: int
    active_processed: int
    elapsed_ms: float
    items_per_sec: float
    peak_traced_kib: float
    memory_per_item_bytes: float
    final_rmse_nm: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "items": self.items, "batches": self.batches, "micro_batch_size": self.micro_batch_size,
            "active_processed": self.active_processed, "elapsed_ms": round(self.elapsed_ms, 3),
            "items_per_sec": round(self.items_per_sec, 1), "peak_traced_kib": round(self.peak_traced_kib, 2),
            "memory_per_item_bytes": round(self.memory_per_item_bytes, 2), "final_rmse_nm": round(self.final_rmse_nm, 6),
        }
