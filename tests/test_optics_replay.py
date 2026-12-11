"""Unit tests for optics_replay: 5-mode parity fuzzer, rollback replay, memory benchmark."""

from __future__ import annotations

from pathlib import Path
import tempfile
import unittest

from mrf_lens_surface.optics_replay.service import (
    generate_aspheric_scan_dataset,
    run_bounded_memory_benchmark,
    run_calibration_rollback_replay,
    run_five_mode_parity_fuzz,
)


class TestOpticsReplay(unittest.TestCase):
    def test_synthetic_dataset_generator_is_deterministic_and_covers_zones(self) -> None:
        a = generate_aspheric_scan_dataset(40, seed=1105, include_edge_masks=True)
        b = generate_aspheric_scan_dataset(40, seed=1105, include_edge_masks=True)
        self.assertEqual(a, b)
        self.assertEqual(len({item.annulus_zone for item in a}), 4)
        self.assertTrue(any(item.masked_edge for item in a))

    def test_five_mode_parity_fuzz_passes_with_zero_drift(self) -> None:
        report = run_five_mode_parity_fuzz(micro_batch_size=6, seed=1105, tolerance=1e-12)
        self.assertTrue(report.all_passed)
        self.assertEqual(report.masked_padding_diff, 0.0)
        self.assertEqual(report.weight_update_max_diff, 0.0)
        for mode_name, diff in report.mode_max_diffs.items():
            self.assertEqual(diff, 0.0, f"{mode_name} had non-zero drift {diff}")

    def test_five_mode_parity_fuzz_with_large_offset_baseline(self) -> None:
        dataset = generate_aspheric_scan_dataset(
            48,
            seed=2202,
            include_edge_masks=True,
            large_offset=1_000_000_000.0,
        )
        report = run_five_mode_parity_fuzz(dataset, micro_batch_size=5, seed=2202, tolerance=1e-12)
        self.assertTrue(report.all_passed)
        self.assertEqual(report.masked_padding_diff, 0.0)

    def test_calibration_rollback_replay_isolates_dirty_state_in_memory(self) -> None:
        rep = run_calibration_rollback_replay(":memory:")
        self.assertTrue(rep.all_passed)
        self.assertEqual(rep.initial_version, 1)
        self.assertEqual(rep.upgraded_version, 2)
        self.assertEqual(rep.restored_version, 1)
        self.assertTrue(rep.optimistic_lock_rejected)
        self.assertTrue(rep.rolled_back_version_rejected)
        self.assertGreaterEqual(rep.dirty_checkpoints_isolated, 1)
        self.assertGreaterEqual(rep.dirty_flags_isolated, 1)
        self.assertTrue(rep.idempotent_replay_deduplicated)

    def test_calibration_rollback_replay_on_sqlite_wal_file(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = Path(tmpdir) / "replay_wal.sqlite3"
            rep = run_calibration_rollback_replay(db_path)
            self.assertTrue(rep.all_passed)
            self.assertTrue(db_path.exists())

    def test_bounded_memory_benchmark_stays_fast_and_bounded(self) -> None:
        bench = run_bounded_memory_benchmark(items=300, batches=15, seed=1105)
        self.assertEqual(bench.items, 300)
        self.assertGreater(bench.active_processed, 200)
        self.assertGreater(bench.items_per_sec, 100.0)
        self.assertLess(bench.peak_traced_kib, 2048.0)


if __name__ == "__main__":
    unittest.main()
