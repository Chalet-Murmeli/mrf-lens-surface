"""Unit tests for polish_ckpt: SQLite WAL persistence, optimistic locking, rollback, idempotency."""

from __future__ import annotations

from pathlib import Path
import tempfile
import threading
import unittest

from mrf_lens_surface.polish_ckpt.contracts import (
    CalibrationVersionError,
    CommitConflictError,
    LensDecisionEntry,
)
from mrf_lens_surface.polish_ckpt.service import PolishCheckpointStore


class TestPolishCkpt(unittest.TestCase):
    def test_wal_file_store_creates_schema_and_persists_calibrations(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = Path(tmpdir) / "mrf_wal.sqlite3"
            store = PolishCheckpointStore(db_path)
            try:
                cal = store.save_calibration(
                    [180.0, 12.0, 1.6, 280.0, 40.0],
                    [0.0] * 5,
                    [10.0, 1.0, 0.1, 20.0, 5.0],
                    note="wal_init",
                )
                self.assertEqual(cal.version, 1)
                self.assertTrue(cal.active)
            finally:
                store.close()

            reopened = PolishCheckpointStore(db_path)
            try:
                active = reopened.get_active_calibration()
                self.assertIsNotNone(active)
                self.assertEqual(active.version, 1)
                self.assertEqual(active.note, "wal_init")
            finally:
                reopened.close()

    def test_optimistic_version_lock_rejects_stale_calibration_and_commit(self) -> None:
        store = PolishCheckpointStore(":memory:")
        try:
            v1 = store.save_calibration([0.0] * 5, [0.0] * 5, [1.0] * 5, note="v1")
            v2 = store.save_calibration(
                [0.0] * 5, [0.0] * 5, [1.0] * 5, note="v2", expected_version=v1.version
            )
            self.assertEqual(v2.version, 2)
            with self.assertRaises(CalibrationVersionError):
                store.save_calibration(
                    [0.0] * 5, [0.0] * 5, [1.0] * 5, note="stale", expected_version=v1.version
                )
            with self.assertRaises(CalibrationVersionError):
                store.commit_surface_update(
                    batch_id="stale-commit",
                    payload_hash="h1",
                    calibration_version=v2.version,
                    step=1,
                    weights=[0.1] * 5,
                    bias=1.0,
                    grad_norm=0.5,
                    effective_weight=4.0,
                    accepted_count=4,
                    masked_count=0,
                    cutoff_dropped=0,
                    expected_version=v1.version,
                )
        finally:
            store.close()

    def test_idempotent_commit_deduplicates_and_rejects_conflicting_payload(self) -> None:
        store = PolishCheckpointStore(":memory:")
        try:
            v1 = store.save_calibration([0.0] * 5, [0.0] * 5, [1.0] * 5)
            ckpt1, rec1 = store.commit_surface_update(
                batch_id="batch-idem-1",
                payload_hash="digest-aaa",
                calibration_version=v1.version,
                step=1,
                weights=[0.2] * 5,
                bias=15.0,
                grad_norm=1.1,
                effective_weight=8.0,
                accepted_count=8,
                masked_count=1,
                cutoff_dropped=0,
                expected_version=v1.version,
            )
            ckpt2, rec2 = store.commit_surface_update(
                batch_id="batch-idem-1",
                payload_hash="digest-aaa",
                calibration_version=v1.version,
                step=2,
                weights=[0.9] * 5,
                bias=99.0,
                grad_norm=9.9,
                effective_weight=8.0,
                accepted_count=8,
                masked_count=1,
                cutoff_dropped=0,
                expected_version=v1.version,
            )
            self.assertFalse(rec1.deduplicated)
            self.assertTrue(rec2.deduplicated)
            self.assertEqual(ckpt1.checkpoint_id, ckpt2.checkpoint_id)
            self.assertEqual(ckpt2.step, 1)

            with self.assertRaises(CommitConflictError):
                store.commit_surface_update(
                    batch_id="batch-idem-1",
                    payload_hash="digest-DIFFERENT",
                    calibration_version=v1.version,
                    step=2,
                    weights=[0.2] * 5,
                    bias=15.0,
                    grad_norm=1.1,
                    effective_weight=8.0,
                    accepted_count=8,
                    masked_count=0,
                    cutoff_dropped=0,
                )
        finally:
            store.close()

    def test_rollback_isolates_newer_calibrations_checkpoints_and_flags(self) -> None:
        store = PolishCheckpointStore(":memory:")
        try:
            v1 = store.save_calibration([0.0] * 5, [0.0] * 5, [1.0] * 5, note="v1")
            ckpt_v1, _ = store.commit_surface_update(
                batch_id="b-v1",
                payload_hash="d1",
                calibration_version=v1.version,
                step=1,
                weights=[0.1] * 5,
                bias=10.0,
                grad_norm=0.8,
                effective_weight=5.0,
                accepted_count=5,
                masked_count=0,
                cutoff_dropped=0,
            )
            v2 = store.save_calibration([1.0] * 5, [0.0] * 5, [2.0] * 5, note="v2")
            store.commit_surface_update(
                batch_id="b-v2",
                payload_hash="d2",
                calibration_version=v2.version,
                step=1,
                weights=[0.9] * 5,
                bias=22.0,
                grad_norm=3.2,
                effective_weight=5.0,
                accepted_count=5,
                masked_count=0,
                cutoff_dropped=0,
            )
            store.record_flagged_annuli(
                batch_id="b-v2",
                calibration_version=v2.version,
                entries=[("ASP-L420-001", "Z03_OUTER", 100.0, "quarantine", 9.0, "pv_spike")],
            )

            rb = store.rollback_to_version(v1.version, reason="isolate_v2")
            self.assertEqual(rb.target_version, v1.version)
            self.assertEqual(rb.deactivated_calibrations, 1)
            self.assertEqual(rb.deactivated_checkpoints, 1)
            self.assertEqual(rb.deactivated_flags, 1)
            self.assertEqual(rb.restored_checkpoint_id, ckpt_v1.checkpoint_id)

            self.assertEqual(store.get_active_calibration().version, v1.version)
            self.assertTrue(store.get_calibration(v2.version).rolled_back)
            self.assertEqual(store.get_latest_checkpoint().checkpoint_id, ckpt_v1.checkpoint_id)
            self.assertEqual(len(store.list_flagged_annuli(active_only=True)), 0)
            self.assertEqual(len(store.list_flagged_annuli(active_only=False)), 1)
        finally:
            store.close()

    def test_rollback_missing_version_raises_version_error(self) -> None:
        store = PolishCheckpointStore(":memory:")
        try:
            with self.assertRaises(CalibrationVersionError):
                store.rollback_to_version(99)
        finally:
            store.close()

    def _decision_entry(self, version: int, *, lens: str = "ASP-L420-001", step: int = 1) -> LensDecisionEntry:
        return LensDecisionEntry(
            lens_serial=lens, calibration_version=version, checkpoint_step=step, decision="HOLD",
            release_scope="NONE", full_release_allowed=False, model_update_blocked=True,
            pre_rmse_nm=10.0, post_rmse_nm=12.5, max_pv_error_nm=240.0,
            measured_zones=("Z01_CENTER", "Z02_MID"), missing_zones=("Z03_OUTER", "Z04_MARGIN"),
            usable_zones=(), hold_reasons=("max_pv_error_nm=240.00>180.0",),
        )

    def test_lens_decisions_are_idempotent_and_conflict_on_payload_mismatch(self) -> None:
        store = PolishCheckpointStore(":memory:")
        try:
            v1 = store.save_calibration([0.0] * 5, [0.0] * 5, [1.0] * 5, note="v1")
            entry = self._decision_entry(v1.version)
            first = store.record_lens_decisions(batch_id="b-hold", payload_hash="h-1", entries=[entry])
            replay = store.record_lens_decisions(batch_id="b-hold", payload_hash="h-1", entries=[entry])
            self.assertEqual(len(first), 1)
            self.assertFalse(first[0].deduplicated)
            self.assertTrue(replay[0].deduplicated)
            self.assertEqual(first[0].decision_id, replay[0].decision_id)
            self.assertEqual(len(store.list_lens_decisions()), 1)

            with self.assertRaises(CommitConflictError):
                store.record_lens_decisions(batch_id="b-hold", payload_hash="h-DIFFERENT", entries=[entry])
            found = store.find_decisions_by_batch_id("b-hold")
            self.assertEqual(len(found), 1)
            self.assertEqual(found[0].decision, "HOLD")
            self.assertTrue(found[0].model_update_blocked)
        finally:
            store.close()

    def test_reconcile_snapshot_is_atomic_under_concurrent_rollback(self) -> None:
        store = PolishCheckpointStore(":memory:")
        try:
            v1 = store.save_calibration([0.0] * 5, [0.0] * 5, [1.0] * 5, note="v1")
            store.commit_surface_update(
                batch_id="b-v1", payload_hash="d1", calibration_version=v1.version, step=1,
                weights=[0.1] * 5, bias=10.0, grad_norm=0.8, effective_weight=5.0,
                accepted_count=5, masked_count=0, cutoff_dropped=0,
            )
            v2 = store.save_calibration([1.0] * 5, [0.0] * 5, [2.0] * 5, note="v2")
            store.commit_surface_update(
                batch_id="b-v2", payload_hash="d2", calibration_version=v2.version, step=1,
                weights=[0.9] * 5, bias=22.0, grad_norm=3.2, effective_weight=5.0,
                accepted_count=5, masked_count=0, cutoff_dropped=0,
            )
            store.record_lens_decisions(batch_id="b-v2", payload_hash="d2", entries=[self._decision_entry(v2.version)])

            stop = threading.Event()
            inconsistencies: list[tuple[int, int]] = []

            def toggle_rollback() -> None:
                target = v1.version
                while not stop.is_set():
                    store.rollback_to_version(target, reason="chaos")
                    target = v2.version if target == v1.version else v1.version

            def read_snapshots() -> None:
                while not stop.is_set():
                    snap = store.read_reconcile_snapshot()
                    if snap.active_calibration is not None and snap.latest_checkpoint is not None:
                        if snap.latest_checkpoint.calibration_version != snap.active_calibration.version:
                            inconsistencies.append(
                                (snap.active_calibration.version, snap.latest_checkpoint.calibration_version)
                            )
                    for record in snap.lens_decisions:
                        if snap.active_calibration is not None and record.calibration_version > snap.active_calibration.version:
                            inconsistencies.append((snap.active_calibration.version, record.calibration_version))

            workers = [threading.Thread(target=toggle_rollback) for _ in range(2)]
            readers = [threading.Thread(target=read_snapshots) for _ in range(4)]
            for thread in workers + readers:
                thread.start()
            threading.Event().wait(0.4)
            stop.set()
            for thread in workers + readers:
                thread.join(timeout=5)
            self.assertEqual(inconsistencies, [])
        finally:
            store.close()

    def test_list_calibrations_and_flags_filtered_by_lens_serial(self) -> None:
        store = PolishCheckpointStore(":memory:")
        try:
            v1 = store.save_calibration([0.0] * 5, [0.0] * 5, [1.0] * 5, note="first")
            v2 = store.save_calibration([0.0] * 5, [0.0] * 5, [1.0] * 5, note="second")
            store.record_flagged_annuli(
                batch_id="b1",
                calibration_version=v2.version,
                entries=[
                    ("ASP-L420-001", "Z01_CENTER", 1.0, "downweight", 3.5, "ripple"),
                    ("ASP-L420-002", "Z02_MID", 2.0, "quarantine", 7.1, "spike"),
                ],
            )
            self.assertEqual([c.version for c in store.list_calibrations()], [v1.version, v2.version])
            l1_flags = store.list_flagged_annuli(lens_serial="ASP-L420-001", active_only=True)
            self.assertEqual(len(l1_flags), 1)
            self.assertEqual(l1_flags[0].action, "downweight")
        finally:
            store.close()


if __name__ == "__main__":
    unittest.main()
