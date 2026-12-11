"""Unit tests for surface_diff: pre/post drift metrics and anomalous lens hold decisions."""

from __future__ import annotations

from pathlib import Path
import tempfile
import unittest

from mrf_lens_surface.dwell_update.contracts import DwellModelState
from mrf_lens_surface.figure_sentry.contracts import AnnulusVerdict, SentryAuditReport
from mrf_lens_surface.fluid_norm.contracts import NormalizedAnnulusSample
from mrf_lens_surface.polish_ckpt.service import PolishCheckpointStore
from mrf_lens_surface.surface_diff.contracts import LensHoldPolicy
from mrf_lens_surface.surface_diff.service import (
    SurfaceDiffService,
    compute_lens_reconcile_report,
    evaluate_model_update_gate,
)


def _sample(
    idx: int,
    *,
    lens_serial: str = "ASP-L420-001",
    zone: str = "Z01_CENTER",
    pv_nm: float = 30.0,
    target_nm: float = 18.0,
    x0: float = 1.0,
    active: bool = True,
) -> NormalizedAnnulusSample:
    return NormalizedAnnulusSample(
        canonical_key=f"{lens_serial}:{zone}:{idx:04d}",
        lens_serial=lens_serial,
        annulus_zone=zone,
        scan_ts=1_730_000_000.0 + idx,
        calibration_version=1,
        features=(x0, 0.0, 0.0, 0.0, 0.0) if active else (0.0, 0.0, 0.0, 0.0, 0.0),
        pv_error_nm=pv_nm,
        target_removal_nm=target_nm,
        effective_weight=1.0 if active else 0.0,
        active=active,
    )


class TestSurfaceDiff(unittest.TestCase):
    def test_healthy_lens_shows_rmse_improvement_and_releases(self) -> None:
        samples = [
            _sample(1, zone="Z01_CENTER", target_nm=18.0, x0=1.0, pv_nm=28.0),
            _sample(2, zone="Z02_MID", target_nm=20.0, x0=2.0, pv_nm=32.0),
            _sample(3, zone="Z03_OUTER", target_nm=22.0, x0=3.0, pv_nm=30.0),
            _sample(4, zone="Z04_MARGIN", target_nm=24.0, x0=4.0, pv_nm=31.0),
            _sample(5, zone="Z04_MARGIN", target_nm=999.0, active=False),
        ]
        pre = DwellModelState(calibration_version=1, step=0, weights=(0.0, 0.0, 0.0, 0.0, 0.0), bias=10.0)
        post = DwellModelState(calibration_version=1, step=1, weights=(2.0, 0.0, 0.0, 0.0, 0.0), bias=16.0)
        report = compute_lens_reconcile_report("ASP-L420-001", samples, pre_state=pre, post_state=post)
        self.assertEqual(report.decision, "RELEASE")
        self.assertEqual(report.release_scope, "FULL")
        self.assertTrue(report.full_release_allowed)
        self.assertEqual(report.missing_zones, ())
        self.assertEqual(report.usable_zones, ("Z01_CENTER", "Z02_MID", "Z03_OUTER", "Z04_MARGIN"))
        self.assertEqual(report.active_samples, 4)
        self.assertEqual(report.masked_samples, 1)
        self.assertGreater(report.pre_rmse_nm, report.post_rmse_nm)
        self.assertAlmostEqual(report.post_rmse_nm, 0.0, places=12)
        self.assertEqual(len(report.zone_metrics), 4)

    def test_missing_outer_zones_yield_local_release_with_usable_range(self) -> None:
        samples = [
            _sample(1, zone="Z01_CENTER", target_nm=18.0, x0=1.0, pv_nm=28.0),
            _sample(2, zone="Z02_MID", target_nm=20.0, x0=2.0, pv_nm=32.0),
        ]
        pre = DwellModelState(calibration_version=1, step=0, weights=(0.0,) * 5, bias=10.0)
        post = DwellModelState(calibration_version=1, step=1, weights=(2.0, 0.0, 0.0, 0.0, 0.0), bias=16.0)
        report = compute_lens_reconcile_report("ASP-L420-001", samples, pre_state=pre, post_state=post)
        # Local figuring may proceed on the measured range, but full-mirror release lacks basis.
        self.assertEqual(report.decision, "LOCAL_RELEASE")
        self.assertEqual(report.release_scope, "LOCAL")
        self.assertFalse(report.full_release_allowed)
        self.assertEqual(report.measured_zones, ("Z01_CENTER", "Z02_MID"))
        self.assertEqual(report.missing_zones, ("Z03_OUTER", "Z04_MARGIN"))
        self.assertEqual(report.missing_outer_zones, ("Z03_OUTER", "Z04_MARGIN"))
        self.assertEqual(report.usable_zones, ("Z01_CENTER", "Z02_MID"))
        self.assertEqual(report.hold_reasons, ())

    def test_quality_hold_takes_precedence_over_missing_coverage(self) -> None:
        samples = [_sample(1, zone="Z01_CENTER", pv_nm=240.0, target_nm=18.0)]
        state = DwellModelState(calibration_version=1, step=1, weights=(0.0,) * 5, bias=18.0)
        report = compute_lens_reconcile_report("ASP-L420-001", samples, pre_state=state, post_state=state)
        self.assertEqual(report.decision, "HOLD")
        self.assertEqual(report.release_scope, "NONE")
        self.assertEqual(report.usable_zones, ())
        self.assertFalse(report.full_release_allowed)

    def test_lens_with_no_active_samples_is_held_for_insufficient_evidence(self) -> None:
        samples = [_sample(1, zone="Z03_OUTER", active=False)]
        state = DwellModelState(calibration_version=1, step=1, weights=(0.0,) * 5, bias=18.0)
        report = compute_lens_reconcile_report("ASP-L420-001", samples, pre_state=state, post_state=state)
        self.assertEqual(report.decision, "HOLD")
        self.assertTrue(any("insufficient_active_samples" in r for r in report.hold_reasons))

    def test_out_of_limit_degraded_lens_trips_model_update_gate(self) -> None:
        samples = [_sample(1, pv_nm=240.0, target_nm=18.0, x0=1.0)]
        pre = DwellModelState(calibration_version=1, step=1, weights=(0.0,) * 5, bias=10.0)
        post = DwellModelState(calibration_version=1, step=2, weights=(0.0,) * 5, bias=30.0)
        report = compute_lens_reconcile_report("ASP-L420-001", samples, pre_state=pre, post_state=post)
        self.assertTrue(report.pv_over_limit)
        self.assertTrue(report.figure_degraded)
        self.assertLess(report.rmse_improvement_nm, 0.0)
        gate = evaluate_model_update_gate([report])
        self.assertTrue(gate.blocked)
        self.assertEqual(gate.blocking_lenses, ("ASP-L420-001",))

    def test_over_limit_but_improving_lens_does_not_block_update(self) -> None:
        samples = [_sample(1, pv_nm=240.0, target_nm=18.0, x0=1.0)]
        pre = DwellModelState(calibration_version=1, step=1, weights=(0.0,) * 5, bias=10.0)
        post = DwellModelState(calibration_version=1, step=2, weights=(0.0,) * 5, bias=17.0)
        report = compute_lens_reconcile_report("ASP-L420-001", samples, pre_state=pre, post_state=post)
        self.assertTrue(report.pv_over_limit)
        self.assertFalse(report.figure_degraded)
        self.assertEqual(report.decision, "HOLD")
        gate = evaluate_model_update_gate([report])
        self.assertFalse(gate.blocked)

    def test_high_pv_error_triggers_lens_hold(self) -> None:
        samples = [_sample(1, pv_nm=240.0, target_nm=18.0)]
        state = DwellModelState(calibration_version=1, step=1, weights=(0.0,) * 5, bias=18.0)
        report = compute_lens_reconcile_report(
            "ASP-L420-001",
            samples,
            pre_state=state,
            post_state=state,
            policy=LensHoldPolicy(max_pv_hold_nm=180.0),
        )
        self.assertEqual(report.decision, "HOLD")
        self.assertTrue(any("max_pv_error_nm" in r for r in report.hold_reasons))

    def test_quarantined_annulus_in_sentry_report_triggers_hold(self) -> None:
        samples = [_sample(i, pv_nm=30.0, target_nm=18.0) for i in range(4)]
        state = DwellModelState(calibration_version=1, step=1, weights=(0.0,) * 5, bias=18.0)
        sentry_rep = SentryAuditReport(
            calibration_version=1,
            evaluated_count=4,
            accepted_count=3,
            downweighted_count=0,
            quarantined_count=1,
            pv_median_nm=30.0,
            pv_robust_sigma_nm=2.5,
            removal_median_nm=18.0,
            removal_robust_sigma_nm=2.5,
            verdicts=(
                AnnulusVerdict("k0", "ASP-L420-001", "Z03_OUTER", 100.0, "quarantine", 8.5, 0.0, "spike"),
            ),
        )
        report = compute_lens_reconcile_report(
            "ASP-L420-001",
            samples,
            pre_state=state,
            post_state=state,
            sentry_report=sentry_rep,
        )
        self.assertEqual(report.decision, "HOLD")
        self.assertEqual(report.quarantined_count, 1)

    def test_parity_drift_above_tolerance_triggers_hold(self) -> None:
        samples = [_sample(1, pv_nm=25.0, target_nm=18.0)]
        state = DwellModelState(calibration_version=1, step=1, weights=(0.0,) * 5, bias=18.0)
        report = compute_lens_reconcile_report(
            "ASP-L420-001",
            samples,
            pre_state=state,
            post_state=state,
            parity_max_diff=1e-6,
            policy=LensHoldPolicy(parity_tolerance=1e-12),
        )
        self.assertEqual(report.decision, "HOLD")
        self.assertTrue(any("parity_drift" in r for r in report.hold_reasons))

    def test_reconcile_batch_sorts_reports_by_lens_serial(self) -> None:
        store = PolishCheckpointStore(":memory:")
        try:
            svc = SurfaceDiffService(store)
            samples = [
                _sample(1, lens_serial="ASP-L420-002", target_nm=18.0),
                _sample(2, lens_serial="ASP-L420-001", target_nm=18.0),
            ]
            state = DwellModelState(calibration_version=1, step=1, weights=(0.0,) * 5, bias=18.0)
            reports = svc.reconcile_batch(samples, pre_state=state, post_state=state)
            self.assertEqual([r.lens_serial for r in reports], ["ASP-L420-001", "ASP-L420-002"])
        finally:
            store.close()

    def test_summarize_store_reflects_active_flags_and_clears_after_rollback(self) -> None:
        store = PolishCheckpointStore(":memory:")
        try:
            v1 = store.save_calibration([0.0] * 5, [0.0] * 5, [1.0] * 5, note="v1")
            v2 = store.save_calibration([0.0] * 5, [0.0] * 5, [1.0] * 5, note="v2")
            store.record_flagged_annuli(
                batch_id="b2",
                calibration_version=v2.version,
                entries=[("ASP-L420-009", "Z02_MID", 10.0, "quarantine", 9.0, "ripple")],
            )
            svc = SurfaceDiffService(store)
            before = svc.summarize_store()
            self.assertEqual(before.active_calibration_version, v2.version)
            self.assertEqual(before.lens_decisions.get("ASP-L420-009"), "HOLD")

            store.rollback_to_version(v1.version, reason="cleanup")
            after = svc.summarize_store()
            self.assertEqual(after.active_calibration_version, v1.version)
            self.assertEqual(after.total_active_flags, 0)
            self.assertEqual(after.lens_decisions, {})
        finally:
            store.close()

    def test_persisted_hold_decisions_survive_restart_and_merge_into_summary(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = Path(tmpdir) / "mrf_decisions.sqlite3"
            store = PolishCheckpointStore(db_path)
            v1 = store.save_calibration([0.0] * 5, [0.0] * 5, [1.0] * 5, note="v1")
            svc = SurfaceDiffService(store)
            samples = [_sample(1, pv_nm=240.0, target_nm=18.0)]
            pre = DwellModelState(calibration_version=v1.version, step=0, weights=(0.0,) * 5, bias=10.0)
            post = DwellModelState(calibration_version=v1.version, step=1, weights=(0.0,) * 5, bias=30.0)
            reports = svc.reconcile_batch(samples, pre_state=pre, post_state=post)
            gate = svc.evaluate_update_gate(reports)
            self.assertTrue(gate.blocked)
            records = svc.persist_lens_decisions(
                batch_id="batch-hold-1", payload_hash="digest-1", reports=reports,
                model_update_blocked=gate.blocked, online_checkpoint_step=0,
            )
            self.assertEqual(len(records), 1)
            self.assertEqual(records[0].decision, "HOLD")
            self.assertTrue(records[0].model_update_blocked)
            store.close()

            # After a restart the HOLD conclusion is still queryable.
            reopened = PolishCheckpointStore(db_path)
            try:
                svc2 = SurfaceDiffService(reopened)
                summary = svc2.summarize_store()
                self.assertEqual(summary.lens_decisions.get("ASP-L420-001"), "HOLD")
                self.assertEqual(summary.held_lenses, ("ASP-L420-001",))
                self.assertEqual(summary.persisted_decision_count, 1)
                active = svc2.list_lens_decisions()
                self.assertEqual(len(active), 1)
                self.assertEqual(active[0].batch_id, "batch-hold-1")
            finally:
                reopened.close()

    def test_rollback_isolates_decisions_but_history_stays_traceable(self) -> None:
        store = PolishCheckpointStore(":memory:")
        try:
            v1 = store.save_calibration([0.0] * 5, [0.0] * 5, [1.0] * 5, note="v1")
            v2 = store.save_calibration([0.0] * 5, [0.0] * 5, [1.0] * 5, note="v2")
            svc = SurfaceDiffService(store)
            samples = [_sample(1, pv_nm=240.0, target_nm=18.0)]
            post = DwellModelState(calibration_version=v2.version, step=1, weights=(0.0,) * 5, bias=30.0)
            pre = DwellModelState(calibration_version=v2.version, step=0, weights=(0.0,) * 5, bias=10.0)
            reports = svc.reconcile_batch(samples, pre_state=pre, post_state=post)
            svc.persist_lens_decisions(
                batch_id="batch-v2-hold", payload_hash="digest-v2", reports=reports,
                model_update_blocked=True, online_checkpoint_step=0,
            )
            self.assertEqual(svc.summarize_store().held_lenses, ("ASP-L420-001",))

            receipt = store.rollback_to_version(v1.version, reason="isolate_v2")
            self.assertEqual(receipt.deactivated_decisions, 1)
            after = svc.summarize_store()
            self.assertEqual(after.held_lenses, ())
            self.assertEqual(after.persisted_decision_count, 0)
            # Historical verdicts remain queryable for audit even though isolated.
            history = svc.list_lens_decisions(active_only=False)
            self.assertEqual(len(history), 1)
            self.assertEqual(history[0].decision, "HOLD")
            self.assertFalse(history[0].active)
            self.assertEqual(history[0].calibration_version, v2.version)
        finally:
            store.close()


if __name__ == "__main__":
    unittest.main()
