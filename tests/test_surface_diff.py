"""Unit tests for surface_diff: pre/post drift metrics and anomalous lens hold decisions."""

from __future__ import annotations

import unittest

from mrf_lens_surface.dwell_update.contracts import DwellModelState
from mrf_lens_surface.figure_sentry.contracts import AnnulusVerdict, SentryAuditReport
from mrf_lens_surface.fluid_norm.contracts import NormalizedAnnulusSample
from mrf_lens_surface.polish_ckpt.service import PolishCheckpointStore
from mrf_lens_surface.surface_diff.contracts import LensHoldPolicy
from mrf_lens_surface.surface_diff.service import (
    SurfaceDiffService,
    compute_lens_reconcile_report,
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
            _sample(3, zone="Z04_MARGIN", target_nm=999.0, active=False),
        ]
        pre = DwellModelState(calibration_version=1, step=0, weights=(0.0, 0.0, 0.0, 0.0, 0.0), bias=10.0)
        post = DwellModelState(calibration_version=1, step=1, weights=(2.0, 0.0, 0.0, 0.0, 0.0), bias=16.0)
        report = compute_lens_reconcile_report("ASP-L420-001", samples, pre_state=pre, post_state=post)
        self.assertEqual(report.decision, "RELEASE")
        self.assertEqual(report.active_samples, 2)
        self.assertEqual(report.masked_samples, 1)
        self.assertGreater(report.pre_rmse_nm, report.post_rmse_nm)
        self.assertAlmostEqual(report.post_rmse_nm, 0.0, places=12)
        self.assertEqual(len(report.zone_metrics), 2)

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


if __name__ == "__main__":
    unittest.main()
