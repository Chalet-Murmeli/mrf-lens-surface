"""Unit tests for figure_sentry: MSF ripple outlier quarantine and down-weight arbitration."""

from __future__ import annotations

import unittest

from mrf_lens_surface.figure_sentry.contracts import FigureSentryConfig
from mrf_lens_surface.figure_sentry.service import (
    FigureSentryService,
    compute_median_mad,
    evaluate_ripple_verdicts,
)
from mrf_lens_surface.fluid_norm.contracts import NormalizedAnnulusSample
from mrf_lens_surface.polish_ckpt.service import PolishCheckpointStore


def _norm(
    idx: int,
    *,
    pv_error_nm: float = 32.0,
    target_removal_nm: float = 18.0,
    weight: float = 1.0,
    active: bool = True,
) -> NormalizedAnnulusSample:
    return NormalizedAnnulusSample(
        canonical_key=f"ASP-L420-001:Z02_MID:{idx:04d}",
        lens_serial="ASP-L420-001",
        annulus_zone="Z02_MID",
        scan_ts=1_730_000_000.0 + idx,
        calibration_version=1,
        features=(0.1 * idx, -0.2, 0.3, 0.0, 0.4),
        pv_error_nm=pv_error_nm,
        target_removal_nm=target_removal_nm,
        effective_weight=weight if active else 0.0,
        active=active,
    )


class TestFigureSentry(unittest.TestCase):
    def test_median_mad_enforces_deterministic_scale_floor(self) -> None:
        med, sigma = compute_median_mad([30.0, 30.0, 30.0, 30.0], min_scale=2.5)
        self.assertEqual(med, 30.0)
        self.assertEqual(sigma, 2.5)

    def test_extreme_msf_ripple_outlier_is_quarantined_to_zero_weight(self) -> None:
        samples = [_norm(i, pv_error_nm=30.0 + (i % 3), target_removal_nm=18.0) for i in range(10)]
        samples.append(_norm(99, pv_error_nm=520.0, target_removal_nm=220.0))
        adjusted, report = evaluate_ripple_verdicts(samples)
        self.assertEqual(report.quarantined_count, 1)
        self.assertEqual(report.accepted_count, 10)
        quarantined = [s for s in adjusted if s.canonical_key.endswith("0099")][0]
        self.assertFalse(quarantined.active)
        self.assertEqual(quarantined.effective_weight, 0.0)

    def test_moderate_ripple_annulus_is_downweighted_deterministically(self) -> None:
        cfg = FigureSentryConfig(downweight_sigma=3.0, quarantine_sigma=6.0, min_mad_nm=2.5)
        samples = [_norm(i, pv_error_nm=30.0, target_removal_nm=18.0) for i in range(12)]
        # Deviation = 10.0 nm -> 10.0 / 2.5 = 4.0 sigma (between 3.0 and 6.0)
        samples.append(_norm(50, pv_error_nm=40.0, target_removal_nm=18.0, weight=1.2))
        adjusted, report = evaluate_ripple_verdicts(samples, cfg)
        self.assertEqual(report.downweighted_count, 1)
        self.assertEqual(report.quarantined_count, 0)
        target = [s for s in adjusted if s.canonical_key.endswith("0050")][0]
        self.assertTrue(target.active)
        self.assertAlmostEqual(target.effective_weight, 1.2 * (3.0 / 4.0), places=9)

    def test_masked_slots_bypass_sentry_and_remain_inactive(self) -> None:
        samples = [_norm(i) for i in range(6)]
        samples.append(_norm(77, pv_error_nm=999.0, target_removal_nm=999.0, active=False))
        adjusted, report = evaluate_ripple_verdicts(samples)
        self.assertEqual(report.evaluated_count, 6)
        self.assertEqual(report.quarantined_count, 0)
        masked = [s for s in adjusted if s.canonical_key.endswith("0077")][0]
        self.assertFalse(masked.active)

    def test_arbitrate_and_persist_writes_flagged_annuli_to_store(self) -> None:
        store = PolishCheckpointStore(":memory:")
        try:
            store.save_calibration([0.0] * 5, [0.0] * 5, [1.0] * 5, note="v1")
            sentry = FigureSentryService(store)
            samples = [_norm(i) for i in range(10)]
            samples.append(_norm(88, pv_error_nm=600.0, target_removal_nm=18.0))
            _, report = sentry.arbitrate_and_persist(samples, batch_id="sentry-b1", persist_flags=True)
            self.assertEqual(report.quarantined_count, 1)
            flags = store.list_flagged_annuli(active_only=True)
            self.assertEqual(len(flags), 1)
            self.assertEqual(flags[0].action, "quarantine")
            self.assertEqual(flags[0].batch_id, "sentry-b1")
        finally:
            store.close()

    def test_verdict_scoring_is_independent_of_input_order(self) -> None:
        samples = [_norm(i, pv_error_nm=30.0 + (i % 2)) for i in range(10)]
        samples.append(_norm(44, pv_error_nm=41.0))
        adj_a, rep_a = evaluate_ripple_verdicts(samples)
        adj_b, rep_b = evaluate_ripple_verdicts(list(reversed(samples)))
        self.assertEqual(rep_a.verdicts, rep_b.verdicts)
        map_a = {s.canonical_key: s.effective_weight for s in adj_a}
        map_b = {s.canonical_key: s.effective_weight for s in adj_b}
        self.assertEqual(map_a, map_b)


if __name__ == "__main__":
    unittest.main()
