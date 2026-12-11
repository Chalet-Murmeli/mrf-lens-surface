"""Unit tests for fluid_norm: large-offset centering, sentinel isolation, zero-variance guard."""

from __future__ import annotations

import math
import unittest

from mrf_lens_surface.fluid_norm.contracts import FluidNormConfig
from mrf_lens_surface.fluid_norm.service import (
    FluidNormalizerService,
    fit_shifted_channel_stats,
    is_interferometer_sentinel,
)
from mrf_lens_surface.polish_ckpt.contracts import CalibrationVersionError
from mrf_lens_surface.polish_ckpt.service import PolishCheckpointStore
from mrf_lens_surface.ring_capture.contracts import AnnulusScanSample
from mrf_lens_surface.ring_capture.service import capture_annulus_stream


def _make_sample(
    idx: int,
    *,
    wheel_rpm: float | None = None,
    coil_current_a: float | None = None,
    ribbon_height_mm: float | None = None,
    immersion_depth_um: float | None = None,
    dwell_ms: float | None = None,
    rms_removal_nm: float = 20.0,
    masked_edge: bool = False,
) -> AnnulusScanSample:
    return AnnulusScanSample(
        lens_serial="ASP-L420-010",
        annulus_zone="Z02_MID",
        wheel_rpm=180.0 + idx * 2.0 if wheel_rpm is None else wheel_rpm,
        coil_current_a=12.0 + idx * 0.5 if coil_current_a is None else coil_current_a,
        ribbon_height_mm=1.6 + idx * 0.05 if ribbon_height_mm is None else ribbon_height_mm,
        immersion_depth_um=270.0 + idx * 5.0 if immersion_depth_um is None else immersion_depth_um,
        dwell_ms=40.0 + idx * 2.5 if dwell_ms is None else dwell_ms,
        pv_error_nm=35.0 + idx * 0.5,
        rms_removal_nm=rms_removal_nm,
        aperture_weight=1.0,
        masked_edge=masked_edge,
        scan_ts=1_730_000_000.0 + idx,
    )


class TestFluidNorm(unittest.TestCase):
    def test_large_offset_baseline_centering_preserves_sub_nanometer_variance(self) -> None:
        base_offset = 1_000_000_000.0
        deltas = (-0.3, -0.1, 0.1, 0.3)
        samples = [
            _make_sample(idx, ribbon_height_mm=base_offset + d)
            for idx, d in enumerate(deltas)
        ]
        slots, _ = capture_annulus_stream(samples)
        anchors, means, stds, zero_vars = fit_shifted_channel_stats(slots)
        self.assertAlmostEqual(anchors[2], base_offset + deltas[0], places=6)
        self.assertNotIn(2, zero_vars)
        expected_std = math.sqrt(sum(d * d for d in deltas) / len(deltas))
        self.assertAlmostEqual(stds[2], expected_std, places=10)
        self.assertAlmostEqual(means[2], 0.3, places=10)

    def test_zero_variance_channel_produces_safe_zero_normalized_values(self) -> None:
        store = PolishCheckpointStore(":memory:")
        try:
            normalizer = FluidNormalizerService(store, FluidNormConfig(variance_floor=1e-12))
            samples = [_make_sample(idx, wheel_rpm=185.0) for idx in range(6)]
            slots, _ = capture_annulus_stream(samples)
            cal = normalizer.fit_and_register(slots, note="const_wheel")
            normed, report = normalizer.normalize_slots(slots, calibration_version=cal.version)
            self.assertIn(0, report.zero_variance_channels)
            self.assertEqual(cal.stds[0], 0.0)
            self.assertTrue(all(item.features[0] == 0.0 for item in normed))
            self.assertTrue(all(math.isfinite(v) for item in normed for v in item.features))
        finally:
            store.close()

    def test_interferometer_sentinel_and_nan_dropouts_are_isolated(self) -> None:
        self.assertTrue(is_interferometer_sentinel(-9999.0))
        self.assertTrue(is_interferometer_sentinel(float("nan")))
        self.assertTrue(is_interferometer_sentinel(float("inf")))
        self.assertFalse(is_interferometer_sentinel(1_000_000_000.25))

        store = PolishCheckpointStore(":memory:")
        try:
            normalizer = FluidNormalizerService(store)
            samples = [_make_sample(i) for i in range(6)]
            samples.append(_make_sample(7, coil_current_a=-9999.0, dwell_ms=float("nan")))
            samples.append(_make_sample(8, rms_removal_nm=float("nan")))
            slots, _ = capture_annulus_stream(samples)
            cal = normalizer.fit_and_register(slots, note="sentinel_test")
            normed, report = normalizer.normalize_slots(slots, calibration_version=cal.version)
            self.assertEqual(report.sentinel_repairs, 1)
            self.assertEqual(report.target_dropouts, 1)
            repaired_items = [item for item in normed if item.repaired_channels]
            self.assertEqual(len(repaired_items), 1)
            self.assertEqual(repaired_items[0].repaired_channels, (1, 4))
            self.assertEqual(repaired_items[0].features[1], 0.0)
            self.assertEqual(repaired_items[0].features[4], 0.0)
        finally:
            store.close()

    def test_masked_edge_slots_do_not_influence_fitted_calibration_or_outputs(self) -> None:
        store = PolishCheckpointStore(":memory:")
        try:
            normalizer = FluidNormalizerService(store)
            clean = [_make_sample(i) for i in range(5)]
            with_masked = list(clean) + [
                _make_sample(99, wheel_rpm=9500.0, coil_current_a=500.0, masked_edge=True)
            ]
            s_clean, _ = capture_annulus_stream(clean)
            s_mask, _ = capture_annulus_stream(with_masked)
            a1, m1, sd1, _ = fit_shifted_channel_stats(s_clean)
            a2, m2, sd2, _ = fit_shifted_channel_stats(s_mask)
            self.assertEqual(a1, a2)
            self.assertEqual(m1, m2)
            self.assertEqual(sd1, sd2)

            cal = normalizer.fit_and_register(s_mask)
            normed, rep = normalizer.normalize_slots(s_mask, calibration_version=cal.version)
            self.assertEqual(rep.masked_slots, 1)
            masked_norm = [n for n in normed if not n.active]
            self.assertEqual(masked_norm[0].features, (0.0, 0.0, 0.0, 0.0, 0.0))
            self.assertEqual(masked_norm[0].effective_weight, 0.0)
        finally:
            store.close()

    def test_rolled_back_calibration_version_is_rejected(self) -> None:
        store = PolishCheckpointStore(":memory:")
        try:
            normalizer = FluidNormalizerService(store)
            slots, _ = capture_annulus_stream([_make_sample(i) for i in range(5)])
            v1 = normalizer.fit_and_register(slots, note="v1")
            v2 = normalizer.fit_and_register(slots, note="v2")
            store.rollback_to_version(v1.version, reason="bad_fluid")
            with self.assertRaises(CalibrationVersionError):
                normalizer.normalize_slots(slots, calibration_version=v2.version)
            normed, rep = normalizer.normalize_slots(slots)
            self.assertEqual(rep.calibration_version, v1.version)
            self.assertEqual(len(normed), 5)
        finally:
            store.close()

    def test_fit_stats_are_order_invariant_across_permutations(self) -> None:
        samples = [_make_sample(i) for i in range(12)]
        s_fwd, _ = capture_annulus_stream(samples)
        s_rev, _ = capture_annulus_stream(list(reversed(samples)))
        self.assertEqual(fit_shifted_channel_stats(s_fwd), fit_shifted_channel_stats(s_rev))


if __name__ == "__main__":
    unittest.main()
