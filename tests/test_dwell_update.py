"""Unit tests for dwell_update: gradient clipping, LR decay, residual prediction, commits."""

from __future__ import annotations

import math
import unittest

from mrf_lens_surface.dwell_update.contracts import DwellModelState, DwellUpdateConfig
from mrf_lens_surface.dwell_update.service import (
    DwellUpdaterService,
    clip_gradient_vector,
    compute_decayed_step_size,
    predict_annulus_removal,
    predict_batch_residuals,
)
from mrf_lens_surface.fluid_norm.contracts import NormalizedAnnulusSample
from mrf_lens_surface.polish_ckpt.service import PolishCheckpointStore
from mrf_lens_surface.ribbon_combine.contracts import ReductionSummary


def _summary(
    *,
    grad_w: tuple[float, ...] = (0.5, -0.4, 0.2, 0.1, -0.3),
    grad_b: float = -2.0,
    active_count: int = 10,
    total_weight: float = 10.0,
    cal_ver: int = 1,
) -> ReductionSummary:
    return ReductionSummary(
        calibration_version=cal_ver,
        active_count=active_count,
        masked_count=0,
        total_effective_weight=total_weight,
        weighted_feature_means=(0.0, 0.0, 0.0, 0.0, 0.0),
        weighted_target_mean=18.0,
        weighted_pv_mean_nm=32.0,
        grad_weights=grad_w,
        grad_bias=grad_b,
        weighted_mse_nm2=4.0,
        weighted_rmse_nm=2.0,
    )


class TestDwellUpdate(unittest.TestCase):
    def test_gradient_clipping_caps_exploding_l2_norm(self) -> None:
        cw, cb, raw_norm, clipped_norm, clipped = clip_gradient_vector(
            (300.0, -400.0, 0.0, 0.0, 0.0),
            0.0,
            max_grad_norm=5.0,
        )
        self.assertTrue(clipped)
        self.assertAlmostEqual(raw_norm, 500.0, places=9)
        self.assertAlmostEqual(clipped_norm, 5.0, places=9)
        self.assertAlmostEqual(cw[0], 3.0, places=9)
        self.assertAlmostEqual(cw[1], -4.0, places=9)
        self.assertEqual(cb, 0.0)

    def test_step_size_decay_monotonically_decreases_to_floor(self) -> None:
        lr0 = compute_decayed_step_size(0, base_lr=0.1, decay_rate=0.5, min_lr=0.01)
        lr5 = compute_decayed_step_size(5, base_lr=0.1, decay_rate=0.5, min_lr=0.01)
        lr999 = compute_decayed_step_size(9999, base_lr=0.1, decay_rate=0.5, min_lr=0.01)
        self.assertGreater(lr0, lr5)
        self.assertEqual(lr999, 0.01)

    def test_empty_reduction_keeps_weights_and_step_unchanged(self) -> None:
        store = PolishCheckpointStore(":memory:")
        try:
            updater = DwellUpdaterService(store)
            state = DwellModelState(calibration_version=1, step=3, weights=(0.1, 0.2, 0.3, 0.4, 0.5), bias=12.0)
            empty_sum = _summary(active_count=0, total_weight=0.0)
            out = updater.apply_reduction_pure(state, empty_sum)
            self.assertEqual(out.updated_state, state)
            self.assertEqual(out.raw_grad_norm, 0.0)
            self.assertFalse(out.was_clipped)
        finally:
            store.close()

    def test_pure_update_applies_l2_regularization_and_clipping(self) -> None:
        store = PolishCheckpointStore(":memory:")
        try:
            cfg = DwellUpdateConfig(base_lr=0.1, decay_rate=0.0, max_grad_norm=2.0, l2_lambda=0.01)
            updater = DwellUpdaterService(store, cfg)
            state = DwellModelState(calibration_version=1, step=0, weights=(1.0, 0.0, 0.0, 0.0, 0.0), bias=10.0)
            huge_sum = _summary(grad_w=(50.0, 0.0, 0.0, 0.0, 0.0), grad_b=0.0)
            out = updater.apply_reduction_pure(state, huge_sum)
            self.assertTrue(out.was_clipped)
            self.assertAlmostEqual(out.clipped_grad_norm, 2.0, places=9)
            self.assertAlmostEqual(out.updated_state.weights[0], 0.8, places=9)
            self.assertEqual(out.updated_state.step, 1)
        finally:
            store.close()

    def test_commit_reduction_update_is_idempotent_on_duplicate_batch_id(self) -> None:
        store = PolishCheckpointStore(":memory:")
        try:
            cal = store.save_calibration([0.0] * 5, [0.0] * 5, [1.0] * 5, note="v1")
            updater = DwellUpdaterService(store)
            summary = _summary(cal_ver=cal.version)
            out1 = updater.commit_reduction_update(
                batch_id="dwell-batch-01",
                payload_hash="hash-abc",
                summary=summary,
                expected_version=cal.version,
            )
            out2 = updater.commit_reduction_update(
                batch_id="dwell-batch-01",
                payload_hash="hash-abc",
                summary=summary,
                expected_version=cal.version,
            )
            self.assertIsNotNone(out1.commit_receipt)
            self.assertFalse(out1.commit_receipt.deduplicated)
            self.assertIsNotNone(out2.commit_receipt)
            self.assertTrue(out2.commit_receipt.deduplicated)
            self.assertEqual(out1.updated_state, out2.updated_state)
            self.assertEqual(out1.checkpoint.checkpoint_id, out2.checkpoint.checkpoint_id)
        finally:
            store.close()

    def test_predict_annulus_removal_and_batch_residuals(self) -> None:
        pred = predict_annulus_removal((1.0, -2.0, 0.5, 0.0, 3.0), (2.0, 1.0, 4.0, 0.0, -1.0), 10.0)
        self.assertTrue(math.isclose(pred, 9.0, abs_tol=1e-12))

        state = DwellModelState(calibration_version=1, step=1, weights=(2.0, 0.0, 0.0, 0.0, 0.0), bias=10.0)
        sample = NormalizedAnnulusSample(
            canonical_key="k1",
            lens_serial="ASP-L420-001",
            annulus_zone="Z01_CENTER",
            scan_ts=100.0,
            calibration_version=1,
            features=(1.5, 0.0, 0.0, 0.0, 0.0),
            pv_error_nm=30.0,
            target_removal_nm=12.0,
            effective_weight=1.0,
            active=True,
        )
        preds = predict_batch_residuals([sample], state)
        self.assertEqual(len(preds), 1)
        self.assertAlmostEqual(preds[0].predicted_removal_nm, 13.0, places=12)
        self.assertAlmostEqual(preds[0].residual_nm, 1.0, places=12)


if __name__ == "__main__":
    unittest.main()
