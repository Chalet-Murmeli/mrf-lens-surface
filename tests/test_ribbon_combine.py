"""Unit tests for ribbon_combine: 5-mode numerical parity and fixed-point shard merging."""

from __future__ import annotations

import random
import unittest

from mrf_lens_surface.fluid_norm.contracts import NormalizedAnnulusSample
from mrf_lens_surface.ribbon_combine.contracts import ShardPartialSum
from mrf_lens_surface.ribbon_combine.service import (
    RibbonShardReducer,
    compare_reduction_summaries,
    empty_partial_sum,
    finalize_partial_sum,
    merge_partial_sums,
    reduce_annulus_shard,
)


def _norm_samples(count: int = 36, seed: int = 42) -> list[NormalizedAnnulusSample]:
    rng = random.Random(seed)
    zones = ("Z01_CENTER", "Z02_MID", "Z03_OUTER", "Z04_MARGIN")
    items: list[NormalizedAnnulusSample] = []
    for idx in range(count):
        active = (idx % 7) != 0
        feats = tuple(rng.uniform(-2.5, 2.5) for _ in range(5))
        items.append(
            NormalizedAnnulusSample(
                canonical_key=f"ASP-L420-001:{zones[idx % 4]}:{idx:06d}",
                lens_serial="ASP-L420-001",
                annulus_zone=zones[idx % 4],
                scan_ts=1_730_000_000.0 + idx,
                calibration_version=1,
                features=feats if active else (0.0, 0.0, 0.0, 0.0, 0.0),
                pv_error_nm=30.0 + rng.uniform(-4.0, 6.0),
                target_removal_nm=18.0 + 0.9 * feats[0] - 0.4 * feats[2] + rng.uniform(-0.3, 0.3),
                effective_weight=rng.uniform(0.5, 1.8) if active else 0.0,
                active=active,
            )
        )
    return items


class TestRibbonCombine(unittest.TestCase):
    def test_five_mode_reduction_parity_exact_match(self) -> None:
        samples = _norm_samples(48, seed=1105)
        weights = (0.35, -0.22, 0.14, 0.41, -0.09)
        bias = 15.25
        reducer = RibbonShardReducer()

        full = finalize_partial_sum(
            reduce_annulus_shard(samples, weights=weights, bias=bias, calibration_version=1)
        )
        single = reducer.reduce_single_stream(samples, weights=weights, bias=bias, calibration_version=1)
        micro = reducer.reduce_micro_batches(
            samples, micro_batch_size=5, weights=weights, bias=bias, calibration_version=1
        )
        shuffled = list(samples)
        random.Random(999).shuffle(shuffled)
        shuf_sum = finalize_partial_sum(
            reduce_annulus_shard(shuffled, weights=weights, bias=bias, calibration_version=1)
        )
        sharded, zone_partials = reducer.reduce_annulus_sharded(
            samples, weights=weights, bias=bias, calibration_version=1
        )

        self.assertEqual(len(zone_partials), 4)
        for name, candidate in (
            ("single", single),
            ("micro_batch", micro),
            ("shuffled", shuf_sum),
            ("annulus_sharded", sharded),
        ):
            comp = compare_reduction_summaries(full, candidate, candidate_mode=name, tolerance=1e-12)
            self.assertTrue(comp.within_tolerance, f"{name} drifted by {comp.max_abs_diff}")
            self.assertEqual(comp.max_abs_diff, 0.0)

    def test_masked_slots_contribute_exact_zero_to_reduction(self) -> None:
        base = _norm_samples(20, seed=7)
        padded = list(base) + [
            NormalizedAnnulusSample(
                canonical_key=f"ASP-L420-001:Z04_MARGIN:PAD{i}",
                lens_serial="ASP-L420-001",
                annulus_zone="Z04_MARGIN",
                scan_ts=1_730_000_500.0 + i,
                calibration_version=1,
                features=(12.0, -9.0, 8.0, 7.0, 6.0),
                pv_error_nm=999.0,
                target_removal_nm=888.0,
                effective_weight=5.0,
                active=False,
            )
            for i in range(4)
        ]
        weights = (0.1, 0.2, 0.3, 0.4, 0.5)
        s_base = finalize_partial_sum(reduce_annulus_shard(base, weights=weights, bias=10.0, calibration_version=1))
        s_pad = finalize_partial_sum(reduce_annulus_shard(padded, weights=weights, bias=10.0, calibration_version=1))
        comp = compare_reduction_summaries(s_base, s_pad, tolerance=0.0)
        self.assertEqual(comp.max_abs_diff, 0.0)
        self.assertEqual(s_base.active_count, s_pad.active_count)
        self.assertEqual(s_pad.masked_count, s_base.masked_count + 4)

    def test_partial_sum_json_serialization_roundtrip_is_lossless(self) -> None:
        samples = _norm_samples(16, seed=13)
        part = reduce_annulus_shard(samples, weights=(0.2, 0.1, -0.3, 0.4, 0.05), bias=17.0, calibration_version=1)
        payload = part.to_serializable()
        restored = ShardPartialSum.from_serializable(payload)
        self.assertEqual(part, restored)

    def test_merge_rejects_mismatched_calibration_versions(self) -> None:
        p1 = empty_partial_sum(calibration_version=1, feature_dim=5, shard_id="a")
        p2 = empty_partial_sum(calibration_version=2, feature_dim=5, shard_id="b")
        with self.assertRaises(ValueError):
            merge_partial_sums([p1, p2])

    def test_empty_or_all_masked_shard_finalizes_to_zero_without_nan(self) -> None:
        empty = empty_partial_sum(calibration_version=1, feature_dim=5)
        summary = finalize_partial_sum(empty)
        self.assertEqual(summary.active_count, 0)
        self.assertEqual(summary.total_effective_weight, 0.0)
        self.assertEqual(summary.grad_weights, (0.0, 0.0, 0.0, 0.0, 0.0))
        self.assertEqual(summary.weighted_rmse_nm, 0.0)

    def test_shard_merge_is_commutative_and_associative(self) -> None:
        samples = _norm_samples(24, seed=55)
        w = (0.1, -0.1, 0.2, -0.2, 0.3)
        p1 = reduce_annulus_shard(samples[:8], weights=w, bias=14.0, calibration_version=1, shard_id="s1")
        p2 = reduce_annulus_shard(samples[8:16], weights=w, bias=14.0, calibration_version=1, shard_id="s2")
        p3 = reduce_annulus_shard(samples[16:], weights=w, bias=14.0, calibration_version=1, shard_id="s3")

        left = merge_partial_sums([merge_partial_sums([p1, p2]), p3], merged_id="m")
        right = merge_partial_sums([p3, merge_partial_sums([p2, p1])], merged_id="m")
        self.assertEqual(left, right)


if __name__ == "__main__":
    unittest.main()
