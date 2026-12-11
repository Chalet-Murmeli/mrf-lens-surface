"""Unit tests for ring_capture: cutoff filtering, edge masking, and micro-batching."""

from __future__ import annotations

import unittest

from mrf_lens_surface.ring_capture.contracts import AnnulusScanSample, WindowCutoffConfig
from mrf_lens_surface.ring_capture.service import (
    capture_annulus_stream,
    compute_payload_digest,
    group_by_annulus_zone,
    parse_scan_records,
    partition_micro_batches,
)


def _sample(
    idx: int,
    *,
    zone: str = "Z02_MID",
    masked_edge: bool = False,
    weight: float = 1.0,
    scan_ts: float = 1_730_000_000.0,
) -> AnnulusScanSample:
    return AnnulusScanSample(
        lens_serial="ASP-L420-001",
        annulus_zone=zone,
        wheel_rpm=180.0 + idx,
        coil_current_a=12.0 + 0.1 * idx,
        ribbon_height_mm=1.6 + 0.01 * idx,
        immersion_depth_um=280.0 + idx,
        dwell_ms=40.0 + idx,
        pv_error_nm=32.0 + idx,
        rms_removal_nm=18.0 + 0.2 * idx,
        aperture_weight=weight,
        masked_edge=masked_edge,
        scan_ts=scan_ts + idx,
    )


class TestRingCapture(unittest.TestCase):
    def test_parse_dict_records_and_reject_missing_fields(self) -> None:
        raw = _sample(1).to_dict()
        raw["masked_edge"] = "false"
        parsed = parse_scan_records([raw])
        self.assertEqual(len(parsed), 1)
        self.assertFalse(parsed[0].masked_edge)
        with self.assertRaises(ValueError):
            parse_scan_records([{"lens_serial": "ASP-L420-001"}])

    def test_future_scan_window_cutoff_drops_late_timestamps(self) -> None:
        records = [
            _sample(1, scan_ts=1000.0),
            _sample(2, scan_ts=1005.0),
            _sample(3, scan_ts=1025.0),
            _sample(4, scan_ts=1090.0),
        ]
        slots, stats = capture_annulus_stream(records, WindowCutoffConfig(cutoff_ts=1010.0))
        self.assertEqual(stats.total_received, 4)
        self.assertEqual(stats.cutoff_dropped, 2)
        self.assertEqual(stats.active_count, 2)
        self.assertTrue(all(slot.sample.scan_ts <= 1010.0 for slot in slots))

    def test_masked_edge_and_nonpositive_weight_slots_are_zeroed(self) -> None:
        records = [
            _sample(1, masked_edge=False, weight=1.25),
            _sample(2, masked_edge=True, weight=5.0),
            _sample(3, masked_edge=False, weight=0.0),
            _sample(4, masked_edge=False, weight=-0.4),
        ]
        slots, stats = capture_annulus_stream(records)
        self.assertEqual(stats.active_count, 1)
        self.assertEqual(stats.masked_count, 3)
        self.assertAlmostEqual(stats.total_effective_weight, 1.25, places=12)
        inactive = [slot for slot in slots if not slot.active]
        self.assertTrue(all(slot.effective_weight == 0.0 for slot in inactive))

    def test_canonical_sorting_and_payload_digest_are_order_invariant(self) -> None:
        forward = [_sample(i, zone=f"Z0{(i % 3) + 1}") for i in range(1, 9)]
        reversed_records = list(reversed(forward))
        slots_a, _ = capture_annulus_stream(forward)
        slots_b, _ = capture_annulus_stream(reversed_records)
        self.assertEqual([s.canonical_key for s in slots_a], [s.canonical_key for s in slots_b])
        self.assertEqual(
            compute_payload_digest(forward, cutoff_ts=2_000_000_000.0),
            compute_payload_digest(reversed_records, cutoff_ts=2_000_000_000.0),
        )

    def test_partition_micro_batches_preserves_counts_and_weights(self) -> None:
        records = [_sample(i, masked_edge=(i % 4 == 0), weight=0.75) for i in range(10)]
        slots, stats = capture_annulus_stream(records)
        batches = partition_micro_batches(slots, micro_batch_size=3)
        self.assertEqual(len(batches), 4)
        self.assertEqual(sum(b.stats.active_count for b in batches), stats.active_count)
        self.assertAlmostEqual(
            sum(b.stats.total_effective_weight for b in batches),
            stats.total_effective_weight,
            places=12,
        )
        with self.assertRaises(ValueError):
            partition_micro_batches(slots, micro_batch_size=0)

    def test_group_by_annulus_zone_shards_deterministically(self) -> None:
        records = [
            _sample(1, zone="Z03_OUTER"),
            _sample(2, zone="Z01_CENTER"),
            _sample(3, zone="Z03_OUTER"),
            _sample(4, zone="Z02_MID"),
        ]
        slots, _ = capture_annulus_stream(records)
        grouped = group_by_annulus_zone(slots)
        self.assertEqual(list(grouped.keys()), ["Z01_CENTER", "Z02_MID", "Z03_OUTER"])
        self.assertEqual(len(grouped["Z03_OUTER"]), 2)


if __name__ == "__main__":
    unittest.main()
