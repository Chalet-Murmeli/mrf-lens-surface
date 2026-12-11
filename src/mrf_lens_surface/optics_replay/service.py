"""5-mode parity fuzzer, rollback isolation replay, and tracemalloc benchmark."""

from __future__ import annotations

import random
import time
import tracemalloc
from pathlib import Path
from typing import Sequence

from mrf_lens_surface.dwell_update.contracts import DwellModelState
from mrf_lens_surface.dwell_update.service import DwellUpdaterService
from mrf_lens_surface.figure_sentry.service import FigureSentryService
from mrf_lens_surface.fluid_norm.service import FluidNormalizerService
from mrf_lens_surface.polish_ckpt.contracts import CalibrationVersionError
from mrf_lens_surface.polish_ckpt.service import PolishCheckpointStore
from mrf_lens_surface.ribbon_combine.service import (
    RibbonShardReducer, compare_reduction_summaries, empty_partial_sum,
    finalize_partial_sum, merge_partial_sums, reduce_annulus_shard,
)
from mrf_lens_surface.ring_capture.contracts import AnnulusScanSample, WindowCutoffConfig
from mrf_lens_surface.ring_capture.service import capture_annulus_stream, compute_payload_digest
from mrf_lens_surface.surface_diff.service import SurfaceDiffService

from .contracts import BoundedMemoryBenchResult, FiveModeParityReport, RollbackReplayReport

_ZONES = ("Z01_CENTER", "Z02_MID", "Z03_OUTER", "Z04_MARGIN")
_ZONE_WEIGHTS = {"Z01_CENTER": 0.45, "Z02_MID": 0.85, "Z03_OUTER": 1.25, "Z04_MARGIN": 1.55}


def generate_aspheric_scan_dataset(
    num_items: int = 80, *, seed: int = 1105, base_ts: float = 1_730_000_000.0,
    include_edge_masks: bool = True, include_future_scans: bool = False,
    large_offset: float = 0.0, include_outliers: bool = False, lens_count: int = 2,
) -> list[AnnulusScanSample]:
    """Deterministically generate synthetic MRF aspheric lens annular scan records."""
    rng = random.Random(seed)
    samples: list[AnnulusScanSample] = []
    for idx in range(num_items):
        lens_serial = f"ASP-L420-{(idx % max(1, lens_count)) + 1:03d}"
        zone = _ZONES[(idx // max(1, lens_count)) % len(_ZONES)]
        masked_edge = include_edge_masks and (idx % 9 == 0)
        wheel_rpm = 180.0 + rng.uniform(-18.0, 18.0)
        coil_current_a = 12.5 + rng.uniform(-1.8, 1.8)
        ribbon_height_mm = 1.65 + rng.uniform(-0.18, 0.18) + large_offset
        immersion_depth_um = 280.0 + rng.uniform(-35.0, 35.0)
        dwell_ms = 42.0 + rng.uniform(-10.0, 14.0)
        true_removal = (
            18.5 + 0.08 * (wheel_rpm - 180.0) + 1.9 * (coil_current_a - 12.5)
            - 3.4 * ((ribbon_height_mm - large_offset) - 1.65)
            + 0.05 * (immersion_depth_um - 280.0) + 0.35 * (dwell_ms - 42.0) + rng.gauss(0.0, 0.35)
        )
        pv_error_nm = max(4.0, 34.0 + 0.45 * abs(true_removal - 18.5) + rng.gauss(0.0, 1.8))
        aperture_weight = _ZONE_WEIGHTS[zone] * rng.uniform(0.92, 1.08)
        scan_ts = base_ts + idx * 1.5
        if include_future_scans and idx >= num_items - 3:
            scan_ts = base_ts + num_items * 1.5 + 3600.0
        if include_outliers and not masked_edge and idx == max(2, num_items // 2):
            pv_error_nm, true_removal = 620.0, 410.0
        samples.append(AnnulusScanSample(
            lens_serial, zone, wheel_rpm, coil_current_a, ribbon_height_mm, immersion_depth_um,
            dwell_ms, pv_error_nm, true_removal, aperture_weight, masked_edge, scan_ts,
        ))
    return samples


def run_five_mode_parity_fuzz(
    samples: Sequence[AnnulusScanSample] | None = None, *, micro_batch_size: int = 7,
    seed: int = 2026, tolerance: float = 1e-12, cutoff_ts: float | None = None,
) -> FiveModeParityReport:
    """Verify exact numeric parity across 5 execution modes plus masked-edge padding."""
    dataset = list(samples) if samples is not None else generate_aspheric_scan_dataset(72, seed=seed)
    store = PolishCheckpointStore(":memory:")
    try:
        captured, stats = capture_annulus_stream(dataset, WindowCutoffConfig(cutoff_ts=cutoff_ts, sort_canonically=True))
        normalizer = FluidNormalizerService(store)
        cal = normalizer.fit_and_register(captured, note="five_mode_parity")
        normalized, _ = normalizer.normalize_slots(captured, calibration_version=cal.version)

        init_w, init_b = (0.12, -0.08, 0.05, 0.14, -0.04), 12.0
        init_state = DwellModelState(cal.version, 0, init_w, init_b)
        reducer = RibbonShardReducer()

        full_sum = finalize_partial_sum(reduce_annulus_shard(normalized, weights=init_w, bias=init_b, calibration_version=cal.version, shard_id="full"))
        single_sum = reducer.reduce_single_stream(normalized, weights=init_w, bias=init_b, calibration_version=cal.version)
        micro_sum = reducer.reduce_micro_batches(normalized, micro_batch_size=micro_batch_size, weights=init_w, bias=init_b, calibration_version=cal.version)
        shuffled = list(normalized)
        random.Random(seed + 19).shuffle(shuffled)
        shuf_sum = finalize_partial_sum(reduce_annulus_shard(shuffled, weights=init_w, bias=init_b, calibration_version=cal.version, shard_id="shuffled"))
        sharded_sum, _ = reducer.reduce_annulus_sharded(normalized, weights=init_w, bias=init_b, calibration_version=cal.version)

        updater = DwellUpdaterService(store)
        ref_out = updater.apply_reduction_pure(init_state, full_sum)
        mode_diffs: dict[str, float] = {}
        weight_max_diff = 0.0
        for name, summary in (("single", single_sum), ("micro_batch", micro_sum), ("shuffled", shuf_sum), ("annulus_sharded", sharded_sum)):
            comp = compare_reduction_summaries(full_sum, summary, candidate_mode=name, tolerance=tolerance)
            mode_diffs[name] = comp.max_abs_diff
            cand_out = updater.apply_reduction_pure(init_state, summary)
            w_diff = max((abs(a - b) for a, b in zip(ref_out.updated_state.weights, cand_out.updated_state.weights)), default=0.0)
            weight_max_diff = max(weight_max_diff, w_diff, abs(ref_out.updated_state.bias - cand_out.updated_state.bias))

        padded = list(dataset) + [
            AnnulusScanSample("ASP-L420-PAD", "Z04_MARGIN", 999.0, 88.0, 5.5, 777.0, 444.0, 950.0, 820.0, 9.5, True, 1_730_000_001.0 + i)
            for i in range(6)
        ]
        pad_slots, _ = capture_annulus_stream(padded, WindowCutoffConfig(cutoff_ts=cutoff_ts, sort_canonically=True))
        pad_norm, _ = normalizer.normalize_slots(pad_slots, calibration_version=cal.version)
        pad_sum = finalize_partial_sum(reduce_annulus_shard(pad_norm, weights=init_w, bias=init_b, calibration_version=cal.version, shard_id="padded"))
        pad_diff = compare_reduction_summaries(full_sum, pad_sum, candidate_mode="masked_padded", tolerance=tolerance).max_abs_diff

        passed = all(d <= tolerance for d in mode_diffs.values()) and pad_diff <= tolerance and weight_max_diff <= tolerance
        return FiveModeParityReport(len(dataset), stats.active_count, stats.masked_count, micro_batch_size, tolerance, passed, mode_diffs, pad_diff, weight_max_diff)
    finally:
        store.close()


def run_calibration_rollback_replay(db_path: str | Path = ":memory:") -> RollbackReplayReport:
    """Replay v1->v2 calibration upgrade, dirty commit, rollback isolation, and idempotent retry."""
    store = PolishCheckpointStore(db_path)
    try:
        norm, updater, sentry, diff_svc = FluidNormalizerService(store), DwellUpdaterService(store), FigureSentryService(store), SurfaceDiffService(store)

        batch_a = generate_aspheric_scan_dataset(24, seed=101, include_edge_masks=True)
        slots_a, stats_a = capture_annulus_stream(batch_a)
        cal_v1 = norm.fit_and_register(slots_a, note="cal_v1_clean")
        norm_a, _ = norm.normalize_slots(slots_a, calibration_version=cal_v1.version)
        s0 = updater.load_current_state(cal_v1.version)
        sum_a = finalize_partial_sum(reduce_annulus_shard(norm_a, weights=s0.weights, bias=s0.bias, calibration_version=cal_v1.version))
        updater.commit_reduction_update(batch_id="batch-v1-a", payload_hash=compute_payload_digest(batch_a), summary=sum_a, cutoff_dropped=stats_a.cutoff_dropped, expected_version=cal_v1.version)

        batch_b = generate_aspheric_scan_dataset(24, seed=202, include_outliers=True)
        slots_b, stats_b = capture_annulus_stream(batch_b)
        cal_v2 = norm.fit_and_register(slots_b, note="cal_v2_corrupted", expected_version=cal_v1.version)
        norm_b, _ = norm.normalize_slots(slots_b, calibration_version=cal_v2.version)
        adj_b, _ = sentry.arbitrate_and_persist(norm_b, batch_id="batch-v2-b", persist_flags=True)
        sv2 = updater.load_current_state(cal_v2.version)
        sum_b = finalize_partial_sum(reduce_annulus_shard(adj_b, weights=sv2.weights, bias=sv2.bias, calibration_version=cal_v2.version))

        opt_rejected = False
        try:
            updater.commit_reduction_update(batch_id="batch-stale-lock", payload_hash=compute_payload_digest(batch_b), summary=sum_b, expected_version=cal_v1.version)
        except CalibrationVersionError:
            opt_rejected = True

        updater.commit_reduction_update(batch_id="batch-v2-b", payload_hash=compute_payload_digest(batch_b), summary=sum_b, cutoff_dropped=stats_b.cutoff_dropped, expected_version=cal_v2.version)
        rb = store.rollback_to_version(cal_v1.version, reason="corrupt_fluid_batch")

        rb_rejected = False
        try:
            norm.normalize_slots(slots_a, calibration_version=cal_v2.version)
        except CalibrationVersionError:
            rb_rejected = True

        summary_after = diff_svc.summarize_store()
        batch_c = generate_aspheric_scan_dataset(18, seed=303)
        slots_c, stats_c = capture_annulus_stream(batch_c)
        norm_c, _ = norm.normalize_slots(slots_c)
        sr = updater.load_current_state(cal_v1.version)
        sum_c = finalize_partial_sum(reduce_annulus_shard(norm_c, weights=sr.weights, bias=sr.bias, calibration_version=cal_v1.version))
        digest_c = compute_payload_digest(batch_c)
        c1 = updater.commit_reduction_update(batch_id="batch-v1-c", payload_hash=digest_c, summary=sum_c, cutoff_dropped=stats_c.cutoff_dropped, expected_version=cal_v1.version)
        c2 = updater.commit_reduction_update(batch_id="batch-v1-c", payload_hash=digest_c, summary=sum_c, cutoff_dropped=stats_c.cutoff_dropped, expected_version=cal_v1.version)

        post_ok = summary_after.active_calibration_version == cal_v1.version and summary_after.total_active_flags == 0 and c1.updated_state.step == 2
        dedup_ok = c2.commit_receipt is not None and c2.commit_receipt.deduplicated and c2.updated_state.step == c1.updated_state.step
        passed = opt_rejected and rb_rejected and rb.deactivated_checkpoints >= 1 and rb.deactivated_flags >= 1 and post_ok and dedup_ok
        return RollbackReplayReport(cal_v1.version, cal_v2.version, rb.target_version, opt_rejected, rb_rejected, rb.deactivated_checkpoints, rb.deactivated_flags, post_ok, dedup_ok, passed)
    finally:
        store.close()


def run_bounded_memory_benchmark(*, items: int = 600, batches: int = 30, seed: int = 1105) -> BoundedMemoryBenchResult:
    """Measure streaming micro-batch throughput and peak traced memory via tracemalloc."""
    if items <= 0 or batches <= 0:
        raise ValueError("items and batches must be positive integers")
    micro_size = max(1, (items + batches - 1) // batches)
    store = PolishCheckpointStore(":memory:")
    try:
        normalizer = FluidNormalizerService(store)
        warmup_slots, _ = capture_annulus_stream(generate_aspheric_scan_dataset(min(40, items), seed=seed))
        cal = normalizer.fit_and_register(warmup_slots, note="bench_calibration")
        weights, bias = (0.15, 0.25, -0.10, 0.08, 0.22), 18.0

        tracemalloc.start()
        t0 = time.perf_counter()
        acc = empty_partial_sum(calibration_version=cal.version, feature_dim=5, shard_id="bench")
        produced = 0
        for b_idx in range(batches):
            if produced >= items:
                break
            chunk_n = min(micro_size, items - produced)
            chunk = generate_aspheric_scan_dataset(chunk_n, seed=seed + b_idx + 1, base_ts=1_730_000_000.0 + b_idx * 100.0)
            slots, _ = capture_annulus_stream(chunk)
            norm, _ = normalizer.normalize_slots(slots, calibration_version=cal.version)
            acc = merge_partial_sums((acc, reduce_annulus_shard(norm, weights=weights, bias=bias, calibration_version=cal.version, shard_id=f"b{b_idx}")), merged_id="bench")
            produced += chunk_n
        final_sum = finalize_partial_sum(acc)
        elapsed_s = max(1e-9, time.perf_counter() - t0)
        _, peak_bytes = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        return BoundedMemoryBenchResult(produced, batches, micro_size, final_sum.active_count, elapsed_s * 1000.0, produced / elapsed_s, peak_bytes / 1024.0, peak_bytes / max(1, produced), final_sum.weighted_rmse_nm)
    finally:
        store.close()
