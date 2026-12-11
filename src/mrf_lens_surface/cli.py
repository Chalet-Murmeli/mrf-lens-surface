"""Command-line entry point for mrf_lens_surface (demo, bench, fault-replay, serve)."""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
from typing import Sequence

from mrf_lens_surface.dwell_update.contracts import DwellUpdateOutcome
from mrf_lens_surface.dwell_update.service import DwellUpdaterService
from mrf_lens_surface.figure_sentry.service import FigureSentryService
from mrf_lens_surface.fluid_norm.service import FluidNormalizerService
from mrf_lens_surface.http_api import OpticsApiApplication, create_http_server
from mrf_lens_surface.optics_replay.service import (
    generate_aspheric_scan_dataset, run_bounded_memory_benchmark,
    run_calibration_rollback_replay, run_five_mode_parity_fuzz,
)
from mrf_lens_surface.polish_ckpt.service import PolishCheckpointStore
from mrf_lens_surface.ribbon_combine.service import (
    RibbonShardReducer, finalize_partial_sum, reduce_annulus_shard,
)
from mrf_lens_surface.ring_capture.contracts import AnnulusScanSample, WindowCutoffConfig
from mrf_lens_surface.ring_capture.service import capture_annulus_stream, compute_payload_digest
from mrf_lens_surface.surface_diff.service import SurfaceDiffService


def run_demo() -> dict[str, object]:
    """Run an end-to-end MRF annular polishing demo with 5-mode parity verification."""
    dataset = generate_aspheric_scan_dataset(64, seed=1105, include_edge_masks=True)
    parity = run_five_mode_parity_fuzz(dataset, micro_batch_size=8, seed=1105)
    store = PolishCheckpointStore(":memory:")
    try:
        normalizer, sentry = FluidNormalizerService(store), FigureSentryService(store)
        reducer, updater, diff_svc = RibbonShardReducer(), DwellUpdaterService(store), SurfaceDiffService(store)

        slots, cap_stats = capture_annulus_stream(dataset)
        cal = normalizer.fit_and_register(slots, note="demo_initial_calibration")
        normalized, norm_report = normalizer.normalize_slots(slots, calibration_version=cal.version)
        adjusted, sentry_report = sentry.arbitrate_and_persist(normalized, batch_id="demo-batch-001", persist_flags=True)
        pre_state = updater.load_current_state(cal.version)
        summary, _ = reducer.reduce_annulus_sharded(adjusted, weights=pre_state.weights, bias=pre_state.bias, calibration_version=cal.version)
        payload_hash = compute_payload_digest(dataset)
        candidate = updater.apply_reduction_pure(pre_state, summary)
        reconcile = diff_svc.reconcile_batch(
            adjusted, pre_state=pre_state, post_state=candidate.updated_state,
            sentry_report=sentry_report, parity_max_diff=max(parity.mode_max_diffs.values(), default=0.0),
        )
        gate = diff_svc.evaluate_update_gate(reconcile)
        if gate.blocked:
            outcome = DwellUpdateOutcome(
                pre_state, pre_state, candidate.raw_grad_norm, candidate.clipped_grad_norm,
                candidate.was_clipped, candidate.effective_lr,
            )
        else:
            outcome = updater.commit_reduction_update(
                batch_id="demo-batch-001", payload_hash=payload_hash,
                summary=summary, cutoff_dropped=cap_stats.cutoff_dropped, expected_version=cal.version,
            )
        diff_svc.persist_lens_decisions(
            batch_id="demo-batch-001", payload_hash=payload_hash, reports=reconcile,
            model_update_blocked=gate.blocked, online_checkpoint_step=outcome.updated_state.step,
        )
        return {
            "mode": "demo", "calibration_version": cal.version,
            "model_update_blocked": gate.blocked, "update_gate": gate.to_dict(),
            "capture": {"total_received": cap_stats.total_received, "active_count": cap_stats.active_count, "masked_count": cap_stats.masked_count},
            "normalization_repairs": norm_report.sentinel_repairs, "parity": parity.to_dict(),
            "checkpoint": outcome.checkpoint.to_dict() if outcome.checkpoint else None,
            "reconcile": [r.to_dict() for r in reconcile],
        }
    finally:
        store.close()


def run_fault_replay() -> dict[str, object]:
    """Execute deterministic boundary & fault checks across all 8 subpackages."""
    parity = run_five_mode_parity_fuzz(micro_batch_size=5, seed=4096)
    base_ts = 1_730_000_000.0
    cutoff_data = generate_aspheric_scan_dataset(30, seed=501, base_ts=base_ts, include_future_scans=True)
    _, cap_stats = capture_annulus_stream(cutoff_data, WindowCutoffConfig(cutoff_ts=base_ts + 30 * 1.5))
    cutoff_ok = cap_stats.cutoff_dropped == 3

    store = PolishCheckpointStore(":memory:")
    try:
        normalizer = FluidNormalizerService(store)
        raw_offset = generate_aspheric_scan_dataset(24, seed=602, include_edge_masks=False, large_offset=1_000_000_000.0)
        mutated = [
            AnnulusScanSample(
                s.lens_serial, s.annulus_zone, 180.0, -9999.0 if i == 4 else s.coil_current_a,
                s.ribbon_height_mm, s.immersion_depth_um, s.dwell_ms, s.pv_error_nm,
                s.rms_removal_nm, s.aperture_weight, False, s.scan_ts,
            )
            for i, s in enumerate(raw_offset)
        ]
        slots, _ = capture_annulus_stream(mutated)
        cal = normalizer.fit_and_register(slots, note="fault_offset_zero_var")
        normed, norm_rep = normalizer.normalize_slots(slots, calibration_version=cal.version)
        large_offset_ok = cal.stds[2] > 0.05 and all(math.isfinite(v) for s in normed for v in s.features)
        zero_var_ok = (0 in norm_rep.zero_variance_channels) and all(s.features[0] == 0.0 for s in normed)
        sentinel_ok = norm_rep.sentinel_repairs == 1

        o_slots, _ = capture_annulus_stream(generate_aspheric_scan_dataset(28, seed=703, include_outliers=True))
        o_cal = normalizer.fit_and_register(o_slots, note="fault_outlier_cal")
        o_norm, _ = normalizer.normalize_slots(o_slots, calibration_version=o_cal.version)
        o_adj, o_sentry = FigureSentryService(store).arbitrate_and_persist(o_norm, batch_id="fault-outlier", persist_flags=True)
        updater = DwellUpdaterService(store)
        o_state = updater.load_current_state(o_cal.version)
        o_sum = finalize_partial_sum(reduce_annulus_shard(o_adj, weights=o_state.weights, bias=o_state.bias, calibration_version=o_cal.version))
        o_out = updater.apply_reduction_pure(o_state, o_sum)
        outlier_ok = o_sentry.quarantined_count >= 1 and o_out.clipped_grad_norm <= updater.config.max_grad_norm + 1e-9
    finally:
        store.close()

    rollback = run_calibration_rollback_replay(":memory:")
    all_passed = parity.all_passed and cutoff_ok and large_offset_ok and zero_var_ok and sentinel_ok and outlier_ok and rollback.all_passed
    return {
        "mode": "fault-replay", "all_passed": all_passed, "five_mode_parity": parity.to_dict(),
        "future_cutoff_dropped": cap_stats.cutoff_dropped, "future_cutoff_ok": cutoff_ok,
        "large_offset_ok": large_offset_ok, "zero_variance_ok": zero_var_ok,
        "sentinel_isolated_ok": sentinel_ok, "outlier_quarantine_ok": outlier_ok,
        "rollback_replay": rollback.to_dict(),
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="mrf_lens_surface", description="MRF aspheric optical lens surface figure CLI")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("demo", help="Run end-to-end annular scan demo and 5-mode parity verification")
    bench_p = sub.add_parser("bench", help="Run streaming micro-batch throughput and memory benchmark")
    bench_p.add_argument("--items", type=int, default=600)
    bench_p.add_argument("--batches", type=int, default=30)
    bench_p.add_argument("--seed", type=int, default=1105)
    sub.add_parser("fault-replay", help="Replay numerical edge cases, rollback isolation, and idempotency")
    serve_p = sub.add_parser("serve", help="Start standard-library HTTP API server")
    serve_p.add_argument("--host", default="127.0.0.1")
    serve_p.add_argument("--port", type=int, default=int(os.environ.get("MRF_HTTP_PORT", "18484")))
    serve_p.add_argument("--db", default=os.environ.get("MRF_STATE_DB", ":memory:"))
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.command == "demo":
        print(json.dumps(run_demo(), ensure_ascii=False, indent=2, sort_keys=True))
        return 0
    if args.command == "bench":
        result = run_bounded_memory_benchmark(items=args.items, batches=args.batches, seed=args.seed)
        print(json.dumps(result.to_dict(), ensure_ascii=False, indent=2, sort_keys=True))
        return 0
    if args.command == "fault-replay":
        report = run_fault_replay()
        print(json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True))
        return 0 if report["all_passed"] else 1
    if args.command == "serve":
        app = OpticsApiApplication(args.db)
        server = create_http_server(args.host, args.port, app)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
        finally:
            server.server_close()
            app.close()
        return 0
    return 2


if __name__ == "__main__":
    sys.exit(main())
