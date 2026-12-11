"""Annular scan capture service: cutoff filtering, edge masking, micro-batching."""

from __future__ import annotations

import hashlib
import json
import math
from typing import Iterable, Mapping, Sequence

from .contracts import (
    AnnulusScanSample, CaptureBatchStats, CapturedMicroBatch, CapturedSlot, WindowCutoffConfig,
)

_REQUIRED_KEYS = (
    "lens_serial", "annulus_zone", "wheel_rpm", "coil_current_a", "ribbon_height_mm",
    "immersion_depth_um", "dwell_ms", "pv_error_nm", "rms_removal_nm",
    "aperture_weight", "masked_edge", "scan_ts",
)


def parse_scan_records(records: Sequence[AnnulusScanSample | Mapping[str, object]]) -> list[AnnulusScanSample]:
    """Coerce raw dict payloads or sample objects into validated AnnulusScanSample items."""
    parsed: list[AnnulusScanSample] = []
    for idx, item in enumerate(records):
        if isinstance(item, AnnulusScanSample):
            parsed.append(item)
            continue
        if not isinstance(item, Mapping):
            raise ValueError(f"record at index {idx} must be a mapping or AnnulusScanSample")
        missing = [key for key in _REQUIRED_KEYS if key not in item]
        if missing:
            raise ValueError(f"record at index {idx} missing fields: {', '.join(missing)}")
        lens_serial = str(item["lens_serial"]).strip()
        annulus_zone = str(item["annulus_zone"]).strip()
        if not lens_serial or not annulus_zone:
            raise ValueError(f"record at index {idx} requires non-empty lens_serial and annulus_zone")
        masked_raw = item["masked_edge"]
        masked_edge = masked_raw.strip().lower() in {"1", "true", "yes"} if isinstance(masked_raw, str) else bool(masked_raw)
        parsed.append(AnnulusScanSample(
            lens_serial, annulus_zone, float(item["wheel_rpm"]), float(item["coil_current_a"]),
            float(item["ribbon_height_mm"]), float(item["immersion_depth_um"]), float(item["dwell_ms"]),
            float(item["pv_error_nm"]), float(item["rms_removal_nm"]), float(item["aperture_weight"]),
            masked_edge, float(item["scan_ts"]),
        ))
    return parsed


def _fmt(value: float) -> str:
    return f"{value:.9f}" if math.isfinite(value) else "NONFINITE"


def build_canonical_slot_key(sample: AnnulusScanSample, duplicate_rank: int = 0) -> str:
    """Create a deterministic order-independent coordinate key for an annular scan."""
    ts_us = int(round(sample.scan_ts * 1_000_000)) if math.isfinite(sample.scan_ts) else 0
    signature = "|".join((
        sample.lens_serial, sample.annulus_zone, f"{ts_us:020d}",
        _fmt(sample.wheel_rpm), _fmt(sample.coil_current_a), _fmt(sample.ribbon_height_mm),
        _fmt(sample.immersion_depth_um), _fmt(sample.dwell_ms), _fmt(sample.pv_error_nm),
        _fmt(sample.rms_removal_nm), _fmt(sample.aperture_weight), "1" if sample.masked_edge else "0",
    ))
    digest = hashlib.sha256(signature.encode("utf-8")).hexdigest()[:16]
    return f"{sample.lens_serial}:{sample.annulus_zone}:{ts_us:020d}:{digest}:{duplicate_rank:04d}"


def compute_payload_digest(samples: Sequence[AnnulusScanSample], cutoff_ts: float | None = None) -> str:
    """Compute an order-invariant SHA-256 content digest for idempotent commit checks."""
    canonical_rows = sorted(build_canonical_slot_key(sample, 0) for sample in samples)
    body = json.dumps({"cutoff_ts": cutoff_ts, "rows": canonical_rows}, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(body.encode("utf-8")).hexdigest()


def _evaluate_slot_mask(sample: AnnulusScanSample, min_aperture_weight: float) -> tuple[bool, float, str]:
    if sample.masked_edge:
        return False, 0.0, "masked_edge"
    if not math.isfinite(sample.aperture_weight):
        return False, 0.0, "nonfinite_aperture_weight"
    if sample.aperture_weight <= min_aperture_weight:
        return False, 0.0, "nonpositive_aperture_weight"
    return True, float(sample.aperture_weight), ""


def capture_annulus_stream(
    records: Sequence[AnnulusScanSample | Mapping[str, object]],
    config: WindowCutoffConfig | None = None,
) -> tuple[list[CapturedSlot], CaptureBatchStats]:
    """Filter future scan timestamps, mask chamfer edges, and assign canonical keys."""
    cfg = config or WindowCutoffConfig()
    samples = parse_scan_records(records)
    cutoff_dropped = 0
    retained: list[AnnulusScanSample] = []

    for sample in samples:
        if not math.isfinite(sample.scan_ts) or (cfg.cutoff_ts is not None and sample.scan_ts > cfg.cutoff_ts):
            cutoff_dropped += 1
            continue
        retained.append(sample)

    base_keys = [build_canonical_slot_key(s, 0) for s in retained]
    order = sorted(range(len(retained)), key=lambda i: base_keys[i]) if cfg.sort_canonically else list(range(len(retained)))

    seen_counts: dict[str, int] = {}
    captured: list[CapturedSlot] = []
    zone_counts: dict[str, int] = {}
    active_count = masked_count = 0
    eff_weights: list[float] = []

    for idx in order:
        sample = retained[idx]
        base = base_keys[idx]
        rank = seen_counts.get(base, 0)
        seen_counts[base] = rank + 1
        key = build_canonical_slot_key(sample, rank)
        active, eff_weight, reason = _evaluate_slot_mask(sample, cfg.min_aperture_weight)
        if active:
            active_count += 1
            eff_weights.append(eff_weight)
            zone_counts[sample.annulus_zone] = zone_counts.get(sample.annulus_zone, 0) + 1
        else:
            masked_count += 1
        captured.append(CapturedSlot(key, sample, eff_weight, active, reason))

    stats = CaptureBatchStats(
        len(samples), active_count, masked_count, cutoff_dropped,
        math.fsum(eff_weights), dict(sorted(zone_counts.items())),
    )
    return captured, stats


def partition_micro_batches(slots: Sequence[CapturedSlot], micro_batch_size: int) -> list[CapturedMicroBatch]:
    """Slice captured slots into deterministic micro-batches preserving per-batch stats."""
    if micro_batch_size <= 0:
        raise ValueError("micro_batch_size must be a positive integer")
    batches: list[CapturedMicroBatch] = []
    for batch_idx, start in enumerate(range(0, len(slots), micro_batch_size)):
        chunk = tuple(slots[start : start + micro_batch_size])
        active_chunk = tuple(slot for slot in chunk if slot.active)
        zone_counts: dict[str, int] = {}
        for slot in active_chunk:
            zone_counts[slot.sample.annulus_zone] = zone_counts.get(slot.sample.annulus_zone, 0) + 1
        stats = CaptureBatchStats(
            len(chunk), len(active_chunk), len(chunk) - len(active_chunk), 0,
            math.fsum(slot.effective_weight for slot in active_chunk), dict(sorted(zone_counts.items())),
        )
        batches.append(CapturedMicroBatch(batch_idx, chunk, active_chunk, stats))
    return batches


def group_by_annulus_zone(slots: Iterable[CapturedSlot]) -> dict[str, list[CapturedSlot]]:
    """Partition captured slots into deterministic annulus-zone shards sorted by key."""
    grouped: dict[str, list[CapturedSlot]] = {}
    for slot in slots:
        grouped.setdefault(slot.sample.annulus_zone, []).append(slot)
    return {zone: sorted(grouped[zone], key=lambda item: item.canonical_key) for zone in sorted(grouped)}


def summarize_aperture_coverage(
    slots: Sequence[CapturedSlot],
    required_zones: Sequence[str] = ("Z01_CENTER", "Z02_MID", "Z03_OUTER", "Z04_MARGIN"),
) -> dict[str, object]:
    """Check annular clear-aperture coverage and masked-edge ratios per zone."""
    per_zone_active: dict[str, int] = {}
    per_zone_masked: dict[str, int] = {}
    per_zone_weight: dict[str, list[float]] = {}
    for slot in slots:
        zone = slot.sample.annulus_zone
        if slot.active:
            per_zone_active[zone] = per_zone_active.get(zone, 0) + 1
            per_zone_weight.setdefault(zone, []).append(slot.effective_weight)
        else:
            per_zone_masked[zone] = per_zone_masked.get(zone, 0) + 1
    missing = [zone for zone in required_zones if per_zone_active.get(zone, 0) == 0]
    zone_weights = {zone: math.fsum(vals) for zone, vals in sorted(per_zone_weight.items())}
    return {
        "active_zones": sorted(per_zone_active),
        "missing_required_zones": missing,
        "complete_coverage": len(missing) == 0,
        "zone_active_counts": dict(sorted(per_zone_active.items())),
        "zone_masked_counts": dict(sorted(per_zone_masked.items())),
        "zone_effective_weights": zone_weights,
    }

