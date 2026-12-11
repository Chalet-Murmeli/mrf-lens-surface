"""Mid-spatial-frequency ripple detection and quarantine/down-weight arbitration."""

from __future__ import annotations

import math
from typing import Sequence

from mrf_lens_surface.fluid_norm.contracts import NormalizedAnnulusSample
from mrf_lens_surface.polish_ckpt.service import PolishCheckpointStore

from .contracts import AnnulusVerdict, FigureSentryConfig, SentryAuditReport

_MAD_TO_SIGMA = 1.4826


def compute_median_mad(values: Sequence[float], *, min_scale: float = 2.5) -> tuple[float, float]:
    """Compute exact median and robust MAD-scaled sigma with a deterministic floor."""
    clean = sorted(float(v) for v in values if math.isfinite(v))
    n = len(clean)
    if n == 0:
        return 0.0, min_scale
    mid = n // 2
    median = clean[mid] if n % 2 == 1 else 0.5 * (clean[mid - 1] + clean[mid])
    abs_devs = sorted(abs(v - median) for v in clean)
    mad = abs_devs[mid] if n % 2 == 1 else 0.5 * (abs_devs[mid - 1] + abs_devs[mid])
    return median, max(min_scale, _MAD_TO_SIGMA * mad)


def evaluate_ripple_verdicts(
    samples: Sequence[NormalizedAnnulusSample], config: FigureSentryConfig | None = None,
) -> tuple[list[NormalizedAnnulusSample], SentryAuditReport]:
    """Score active samples for MSF ripple/removal spikes and apply weight arbitration."""
    cfg = config or FigureSentryConfig()
    ordered = sorted(samples, key=lambda item: item.canonical_key)
    active_samples = [s for s in ordered if s.active and s.effective_weight > 0.0]

    calibration_version = ordered[0].calibration_version if ordered else 0
    pv_med, pv_sigma = compute_median_mad([s.pv_error_nm for s in active_samples], min_scale=cfg.min_mad_nm)
    rem_med, rem_sigma = compute_median_mad([s.target_removal_nm for s in active_samples], min_scale=cfg.min_mad_nm)

    adjusted_by_key: dict[str, NormalizedAnnulusSample] = {}
    verdicts: list[AnnulusVerdict] = []
    accepted_count = downweighted_count = quarantined_count = 0

    for sample in ordered:
        if not sample.active or sample.effective_weight <= 0.0:
            adjusted_by_key[sample.canonical_key] = sample
            continue

        pv_z = abs(sample.pv_error_nm - pv_med) / pv_sigma
        rem_z = abs(sample.target_removal_nm - rem_med) / rem_sigma
        severity = max(pv_z, rem_z)
        hard_pv = abs(sample.pv_error_nm) > cfg.hard_pv_ceiling_nm
        hard_rem = abs(sample.target_removal_nm) > cfg.hard_removal_ceiling_nm

        if hard_pv or hard_rem or severity >= cfg.quarantine_sigma:
            quarantined_count += 1
            reasons = []
            if hard_pv:
                reasons.append(f"pv_error_nm={sample.pv_error_nm:.2f}>{cfg.hard_pv_ceiling_nm:.1f}")
            if hard_rem:
                reasons.append(f"rms_removal_nm={sample.target_removal_nm:.2f}>{cfg.hard_removal_ceiling_nm:.1f}")
            if severity >= cfg.quarantine_sigma:
                reasons.append(f"robust_sigma={severity:.2f}>={cfg.quarantine_sigma:.1f}")
            verdicts.append(AnnulusVerdict(
                sample.canonical_key, sample.lens_serial, sample.annulus_zone,
                sample.scan_ts, "quarantine", severity, 0.0, ";".join(reasons),
            ))
            adjusted_by_key[sample.canonical_key] = NormalizedAnnulusSample(
                sample.canonical_key, sample.lens_serial, sample.annulus_zone, sample.scan_ts,
                sample.calibration_version, tuple(0.0 for _ in sample.features),
                sample.pv_error_nm, sample.target_removal_nm, 0.0, False,
                sample.sentinel_repaired, sample.repaired_channels,
            )
        elif severity >= cfg.downweight_sigma:
            downweighted_count += 1
            mult = min(1.0, max(cfg.min_downweight_factor, cfg.downweight_sigma / severity))
            verdicts.append(AnnulusVerdict(
                sample.canonical_key, sample.lens_serial, sample.annulus_zone,
                sample.scan_ts, "downweight", severity, mult, f"msf_ripple_sigma={severity:.2f}",
            ))
            adjusted_by_key[sample.canonical_key] = NormalizedAnnulusSample(
                sample.canonical_key, sample.lens_serial, sample.annulus_zone, sample.scan_ts,
                sample.calibration_version, sample.features, sample.pv_error_nm, sample.target_removal_nm,
                sample.effective_weight * mult, True, sample.sentinel_repaired, sample.repaired_channels,
            )
        else:
            accepted_count += 1
            verdicts.append(AnnulusVerdict(
                sample.canonical_key, sample.lens_serial, sample.annulus_zone,
                sample.scan_ts, "accept", severity, 1.0, "within_figure_tolerance",
            ))
            adjusted_by_key[sample.canonical_key] = sample

    adjusted_ordered = [adjusted_by_key[s.canonical_key] for s in samples]
    report = SentryAuditReport(
        calibration_version, len(active_samples), accepted_count, downweighted_count,
        quarantined_count, pv_med, pv_sigma, rem_med, rem_sigma, tuple(verdicts),
    )
    return adjusted_ordered, report


class FigureSentryService:
    """Evaluates annular ripple verdicts and persists flagged zones to PolishCheckpointStore."""

    def __init__(self, store: PolishCheckpointStore, config: FigureSentryConfig | None = None) -> None:
        self._store = store
        self._config = config or FigureSentryConfig()

    @property
    def config(self) -> FigureSentryConfig:
        return self._config

    def arbitrate_and_persist(
        self, samples: Sequence[NormalizedAnnulusSample], *, batch_id: str, persist_flags: bool = True,
    ) -> tuple[list[NormalizedAnnulusSample], SentryAuditReport]:
        """Apply ripple arbitration and optionally write quarantined/down-weighted rows."""
        adjusted, report = evaluate_ripple_verdicts(samples, self._config)
        if persist_flags and report.calibration_version > 0:
            flagged = [
                (v.lens_serial, v.annulus_zone, v.scan_ts, v.action, v.severity, v.reason)
                for v in report.verdicts if v.action != "accept"
            ]
            if flagged:
                self._store.record_flagged_annuli(
                    batch_id=batch_id, calibration_version=report.calibration_version, entries=flagged,
                )
        return adjusted, report


def summarize_zone_ripples(report: SentryAuditReport) -> dict[str, dict[str, float]]:
    """Aggregate per-annulus-zone arbitration counts and peak severity for diagnostics."""
    buckets: dict[str, list[AnnulusVerdict]] = {}
    for verdict in report.verdicts:
        buckets.setdefault(verdict.annulus_zone, []).append(verdict)
    summary: dict[str, dict[str, float]] = {}
    for zone in sorted(buckets):
        items = buckets[zone]
        total = len(items)
        accepted = sum(1 for item in items if item.action == "accept")
        downweighted = sum(1 for item in items if item.action == "downweight")
        quarantined = sum(1 for item in items if item.action == "quarantine")
        max_sev = max((item.severity for item in items), default=0.0)
        mean_mult = (
            math.fsum(item.weight_multiplier for item in items) / total
            if total > 0
            else 0.0
        )
        summary[zone] = {
            "total": float(total),
            "accepted": float(accepted),
            "downweighted": float(downweighted),
            "quarantined": float(quarantined),
            "max_severity": round(max_sev, 4),
            "mean_weight_multiplier": round(mean_mult, 4),
        }
    return summary


def validate_sentry_thresholds(config: FigureSentryConfig) -> None:
    """Validate figure sentry configuration invariants prior to arbitration."""
    if config.downweight_sigma <= 0.0 or not math.isfinite(config.downweight_sigma):
        raise ValueError("downweight_sigma must be finite and positive")
    if config.quarantine_sigma <= config.downweight_sigma:
        raise ValueError("quarantine_sigma must exceed downweight_sigma")
    if config.min_mad_nm <= 0.0:
        raise ValueError("min_mad_nm must be positive")
    if config.hard_pv_ceiling_nm <= 0.0 or not math.isfinite(config.hard_pv_ceiling_nm):
        raise ValueError("hard_pv_ceiling_nm must be finite and positive")
    if config.hard_removal_ceiling_nm <= 0.0 or not math.isfinite(config.hard_removal_ceiling_nm):
        raise ValueError("hard_removal_ceiling_nm must be finite and positive")
    if not (0.0 < config.min_downweight_factor <= 1.0):
        raise ValueError("min_downweight_factor must lie in (0, 1]")

