"""Fresh-take geometry timing with current fallback and RGB evidence controls."""
from dataclasses import asdict
from pathlib import Path
import time

import numpy as np

from . import timing_geometry as geometry
from . import timing_rgb
from .review_io import save_json
from .sync_screen import screen_triple, peak

SOURCE_EXCLUSIONS = {"003387": ["right"], "002079": ["right"],
                     "008432": ["right"], "002465": ["front"]}
POLICY = {
    "version": "geometry-timing-current-v1",
    "geometry": asdict(geometry.Config()),
    "proposal": "supported joint, weak joint, connected pair tree, partial pair",
    "partial_anchor": "preserve baseline clock of first available pair camera",
    "no_finite_candidate": "reuse available baseline timing with explicit review flag",
    "rgb_minimum_ncc": .60,
    "rgb_maximum_offset_difference_frames": 1.,
    "accepted": False,
}


def complete_proposal(proposal, baseline):
    """Apply the same baseline-anchor fallback used by the retimed pilot."""
    proposal = dict(proposal)
    offsets = proposal.get("offsets_frames", {})
    if not offsets:
        if baseline:
            proposal.update(offsets_frames=dict(baseline), fallback_used=True,
                            proposal_kind="baseline_reused_no_finite_candidate",
                            reasons=proposal.get("reasons", []) + ["baseline_timing_reused"])
        return proposal
    if set(offsets) == set(geometry.VIEWS) or not baseline:
        return proposal
    anchor = next(view for view in geometry.VIEWS if view in offsets)
    if anchor not in baseline or set(baseline) != set(geometry.VIEWS):
        return proposal
    shift = baseline[anchor] - offsets[anchor]
    complete = dict(baseline)
    complete.update({view: float(lag + shift) for view, lag in offsets.items()})
    proposal.update(offsets_frames=complete, partial_pair_offsets_frames=dict(offsets),
                    saved_anchor_view=anchor, saved_anchor_offset_frames=baseline[anchor],
                    proposal_kind="partial_pair_with_saved_anchor", fallback_used=True,
                    reasons=proposal.get("reasons", []) + ["saved_timing_anchor"])
    return proposal


def select_timing(poses, source_root, take, folder):
    """Search native pose geometry, reconcile candidates, retain RGB checks."""
    started = time.perf_counter()
    folder = Path(folder)
    baseline = screen_triple(poses)
    config = geometry.Config()
    reports, arrays = {}, {}
    for first, second in geometry.PAIRS:
        key = first + "_" + second
        previous = baseline.get("pairs", {}).get(key, {}).get("offset_frames")
        included = [] if previous is None else [previous]
        report = geometry.pair_search(poses[first], poses[second], config, include_lags=included)
        if "selected" in report:
            curve = np.asarray(report["whole_clip_motion_curve_proposals_only"], float)
            index = peak(curve[:, 1], curve[:, 0])
            if index is not None:
                wide = float(curve[index, 0])
                if wide not in {row["lag"] for row in report["candidates"]}:
                    report = geometry.pair_search(poses[first], poses[second], config,
                                                  include_lags=included + [wide])
        reports[key] = report
        rows = report.get("candidates", [])
        columns = ("lag", "objective", "ncc", "active_reference_coverage")
        arrays[key + "__candidate_columns"] = np.asarray(columns)
        arrays[key + "__candidates"] = np.asarray([[r[c] for c in columns] for r in rows], float)
        arrays[key + "__F"] = np.asarray([r["F"] for r in rows], float)
    exclusions = SOURCE_EXCLUSIONS.get(take, [])
    proposal = geometry.reconcile(reports, exclusions)
    if not exclusions:
        proposal = complete_proposal(proposal, baseline.get("front_referenced_candidate_frames"))
    proposal.update(status="REVIEW", accepted=False, strict_G1_passed=False,
                    source_excluded_views=exclusions, timing_policy=POLICY["version"])
    offsets = proposal.get("offsets_frames", {})
    fixed, rgb = {}, {}
    signals = {}
    for view in geometry.VIEWS:
        try:
            signals[view] = timing_rgb.extract(Path(source_root) / take / (view + ".mp4"))
            arrays[view + "__rgb_flow"] = signals[view]
        except (AssertionError, ValueError) as error:
            signals[view] = None
            rgb[view] = {"supported": False, "reason": type(error).__name__}
    for first, second in geometry.PAIRS:
        key = first + "_" + second
        if signals[first] is not None and signals[second] is not None:
            check = timing_rgb.compare(signals[first], signals[second])
            curve = check.pop("curve", None)
            if curve is not None:
                arrays[key + "__rgb_curve"] = curve
            rgb[key] = check
        if first not in offsets or second not in offsets or first in exclusions or second in exclusions:
            continue
        lag = offsets[second] - offsets[first]
        if "search_range" in reports[key] and "motion_curve_excluding_confirmation" in reports[key]:
            fixed[key] = geometry.fixed_check(poses[first], poses[second], lag, reports[key], config)
        else:
            fixed[key] = {"status": "REVIEW", "lag": lag, "reasons": ["no_pair_search_support"]}
        if rgb.get(key, {}).get("supported"):
            fixed[key].update(rgb_best_ncc=rgb[key]["best_ncc"],
                              rgb_minus_joint_frames=float(rgb[key]["best_lag"] - lag))
    proposal["rgb_agreement_1frame_ncc060"] = bool(len(fixed) == 3 and all(
        check.get("rgb_best_ncc", -1) >= .60 and abs(check.get("rgb_minus_joint_frames", np.inf)) <= 1.
        for check in fixed.values()))
    proposal["joint_geometry_screen_pass"] = bool(len(fixed) == 3 and all(
        check["status"] == "JOINT_GEOMETRY_SCREEN_PASS" for check in fixed.values()))
    compact = {key: {k: v for k, v in report.items() if k not in (
        "candidates", "motion_curve_excluding_confirmation", "whole_clip_motion_curve_proposals_only")}
        for key, report in reports.items()}
    save_json(folder / "timing_audit.json", {"take": take, "policy": POLICY,
        "baseline": baseline, "proposal": proposal, "pairs": compact,
        "fixed_joint_checks": fixed, "rgb_crosscheck": rgb,
        "seconds": time.perf_counter() - started})
    temporary = folder / "timing_curves.partial.npz"
    np.savez_compressed(temporary, **arrays)
    temporary.replace(folder / "timing_curves.npz")
    return proposal
