"""Reconcile timing candidates and retain weak estimates for explicit review."""
from itertools import combinations

import numpy as np


VIEWS = ("front", "left", "right")
PAIRS = tuple(combinations(VIEWS, 2))


def candidate_rows(report):
    """Keep finite searched estimates, including a standalone pair winner."""
    rows = report.get("candidates", [])
    if not rows and report.get("selected") is not None:
        rows = [report["selected"]]
    return sorted(
        [row for row in rows
         if row.get("lag") is not None and np.isfinite(row["lag"])
         and row.get("objective", 0.0) is not None
         and np.isfinite(row.get("objective", 0.0))],
        key=lambda row: row["lag"],
    )


def joint_minimum(curves):
    """Minimize searched costs with the implied side lag inside sampled support."""
    left = curves["front_left"]
    right = curves["front_right"]
    side = curves["left_right"]
    best = None
    for left_lag, left_cost in left:
        for right_lag, right_cost in right:
            difference = right_lag - left_lag
            if not side[0, 0] <= difference <= side[-1, 0]:
                continue
            index = np.searchsorted(side[:, 0], difference)
            if 0 < index < len(side) and side[index, 0] - side[index - 1, 0] > 1.01:
                continue
            cost = left_cost + right_cost + float(np.interp(difference, side[:, 0], side[:, 1]))
            if best is None or cost < best["objective"]:
                best = {
                    "objective": float(cost),
                    "offsets_frames": {"front": 0.0, "left": float(left_lag), "right": float(right_lag)},
                    "implied_left_right": float(difference),
                }
    return best


def reconcile(pair_reports, excluded_views=(), *, minimum_motion_ncc=0.45,
              minimum_active_coverage=0.65):
    """Return available offsets with their support limitations and review flags.

    Supported solutions retain the original selection objective. If support
    thresholds remove every solution, finite searched candidates are considered
    again and explicitly labelled as fallback estimates. Pair confirmation and
    independent RGB checks remain separate acceptance evidence.
    """
    allowed = [view for view in VIEWS if view not in excluded_views]
    base = {
        "status": "REVIEW", "accepted": False, "strict_G1_passed": False,
        "source_veto_applied": list(excluded_views),
        "scope": "Timing proposal awaiting confirmation and source/RGB checks",
    }
    if len(allowed) < 2:
        return dict(base, reason="fewer_than_two_compatible_views", reasons=["fewer_than_two_compatible_views"])

    rows = {
        f"{first}_{second}": candidate_rows(pair_reports.get(f"{first}_{second}", {}))
        for first, second in combinations(allowed, 2)
    }
    supported = {
        key: [row for row in values
              if row.get("ncc") is not None and row["ncc"] >= minimum_motion_ncc
              and row.get("active_reference_coverage") is not None
              and row["active_reference_coverage"] >= minimum_active_coverage]
        for key, values in rows.items()
    }
    curves = {
        key: np.array([[row["lag"], row.get("objective", 0.0)] for row in values], dtype=float)
        for key, values in rows.items()
    }
    supported_curves = {
        key: np.array([[row["lag"], row.get("objective", 0.0)] for row in values], dtype=float)
        for key, values in supported.items()
    }
    pair_reasons = {
        key: list(pair_reports.get(key, {}).get("reasons", [])) for key in rows
    }
    individual = {
        key: min(values, key=lambda row: row.get("objective", 0.0))["lag"]
        for key, values in rows.items() if values
    }
    # Preserve the existing per-pair winners in provenance when supplied.
    individual.update({
        key: report["selected"]["lag"] for key, report in pair_reports.items()
        if key in rows and report.get("selected") is not None
    })
    base.update(individual_offsets=individual, pair_review_reasons=pair_reasons)

    if len(allowed) == 2:
        key = next(iter(rows))
        if not rows[key]:
            return dict(base, reason="no_finite_pair_candidate", reasons=["no_finite_pair_candidate"])
        pool = supported[key] or rows[key]
        winner = min(pool, key=lambda row: row.get("objective", 0.0))
        weak = not supported[key]
        return dict(
            base, views=allowed, offsets_frames={allowed[0]: 0.0, allowed[1]: float(winner["lag"])},
            proposal_kind="weak_pair_fallback" if weak else "pair_candidate",
            fallback_used=weak, reasons=["weak_pair_support"] if weak else [],
            used_pairs=[key],
        )

    missing = [key for key, values in rows.items() if not values]
    unsupported = [key for key, values in supported.items() if not values]
    reasons = []
    candidate = None
    kind = "supported_joint_candidate"
    if not unsupported:
        candidate = joint_minimum(supported_curves)
        if candidate is None:
            reasons.append("no_joint_support")
    elif missing:
        reasons.append("unsupported_pair")
    else:
        reasons.append("no_motion_supported_joint_solution")

    if candidate is None and not missing:
        candidate = joint_minimum(curves)
        kind = "weak_joint_fallback"

    if candidate is None:
        # A connected pair tree still determines a complete relative timeline.
        # It has no supported three-pair cost and carries that limitation.
        winners = {
            key: min(values, key=lambda row: row.get("objective", 0.0))
            for key, values in rows.items() if values
        }
        if not winners:
            return dict(base, reason="no_finite_pair_candidate", reasons=["no_finite_pair_candidate"])
        if len(winners) == 1:
            key, winner = next(iter(winners.items()))
            first, second = key.split("_")
            return dict(
                base, proposal_kind="partial_pair_fallback", fallback_used=True,
                views=[first, second], offsets_frames={first: 0.0, second: float(winner["lag"])},
                reason="incomplete_camera_support", reasons=["incomplete_camera_support"],
                used_pairs=[key], missing_pairs=missing,
            )
        keys = min(
            combinations(winners, 2),
            key=lambda keys: sum(winners[key].get("objective", 0.0) for key in keys),
        )
        lags = {key: winners[key]["lag"] for key in keys}
        if "front_left" in lags and "front_right" in lags:
            left, right = lags["front_left"], lags["front_right"]
        elif "front_left" in lags:
            left = lags["front_left"]
            right = left + lags["left_right"]
        else:
            right = lags["front_right"]
            left = right - lags["left_right"]
        candidate = {
            "offsets_frames": {"front": 0.0, "left": float(left), "right": float(right)},
            "implied_left_right": float(right - left),
            "pair_tree_objective": float(sum(winners[key].get("objective", 0.0) for key in keys)),
            "used_pairs": list(keys),
        }
        kind = "pair_tree_fallback"
        reasons.append("no_supported_three_pair_cost")

    candidate.update(base)
    candidate.update(
        proposal_kind=kind, fallback_used=kind != "supported_joint_candidate",
        reasons=reasons, unsupported_pairs=unsupported, missing_pairs=missing,
        views=list(VIEWS),
    )
    if reasons:
        candidate["reason"] = reasons[0]
    if all(key in individual for key in ("front_left", "front_right", "left_right")):
        candidate["pairwise_closure_before_reconciliation"] = float(
            individual["front_left"] + individual["left_right"] - individual["front_right"]
        )
    return candidate
