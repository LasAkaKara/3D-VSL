"""Query visibility check and hand gate for the low-shot projected-3D pipeline.

Visibility check (check_query), on the trimmed 2D descriptor and estimated yaw:
  reject  no descriptor (fewer than half the frames have nose + both shoulders, the
          pilot descriptor's own rule) or fewer than MIN_FRAMES frames
  warn    a hand absent from the whole clip (gated, see below); a hand only partly
          visible; no usable yaw anchors (projected at 0 deg); |yaw| beyond the range
          seen in the reference data (YAW_TESTED)
  ok      otherwise
Hand gate: a hand whose hand-shape coordinates are observed in fewer than
ABSENT_FRACTION of the clip's frames is gated: its fingertip-trajectory and hand-shape
coordinates are set to the same constant in the query and in every template, so that
hand costs nothing. Distances then use a KISSME metric fitted for that visibility pattern
(database signers only, the hand gated on both sides of every training pair), rescaled to
the ungated channel scale. With both hands gated the hand-shape channel is dropped from
the weights and from the hub term (weights renormalised).
"""
import numpy as np

# descriptor columns, left hand first: fingertips 12:22 / 22:32, hand shape 32:52 / 52:72
HAND_COLS = {0: np.r_[12:22, 32:52], 1: np.r_[22:32, 52:72]}
SHAPE_COLS = {0: np.r_[32:52], 1: np.r_[52:72]}
HAND_NAMES = {0: 'left', 1: 'right'}
ABSENT_FRACTION = 0.10   # hand visible (>= half its shape coordinates) in < 10% of frames -> gated
PARTIAL_FRACTION = 0.50  # visible in < 50% of frames -> warning only (gaps are interpolated)
YAW_TESTED = 25.0        # |yaw| of the VSL400 reference clips
MIN_FRAMES = 4


def hand_visible_fraction(p, h):
    """Fraction of frames in which at least half of hand h's shape coordinates are observed."""
    return float((p['mask'][:, SHAPE_COLS[h]].astype(bool).mean(1) >= 0.5).mean())


def absent_hands(p, thr=ABSENT_FRACTION):
    return frozenset(h for h in (0, 1) if hand_visible_fraction(p, h) < thr)


def mirrored_gates(g):
    """The gate set of the mirrored query (mirroring swaps the hands)."""
    return frozenset(1 - h for h in g)


def gate(p, hands):
    """Set the gated hands' coordinates to one constant (observed), so they cost nothing."""
    if p is None or not hands:
        return p
    f, m = p['features'].copy(), p['mask'].copy()
    for h in hands:
        f[:, HAND_COLS[h]] = 0.0
        m[:, HAND_COLS[h]] = 1
    return {**p, 'features': f, 'mask': m}


def check_query(p, yaw):
    """{'status': ok|warn|reject, 'gates': frozenset, 'reasons': [...], 'hands': {...}}."""
    if p is None:
        return {'status': 'reject', 'gates': frozenset(), 'hands': {},
                'reasons': ['no usable body: nose and both shoulders must be visible in at least half of the frames']}
    if len(p['features']) < MIN_FRAMES:
        return {'status': 'reject', 'gates': frozenset(), 'hands': {}, 'reasons': [f'clip too short ({len(p["features"])} frames)']}
    reasons, gates = [], set()
    hands = {HAND_NAMES[h]: round(hand_visible_fraction(p, h), 3) for h in (0, 1)}
    for h in (0, 1):
        f = hands[HAND_NAMES[h]]
        if f < ABSENT_FRACTION:
            gates.add(h)
            reasons.append(f'{HAND_NAMES[h]} hand not visible ({100 * f:.0f}% of frames): gated')
        elif f < PARTIAL_FRACTION:
            reasons.append(f'{HAND_NAMES[h]} hand visible in only {100 * f:.0f}% of frames: gaps interpolated')
    if len(gates) == 2:
        reasons.append('no hand visible: matching on body and arm movement only (low confidence)')
    if yaw is None or not np.isfinite(yaw):
        reasons.append('camera angle not estimated (too few of nose/shoulders/hips): templates projected frontally')
    elif abs(yaw) > YAW_TESTED:
        reasons.append(f'camera turned {yaw:+.0f} deg, beyond the +/-{YAW_TESTED:.0f} deg range of the reference recordings')
    return {'status': 'warn' if reasons else 'ok', 'gates': frozenset(gates), 'reasons': reasons, 'hands': hands}


GATE_SETS = (frozenset({0}), frozenset({1}), frozenset({0, 1}))


def tag(g):
    return 'gate' + ''.join(HAND_NAMES[h][0].upper() for h in sorted(g))  # gateL, gateR, gateLR
