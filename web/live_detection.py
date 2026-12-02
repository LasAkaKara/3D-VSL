"""Per-session live detector cache; no mutable state belongs to the shared model."""
from dataclasses import dataclass, asdict

import numpy as np


@dataclass(frozen=True)
class DetectionConfig:
    interval: int = 3
    maximum_age_seconds: float = .2
    edge_fraction: float = .06
    hand_point_drop: int = 5
    motion_guard: bool = True
    maximum_weak_hand_shape_step: float = 1.5
    weak_hand_confidence_fraction: float = .5
    crop_tip_disagreement_palm_fraction: float = .5
    crop_tip_disagreement_shoulder_fraction: float = .1
    crop_tip_disagreement_mad_multiplier: float = 3.


class DetectionState:
    def __init__(self, config=DetectionConfig()):
        self.config = config
        self.details = {}
        self.signer_box = self.signer_wh = None
        self.people = np.empty((0, 4), np.float32)
        self.signer_lost = False
        self.clear()

    @staticmethod
    def overlaps(box, boxes):
        intersection = np.maximum(0, np.minimum(box[2:4], boxes[:, 2:4]) - np.maximum(box[:2], boxes[:, :2])).prod(1)
        area = (box[2:4] - box[:2]).prod()
        areas = (boxes[:, 2:4] - boxes[:, :2]).prod(1)
        return intersection / np.maximum(area + areas - intersection, 1e-6)

    def select_boxes(self, boxes, wh, update=True):
        """Largest person initially; conservative spatial association afterward."""
        boxes = np.asarray(boxes)
        if update:
            self.people = boxes[np.argsort(boxes[:, 0], kind='stable')].copy() if len(boxes) else boxes.copy()
            if self.signer_box is not None and self.signer_wh != tuple(wh):
                self.signer_box *= np.tile(np.array(wh) / self.signer_wh, 2)
            self.signer_wh = tuple(wh)
        chosen = None
        if len(boxes):
            if self.signer_box is None:
                chosen = int(np.argmax((boxes[:, 2:4] - boxes[:, :2]).prod(1)))
            else:
                overlap = self.overlaps(self.signer_box, boxes)
                order = np.argsort(-overlap)
                best = int(order[0])
                area_ratio = (boxes[best, 2:4] - boxes[best, :2]).prod() / max((self.signer_box[2:] - self.signer_box[:2]).prod(), 1.)
                # Overlapping/crossing people cannot be identified reliably by boxes.
                if overlap[best] >= .3 and .5 <= area_ratio <= 2. and (len(order) == 1 or overlap[best] - overlap[order[1]] >= .15):
                    chosen = best
        if update:
            self.signer_lost = self.signer_box is not None and chosen is None
            if chosen is not None:
                self.signer_box = boxes[chosen, :4].astype(float).copy()
        return boxes[chosen:chosen+1] if chosen is not None else boxes[:0]

    def select_person(self, normalized_box):
        """Select one of the last detector results; stale choices fail explicitly."""
        try:
            box = np.asarray(normalized_box, dtype=float)
        except (TypeError, ValueError):
            raise ValueError('Choose a person from the current preview.') from None
        if (box.shape != (4,) or not np.isfinite(box).all() or (box < 0).any()
                or (box > 1).any() or (box[2:] <= box[:2]).any() or not len(self.people)):
            raise ValueError('Choose a person from the current preview.')
        overlap = self.overlaps(box * np.tile(self.signer_wh, 2), self.people)
        order = np.argsort(-overlap)
        if overlap[order[0]] < .5 or (len(order) > 1 and overlap[order[0]] - overlap[order[1]] < .15):
            raise ValueError('Person moved or overlaps another person. Choose again from the current preview.')
        self.signer_box = self.people[order[0], :4].astype(float).copy()
        self.signer_lost = False
        self.clear('signer_changed')

    def signer_status(self):
        selected = -1
        if self.signer_box is not None and len(self.people) and not self.signer_lost:
            selected = int(np.argmax(self.overlaps(self.signer_box, self.people)))
        return {'locked': self.signer_box is not None, 'lost': self.signer_lost,
                'people': [{'box': box[:4].tolist(), 'selected': i == selected} for i, box in enumerate(self.people)]}

    def clear(self, reason="initial"):
        self.boxes = None
        self.wh = None
        self.detected_at = self.captured_at = None
        self.frames = 0
        self.hand_counts = self.hand_roots = None
        self.hand_shape = self.tip_valid = None
        self.current_shape = self.current_tip_valid = None
        self.next_reason = reason

    def reason(self, wh, timestamp, now):
        if self.config.interval == 1:
            return "every_frame"
        if self.wh is not None and tuple(wh) != self.wh:
            self.clear("size_change")
        if self.boxes is None:
            return self.next_reason
        # Check both trusted server time and capture time. Neither client time
        # manipulation nor a stalled connection may keep an old crop alive.
        if now - self.detected_at >= self.config.maximum_age_seconds or timestamp - self.captured_at >= self.config.maximum_age_seconds:
            return "age"
        if self.frames >= self.config.interval:
            return "interval"
        return None

    def detected(self, boxes, wh, timestamp, now):
        self.boxes = np.array(boxes, copy=True)
        self.wh = tuple(wh)
        self.captured_at, self.detected_at = timestamp, now
        self.frames = 0
        self.hand_counts = self.hand_roots = None
        self.hand_shape = self.tip_valid = None

    def quality(self, kp, score, wh, observation_config, check_motion=True):
        from retrieval_core.observations import observation_masks
        _, masks, _, details = observation_masks(kp[None], score[None], np.array(wh), observation_config)
        valid = masks[0]
        if self.config.motion_guard:
            shapes, reliable_tips = [], []
            shoulder = np.linalg.norm(kp[5] - kp[6])
            for root in (91, 112):
                tips = root + np.array([4, 8, 12, 16, 20])
                palm = max(float(np.linalg.norm(kp[root+9] - kp[root])), .06 * shoulder, 1.)
                shapes.append((kp[tips] - kp[root]) / palm)
                reliable_tips.append(valid[tips] & valid[root] & valid[root+9])
            self.current_shape, self.current_tip_valid = np.array(shapes), np.array(reliable_tips)
        counts = np.array([valid[91:112].sum(), valid[112:133].sum()])
        roots = valid[[91, 112]]
        if not valid[[0, 5, 6]].all() or not roots.any():
            return "weak_tracking", counts, roots
        if self.hand_counts is not None and (np.any(self.hand_counts - counts >= self.config.hand_point_drop)
                or np.any(self.hand_roots & ~roots)):
            return "hand_visibility", counts, roots
        # Visibility counts can stay constant while an ambiguous fingertip crosses
        # the later clip-level confidence threshold. Reacquire the crop when a
        # weakly scored hand changes shape/orientation abruptly. Palm-relative
        # coordinates remove simple arm translation; a median over >=3 tips avoids
        # treating one ordinary finger articulation as whole-hand instability.
        if check_motion and self.config.motion_guard and self.hand_shape is not None:
            body_reference = details["threshold"] / observation_config.confidence_fraction
            weak_limit = body_reference * self.config.weak_hand_confidence_fraction
            for hand, root in enumerate((91, 112)):
                common = self.tip_valid[hand] & self.current_tip_valid[hand]
                if common.sum() < 3: continue
                change = np.linalg.norm(self.current_shape[hand] - self.hand_shape[hand], axis=-1)
                confidence = score[root + np.array([4, 8, 12, 16, 20])][common]
                if (np.median(change[common]) > self.config.maximum_weak_hand_shape_step
                        and np.median(confidence) < weak_limit):
                    return "fast_uncertain_hand", counts, roots
        # RTMPose already pads the detector box by 1.25 and adjusts its aspect
        # to 288/384. Guard the actual affine crop, preserving its original scale.
        box = self.boxes[0, :4]
        center = (box[:2] + box[2:]) / 2
        width, height = (box[2:] - box[:2]) * 1.25
        width = max(width, height * .75)
        height = max(height, width / .75)
        scale = np.array([width, height])
        lower, upper = center - scale / 2, center + scale / 2
        joints = np.r_[0, 5, 6, 9, 10, np.arange(91, 133)]
        points = kp[joints[valid[joints]]]
        margin = scale * self.config.edge_fraction
        # Image boundaries cannot be recovered by a larger detected crop.
        low_edge = (points - lower < margin) & (lower >= 0)
        high_edge = (upper - points < margin) & (upper < np.array(wh))
        if low_edge.any() or high_edge.any():
            return "crop_edge", counts, roots
        return None, counts, roots

    def accept(self, counts, roots):
        self.hand_counts, self.hand_roots = counts, roots
        self.hand_shape, self.tip_valid = self.current_shape, self.current_tip_valid
        self.frames += 1

    def gate_crop_disagreement(self, cached_kp, cached_score, fresh_kp, fresh_score):
        """Mark weak, isolated fingertip disagreements between two actual crops.

        Called only on the new fast/uncertain-hand retry. It adds no model pass.
        Keep the primary crop/observations so a confirming probe cannot perturb
        later crop cadence. Raw scores and rejection evidence remain in provenance.
        """
        adjusted = cached_score.copy()
        rejected = []
        body = fresh_score[[5, 6, 7, 8, 9, 10]]
        body = body[np.isfinite(body) & (body > 0)]
        if not len(body): return adjusted, rejected
        weak_limit = float(np.quantile(body, .95)) * self.config.weak_hand_confidence_fraction
        shoulder = np.linalg.norm(fresh_kp[5] - fresh_kp[6])
        for root in (91, 112):
            tips = root + np.array([4, 8, 12, 16, 20])
            finite = np.isfinite(fresh_kp[tips]).all(-1) & np.isfinite(cached_kp[tips]).all(-1)
            finite &= np.isfinite(fresh_score[tips]) & np.isfinite(cached_score[tips])
            if finite.sum() < 3: continue
            delta = np.linalg.norm(fresh_kp[tips] - cached_kp[tips], axis=-1)
            median = float(np.median(delta[finite]))
            mad = float(np.median(np.abs(delta[finite] - median)))
            palm = np.linalg.norm(fresh_kp[root+9] - fresh_kp[root])
            cutoff = max(1., self.config.crop_tip_disagreement_palm_fraction * palm,
                         self.config.crop_tip_disagreement_shoulder_fraction * shoulder,
                         median + self.config.crop_tip_disagreement_mad_multiplier * mad)
            for offset in np.flatnonzero(finite & (delta > cutoff)
                                        & (cached_score[tips] > 0) & (fresh_score[tips] < weak_limit)):
                joint = int(tips[offset])
                rejected.append({"joint": joint, "raw_fresh_score": float(fresh_score[joint]),
                    "cached_score": float(cached_score[joint]), "distance_pixels": float(delta[offset]),
                    "cutoff_pixels": float(cutoff)})
                adjusted[joint] = 0.
        return adjusted, rejected

    def probe_quality(self, boxes, kp, score, wh, observation_config):
        probe = DetectionState(self.config)
        probe.detected(boxes, wh, 0., 0.)
        return probe.quality(kp, score, wh, observation_config)[0]

    def configuration(self):
        return asdict(self.config)
