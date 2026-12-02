"""Detector cadence and crop recovery without requiring a GPU or model downloads."""
from types import SimpleNamespace
import threading
import unittest
from unittest.mock import Mock, patch

import numpy as np

from live_detection import DetectionConfig, DetectionState
from processing import ClipError, VideoProcessor
from retrieval_core.observations import ObservationConfig
from test_enrollment import native


class DetectionTests(unittest.TestCase):
    def setUp(self):
        self.processor = VideoProcessor.__new__(VideoProcessor)
        self.processor.inference_lock = threading.Lock()
        self.processor.recognizer = SimpleNamespace(config=ObservationConfig())
        data = native()
        self.kp, self.score = data["kp"][0], data["score"][0]
        self.outputs = []
        def estimate(image, bboxes):
            kp, score = self.outputs.pop(0) if self.outputs else (self.kp, self.score)
            return kp[None].copy(), score[None].copy()
        self.processor.pose = SimpleNamespace(
            det_model=Mock(return_value=np.array([[100., 80., 300., 320.]], np.float32)),
            pose_model=Mock(side_effect=estimate))
        self.state = DetectionState()
        self.image = np.zeros((400, 400, 3), np.uint8)

    def step(self, t, now=None, state=None, image=None):
        with patch("processing.time.monotonic", return_value=t if now is None else now):
            return self.processor.extract_image(self.image if image is None else image,
                tracking=self.state if state is None else state, capture_timestamp=t)

    def test_detects_first_then_every_third_frame(self):
        reasons = []
        for i in range(7):
            self.step(i / 20)
            reasons.append(self.state.details["reason"])
        self.assertEqual(reasons, ["initial", "reuse", "reuse", "interval", "reuse", "reuse", "interval"])
        self.assertEqual(self.processor.pose.det_model.call_count, 3)
        self.assertEqual(self.processor.pose.pose_model.call_count, 7)

    def test_server_and_capture_age_independently_expire_cache(self):
        self.step(0)
        self.step(.01, now=.21)
        self.assertEqual(self.state.details["reason"], "age")
        self.step(.23, now=.22)
        self.assertEqual(self.state.details["reason"], "age")

    def test_dimensions_and_new_session_never_reuse_another_crop(self):
        self.step(0)
        original = self.state.boxes.copy()
        other = DetectionState()
        self.processor.pose.det_model.return_value = original + 10
        self.step(.05, state=other)
        self.assertEqual(other.details["reason"], "initial")
        np.testing.assert_array_equal(self.state.boxes, original)
        self.step(.06, image=np.zeros((400, 500, 3), np.uint8))
        self.assertEqual(self.state.details["reason"], "size_change")
        self.state.clear("discard")
        self.step(.07)
        self.assertEqual(self.state.details["reason"], "discard")

    def test_weak_tracking_reruns_detection_and_pose_on_same_image(self):
        self.step(0)
        scores = self.score.copy(); scores[5] = 0
        self.outputs = [(self.kp, scores)]
        _, recovered, _ = self.step(.05)
        self.assertEqual(self.state.details["reason"], "retry_weak_tracking")
        self.assertEqual(self.state.details["pose_passes"], 2)
        np.testing.assert_array_equal(recovered, self.score)
        self.assertEqual(self.processor.pose.det_model.call_count, 2)

    def test_hand_visibility_drop_and_crop_edge_refresh_same_frame(self):
        self.step(0)
        scores = self.score.copy(); scores[95:101] = 0
        self.outputs = [(self.kp, scores)]
        self.step(.05)
        self.assertEqual(self.state.details["reason"], "retry_hand_visibility")
        points = self.kp.copy(); points[95] = [323, 250]
        self.outputs = [(points, self.score)]
        self.step(.1)
        self.assertEqual(self.state.details["reason"], "retry_crop_edge")

    def test_no_person_then_multiple_people_selects_one(self):
        self.processor.pose.det_model.return_value = np.empty((0, 4), np.float32)
        kp, score, count = self.step(0)
        self.assertEqual(count, 0)
        self.assertTrue(np.isnan(kp).all()); self.assertFalse(score.any())
        self.processor.pose.pose_model.assert_not_called()
        self.assertIsNone(self.state.boxes)
        self.processor.pose.det_model.return_value = np.ones((2, 4), np.float32)
        self.processor.pose.det_model.return_value = np.array([[100, 80, 300, 320], [5, 5, 50, 70]], np.float32)
        _, _, count = self.step(.05)
        self.assertEqual(count, 1)
        np.testing.assert_array_equal(self.state.signer_box, [100, 80, 300, 320])
        self.assertEqual(len(self.state.people), 2)
        with self.assertRaises(ClipError): self.processor.extract_image(self.image)

    def test_signer_lock_ignores_larger_new_person_and_detector_order(self):
        self.step(0)
        signer = np.array([104, 82, 304, 322], np.float32)
        other = np.array([0, 0, 170, 399], np.float32)
        self.processor.pose.det_model.return_value = np.stack([other, signer])
        self.step(.3)
        np.testing.assert_array_equal(self.state.signer_box, signer)
        boxes = self.processor.pose.pose_model.call_args.kwargs['bboxes']
        np.testing.assert_array_equal(boxes, signer[None])
        self.assertFalse(self.state.signer_lost)

    def test_lost_signer_never_falls_back_to_background_person(self):
        self.step(0)
        original = self.state.signer_box.copy()
        self.processor.pose.det_model.return_value = np.array([[0, 0, 45, 80]], np.float32)
        kp, score, count = self.step(.3)
        self.assertEqual(count, 0)
        self.assertTrue(np.isnan(kp).all()); self.assertFalse(score.any())
        self.assertTrue(self.state.signer_lost)
        np.testing.assert_array_equal(self.state.signer_box, original)
        self.processor.pose.det_model.return_value = original[None]
        _, _, count = self.step(.4)
        self.assertEqual(count, 1); self.assertFalse(self.state.signer_lost)

    def test_crossing_people_pause_instead_of_guessing(self):
        self.step(0)
        self.processor.pose.det_model.return_value = np.array([[95, 80, 295, 320], [105, 80, 305, 320]], np.float32)
        _, _, count = self.step(.3)
        self.assertEqual(count, 0); self.assertTrue(self.state.signer_lost)

    def test_explicit_signer_selection_survives_cache_clear(self):
        self.step(0)
        other = np.array([0, 0, 45, 80], np.float32)
        self.processor.pose.det_model.return_value = np.stack([self.state.signer_box, other])
        self.step(.3)
        self.state.select_person((other / [400, 400, 400, 400]).tolist())
        np.testing.assert_array_equal(self.state.signer_box, other)
        self.assertIsNone(self.state.boxes)
        self.assertEqual(self.state.next_reason, 'signer_changed')
        status = self.state.signer_status()
        self.assertTrue(status['people'][0]['selected'])
        self.state.clear('weak_tracking')
        np.testing.assert_array_equal(self.state.signer_box, other)
        for box in (None, [0, 0, 1], [0, 0, float('nan'), 1], [-1, 0, 1, 1], [0, 0, 0, 1], [.8, .8, 1, 1]):
            with self.subTest(box=box), self.assertRaises(ValueError): self.state.select_person(box)

    def test_signer_selection_scales_with_frame_and_stays_session_local(self):
        self.step(0)
        original = self.state.signer_box.copy()
        other = DetectionState()
        self.processor.pose.det_model.return_value = (original * 2)[None]
        self.step(.3, image=np.zeros((800, 800, 3), np.uint8))
        np.testing.assert_array_equal(self.state.signer_box, original * 2)
        self.assertIsNone(other.signer_box)

    def test_uploads_and_interval_one_keep_every_frame_detection(self):
        for _ in range(3): self.processor.extract_image(self.image)
        state = DetectionState(DetectionConfig(interval=1))
        for i in range(3): self.step(i / 20, state=state)
        self.assertEqual(self.processor.pose.det_model.call_count, 6)
        self.assertEqual(self.processor.pose.pose_model.call_count, 6)

    def test_fast_weak_hand_refreshes_even_when_visibility_count_is_unchanged(self):
        self.step(0)
        points, scores = self.kp.copy(), self.score.copy()
        points[[95, 99, 103, 107, 111], 0] += 60
        scores[91:112] = 3.  # Still above the current 2.5 visibility threshold.
        self.outputs = [(points, scores)]
        _, recovered, _ = self.step(.05)
        self.assertEqual(self.state.details["reason"], "probe_fast_uncertain_hand")
        self.assertEqual(self.state.details["pose_passes"], 2)
        np.testing.assert_array_equal(recovered, scores)
        self.assertTrue(self.state.details["probe_kept_primary"])

    def test_confident_hand_motion_does_not_force_extra_detection(self):
        self.step(0)
        points = self.kp.copy()
        points[[95, 99, 103, 107, 111], 0] += 60
        self.outputs = [(points, self.score)]
        self.step(.05)
        self.assertEqual(self.state.details["reason"], "reuse")

    def test_translation_and_one_finger_articulation_do_not_trigger_motion_guard(self):
        self.step(0)
        points, scores = self.kp.copy(), self.score.copy()
        points[91:112, 0] += 20; points[9, 0] += 20
        points[95, 0] += 30
        scores[91:112] = 3.
        self.outputs = [(points, scores)]
        self.step(.05)
        self.assertEqual(self.state.details["reason"], "reuse")

    def test_motion_guard_can_reproduce_legacy_reuse(self):
        state = DetectionState(DetectionConfig(motion_guard=False))
        self.step(0, state=state)
        points, scores = self.kp.copy(), self.score.copy()
        points[[95, 99, 103, 107, 111], 0] += 60; scores[91:112] = 3.
        self.outputs = [(points, scores)]
        self.step(.05, state=state)
        self.assertEqual(state.details["reason"], "reuse")


    def test_retry_masks_weak_outlier_and_records_original_confidence(self):
        self.step(0)
        cached, scores = self.kp.copy(), self.score.copy()
        cached[[95, 99, 103, 107, 111], 0] += 60; scores[91:112] = 3.
        fresh = cached.copy(); fresh[103] = self.kp[103]
        self.outputs = [(cached, scores), (fresh, scores)]
        _, result, _ = self.step(.05)
        self.assertEqual(self.state.details["reason"], "probe_fast_uncertain_hand")
        self.assertEqual(result[103], 0.)
        self.assertEqual(result[99], 3.)
        self.assertEqual(scores[103], 3.)
        evidence = self.state.details["rejected_crop_tips"]
        self.assertEqual([item["joint"] for item in evidence], [103])
        self.assertEqual(evidence[0]["raw_fresh_score"], 3.)
        self.assertEqual(self.state.details["pose_passes"], 2)

    def test_confirming_probe_preserves_original_detection_cadence(self):
        self.step(0)
        original_boxes = self.state.boxes.copy()
        points, scores = self.kp.copy(), self.score.copy()
        points[[95, 99, 103, 107, 111], 0] += 60; scores[91:112] = 3.
        self.outputs = [(points, scores)]
        self.step(.05)
        self.assertTrue(self.state.details["probe_kept_primary"])
        self.assertEqual(self.state.frames, 2)
        self.assertEqual(self.state.captured_at, 0.)
        np.testing.assert_array_equal(self.state.boxes, original_boxes)
        self.outputs = [(points, scores)]
        self.step(.1)
        self.assertEqual(self.state.details["reason"], "reuse")
        self.step(.15)
        self.assertEqual(self.state.details["reason"], "interval")

    def test_probe_missing_person_cannot_retain_cached_observations(self):
        self.step(0)
        points, scores = self.kp.copy(), self.score.copy()
        points[[95,99,103,107,111], 0] += 60; scores[91:112] = 3.
        self.outputs = [(points, scores)]
        self.processor.pose.det_model.return_value = np.empty((0, 4), np.float32)
        kp, score, count = self.step(.05)
        self.assertEqual(count, 0)
        self.assertTrue(np.isnan(kp).all()); self.assertFalse(score.any())
        self.assertIsNone(self.state.boxes)

    def test_consistency_gate_preserves_confident_or_coherent_hand_disagreement(self):
        shifted = self.kp.copy(); shifted[[95,99,103,107,111], 0] += 60
        scores = self.score.copy(); scores[91:112] = 3.
        _, rejected = self.state.gate_crop_disagreement(shifted, scores, self.kp, scores)
        self.assertFalse(rejected)
        shifted = self.kp.copy(); shifted[103, 0] += 60
        _, rejected = self.state.gate_crop_disagreement(shifted, self.score, self.kp, self.score)
        self.assertFalse(rejected)

    def test_consistency_gate_ignores_small_or_missing_point_differences(self):
        shifted = self.kp.copy(); shifted[103, 0] += 5; shifted[107] = np.nan
        scores = self.score.copy(); scores[91:112] = 3.
        _, rejected = self.state.gate_crop_disagreement(shifted, scores, self.kp, scores)
        self.assertFalse(rejected)


if __name__ == "__main__":
    unittest.main()
