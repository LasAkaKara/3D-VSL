"""Controlled boundary, bounded transport, and cached-live-inference checks."""
import http.client
import json
from pathlib import Path
import tempfile
import threading
import time
from types import SimpleNamespace
import unittest

import cv2
import numpy as np

from processing import ClipError, InferenceBusy, VideoProcessor, smooth_live_points
from gallery import EnrollmentGallery
from live_detection import DetectionConfig
from live import BoundaryConfig, LiveSessions, MAX_SESSIONS, Segmenter
from retrieval_core.observations import ObservationConfig
from server import Jobs, Server
from test_enrollment import core, native


def pose(shift=0., finger=0., tracked=True):
    data = native()
    kp, scores = data["kp"][0].copy(), data["score"][0].copy()
    kp[[9, 10], 0] += shift
    kp[91:133, 0] += shift
    kp[95, 0] += finger
    if not tracked: scores[:] = 0
    return kp, scores


class BoundaryTests(unittest.TestCase):
    def setUp(self):
        self.segmenter = Segmenter(ObservationConfig(), BoundaryConfig(pause_seconds=.6))
        self.t = 0.
        self.segments = []

    def feed(self, shift=0., finger=0., tracked=True, count=1):
        response = None
        for _ in range(count):
            kp, score = pose(shift, finger, tracked)
            response, _ = self.segmenter.observe(self.t, kp, score, (400, 400), .01)
            if response: self.segments.append(response)
            self.t = round(self.t + .1, 6)
        return response

    def start_motion(self):
        self.feed(); self.feed(5); self.feed(10)

    def test_stillness_finishes_once_and_repeated_words_remain_separate(self):
        self.start_motion(); self.feed(10, count=10)
        self.assertEqual(len(self.segments), 1)
        self.feed(10, count=8)
        self.assertEqual(len(self.segments), 1)
        self.feed(15); self.feed(20); self.feed(20, count=10)
        self.assertEqual(len(self.segments), 2)
        for observations, metadata in self.segments:
            self.assertEqual(metadata["boundary"], "pause")
            self.assertTrue((np.diff(observations["timestamps"]) > 0).all())
            self.assertGreaterEqual(len(observations["kp"]), 4)

    def test_short_internal_pause_does_not_split(self):
        self.start_motion(); self.feed(10, count=3)
        self.assertFalse(self.segments)
        self.feed(15); self.feed(20); self.feed(20, count=10)
        self.assertEqual(len(self.segments), 1)

    def test_finger_motion_with_stationary_wrists_prevents_stillness_boundary(self):
        self.feed(); self.feed(finger=5); self.feed(finger=10)
        for i in range(16): self.feed(finger=5 if i % 2 else 10)
        self.assertFalse(self.segments)
        self.assertTrue(self.segmenter.frames)
        self.feed(finger=10, count=10)
        self.assertEqual(len(self.segments), 1)

    def test_tracking_loss_is_not_a_pause_or_a_word(self):
        self.start_motion(); self.feed(10, tracked=False, count=16)
        self.assertFalse(self.segments)
        self.assertFalse(self.segmenter.frames)
        self.assertEqual(self.segmenter.state, "tracking_lost")

    def test_timestamp_gap_discards_active_segment(self):
        self.start_motion(); self.t += 2.
        self.feed(10)
        self.assertFalse(self.segmenter.frames)
        self.assertFalse(self.segments)
        self.assertIn("gap", self.segmenter.message)

    def test_manual_finish_discard_and_invalid_timestamps(self):
        self.start_motion(); self.feed(15, count=4)
        observations, meta = self.segmenter.finish()
        self.assertEqual(meta["boundary"], "manual")
        self.assertFalse(self.segmenter.frames)
        self.assertGreater(len(observations["kp"]), 3)
        with self.assertRaises(ClipError): self.segmenter.finish()
        self.feed(20); self.segmenter.discard()
        self.assertFalse(self.segmenter.frames)
        kp, scores = pose()
        with self.assertRaises(ClipError): self.segmenter.observe(-1, kp, scores, (400, 400))

    def test_duration_limit_never_fabricates_a_word(self):
        self.segmenter = Segmenter(ObservationConfig(), BoundaryConfig(maximum_duration=.8))
        self.feed()
        for i in range(15): self.feed(10 if i % 2 else 20)
        self.assertFalse(self.segments)

    def test_manual_only_mode_preserves_long_holds(self):
        self.segmenter = Segmenter(ObservationConfig(), BoundaryConfig(pause_seconds=.6, auto_split=False))
        self.start_motion(); self.feed(10, count=25)
        self.assertFalse(self.segments)
        self.assertTrue(self.segmenter.frames)
        _, metadata = self.segmenter.finish()
        self.assertEqual(metadata["boundary"], "manual")

    def test_thirty_fps_preserves_long_sign_and_still_enforces_duration(self):
        segmenter = Segmenter(ObservationConfig(), BoundaryConfig(auto_split=False))
        for i in range(301):
            kp, score = pose(10 if i % 2 else 20)
            segmenter.observe(i / 30, kp, score, (400, 400))
        self.assertGreater(len(segmenter.frames), 160)
        observations, _ = segmenter.finish()
        self.assertGreater(observations["timestamps"][-1], 9.)
        for i in range(301, 690):
            kp, score = pose(10 if i % 2 else 20)
            segmenter.observe(i / 30, kp, score, (400, 400))
        self.assertLess(len(segmenter.frames), 100)

    def test_excessive_frame_rate_remains_bounded(self):
        segmenter = Segmenter(ObservationConfig(), BoundaryConfig(auto_split=False))
        for i in range(600):
            kp, score = pose(10 if i % 2 else 20)
            segmenter.observe(i / 100, kp, score, (400, 400))
        self.assertLess(len(segmenter.frames), 512)
        # Tiny but increasing client timestamps must not bypass the memory cap
        # while tracking is lost and its time-based discard has not fired yet.
        segmenter = Segmenter(ObservationConfig(), BoundaryConfig(auto_split=False))
        for i in range(600):
            kp, score = pose(10 if i % 2 else 20, tracked=i < 3)
            segmenter.observe(i / 1000, kp, score, (400, 400))
        self.assertFalse(segmenter.frames)


class ManualCaptureTests(unittest.TestCase):
    def setUp(self):
        self.segmenter = Segmenter(ObservationConfig(), BoundaryConfig(auto_split=False, manual_capture=True))

    def feed(self, t, shift=0., tracked=True):
        kp, scores = pose(shift, tracked=tracked)
        segment, _ = self.segmenter.observe(t, kp, scores, (400, 400))
        self.assertIsNone(segment)
        return kp, scores

    def test_only_explicitly_bounded_raw_frames_are_captured(self):
        for index in range(10):
            self.feed(index*.1, 30 if index % 2 else 0)
        self.assertFalse(self.segmenter.frames)
        self.segmenter.start_capture()
        captured = [self.feed(1.+index*.1, 30 if index % 2 else 0) for index in range(30)]
        native, metadata = self.segmenter.finish('manual_start_stop')
        self.assertEqual(metadata['boundary'], 'manual_start_stop')
        self.assertEqual(metadata['capture_start'], 1.)
        self.assertAlmostEqual(metadata['capture_end'], 2.9)
        self.assertEqual(metadata['capture_controls']['trimmed_frames'], 10)
        self.assertAlmostEqual(metadata['capture_controls']['untrimmed_capture_end'], 3.9)
        self.assertGreaterEqual(metadata['capture_controls']['stop_received_monotonic'], metadata['capture_controls']['start_received_monotonic'])
        np.testing.assert_array_equal(native['kp'], np.stack([row[0] for row in captured[:20]]))
        np.testing.assert_array_equal(native['score'], np.stack([row[1] for row in captured[:20]]))
        self.assertFalse(self.segmenter.recording)
        for index in range(10):
            self.feed(4.+index*.1, 40)
        self.assertFalse(self.segmenter.frames)
        self.assertEqual(self.segmenter.state, 'manual_idle')

    def test_long_stillness_and_missing_landmarks_do_not_end_capture(self):
        self.segmenter.start_capture()
        for index in range(30):
            self.feed(index*.1, tracked=index < 15)
        self.assertTrue(self.segmenter.recording)
        self.assertEqual(len(self.segmenter.frames), 30)
        native, _ = self.segmenter.finish('manual_start_stop')
        self.assertFalse(native['score'][15:].any())

    def test_duplicate_start_does_not_overwrite_and_short_stop_can_retry(self):
        self.segmenter.start_capture()
        self.feed(0.)
        with self.assertRaises(ClipError): self.segmenter.start_capture()
        self.assertEqual(len(self.segmenter.frames), 1)
        with self.assertRaises(ClipError): self.segmenter.finish('manual_start_stop')
        self.assertFalse(self.segmenter.recording)
        self.segmenter.start_capture()
        for index in range(20): self.feed(.1+index*.1)
        native, _ = self.segmenter.finish('manual_start_stop')
        self.assertEqual(len(native['kp']), 10)
        with self.assertRaises(ClipError): self.segmenter.finish('manual_start_stop')

    def test_stop_trim_uses_timestamps_and_keeps_rgb_pose_pairs(self):
        self.segmenter.start_capture()
        times = [0., .11, .29, .5, .72, .83, 1.1, 1.4, 1.8]
        originals = []
        for index, t in enumerate(times):
            kp, score = pose(index)
            self.segmenter.observe(t, kp, score, (400, 400), .01, rgb=bytes([index])*10)
            originals.append(kp)
        native, metadata = self.segmenter.finish('manual_start_stop')
        np.testing.assert_array_equal(native['timestamps'], times[:5])
        np.testing.assert_array_equal(native['kp'], originals[:5])
        self.assertEqual(native['_rgb_frames'], tuple(bytes([i])*10 for i in range(5)))
        self.assertEqual(metadata['rgb_frame_count'], 5)
        self.assertEqual(metadata['rgb_bytes'], 50)
        self.assertAlmostEqual(metadata['extraction_seconds'], .05)
        self.assertEqual(metadata['capture_controls']['stop_trim_seconds'], 1.)
        self.assertEqual(metadata['capture_controls']['trimmed_frames'], 4)

    def test_stop_rejects_capture_too_short_after_trim(self):
        self.segmenter.start_capture()
        for index in range(15): self.feed(index*.1)
        with self.assertRaisesRegex(ClipError, 'after trimming'):
            self.segmenter.finish('manual_start_stop')
        self.assertFalse(self.segmenter.recording)
        self.assertFalse(self.segmenter.frames)

    def test_gap_discard_and_duration_limit_never_submit(self):
        self.segmenter.start_capture(); self.feed(0.); self.feed(2.)
        self.assertFalse(self.segmenter.recording)
        self.assertFalse(self.segmenter.frames)
        self.segmenter = Segmenter(ObservationConfig(), BoundaryConfig(auto_split=False, manual_capture=True, maximum_duration=.8))
        self.segmenter.start_capture()
        for index in range(20): self.feed(index*.1)
        self.assertFalse(self.segmenter.recording)
        self.assertFalse(self.segmenter.frames)


class NoiseBoundaryTests(unittest.TestCase):
    def test_noisy_pause_across_frame_rates_preserves_original_coordinates(self):
        for rate in (12.5, 18., 30.):
            for noise, multiplier in ((1., 1.), (1.5, 2.)):
                with self.subTest(rate=rate, noise=noise):
                    segmenter = Segmenter(ObservationConfig(), BoundaryConfig(noise_multiplier=multiplier))
                    random = np.random.default_rng(42)
                    originals, segments, split_times = [], [], []
                    for index in range(int(rate * 4)):
                        t = index / rate
                        kp, score = pose(0 if t < .5 else min(60, (t - .5) * 100))
                        kp += random.normal(0, noise, kp.shape)
                        originals.append(kp.copy())
                        segment, _ = segmenter.observe(t, kp, score, (640, 480))
                        np.testing.assert_array_equal(kp, originals[-1])
                        if segment:
                            segments.append(segment); split_times.append(t)
                    self.assertEqual(len(segments), 1)
                    self.assertLess(split_times[0], 1.1 + 1.2 + .6)
                    native, metadata = segments[0]
                    start = round(metadata['capture_start'] * rate)
                    np.testing.assert_array_equal(native['kp'], np.stack(originals[start:start+len(native['kp'])]))

    def test_idle_jitter_and_single_tip_outlier_do_not_create_words(self):
        for rate in (12.5, 18., 30.):
            segmenter = Segmenter(ObservationConfig())
            random = np.random.default_rng(42)
            for index in range(int(rate * 4)):
                kp, score = pose(); kp += random.normal(0, .8, kp.shape)
                if index == int(rate * 2):
                    kp[95, 0] += 30
                segment, _ = segmenter.observe(index/rate, kp, score, (640, 480))
                self.assertIsNone(segment)
            self.assertFalse(segmenter.frames)

    def test_palm_scale_jitter_does_not_mimic_finger_movement(self):
        segmenter = Segmenter(ObservationConfig(), BoundaryConfig(pause_seconds=.6))
        segments = []
        for index in range(30):
            kp, score = pose(min(index * 5, 30))
            kp[100, 1] += 8 if index % 2 else -5
            kp[121, 1] += 8 if index % 2 else -5
            segment, _ = segmenter.observe(index*.1, kp, score, (400, 400))
            if segment:
                segments.append(segment)
        self.assertEqual(len(segments), 1)

    def test_slow_finger_drift_is_not_a_pause(self):
        for rate in (12.5, 18., 30.):
            segmenter = Segmenter(ObservationConfig())
            segments = []
            for index in range(int(rate * 6)):
                t = index/rate
                kp, score = pose(min(t*100, 30), finger=max(0., min(t-1, 3))*8)
                segment, _ = segmenter.observe(t, kp, score, (400, 400))
                if segment:
                    self.assertGreaterEqual(t, 4.)
                    segments.append(segment)
            self.assertEqual(len(segments), 1)


class FakeLiveProcessor:
    def __init__(self):
        self.recognizer = SimpleNamespace(config=ObservationConfig())
        self.calls = 0
    def extract_image(self, image, wait=False, **kwargs):
        self.calls += 1
        kp, score = pose(10 * min(self.calls, 3))
        return kp, score, 1


class SessionTests(unittest.TestCase):
    def setUp(self):
        self.processor = FakeLiveProcessor()
        self.saved = []
        self.manager = LiveSessions(self.processor, lambda *segment: self.saved.append(segment) or "a" * 32)
        self.id = self.manager.start(.6)["id"]
        self.jpeg = cv2.imencode(".jpg", np.zeros((400, 400, 3), np.uint8))[1].tobytes()

    def test_live_frame_capacity_overlap_timestamp_validation_and_expiry(self):
        self.manager.frame(self.id, 0., self.jpeg)
        session = self.manager.get(self.id)
        session.lock.acquire()
        try:
            with self.assertRaises(InferenceBusy): self.manager.frame(self.id, .1, self.jpeg)
        finally: session.lock.release()
        with self.assertRaises(ClipError): self.manager.frame(self.id, 0., self.jpeg)
        self.assertEqual(self.processor.calls, 1)
        for _ in range(MAX_SESSIONS - 1): self.manager.start()
        with self.assertRaises(InferenceBusy): self.manager.start()
        session.touched -= 61
        with self.assertRaises(ClipError): self.manager.get(self.id)
        self.manager.start()

    def test_pause_tolerance_validation_and_session_configuration(self):
        self.assertEqual(self.manager.get(self.id).segmenter.config.noise_multiplier, 2.)
        for value in (None, True, 2, 'unknown', []):
            with self.subTest(value=value), self.assertRaises(ClipError):
                self.manager.start(pause_tolerance=value)
        for value, expected in (('normal', 1.), ('relaxed', 2.), ('precise', .5)):
            response = self.manager.start(pause_tolerance=value)
            self.assertEqual(response['pause_tolerance'], value)
            self.assertEqual(self.manager.get(response['id']).segmenter.config.noise_multiplier, expected)
            self.manager.stop(response['id'])

    def test_completed_segment_reuses_native_observations(self):
        job = None
        for index in range(15):
            response = self.manager.frame(self.id, index * .1, self.jpeg)
            job = response.get("job_id") or job
        self.assertEqual(job, "a" * 32)
        self.assertEqual(len(self.saved), 1)
        self.assertEqual(self.saved[0][0]["kp"].shape[1:], (133, 2))
        self.assertEqual(self.processor.calls, 15)

    def test_manual_controls_submit_once_without_motion_or_pause_boundaries(self):
        response = self.manager.start(auto_split=False, manual_capture=True)
        manual = response['id']
        for index in range(10): self.manager.frame(manual, index*.1, self.jpeg)
        self.assertFalse(self.saved)
        self.assertEqual(self.manager.get(manual).segmenter.status()['segment_frames'], 0)
        self.manager.control(manual, 'start_sign')
        for index in range(30): self.manager.frame(manual, 1.+index*.1, self.jpeg)
        self.assertFalse(self.saved)
        response = self.manager.control(manual, 'stop_sign')
        self.assertEqual(response['job_id'], 'a'*32)
        self.assertEqual(len(self.saved), 1)
        self.assertEqual(self.saved[0][1]['boundary'], 'manual_start_stop')
        self.assertEqual(len(self.saved[0][0]['kp']), 20)
        self.assertEqual(len(self.saved[0][0]['_rgb_frames']), 20)
        with self.assertRaises(ClipError): self.manager.control(manual, 'stop_sign')
        for index in range(10): self.manager.frame(manual, 4.+index*.1, self.jpeg)
        self.assertEqual(len(self.saved), 1)
        for value in (True, 1, 'yes'):
            with self.assertRaises(ClipError): self.manager.start(manual_capture=value)
        with self.assertRaises(ClipError): self.manager.control(self.id, 'start_sign')

    def test_pause_stops_inference_and_resume_starts_fresh_without_losing_signer(self):
        manual = self.manager.start(auto_split=False, manual_capture=True)['id']
        session = self.manager.get(manual)
        session.detection.signer_box = np.array([10., 10., 350., 399.])
        self.manager.control(manual, 'start_sign')
        for i in range(10): self.manager.frame(manual, i*.1, self.jpeg)
        calls = self.processor.calls
        paused = self.manager.control(manual, 'pause')
        self.assertTrue(paused['paused'])
        self.assertFalse(paused['recording'])
        self.assertEqual(paused['segment_frames'], 0)
        self.assertEqual(self.manager.frame(manual, 100., self.jpeg)['state'], 'paused')
        self.assertEqual(self.processor.calls, calls)
        self.assertFalse(self.saved)
        for action in ('start_sign', 'stop_sign', 'finish', 'select_signer'):
            with self.assertRaisesRegex(ClipError, 'paused'): self.manager.control(manual, action)
        self.manager.control(manual, 'pause')
        resumed = self.manager.control(manual, 'resume')
        self.assertFalse(resumed['paused'])
        self.assertIsNone(session.segmenter.last_t)
        np.testing.assert_array_equal(session.detection.signer_box, [10., 10., 350., 399.])
        self.manager.control(manual, 'start_sign')
        self.manager.frame(manual, 101., self.jpeg)
        self.assertTrue(session.segmenter.recording)
        self.assertEqual(len(session.segmenter.frames), 1)
        self.manager.control(manual, 'resume')
        self.assertEqual(len(session.segmenter.frames), 1)  # Duplicate resume cannot erase a new sign.

    def test_paused_heartbeat_preserves_and_flushes_held_word_exactly_once(self):
        manual = self.manager.start(auto_split=False, manual_capture=True)['id']
        self.manager.control(manual, 'start_sign')
        for i in range(30): self.manager.frame(manual, i*.1, self.jpeg)
        original = self.manager.submit
        def busy(*_): raise InferenceBusy('busy')
        self.manager.submit = busy
        self.manager.control(manual, 'stop_sign')
        paused = self.manager.control(manual, 'pause')
        self.assertTrue(paused['holding'])
        session = self.manager.get(manual); session.touched -= 59
        touched = session.touched
        self.manager.control(manual, 'pause')
        self.assertGreater(session.touched, touched)
        self.assertEqual(len(session.pending[0]['kp']), 20)
        self.manager.submit = original
        flushed = self.manager.control(manual, 'pause')
        self.assertEqual(flushed['job_id'], 'a'*32)
        self.assertFalse(flushed['holding'])
        self.manager.control(manual, 'pause')
        self.manager.control(manual, 'resume')
        self.assertEqual(len(self.saved), 1)
        self.assertEqual(len(self.saved[0][0]['kp']), 20)

    def test_pause_resume_automatic_mode_does_not_bridge_motion_history(self):
        for i in range(3): self.manager.frame(self.id, i*.1, self.jpeg)
        self.assertTrue(self.manager.get(self.id).segmenter.frames)
        self.manager.control(self.id, 'pause')
        self.manager.control(self.id, 'resume')
        for i in range(16): self.manager.frame(self.id, 50.+i*.1, self.jpeg)
        self.assertFalse(self.manager.get(self.id).segmenter.frames)
        self.assertFalse(self.saved)

    def test_manual_held_capture_is_not_overwritten_or_submitted_twice(self):
        manual = self.manager.start(auto_split=False, manual_capture=True)['id']
        self.manager.control(manual, 'start_sign')
        for index in range(30): self.manager.frame(manual, index*.1, self.jpeg)
        def busy(*args): raise InferenceBusy('busy')
        original = self.manager.submit; self.manager.submit = busy
        response = self.manager.control(manual, 'stop_sign')
        self.assertEqual(response['state'], 'waiting_for_query_slot')
        with self.assertRaises(InferenceBusy): self.manager.control(manual, 'start_sign')
        self.manager.submit = original
        response = self.manager.frame(manual, 3., self.jpeg)
        self.assertEqual(response['job_id'], 'a'*32)
        self.manager.frame(manual, 3.1, self.jpeg)
        self.assertEqual(len(self.saved), 1)

    def test_select_signer_discards_unfinished_and_preserves_other_sessions(self):
        session = self.manager.get(self.id)
        session.detection.select_boxes(np.array([[10, 20, 100, 150], [150, 20, 390, 390]], np.float32), (400, 400))
        session.segmenter.frames = [{'unfinished': True}]
        session.pending = ({'old': True}, {})
        other_id = self.manager.start()['id']
        response = self.manager.control(self.id, 'select_signer', [.025, .05, .25, .375])
        self.assertEqual(response['segment_frames'], 0)
        self.assertIsNone(session.pending)
        self.assertTrue(response['signer']['people'][0]['selected'])
        self.assertIsNone(self.manager.get(other_id).detection.signer_box)
        self.assertEqual(self.saved, [])

    def test_full_query_queue_holds_exactly_one_segment_without_extra_extraction(self):
        busy = [True]
        def submit(*segment):
            if busy[0]: raise InferenceBusy("full")
            self.saved.append(segment); return "b" * 32
        self.manager.submit = submit
        for index in range(15): self.manager.frame(self.id, index * .1, self.jpeg)
        session = self.manager.get(self.id)
        self.assertIsNotNone(session.pending)
        before = self.processor.calls
        response = self.manager.frame(self.id, 1.6, self.jpeg)
        self.assertEqual(response["state"], "waiting_for_query_slot")
        self.assertEqual(self.processor.calls, before)
        busy[0] = False
        response = self.manager.frame(self.id, 1.7, self.jpeg)
        self.assertEqual(response["job_id"], "b" * 32)
        self.assertIsNone(session.pending)
        self.assertEqual(self.processor.calls, before)
        self.assertEqual(len(self.saved), 1)

    def test_stop_during_inference_cannot_submit_a_late_segment(self):
        entered, release = threading.Event(), threading.Event()
        original = self.processor.extract_image
        def blocked(*args, **kwargs):
            entered.set(); release.wait(3); return original(*args, **kwargs)
        self.processor.extract_image = blocked
        errors = []
        def frame():
            try: self.manager.frame(self.id, 0., self.jpeg)
            except ClipError as error: errors.append(str(error))
        worker = threading.Thread(target=frame); worker.start()
        self.assertTrue(entered.wait(3)); self.manager.stop(self.id); release.set(); worker.join(3)
        self.assertTrue(errors)
        self.assertFalse(self.saved)

    def test_shared_pose_model_rejects_busy_live_inference(self):
        processor = VideoProcessor.__new__(VideoProcessor)
        processor.inference_lock = threading.Lock(); processor.inference_lock.acquire()
        try:
            with self.assertRaises(InferenceBusy): processor.extract_image(np.zeros((64, 64, 3), np.uint8), wait=False)
        finally: processor.inference_lock.release()


class LiveSmoothingTests(unittest.TestCase):
    def test_rts_suppresses_a_spike_without_crossing_gaps(self):
        observations = native()
        observations["kp"][[2, 4, 6], 95, 0] += 8
        observations["score"][4, 95] = 0
        observations["timestamps"][6:] += .2
        original = observations["kp"].copy()

        smoothed, changed = smooth_live_points(observations, ObservationConfig())

        self.assertGreater(changed, 0)
        self.assertLess(smoothed["kp"][2, 95, 0], 158)
        np.testing.assert_array_equal(smoothed["kp"][4:6, 95], original[4:6, 95])
        observations["kp"][6:, 95, 0] += 30
        shifted, _ = smooth_live_points(observations, ObservationConfig())
        np.testing.assert_array_equal(smoothed["kp"][:6], shifted["kp"][:6])
        np.testing.assert_array_equal(smoothed["score"], observations["score"])
        np.testing.assert_array_equal(smoothed["timestamps"], observations["timestamps"])


class LiveHTTPTests(unittest.TestCase):
    def test_transport_validation_and_cached_native_query(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            processor = VideoProcessor.__new__(VideoProcessor)
            processor.recognizer = core(root / "core")
            processor.application_gallery = EnrollmentGallery(root / "gallery", processor.recognizer)
            processor.method = "learned"
            processor.live_detection_config = DetectionConfig()
            processor.extract_image = FakeLiveProcessor().extract_image
            jobs = Jobs(processor, root / "jobs")
            server = Server(("127.0.0.1", 0), jobs)
            worker = threading.Thread(target=server.serve_forever, daemon=True); worker.start()
            def request(method, path, body=b"", content_type="application/json"):
                conn = http.client.HTTPConnection(*server.server_address, timeout=5)
                try:
                    try:
                        conn.request(method, path, body, {"Content-Type": content_type})
                    except BrokenPipeError:
                        # Oversized Content-Length is rejected before body upload.
                        # The response remains readable after this early close.
                        pass
                    response = conn.getresponse(); return response.status, json.loads(response.read())
                finally: conn.close()
            try:
                status, session = request("POST", "/api/live", b'{"pause_seconds":0.6}')
                self.assertEqual(status, 200)
                self.assertEqual(session["pause_tolerance"], "relaxed")
                endpoint = f"/api/live/{session['id']}/frames?t=0"
                self.assertEqual(request("POST", endpoint, b"bad", "text/plain")[0], 415)
                self.assertEqual(request("POST", endpoint, b"bad", "image/jpeg")[0], 422)
                self.assertEqual(request("POST", endpoint, b"x" * 524289, "image/jpeg")[0], 413)
                self.assertEqual(request("POST", "/api/live", b'{"pause_seconds":0}')[0], 422)
                observations = native()
                observations["kp"][3, 95, 0] += 8
                observations["score"][4, 95] = 0
                metadata = {"source_kind": "live", "boundary": "manual", "extraction_seconds": .1, "capture_end": 1.}
                query_id = jobs.submit_live(observations, metadata)
                until = time.monotonic() + 5
                while jobs.get(query_id)["status"] not in ("complete", "failed") and time.monotonic() < until: time.sleep(.01)
                result = jobs.get(query_id)
                self.assertEqual(result["status"], "complete", result)
                self.assertTrue(result["result"]["match_accepted"])
                self.assertEqual(len(result["result"]["ranking"]), 5)
                comparison = result["result"]["postprocessing"]
                self.assertEqual(len(comparison["ranking"]), 5)
                self.assertEqual(comparison["method"], "kalman_rts_2d")
                self.assertGreater(comparison["changed_landmarks"], 0)
                raw_status, raw_pose = request("GET", result["pose_url"])
                post_status, post_pose = request("GET", result["postprocessed_pose_url"])
                self.assertEqual((raw_status, post_status), (200, 200))
                self.assertEqual(post_pose["timestamps"], raw_pose["timestamps"])
                self.assertEqual(post_pose["wh"], raw_pose["wh"])
                self.assertEqual(raw_pose["kp"][3][95], [158., 250.])
                smoothed, _ = smooth_live_points(observations, processor.recognizer.config)
                self.assertEqual(post_pose["kp"][3][95], smoothed["kp"][3, 95].tolist())
                self.assertEqual(post_pose["kp"][4][95], [None, None])
                self.assertEqual(request("GET", f"/api/enrollments/{query_id}/pose-smoothed.json")[0], 404)
                with np.load(root / "jobs" / query_id / "native.npz") as saved:
                    np.testing.assert_array_equal(saved["kp"], observations["kp"])
                self.assertEqual(result["result"]["live_segment"]["live_detection"]["interval"], 3)
                self.assertRegex(result["result"]["live_segment"]["live_detection_code_sha256"], r"^[0-9a-f]{64}$")
                self.assertFalse((root / "jobs" / query_id / "upload.video").exists())
                self.assertEqual(request("DELETE", f"/api/live/{session['id']}")[0], 200)
            finally:
                server.shutdown(); server.server_close(); jobs.close(); processor.application_gallery.close()


if __name__ == "__main__": unittest.main()
