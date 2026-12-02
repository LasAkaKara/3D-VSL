"""Lower-edge exits can confirm a rest; arbitrary missing hands cannot."""
import unittest
import numpy as np
from live import Segmenter, BoundaryConfig
from retrieval_core.observations import ObservationConfig
from test_live import pose


def lowered_pose(visible=False, missing=False, finger=0., torso=0.):
    kp, score = pose()
    kp[[7, 8], 1] = 240
    y = 310 if visible else 390
    for wrist, root, x in ((9, 91, 150), (10, 112, 250)):
        kp[wrist] = [x, y]; kp[root:root+21] = [x, y]
        kp[root+9, 1] += 15
    kp[95, 0] += finger
    kp[:, 0] += torso
    if missing: score[np.r_[9, 10, 91:133]] = 0
    return kp, score


class LoweredRestTests(unittest.TestCase):
    def setUp(self):
        self.engine = Segmenter(ObservationConfig())
        self.t = 0.; self.segments = []

    def feed(self, kp, score, detection=None):
        before = kp.copy()
        segment, detail = self.engine.observe(self.t, kp, score, (400, 480) if kp[9, 1] == 310 else (400, 400), detection=detection)
        np.testing.assert_array_equal(kp, before)
        self.t = round(self.t+.1, 6)
        if segment: self.segments.append(segment)
        return detail

    def sign(self, wh=(400, 400)):
        for i in range(7):
            kp, score = pose(i*8)
            segment, _ = self.engine.observe(self.t, kp, score, wh)
            self.t = round(self.t+.1, 6)
            if segment: self.segments.append(segment)
        self.assertGreaterEqual(self.engine.raised_motion_frames, 2)

    def test_bottom_edge_exit_keeps_raw_missing_hands_and_finishes_once(self):
        self.sign()
        for _ in range(6): self.feed(*lowered_pose())
        self.assertTrue(self.engine.lowered_rest)
        for _ in range(14): self.feed(*lowered_pose(missing=True))
        self.assertEqual(len(self.segments), 1)
        raw, metadata = self.segments[0]
        self.assertEqual(metadata['boundary'], 'pause')
        self.assertTrue((raw['score'][:, 91:133] == 0).all(-1).any())
        self.assertFalse(self.engine.lowered_rest)

    def test_chest_level_occlusion_does_not_finish(self):
        self.sign()
        for _ in range(18):
            kp, score = pose(48)
            score[np.r_[9, 10, 91:133]] = 0
            self.feed(kp, score)
        self.assertFalse(self.segments)
        self.assertEqual(self.engine.state, 'tracking_lost')

    def test_low_idle_fingertip_jitter_does_not_start_a_word(self):
        for i in range(45):
            self.feed(*lowered_pose(finger=25 if i < 25 and i%2 else 0))
        self.assertFalse(self.segments)
        self.assertFalse(self.engine.frames)

    def test_visible_low_fingers_still_veto_rest(self):
        self.sign((400, 480))
        for i in range(30): self.feed(*lowered_pose(visible=True, finger=15 if i%2 else 0))
        self.assertTrue(self.engine.lowered_rest)
        self.assertFalse(self.segments)
        for _ in range(20): self.feed(*lowered_pose(visible=True))
        self.assertEqual(len(self.segments), 1)

    def test_lost_signer_cannot_be_completed_as_lowered_rest(self):
        self.sign()
        for _ in range(5): self.feed(*lowered_pose())
        for _ in range(18): self.feed(*lowered_pose(), detection={'signer_lost': True})
        self.assertFalse(self.segments)
        self.assertFalse(self.engine.lowered_rest)

    def test_torso_motion_vetoes_rest_and_stale_exit_expires(self):
        self.sign()
        for _ in range(5): self.feed(*lowered_pose())
        for i in range(28): self.feed(*lowered_pose(missing=True, torso=i*2))
        self.assertFalse(self.segments)
        self.assertFalse(self.engine.lowered_rest)


if __name__ == '__main__':
    unittest.main()
