"""Capture/video timing and exact allowlisted reference-skeleton identity."""
import hashlib
import json
from pathlib import Path
import subprocess
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import zipfile

import cv2
import numpy as np
from capture_preview import make_preview
from live import BoundaryConfig, Segmenter
from processing import ClipError
from reference_skeleton import ReferenceSkeletons
from retrieval_core.observations import ObservationConfig
from test_enrollment import native


class CaptureComparisonTests(unittest.TestCase):
    def test_video_pts_match_pose_timestamps_and_rgb_is_bounded(self):
        arrays = native(); arrays['timestamps'] = np.array([0., .061, .133, .212, .3, .363, .455, .53])
        original = arrays['kp'].copy()
        with tempfile.TemporaryDirectory() as directory:
            directory = Path(directory); (directory/'frames').mkdir()
            for index in range(8):
                image = np.full((400, 400, 3), index*20, np.uint8)
                (directory/'frames'/f'{index:05d}.jpg').write_bytes(cv2.imencode('.jpg', image)[1].tobytes())
            self.assertTrue(make_preview(directory, arrays, ObservationConfig()))
            info = json.loads(subprocess.check_output(['ffprobe', '-v', 'error', '-show_frames', '-show_format',
                '-show_entries', 'frame=best_effort_timestamp_time:format=duration', '-of', 'json', str(directory/'preview.mp4')]))
            pts = [float(row['best_effort_timestamp_time']) for row in info['frames']]
            np.testing.assert_allclose(pts[:8], arrays['timestamps'], atol=.001)
            self.assertEqual(len(pts), 9)  # Final hold frame.
            self.assertGreater(float(info['format']['duration']), pts[-1])
            pose = json.loads((directory/'pose.json').read_text())
            self.assertEqual(pose['timestamps'], arrays['timestamps'].tolist())
            self.assertEqual(len(pose['kp']), 8)
            self.assertFalse((directory/'frames').exists())
            np.testing.assert_array_equal(arrays['kp'], original)
        segmenter = Segmenter(ObservationConfig(), BoundaryConfig(auto_split=False, manual_capture=True))
        segmenter.start_capture()
        with patch('live.MAX_CAPTURE_RGB_BYTES', 20):
            for i in range(3):
                segmenter.observe(i*.1, arrays['kp'][0], arrays['score'][0], arrays['wh'], rgb=b'x'*10)
        self.assertFalse(segmenter.recording)
        self.assertFalse(segmenter.frames)

    def test_old_capture_keeps_skeleton_without_invented_rgb(self):
        with tempfile.TemporaryDirectory() as directory:
            self.assertFalse(make_preview(Path(directory), native(), ObservationConfig()))
            self.assertTrue((Path(directory)/'pose.json').exists())
            self.assertFalse((Path(directory)/'preview.mp4').exists())

    def test_native_reference_identity_and_source_hash(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory); np.savez_compressed(root/'native.npz', **native())
            raw = (root/'native.npz').read_bytes()
            with zipfile.ZipFile(root/'native.zip', 'w') as archive: archive.writestr('one.npz', raw)
            row = {'take': '000123', 'gloss': 'Example', 'cache': {'archive': 'native.zip', 'member': 'one.npz',
                'output_sha256': hashlib.sha256(raw).hexdigest()}}
            core = SimpleNamespace(bundle={'root': str(root), 'run_id': 'native-model'}, root=Path(root).resolve(), config=ObservationConfig(), templates=[row])
            service = ReferenceSkeletons(SimpleNamespace(recognizer=core))
            result = {'backend': 'native', 'model_run_id': 'native-model', 'ranking': [{'label': 'Example', 'template_take': '000123'}]}
            payload = service.get(result, 1)
            self.assertEqual(payload['template_take'], '000123')
            self.assertEqual(payload['representation'], 'Native 2D skeleton')
            self.assertEqual(payload['wh'], [640, 400])
            json.dumps(payload, allow_nan=False)
            for rank in (0, 2, 6):
                with self.assertRaises(ClipError): service.get(result, rank)
            row['cache']['output_sha256'] = '0'*64
            with self.assertRaisesRegex(ClipError, 'differs'):
                ReferenceSkeletons(SimpleNamespace(recognizer=core)).get(result, 1)

    def test_projected_reference_uses_winning_take_and_query_view(self):
        import projected
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory); n = native()
            points = np.concatenate([n['kp'], np.full((*n['kp'].shape[:2], 1), 500.)], axis=-1)
            path = root/'fusion.npz'
            np.savez_compressed(path, front__current_rts=points,
                current_observation_weights=np.ones((8, 3, 133)), current_temporal_only_hands=np.zeros((8, 2), bool), front__times=n['timestamps'])
            row = {'take': '000456', 'bank': '.', 'path': 'fusion.npz', 'sha256': projected.sha(path)}
            engine = SimpleNamespace(run_id='projected-model', records=[row])
            service = ReferenceSkeletons(SimpleNamespace(projected=engine))
            result = {'backend': 'projected', 'model_run_id': 'projected-model', 'quality': {'projection_yaw_degrees': 12.},
                      'ranking': [{'label': '3D example', 'template_take': '000456'}]}
            with patch('projected.ROOT', root):
                payload = service.get(result, 1)
                self.assertEqual(payload['template_take'], '000456')
                self.assertEqual(payload['projection_yaw_degrees'], 12.)
                self.assertEqual(payload['representation'], 'Projected reconstructed 3D')
                self.assertGreaterEqual(len(payload['kp']), 4)
                json.dumps(payload, allow_nan=False)
                row['sha256'] = '0'*64
                with self.assertRaises(ClipError): ReferenceSkeletons(SimpleNamespace(projected=engine)).get(result, 1)

    def test_removed_saved_reference_is_not_served_from_cache(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)/'pose.json'; data = native()
            path.write_text(json.dumps({'kp': data['kp'].tolist(), 'timestamps': data['timestamps'].tolist(), 'wh': data['wh'].tolist()}))
            active = [True]
            gallery = SimpleNamespace(asset=lambda *args: path if active[0] else None)
            processor = SimpleNamespace(recognizer=SimpleNamespace(bundle={'run_id': 'native'}), application_gallery=gallery)
            service = ReferenceSkeletons(processor)
            result = {'backend': 'native', 'model_run_id': 'native', 'ranking': [{'label': 'Saved', 'template_take': 'a'*32, 'template_source': 'application'}]}
            self.assertEqual(service.get(result, 1)['template_take'], 'a'*32)
            active[0] = False
            with self.assertRaisesRegex(ClipError, 'removed'): service.get(result, 1)


if __name__ == '__main__':
    unittest.main()
