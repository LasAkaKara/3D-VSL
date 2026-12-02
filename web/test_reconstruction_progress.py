"""Three-view previews preserve native image geometry and missing observations."""
from pathlib import Path
import shutil
import subprocess
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from capture_preview import draw_pose
from processing import ClipError, file_hash, probe_clip
from reconstruction_enrollment import ReconstructionEnrollment, ROLES
from retrieval_core.observations import ObservationConfig
from test_enrollment import native


class ReconstructionProgressTests(unittest.TestCase):
    def test_reconstruction_extracts_all_three_trimmed_processing_copies(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source, output = root / 'originals', root / 'processing'
            source.mkdir()
            subprocess.run(['ffmpeg', '-nostdin', '-v', 'error', '-f', 'lavfi', '-i',
                'color=red:s=128x128:r=25:d=3', str(source / 'front.mp4')], check=True)
            for role in ('left', 'right'):
                shutil.copyfile(source / 'front.mp4', source / f'{role}.mp4')
            take = dict(id='fixture', signer='', views={role: dict(file=f'{role}.mp4',
                sha256=file_hash(source / f'{role}.mp4')) for role in ROLES})
            runner = ReconstructionEnrollment(SimpleNamespace(), root)
            observed = []

            def extract(video, _destination, role, _progress):
                info = probe_clip(video)
                self.assertEqual(info['frames'], 25)
                self.assertAlmostEqual(info['duration'], 1.)
                observed.append(role)
                if role == 'right':
                    raise ClipError('Stop after checking trimmed inference inputs')

            with patch.object(runner, 'available', return_value=True), patch.object(runner, 'extract', side_effect=extract):
                with self.assertRaisesRegex(ClipError, 'Stop after checking'):
                    runner.process(take, source, output, 'Word', lambda **_: None)
            self.assertEqual(observed, list(ROLES))
            for role in ROLES:
                self.assertEqual(file_hash(source / f'{role}.mp4'), take['views'][role]['sha256'])

    def test_mixed_portrait_and_landscape_previews_preserve_geometry(self):
        config = ObservationConfig()
        renderer = ReconstructionEnrollment(SimpleNamespace(recognizer=SimpleNamespace(config=config)), '.')
        views = {}
        for role, wh in zip(ROLES, ([1280, 720], [720, 1280], [720, 1280])):
            view = native()
            view['kp'] = np.tile(view['kp'], (2, 1, 1))
            view['score'] = np.tile(view['score'], (2, 1))
            view['timestamps'] = np.arange(16) / 25.
            view['wh'] = np.array(wh)
            view['kp'][:, 5, 0] = -2  # Must stay invalid after fitting into a wider panel.
            views[role] = view
        views['right'] = {key: value[:13] if key != 'wh' else value for key, value in views['right'].items()}
        original = views['front']['kp'].copy()
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            with patch('reconstruction_enrollment.draw_pose', wraps=draw_pose) as draw:
                renderer.pose_preview(views, directory, 'native.mp4')
            self.assertEqual(len(draw.call_args_list), 16 + 16 + 13)
            for role, call in zip(ROLES, draw.call_args_list[:3]):
                points, score = call.args[1:3]
                scale = min(464 / views[role]['wh'][0], 432 / views[role]['wh'][1])
                np.testing.assert_allclose(points[9] - points[10],
                                           (views[role]['kp'][0, 9] - views[role]['kp'][0, 10]) * scale)
                self.assertEqual(score[5], 0)
            info = probe_clip(directory / 'native.mp4')
            self.assertEqual(info['frames'], 16)
            self.assertEqual((info['width'], info['height']), (1280, 426))
            self.assertFalse((directory / 'native.mp4.raw.mp4').exists())
        np.testing.assert_array_equal(views['front']['kp'], original)


if __name__ == '__main__':
    unittest.main()
