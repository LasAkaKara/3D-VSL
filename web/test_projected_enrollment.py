"""3D publication, restart, integrity and retrieval through the real DTW kernel."""
import json
from pathlib import Path
import tempfile
import threading
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from gallery import GalleryConflict
from processing import ClipError, file_hash
from projected import CHANNELS, Kernel, body, expand, pack
from projected_gallery import ASSETS, ProjectedEnrollmentGallery, prepare_views
from projected_views import GATES, PrecomputedProjectedRecognizer
from reference_skeleton import ReferenceSkeletons
from test_enrollment import native


def engine(root):
    value = PrecomputedProjectedRecognizer.__new__(PrecomputedProjectedRecognizer)
    value.run_id = 'frozen-model'
    value.manifest = {'artifacts': {'deployment.pkl': 'frozen-sha'}}
    value.lock = threading.RLock()
    value.metric = {name: np.eye(section.stop-section.start) for name, section in CHANNELS.items()}
    value.gated_metrics = {g: {name: matrix for name, matrix in value.metric.items()
                             if name != 'shape' or len(g) < 2} for g in GATES if g}
    value.base_records = value.records = [dict(take='frozen', gloss='Frozen word', signer_id='reference')]
    value.labels = ['Frozen word']
    value.base_hub = value.hub = np.zeros((1, 3), np.float32)
    value.base_alpha = value.alpha = .75
    value.scales = np.ones(3, np.float32)
    value.fill = np.full(3, 100., np.float32)
    value.weights = np.ones(3, np.float32) / 3
    value.factors = {g: np.ones(3, np.float32) for g in GATES}
    value.estimator = lambda *_: (0., 0.)
    value.cache = {}
    from collections import OrderedDict
    value.cache = OrderedDict()
    value.cache_entries = 4
    value._view_sources = []
    value.application_gallery = None
    value.application_version = -1
    value.application_views = {}
    value.application_ids = set()
    value.kernel = Kernel(root / 'kernel', threads=1)
    value.view_store = SimpleNamespace(manifest_sha256='views', load=lambda yaw, gates, dimensions: {
        name: pack([dict(features=np.full((4, width), 100., np.float32),
                         mask=np.ones((4, width), np.uint8))]) for name, width in dimensions.items()})
    return value


class ProjectedEnrollmentTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name)
        self.engine = engine(self.root)
        self.gallery = ProjectedEnrollmentGallery(self.root / 'gallery', self.engine)
        self.engine.application_gallery = self.gallery
        self.engine.sync_application_gallery()
        self.directory = self.root / 'processed'
        self.directory.mkdir()
        n = native()
        xyz = np.concatenate([n['kp'], np.full((*n['kp'].shape[:2], 1), 500.)], axis=-1)
        self.skeleton = body(dict(front__current_rts=xyz, current_observation_weights=np.ones((8, 3, 133)),
            current_temporal_only_hands=np.zeros((8, 2), bool), front__times=n['timestamps']))
        np.savez_compressed(self.directory / 'body.npz', **self.skeleton)
        prepare_views(self.directory, self.skeleton, self.engine)
        for name in ASSETS:
            if not (self.directory / name).exists():
                (self.directory / name).write_bytes(b'reviewed artifact')
        self.job = dict(id='a'*32, state='review', label='Chào mới', model_run_id=self.engine.run_id,
                        frames=len(self.skeleton['times']), duration=.32,
                        hashes={name: file_hash(self.directory / name) for name in ASSETS})

    def tearDown(self):
        self.engine.close()
        self.temporary.cleanup()

    def query(self):
        from signlib.projection import project
        points, valid = expand(self.skeleton)
        return dict(kp=project(points, 0., self.skeleton['distance'])*100+[300, 200],
                    score=valid.astype(float)*10, timestamps=self.skeleton['times'], wh=np.array([800, 800]))

    def test_publication_changes_real_3d_ranking_and_reference_then_survives_restart(self):
        self.assertEqual(self.engine.recognize(self.query())['ranking']['projected'][0]['label'], 'Frozen word')
        status = self.gallery.publish(self.directory, self.job, 0)
        result = self.engine.recognize(self.query(), score_guard=True)
        winner = result['ranking']['projected'][0]
        self.assertEqual(winner['label'], 'Chào mới')
        self.assertEqual(winner['template_source'], 'application_projected')
        self.assertAlmostEqual(winner['distance'], 0., places=10)
        self.assertEqual(result['application_gallery_version'], 1)
        self.assertEqual(result['gallery_templates'], 2)
        self.assertFalse(result['quality']['hub_correction_applied'])
        self.assertEqual(self.engine.base_records[0]['take'], 'frozen')
        for removed in ((0,), (1,), (0, 1)):
            query = self.query()
            for hand in removed:
                query['score'][:, 91+21*hand:112+21*hand] = 0
            gated = self.engine.recognize(query, score_guard=True)
            if gated['status'] == 'ranked':
                self.assertEqual(gated['ranking']['projected'][0]['label'], 'Chào mới')
            else:
                self.assertEqual(gated['status'], 'unusable')
                self.assertEqual(gated['ranking'], {})
        reference = ReferenceSkeletons(SimpleNamespace(projected=self.engine)).get(
            dict(model_run_id=self.engine.run_id, backend='projected', ranking=[winner], quality=result['quality']), 1)
        self.assertEqual(reference['label'], 'Chào mới')
        self.assertGreaterEqual(len(reference['kp']), 4)
        json.dumps(reference, allow_nan=False)
        self.gallery.close()
        self.gallery = ProjectedEnrollmentGallery(self.root / 'gallery', self.engine)
        self.engine.application_gallery = self.gallery
        self.assertEqual(self.gallery.status(), status)
        np.testing.assert_array_equal(self.gallery.body(winner['template_take'])['points'], self.skeleton['points'])

    def test_failed_or_stale_or_changed_jobs_cannot_publish(self):
        with self.assertRaisesRegex(ClipError, 'unavailable'):
            ReferenceSkeletons(SimpleNamespace(projected=None)).get(dict(
                model_run_id='frozen-model', backend='projected', ranking=[dict(
                    label='Saved', template_take='a'*32, template_source='application_projected')]), 1)
        with self.assertRaises(ClipError):
            self.gallery.publish(self.directory, dict(self.job, state='failed'), 0)
        with self.assertRaises(GalleryConflict):
            self.gallery.publish(self.directory, self.job, 9)
        (self.directory / 'front.mp4').write_bytes(b'changed')
        with self.assertRaisesRegex(ClipError, 'changed'):
            self.gallery.publish(self.directory, self.job, 0)
        self.assertEqual(self.gallery.status()['version'], 0)

    def test_atomic_failure_preserves_previous_library_and_replacement_requires_confirmation(self):
        initial = self.gallery.publish(self.directory, self.job, 0)
        with self.assertRaises(GalleryConflict):
            self.gallery.publish(self.directory, self.job, 1)
        template_id = initial['templates'][0]['id']
        with patch('gallery.atomic_json', side_effect=OSError('simulated disk failure')):
            with self.assertRaises(OSError):
                self.gallery.publish(self.directory, self.job, 1, template_id)
        self.assertEqual(self.gallery.status(), initial)
        self.assertEqual(self.engine.application_version, 1)
        self.assertEqual(len(list((self.gallery.root / 'templates').iterdir())), 1)
        updated = self.gallery.publish(self.directory, self.job, 1, template_id)
        self.assertNotEqual(updated['templates'][0]['id'], template_id)
        historical = ProjectedEnrollmentGallery(self.root / 'gallery', self.engine, read_only=True)
        try:
            historical.use_version(1)
            self.assertEqual(historical.status(), initial)
            np.testing.assert_array_equal(historical.body(template_id)['points'], self.skeleton['points'])
        finally:
            historical.close()

    def test_restart_rejects_corruption_and_another_writer(self):
        with self.assertRaisesRegex(ValueError, 'another server'):
            ProjectedEnrollmentGallery(self.root / 'gallery', self.engine)
        state = self.gallery.publish(self.directory, self.job, 0)
        self.gallery.close()
        (self.gallery.root / 'templates' / state['templates'][0]['id'] / 'views.npz').write_bytes(b'corrupt')
        with self.assertRaisesRegex(ValueError, 'integrity'):
            ProjectedEnrollmentGallery(self.root / 'gallery', self.engine)


if __name__ == '__main__':
    unittest.main()
