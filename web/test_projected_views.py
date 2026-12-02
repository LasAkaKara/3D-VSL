"""Storage integrity, missing-view behavior and the actual mapped DTW interface."""
import json
from pathlib import Path
import tempfile
import threading
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from projected import Kernel, ProjectedRecognizer, pack, sha
from projected_views import (
    FORMAT_VERSION, GATES, STUDIO_SCORE_POLICY, PrecomputedProjectedRecognizer, ViewStore, view_key,
)


class ViewStoreTests(unittest.TestCase):
    def setUp(self):
        self.temporary=tempfile.TemporaryDirectory();self.root=Path(self.temporary.name)
        self.features=np.array([[1.,2.],[3.,4.],[5.,6.],[7.,8.]],np.float32)
        np.save(self.root/'features.npy',self.features)
        np.save(self.root/'offsets.npy',np.array([0,2,4],np.int64))
        def descriptor(name):
            path=self.root/name
            return dict(path=name,bytes=path.stat().st_size,sha256=sha(path))
        entry=dict(offsets=descriptor('offsets.npy'),channels={'traj':descriptor('features.npy')})
        self.manifest=dict(format_version=FORMAT_VERSION,complete=True,base_manifest_sha256='base',
            base_run_id='model',templates=2,views={view_key(0,g):entry for g in GATES})
        self.write_manifest()

    def tearDown(self):self.temporary.cleanup()

    def write_manifest(self):
        (self.root/'manifest.json').write_text(json.dumps(self.manifest))

    def store(self):return ViewStore(self.root,'base','model',2,required_yaws=(0,))

    def test_loads_readonly_memmap_and_reconstructs_exact_masks(self):
        value=self.store().load(0,(),{'traj':2})['traj']
        self.assertIsInstance(value['features'],np.memmap)
        self.assertFalse(value['features'].flags.writeable)
        self.assertFalse(value['mask'].flags.writeable)
        np.testing.assert_array_equal(value['features'],self.features)
        np.testing.assert_array_equal(value['mask'],np.ones((4,2),np.uint8))
        np.testing.assert_array_equal(value['offsets'],[0,2,4])

    def test_rechecks_modified_payload_after_first_successful_load(self):
        store=self.store();store.load(0,(),{'traj':2})
        altered=self.features.copy();altered[0,0]=99.
        np.save(self.root/'features.npy',altered)
        with self.assertRaisesRegex(ValueError,'integrity failure'):store.load(0,(),{'traj':2})

    def test_rejects_incomplete_or_wrong_model_before_serving(self):
        self.manifest['complete']=False;self.write_manifest()
        with self.assertRaisesRegex(ValueError,'do not match'):self.store()
        self.manifest['complete']=True;self.manifest['base_run_id']='different';self.write_manifest()
        with self.assertRaisesRegex(ValueError,'do not match'):self.store()

    def test_missing_pattern_is_error_without_projection_fallback(self):
        del self.manifest['views'][view_key(0,(1,))];self.write_manifest()
        with self.assertRaisesRegex(ValueError,'incomplete'):self.store()
        with self.assertRaises(ValueError):view_key(1,())
        with self.assertRaises(ValueError):view_key(0,(2,))

    def test_corrupt_dimensions_are_rejected_even_with_a_valid_checksum(self):
        with self.assertRaisesRegex(ValueError,'shape or dtype'):self.store().load(0,(),{'traj':3})

    def test_original_cpp_kernel_accepts_mapped_readonly_views(self):
        kernel=Kernel(self.root/'native',threads=2)
        try:
            mapped=self.store().load(0,(),{'traj':2})['traj']
            q=dict(features=self.features[:2].copy(),mask=np.ones((2,2),np.uint8),penalties=np.ones(2,np.float32))
            in_memory=pack([q,dict(q,features=self.features[2:].copy())])
            np.testing.assert_array_equal(kernel.distances(q,mapped),kernel.distances(q,in_memory))
        finally:kernel.close()


class ProjectedScoreGuardTests(unittest.TestCase):
    def test_only_guarded_negative_scores_are_reranked_without_the_gallery_adjustment(self):
        recognizer = PrecomputedProjectedRecognizer.__new__(PrecomputedProjectedRecognizer)
        recognizer.lock = threading.RLock()
        recognizer.alpha = .75
        recognizer.view_store = SimpleNamespace(manifest_sha256='fixture-view')

        for score_guard, score, expected_calls in ((True, -.1, [.75, 0.]), (True, 0., [.75]), (False, -.1, [.75])):
            with self.subTest(score_guard=score_guard, score=score):
                calls = []

                def recognize(*_):
                    calls.append(recognizer.alpha)
                    return {
                        'status': 'ranked', 'seconds': 1., 'quality': {},
                        'ranking': {'projected': [{'distance': score if recognizer.alpha else .6}]},
                        'latency': {'preprocessing': .1, 'projection': .2, 'dtw': .7, 'gallery_cache_hits': [True]},
                    }

                with patch.object(ProjectedRecognizer, 'recognize', side_effect=recognize):
                    result = recognizer.recognize({}, score_guard=score_guard)
                reranked = len(expected_calls) == 2
                self.assertEqual(calls, expected_calls)
                self.assertEqual(recognizer.alpha, .75)
                self.assertEqual(result['ranking']['projected'][0]['distance'], .6 if reranked else score)
                self.assertEqual(result['seconds'], len(expected_calls))
                if score_guard:
                    self.assertEqual(result['score_policy'], STUDIO_SCORE_POLICY)
                    self.assertEqual(result['quality']['hub_correction_applied'], not reranked)
                else:
                    self.assertNotIn('score_policy', result)


if __name__=='__main__':unittest.main()
