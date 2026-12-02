"""Independent recurrence checks and backend/session integration contracts."""
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest

import numpy as np

from projected import Kernel,pack,transform,CFG
from processing import VideoProcessor,ClipError,match_outcome
from live import LiveSessions
from retrieval_core.observations import ObservationConfig


def payload(values):
    x=np.array(values,np.float32)
    return dict(features=x,mask=np.ones(x.shape,np.uint8),penalties=np.ones(x.shape[1],np.float32))


def scalar_dtw(a,b):
    n,m=len(a),len(b)
    d=np.full((n+1,m+1),np.inf);d[0,0]=0.
    band=max(2,int(CFG['band_fraction']*max(n,m)),int(np.ceil(m/n)))
    for i in range(1,n+1):
        center=i*m/n
        for j in range(max(0,int(center-band)-1),min(m,int(center+band)+1)):
            cost=sum((float(a[i-1,k])-float(b[j,k]))**2 for k in range(a.shape[1]))
            d[i,j+1]=cost+min(d[i-1,j],d[i-1,j+1],d[i,j])
    return d[n,m]/(n+m)


class ProjectedKernelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.directory=tempfile.TemporaryDirectory()
        cls.kernel=Kernel(Path(cls.directory.name),threads=3)

    @classmethod
    def tearDownClass(cls):
        cls.kernel.close();cls.directory.cleanup()

    def test_unequal_lengths_match_independent_python_dp(self):
        rng=np.random.default_rng(20261124)
        q=payload(rng.normal(size=(7,4)))
        gallery=[payload(rng.normal(size=(n,4))) for n in (4,7,13,20)]
        actual=self.kernel.distances(q,pack(gallery))
        expected=[scalar_dtw(q['features'],g['features']) for g in gallery]
        np.testing.assert_allclose(actual,expected,rtol=0,atol=1e-12)

    def test_parallel_template_slices_preserve_order_and_missing_rows(self):
        q=payload([[1.,2.],[3.,4.],[4.,5.],[6.,7.]])
        gallery=pack([q,None,payload([[0.,0.]]*9),q])
        np.testing.assert_array_equal(self.kernel.distances(q,gallery),self.kernel.one(q,gallery))
        self.assertEqual(self.kernel.distances(q,gallery)[0],0.)
        self.assertTrue(np.isinf(self.kernel.distances(q,gallery)[1]))

    def test_transform_interpolates_in_feature_space_before_correlations(self):
        q=payload([[0.,2.],[999.,3.],[4.,4.]])
        q['mask'][1,0]=0
        L=np.array([[1.,2.],[-1.,3.]],np.float64)
        actual=transform(q,L)
        expected=np.array([[0.,2.],[2.,3.],[4.,4.]])@L.T
        np.testing.assert_array_equal(actual['features'],expected.astype(np.float32))
        np.testing.assert_array_equal(actual['mask'],np.ones((3,2)))
        self.assertEqual(q['features'][1,0],999.)


class BackendIntegrationTests(unittest.TestCase):
    def test_match_cutoff_uses_the_metric_and_only_the_closest_distance(self):
        for backend, method, limit in (('projected', 'projected', 5), ('native', 'weighted', 5), ('native', 'learned', 80)):
            result = {'backend': backend, 'method': method}
            for best, accepted in ((limit - .01, True), (limit, True), (limit + .01, False)):
                with self.subTest(method=method, best=best):
                    ranking = [{'distance': best}, {'distance': limit + 20}]
                    self.assertEqual(match_outcome(result, ranking),
                                     {'match_accepted': accepted, 'match_distance_limit': limit})

    def processor(self):
        p=VideoProcessor.__new__(VideoProcessor)
        p.backend='projected';p.method='learned'
        p.recognizer=SimpleNamespace(config=ObservationConfig())
        p.projected=SimpleNamespace(recognize=lambda n,k,score_guard:{'backend':'projected','ranking':{'projected':[]},
                                                                    'score_guard':score_guard})
        p.application_gallery=SimpleNamespace(recognize=lambda n,m,k:{'ranking':{m:[]},'application_gallery_version':3})
        return p

    def test_native_enrollment_library_is_not_mixed_into_projected_scores(self):
        p=self.processor()
        self.assertEqual(p.recognize({},'native')['application_gallery_version'],3)
        self.assertEqual(p.recognize({})['backend'],'projected')
        self.assertTrue(p.recognize({})['score_guard'])
        self.assertNotIn('learned',p.recognize({})['ranking'])

    def test_unavailable_backend_rejected(self):
        p=self.processor();p.projected=None
        with self.assertRaises(ClipError):p.query_backend('projected')
        with self.assertRaises(ClipError):p.query_backend('other')

    def test_live_session_pins_backend_until_queued_sign_is_submitted(self):
        p=self.processor();received=[]
        sessions=LiveSessions(p,lambda native,metadata:received.append(metadata) or 'job')
        a=sessions.start(backend='projected')['id'];b=sessions.start(backend='native')['id']
        p.backend='native'
        for session_id in (a,b):
            session=sessions.get(session_id);session.pending=({},dict(boundary='manual'))
            self.assertEqual(sessions.flush(session),'job')
        self.assertEqual([r['query_backend'] for r in received],['projected','native'])


if __name__=='__main__':unittest.main()
