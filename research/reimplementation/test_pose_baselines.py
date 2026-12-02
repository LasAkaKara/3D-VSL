"""Independent recurrence checks, preprocessing invariants and retrieval accounting."""
import unittest

import numpy as np

from data_selection import select_k
from pose_baselines import Matcher, label_scores, metrics, prepare_pose, resample
from run_pose_sweep import reduce_budgets


def reference(q, g, gamma):
    """Full-matrix Python reference, independent of the rolling native kernel."""
    costs = ((q.astype(float)[:, None] - g.astype(float)[None]) ** 2).sum(-1)
    r = np.full((len(q) + 1, len(g) + 1), np.inf)
    r[0, 0] = 0
    for i in range(1, len(q) + 1):
        for j in range(1, len(g) + 1):
            previous = np.array([r[i - 1, j], r[i, j - 1], r[i - 1, j - 1]])
            value = previous.min() if gamma == 0 else -gamma * np.logaddexp.reduce(-previous / gamma)
            r[i, j] = costs[i - 1, j - 1] + value
    return r[-1, -1]


class PoseBaselinesTest(unittest.TestCase):
    def test_native_against_reference(self):
        rng = np.random.default_rng(7)
        for gamma in (0, 1e-6, 0.3, 1, 100):
            for nq, ng in ((1, 1), (1, 4), (4, 1), (3, 7)):
                q = rng.normal(size=(nq, 3)).astype(np.float32)
                gallery = [rng.normal(size=(ng, 3)).astype(np.float32) for _ in range(3)]
                scores = Matcher(gallery, frames=5, gamma=gamma).distances(q)
                np.testing.assert_allclose(scores["dtw"], [np.sqrt(reference(q, g, 0)) for g in gallery], atol=1e-10)
                np.testing.assert_allclose(scores["soft_dtw"], [reference(q, g, gamma) for g in gallery], atol=1e-10)
                np.testing.assert_allclose(scores["euclidean"],
                    [np.linalg.norm(resample(q, 5).astype(float) - resample(g, 5)) for g in gallery], atol=1e-10)

    def test_warp_and_soft_self_cost(self):
        q = np.array([[0], [1], [2]], np.float32)
        g = np.array([[0], [1], [1], [2]], np.float32)
        scores = Matcher([g], gamma=0).distances(q)
        self.assertEqual(scores["dtw"][0], 0)
        self.assertEqual(scores["soft_dtw"][0], 0)
        self.assertGreater(scores["euclidean"][0], 0)
        zeros = np.zeros((2, 1), np.float32)
        self.assertAlmostEqual(Matcher([zeros], ("soft_dtw",)).distances(zeros)["soft_dtw"][0], -np.log(3))
        # Published tslearn soft_dtw example (gamma=1).
        x = np.array([[1], [2], [3]], np.float32)
        y = np.array([[1], [2], [2], [3]], np.float32)
        self.assertAlmostEqual(Matcher([y], ("soft_dtw",)).distances(x)["soft_dtw"][0], -1.581, places=3)

    def test_native_high_dimensional_pose(self):
        rng = np.random.default_rng(19)
        q = rng.normal(size=(17, 108)).astype(np.float32)
        g = rng.normal(size=(23, 108)).astype(np.float32)
        scores = Matcher([g]).distances(q)
        self.assertAlmostEqual(scores["dtw"][0], np.sqrt(reference(q, g, 0)), places=10)
        self.assertAlmostEqual(scores["soft_dtw"][0], reference(q, g, 1), places=9)

    def test_pose_normalization_and_missing_values(self):
        p = np.ones((6, 54, 3), np.float32)
        p[:, 5, :2], p[:, 6, :2] = [2, 1], [0, 1]
        p[:, 20, 0] = np.arange(6)
        expected = prepare_pose(p)
        moved = p.copy()
        moved[..., :2] = moved[..., :2] * 7 + [43, -12]
        np.testing.assert_allclose(prepare_pose(moved), expected, atol=1e-6)
        p[2:4, 20] = np.nan
        np.testing.assert_allclose(prepare_pose(p), expected)
        self.assertEqual(prepare_pose(p, max_frames=3).shape, (3, 108))
        p[:, 20] = np.nan
        self.assertTrue((prepare_pose(p)[:, 40:42] == 0).all())
        with self.assertRaises(ValueError):
            prepare_pose(np.zeros_like(p))

    def test_ranking_counts_failures_and_unique_labels(self):
        np.testing.assert_array_equal(label_scores([3, 1, 2], [0, 0, 1], 3), [1, 2, np.inf])
        result = metrics(np.array([[1, 1], [np.inf, np.inf], [np.inf, 2]]), np.array([0, 1, 0]))
        self.assertAlmostEqual(result["top1"], 1 / 3)
        self.assertAlmostEqual(result["top5"], 1 / 3)
        self.assertEqual(result["failed_queries"], 1)

    def test_nested_budget_selection(self):
        rows = [dict(video_id=str(i), key=str(i), signer=str(i % 3), label=i // 6) for i in range(12)]
        small, large = select_k(rows, 2), select_k(rows, 4)
        self.assertEqual(len(small), 4)
        self.assertTrue({r["key"] for r in small} <= {r["key"] for r in large})
        self.assertEqual(select_k(rows[::-1], 2), small)
        with self.assertRaises(ValueError):
            select_k(rows, 7)

    def test_shared_pass_matches_separate_budget_matchers(self):
        rng = np.random.default_rng(71)
        gallery = [rng.normal(size=(i + 2, 5)).astype(np.float32) for i in range(6)]
        labels = np.array([0, 1, 2, 0, 1, 2])
        membership = [np.arange(6) < 3, np.ones(6, bool)]
        q = rng.normal(size=(4, 5)).astype(np.float32)
        shared = reduce_budgets(Matcher(gallery).distances(q), labels, membership, 3)
        for ki, keep in enumerate(membership):
            separate = Matcher([g for g, yes in zip(gallery, keep) if yes]).distances(q)
            for mi, method in enumerate(("euclidean", "dtw", "soft_dtw")):
                np.testing.assert_array_equal(shared[ki, mi], label_scores(separate[method], labels[keep], 3))

    def test_reject_invalid_matcher_inputs(self):
        q = np.ones((3, 2), np.float32)
        for bad in ([], [q[:0]], [q * np.nan], [q, np.ones((3, 4))]):
            with self.assertRaises(ValueError):
                Matcher(bad)
        with self.assertRaises(ValueError):
            Matcher([q], gamma=-1)
        with self.assertRaises(ValueError):
            Matcher([q]).distances(np.ones((3, 4)))


if __name__ == "__main__":
    unittest.main()
