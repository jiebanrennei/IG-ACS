import unittest
import numpy as np
import scipy.sparse as sp
from intent_candidate_retrieval import (mix_candidates, candidate_metrics,
    distribution_quality, build_shared_distribution, ranked_ids)


class CandidateTests(unittest.TestCase):
    def test_exact_budget_and_shared_prefix(self):
        base = np.array([1, 2, 3, 4])
        for scores in (np.arange(8.), -np.arange(8.), np.zeros(8)):
            candidates = mix_candidates(base, scores, 0, 4, .5, np.arange(8))
            np.testing.assert_array_equal(candidates[:2], [1, 2])
            self.assertEqual(len(set(candidates)), 4)
            self.assertNotIn(0, candidates)

    def test_all_structural_is_exact_control(self):
        base = np.array([3, 2, 1])
        np.testing.assert_array_equal(mix_candidates(base, np.arange(5.), 0, 3, 1., np.arange(5)), base)

    def test_short_component_not_filled_from_global(self):
        with self.assertRaises(ValueError):
            mix_candidates([1], np.arange(5.), 0, 3, .5, np.arange(5))

    def test_ties_use_seeded_priority_not_label_sorted_ids(self):
        np.testing.assert_array_equal(ranked_ids(np.ones(5), 0, [0, 4, 3, 2, 1]), [4, 3, 2, 1])

    def test_replacement_accounting(self):
        y = np.array([0, 0, 1, 0, 1, 0])
        result = candidate_metrics([1, 4, 5], [1, 2, 3], y, 0, np.arange(6.), np.arange(6))
        self.assertEqual(result['new_hits'], 1)
        self.assertEqual(result['lost_hits'], 1)
        self.assertEqual(result['delta_recall'], 0)
        self.assertEqual(result['new_precision'], .5)

    def test_no_new_nodes_is_undefined_precision(self):
        result = candidate_metrics([1, 2], [1, 2], np.array([0, 0, 1]), 0, np.ones(3), np.arange(3))
        self.assertIsNone(result['new_precision'])

    def test_uniform_or_collapsed_distribution_blocked(self):
        for d in (np.full((8, 2), .5), np.tile([1., 0.], (8, 1))):
            self.assertTrue(distribution_quality(d, [0, 1], [d])['blocking_issues'])

    def test_shared_distribution_propagates_in_same_coordinates(self):
        rng = np.random.RandomState(11)
        x = np.vstack([rng.normal([3, 0, 0], .1, (20, 3)), rng.normal([0, 3, 0], .1, (20, 3))])
        a = sp.eye(40, format='csr')
        d, p, degree, quality = build_shared_distribution(x, [a, 2*a], [0, 20], 2, 2, 7)
        np.testing.assert_allclose(p[0], d)
        np.testing.assert_allclose(p[1], d)
        self.assertFalse(quality['blocking_issues'])
        second = build_shared_distribution(x, [a], [0, 20], 2, 2, 7)[0]
        np.testing.assert_array_equal(d, second)


if __name__ == '__main__':
    unittest.main()
