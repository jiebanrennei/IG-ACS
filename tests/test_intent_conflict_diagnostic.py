import unittest
import numpy as np
import scipy.sparse as sp
from intent_conflict_diagnostic import (QueryConflictEvidence, combine_evidence,
    propagate, probe_scores, ranking_metrics)


class EvidenceTests(unittest.TestCase):
    def setUp(self):
        self.d = np.array([[[1, 0], [1, 0], [0, 1], [0, 1], [.5, .5]],
                           [[0, 1], [1, 0], [0, 1], [1, 0], [.5, .5]]], dtype=float)
        self.a = sp.csr_matrix(np.array([[0, 1, 0, 0, 0], [1, 0, 1, 0, 0],
            [0, 1, 0, 1, 0], [0, 0, 1, 0, 0], [0, 0, 0, 0, 0]], dtype=float))
        self.intents = np.array([[1, 0], [1, .1], [0, 1], [.1, 1], [1, 1]])
        self.cache = QueryConflictEvidence(self.d, [self.a, self.a], self.intents)

    def test_matrix_propagation_and_isolate(self):
        p, degree = propagate(self.d, [self.a, self.a])
        np.testing.assert_allclose(p[0, 1], [.5, .5])
        self.assertEqual(degree[0, 4], 0)
        for key in ('recovery', 'camouflage', 'observed'):
            np.testing.assert_array_equal(self.cache.score(0)[key][:, 4], 0)

    def test_cluster_names_are_arbitrary(self):
        permuted = self.d.copy()
        permuted[0] = permuted[0, :, ::-1]
        other = QueryConflictEvidence(permuted, [self.a, self.a], self.intents)
        for key in ('semantic', 'observed', 'recovery', 'camouflage'):
            np.testing.assert_allclose(self.cache.score(0)[key], other.score(0)[key], atol=1e-12)

    def test_intent_mismatch_changes_evidence(self):
        self.assertGreater(np.max(np.abs(self.cache.score(0)['semantic'] -
            self.cache.score(0, 2)['semantic'])), .1)

    def test_relation_swap_pairs_scalar_evidence(self):
        e = self.cache.score(0)
        alpha = np.tile([[.9], [.1]], (1, 5))
        swap = combine_evidence(e, alpha, swap=True)
        np.testing.assert_allclose(swap['semantic'], .9*e['semantic'][1]+.1*e['semantic'][0])

    def test_shuffle_recomputes_context(self):
        shuffled = QueryConflictEvidence(self.d[:, [2, 3, 0, 1, 4]], [self.a, self.a], self.intents)
        self.assertFalse(np.allclose(self.cache.p, shuffled.p))

    def test_zero_weight_preserves_ranking_and_excludes_anchor(self):
        base = np.array([1, .9, .6, .3, .1])
        e = combine_evidence(self.cache.score(0), np.full((2, 5), .5))
        scores = probe_scores(base, e, 0, weight=0)['recovery']
        self.assertTrue(np.isneginf(scores[0]))
        y = np.array([0, 0, 1, 1, 1])
        self.assertEqual(ranking_metrics(scores, y, 0), ranking_metrics(base, y, 0))

    def test_no_label_input_or_state_mutation(self):
        before = self.cache.d.copy()
        first = self.cache.score(0)
        self.cache.score(1)
        np.testing.assert_array_equal(before, self.cache.d)
        np.testing.assert_array_equal(first['semantic'], self.cache.score(0)['semantic'])

    def test_invalid_distribution_rejected(self):
        with self.assertRaises(ValueError):
            QueryConflictEvidence(self.d*2, [self.a, self.a], self.intents)


if __name__ == '__main__':
    unittest.main()
