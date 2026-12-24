import unittest
import numpy as np
from recovery_candidates import evidence_candidates, VisibleCandidateCache


class RecoveryCandidateTests(unittest.TestCase):
    def test_cache_invalidation_matches_cold_visible_computation(self):
        x = np.random.default_rng(11).normal(size=(9, 4)).astype(np.float32)
        full = np.array([1, 11, 21, 31, 41, 51, 61, 71])
        cache = VisibleCandidateCache(capacity=2)
        a, info = cache.get(x, full, full, 8, 2)
        self.assertFalse(info['cache_hit'])
        again, info = cache.get(x.copy(), full.copy(), full.copy(), 8, 2)
        self.assertTrue(info['cache_hit'])
        np.testing.assert_array_equal(a, again)
        visible = full[1:]
        masked, info = cache.get(x, visible, visible, 8, 2)
        self.assertFalse(info['cache_hit'])
        cold, _ = evidence_candidates(x, visible, 8, k=2, structural_codes=visible)
        np.testing.assert_array_equal(masked, cold['attribute_structure'])
        _, info = cache.get(x, visible, visible[1:], 8, 2)
        self.assertFalse(info['cache_hit'])
        changed = x.copy(); changed[0] *= -1
        _, info = cache.get(changed, visible, visible[1:], 8, 2)
        self.assertFalse(info['cache_hit'])
        self.assertEqual(len(cache.entries), 2)
        with self.assertRaises(ValueError):
            evidence_candidates(x, visible, 8, k=2, structural_codes=full)

    def test_visible_only_budget_determinism_and_no_self_edges(self):
        rng = np.random.default_rng(7)
        x = rng.normal(size=(12, 4))
        visible = np.array([1, 14, 27, 40, 53, 66, 79, 92, 105, 118, 131])
        a, _ = evidence_candidates(x, visible, 12, k=2, block_size=3)
        b, _ = evidence_candidates(x, visible, 12, k=2, block_size=5)
        for name, codes in a.items():
            self.assertEqual(len(codes), 12)
            self.assertEqual(len(np.unique(codes)), 12)
            self.assertTrue(np.all(codes//12 < codes % 12))
            self.assertEqual(len(np.intersect1d(codes, visible)), 0)
            np.testing.assert_array_equal(codes, b[name])

    def test_structure_changes_preferences_with_ambiguous_attributes(self):
        x = np.array([[1, 0, 0], [1, 0, 0], [0, 1, 0],
                      [0, 1, 0], [0, 0, 1], [0, .8, .6]])
        # 3 and 5 share neighbor 4; attributes alone prefer other pairs.
        pools, _ = evidence_candidates(x, np.array([22, 29]), 1, k=1)
        self.assertEqual(pools['attribute_structure'].tolist(), [23])
        self.assertNotEqual(pools['attribute_nonedge'].tolist(), [23])

    def test_empty_complete_and_invalid_inputs(self):
        x = np.ones((4, 2))
        pools, info = evidence_candidates(x, [], 3, k=1)
        self.assertEqual(info['visible_isolated_nodes'], 4)
        self.assertEqual(len(pools['attribute_structure']), 3)
        complete = np.array([1, 2, 3, 6, 7, 11])
        pools, _ = evidence_candidates(x, complete, 0, k=1)
        self.assertEqual(len(pools['attribute_structure']), 0)
        with self.assertRaises(ValueError):
            evidence_candidates(x, complete, 1, k=1)


if __name__ == '__main__':
    unittest.main()
