import ast
from pathlib import Path
import unittest

import numpy as np
from eval import _apply_query_boost, _boost_multiplier


class QueryBoostTests(unittest.TestCase):
    def test_legacy_exact_and_disabled(self):
        s = np.array([1., .8, -.2])
        m = _boost_multiplier(np.array([.2, .5, .9]), 1.5, 3)
        np.testing.assert_array_equal(_apply_query_boost(s, m, 0), s * m)
        np.testing.assert_array_equal(_apply_query_boost(s, None, 0, 'query_gate'), s)

    def test_low_relevance_unchanged_high_relevance_bounded(self):
        s = np.array([1., .9, .7, .3, -.2])
        result = _apply_query_boost(s, np.full(5, 1.5), 0, 'query_gate')
        np.testing.assert_array_equal(result[[0, 3, 4]], s[[0, 3, 4]])
        self.assertTrue(np.all(result[1:3] > s[1:3]))
        self.assertTrue(np.all(result[1:3] < s[0]))

    def test_same_prior_different_query(self):
        m = np.array([1., 1., 1.5, 1., 1.])
        a = _apply_query_boost(np.array([1., .2, .9, .3, .4]), m, 0, 'query_gate')
        b = _apply_query_boost(np.array([.5, 1., .2, .6, .7]), m, 1, 'query_gate')
        self.assertGreater(a[2], .9)
        self.assertEqual(b[2], .2)

    def test_degenerate_inputs_and_validation(self):
        for s in (np.ones(4), np.zeros(4), np.array([1.])):
            np.testing.assert_array_equal(_apply_query_boost(s, np.full(len(s), 1.5), 0, 'query_gate'), s)
        with self.assertRaises(ValueError):
            _apply_query_boost(np.array([1., np.nan]), np.ones(2), 0, 'query_gate')
        with self.assertRaises(ValueError):
            _apply_query_boost(np.ones(3), np.ones(2), 0, 'query_gate')

    def test_both_search_paths_use_gate_after_scoring(self):
        tree = ast.parse(Path('eval.py').read_text(encoding='utf-8-sig'))
        for name in ('community_search_dynamic', 'community_search_greedy_dynamic'):
            fn = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == name)
            calls = [n for n in ast.walk(fn) if isinstance(n, ast.Call)
                     and isinstance(n.func, ast.Name) and n.func.id == '_apply_query_boost']
            self.assertEqual(len(calls), 1, name)


if __name__ == '__main__':
    unittest.main()
