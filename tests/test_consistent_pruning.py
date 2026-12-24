import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch
import eval as evaluation
from eval import _search_objective, _prune_community_edges, _query_connected


class ConsistentPruningTests(unittest.TestCase):
    def test_shared_formula_matches_previous_selection(self):
        sums = np.array([1., 1.8, 2.3, 2.7])
        sizes = np.arange(1., 5.)
        for w in (0., .3, 1.):
            previous = (sums - sizes * .4) / sizes**w + .15 * sums / sizes
            np.testing.assert_allclose(_search_objective(sums, sizes, .4, w, .15), previous,
                                       rtol=0., atol=1e-15)

    def test_balance_term_changes_decision_without_decreasing_objective(self):
        # Density alone prefers retaining node 1; the full objective does not.
        scores = np.array([1., .1])
        adj = [{1}, {0}]
        old = _prune_community_edges(0, {0, 1}, scores, adj, .05, 0.)
        new = _prune_community_edges(0, {0, 1}, scores, adj, .05, 0.,
                                    balance_alpha=.15, preserve_connected=True)
        self.assertEqual(old, {0, 1})
        self.assertEqual(new, {0})
        self.assertGreater(_search_objective(1., 1, .05, 0., .15),
                           _search_objective(1.1, 2, .05, 0., .15))

    def test_bridge_is_preserved_but_bad_leaf_can_be_removed(self):
        adj = [{1}, {0, 2}, {1}]
        scores = np.array([1., -.8, .9])
        old = _prune_community_edges(0, {0, 1, 2}, scores, adj, 0., 0.)
        self.assertEqual(old, {0, 2})
        new = _prune_community_edges(0, {0, 1, 2}, scores, adj, 0., 0.,
                                    balance_alpha=.15, preserve_connected=True)
        self.assertEqual(new, {0, 1, 2})
        leaf_scores = np.array([1., .9, -.8])
        new = _prune_community_edges(0, {0, 1, 2}, leaf_scores, adj, 0., 0.,
                                    balance_alpha=.15, preserve_connected=True)
        self.assertEqual(new, {0, 1})
        self.assertTrue(_query_connected(new, adj, 0))

    def test_disconnected_input_rejected(self):
        with self.assertRaises(ValueError):
            _prune_community_edges(0, {0, 2}, np.ones(3), [{1}, {0, 2}, {1}], 0., .3,
                                   preserve_connected=True)

    def test_dynamic_entry_forwards_mode_and_matches_legacy_when_off(self):
        x = torch.tensor([[1., 0.], [.9, .1], [.3, .7], [0., 1.]])
        ei = torch.tensor([[0, 1, 1, 2, 2, 3], [1, 0, 2, 1, 3, 2]])
        data = SimpleNamespace(x=x, y=torch.tensor([0, 0, 1, 1]), edge_index=ei)
        def encoder(features, edges, weights, intent):
            return features
        args = dict(encoder_fn=encoder, intent_generator=lambda row: row,
                    data=data, edge_weight=None, queries=[0], w_list=[.3])
        baseline = evaluation.community_search_greedy_dynamic(**args)
        explicit = evaluation.community_search_greedy_dynamic(**args, consistent_pruning=False)
        self.assertEqual(baseline, explicit)
        original = evaluation._prune_community_edges
        with patch.object(evaluation, '_prune_community_edges', wraps=original) as spy:
            evaluation.community_search_greedy_dynamic(**args, consistent_pruning=True)
            self.assertTrue(spy.call_args.kwargs['preserve_connected'])
            self.assertEqual(spy.call_args.kwargs['balance_alpha'], .15)


if __name__ == '__main__':
    unittest.main()
