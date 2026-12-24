import unittest
import numpy as np
from reconstruction_diagnostics import canonical_codes, edge_recovery_metrics, community_metrics


class ReconstructionDiagnosticsTests(unittest.TestCase):
    def test_denominators_and_mass(self):
        r = edge_recovery_metrics([1, 2, 3], [.8, .1, .1], [1, 3, 4, 5], (1, 10))
        self.assertEqual(r['candidate_recall'], .5)
        self.assertAlmostEqual(r['weight_precision'], .9)
        self.assertAlmostEqual(r['weight_recall'], .225)
        self.assertEqual(r['top_budget'][0]['recall'], .25)
        self.assertEqual(r['top_budget'][0]['conditional_recall'], .5)
        self.assertEqual(r['top_budget'][1]['actual'], 3)

    def test_empty_truth_and_uncovered_truth(self):
        r = edge_recovery_metrics([], [], [], (1,))
        self.assertIsNone(r['candidate_recall'])
        self.assertIsNone(r['weight_precision'])
        r = edge_recovery_metrics([1], [.2], [2], (1,))
        self.assertEqual(r['candidate_recall'], 0)
        self.assertIsNone(r['candidate_AP'])

    def test_uniform_ties_do_not_imply_discrimination(self):
        r = edge_recovery_metrics([4, 2, 3, 1], [.2] * 4, [1, 4], (2,))
        self.assertEqual(r['candidate_AP_lift'], 1)
        self.assertEqual(r['weight_precision_lift'], 1)
        a = edge_recovery_metrics([1, 2, 3, 4], [.2] * 4, [1, 4], (2,))
        self.assertEqual(a['top_budget'], r['top_budget'])

    def test_canonical_and_community(self):
        np.testing.assert_array_equal(canonical_codes([[3, 1], [1, 3]], 5), [8])
        self.assertEqual(community_metrics([1, 2], [2, 3])['F1'], 50)
        with self.assertRaises(ValueError):
            canonical_codes([[1, 1]], 5)


if __name__ == '__main__':
    unittest.main()
