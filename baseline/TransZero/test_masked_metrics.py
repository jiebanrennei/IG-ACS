import unittest
import numpy as np
from masked_metrics import evaluate_masked


class MaskedMetricsTest(unittest.TestCase):
    def test_hand_calculation(self):
        rows, summary = evaluate_masked([[1, 1, 0, 0]], [[0, 1, 1, 0]], [[0, 1], [1, 2]])
        for key, expected in dict(Precision=.5, Recall=.5, F1=.5, Jaccard=1/3, ARR=.5, MDR=.5, ACS=.4).items():
            self.assertAlmostEqual(rows[0][key], expected)
            self.assertAlmostEqual(summary[key]['mean'], expected)
            self.assertEqual(summary[key]['std'], 0)

    def test_empty_deleted_and_no_hidden_members(self):
        for edges in ([], [[2, 3]]):
            rows, _ = evaluate_masked([[1, 0, 0, 0]], [[1, 0, 0, 0]], edges)
            self.assertEqual(rows[0]['ARR'], 0)
            self.assertEqual(rows[0]['MDR'], 0)
            self.assertEqual(rows[0]['ACS'], .4 if edges else 0)

    def test_duplicate_edges_match_eda_denominator(self):
        rows, _ = evaluate_masked([[1, 1]], [[1, 1]], [[0, 1], [0, 1]])
        self.assertEqual(rows[0]['MDR'], .5)

    def test_invalid_indices_rejected(self):
        for edges in ([[0, 2]], [[-1, 1]], [[0, .5]]):
            with self.assertRaises(ValueError):
                evaluate_masked([[1, 1]], [[1, 1]], edges)


if __name__ == '__main__':
    unittest.main()
