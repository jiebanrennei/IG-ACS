import unittest
from unittest.mock import patch
import numpy as np
import torch
from evaluation_runtime import resolve_device, validate_search_inputs


class EvaluationRuntimeTests(unittest.TestCase):
    def test_cpu_selection_does_not_depend_on_cuda(self):
        with patch('torch.cuda.is_available', side_effect=AssertionError('must not probe CUDA')):
            self.assertEqual(resolve_device('cpu'), torch.device('cpu'))
        with patch('torch.cuda.is_available', return_value=False):
            self.assertEqual(resolve_device(), torch.device('cpu'))
            with self.assertRaises(RuntimeError):
                resolve_device('cuda')

    def test_preserves_query_order_and_duplicates(self):
        x = torch.randn(3, 2)
        ei = torch.tensor([[0, 1], [1, 2]])
        q = np.array([2, 0, 2])
        actual = validate_search_inputs(x, [ei, ei], [torch.ones(2)]*2, q)
        np.testing.assert_array_equal(q, actual)

    def test_bad_indices_fail_before_encoder(self):
        x = torch.randn(3, 2)
        ei = torch.tensor([[0, 1], [1, 2]])
        for q in ([-1], [3], [1.5], [[1]]):
            with self.assertRaises(ValueError):
                validate_search_inputs(x, ei, None, q)
        with self.assertRaises(ValueError):
            validate_search_inputs(x, torch.tensor([[0, 1], [1, 3]]), None, [1])
        with self.assertRaises(ValueError):
            validate_search_inputs(x, ei, torch.ones(3), [1])
        x[0, 0] = float('nan')
        with self.assertRaises(ValueError):
            validate_search_inputs(x, ei, None, [1])


if __name__ == '__main__':
    unittest.main()
