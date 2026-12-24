"""Small numerical checks only; does not load datasets or train models."""
import unittest
import warnings

import dgl
import torch

from utils import conductance_hop, laplacian_positional_encoding


def dense_reference(adj, hops):
    current = adj
    scores = []
    for _ in range(hops + 1):
        current = current @ adj
        scores.append(current.sum(0) - current.sign().sum(0))
    maximum = torch.stack(scores, dim=1).argmax(1)
    return ((torch.arange(hops + 1)[None, :] <= maximum[:, None]) |
            (maximum[:, None] == 0)).float()


class SparseCompatibilityTest(unittest.TestCase):
    def test_conductance_matches_dense_reference(self):
        generator = torch.Generator().manual_seed(42)
        random_graph = (torch.rand(9, 9, generator=generator) > 0.65).float()
        random_graph = torch.maximum(random_graph, random_graph.T)
        random_graph.fill_diagonal_(0)
        random_graph[-1, :] = 0
        random_graph[:, -1] = 0
        graphs = [random_graph, torch.zeros(4, 4),
                  torch.tensor([[0., 1., 0.], [1., 0., 1.], [0., 1., 0.]])]
        for graph in graphs:
            for hops in (0, 1, 3, 5):
                expected = dense_reference(graph, hops)
                for value in (graph, graph.to_sparse()):
                    with self.subTest(nodes=len(graph), hops=hops, layout=value.layout):
                        actual = conductance_hop(value, hops)
                        self.assertEqual(actual.shape, expected.shape)
                        self.assertTrue(torch.equal(actual, expected))

    def test_position_encoding_is_finite_real(self):
        nodes = torch.arange(8)
        neighbors = (nodes + 1) % 8
        graph = dgl.graph((torch.cat([nodes, neighbors]),
                           torch.cat([neighbors, nodes])), num_nodes=8)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always')
            encoding = laplacian_positional_encoding(graph, 2)
        self.assertEqual(encoding.shape, (8, 2))
        self.assertEqual(encoding.dtype, torch.float32)
        self.assertTrue(torch.isfinite(encoding).all())
        self.assertFalse(any('Casting complex' in str(w.message) for w in caught))


if __name__ == '__main__':
    unittest.main()
