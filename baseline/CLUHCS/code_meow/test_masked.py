"""Small fixture checks; no production training or dataset conversion."""
import tempfile
import unittest
import pickle
import json
from types import SimpleNamespace
from pathlib import Path

import numpy as np
import scipy.sparse as sp
import torch

from masked_data import generate_queries, load_inputs, safe_pathsim, model_inputs, normalized_adj, read_matrix
from module.meow import MEOW
from module.preprocess import pathsim
from module.communitySearch import optimized_community_search
import dgl


class MaskedTest(unittest.TestCase):
    def test_evaluation_output(self):
        from run_masked import evaluate
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory)
            labels = np.array([0, 1, 2])
            np.save(output / 'PreEmb.npy', np.eye(3, dtype=np.float32))
            np.save(output / 'queries.npy', generate_queries(labels, 1, 42))
            data = dict(labels=labels, search_adj=sp.csr_matrix([[0, 1, 0], [1, 0, 0], [0, 0, 0]]),
                        deleted=np.array([[0, 1]]), manifest=dict(protocol='fixture'))
            args = SimpleNamespace(num_queries=1, query_seed=42, w=.2, dataset='ACM', mask='random', seed=0)
            evaluate(data, args, output, torch.device('cpu'))
            summary = json.loads((output / 'metrics.json').read_text(encoding='utf-8'))['summary']
            for key in ['Precision', 'Recall', 'F1', 'Jaccard']:
                self.assertEqual(summary[key]['mean'], 1.)
            self.assertEqual(summary['ARR']['mean'], 0.)
            self.assertEqual(summary['MDR']['mean'], 0.)
            self.assertAlmostEqual(summary['ACS']['mean'], .4)

    def test_npy_disguised_as_npz(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 't_feat.npz'
            with path.open('wb') as stream:
                np.save(stream, np.eye(3, dtype=np.float32))
            self.assertTrue(np.array_equal(read_matrix(path).toarray(), np.eye(3)))

    def test_query_parity(self):
        labels = np.array([-1, 2, 0, 1, 2, 0, 1])
        np.random.seed(42)
        valid = np.flatnonzero(labels >= 0)
        reference = []
        for _ in range(150):
            label = np.random.choice(np.unique(labels[valid]))
            reference.append(int(np.random.choice(valid[labels[valid] == label])))
        self.assertEqual(generate_queries(labels).tolist(), reference)

    def test_pathsim_parity_and_zero_diagonal(self):
        matrix = sp.csr_matrix([[2., 1., 0.], [1., 2., 1.], [0., 1., 2.]])
        _, reference = pathsim([matrix], .4)
        actual, repairs = safe_pathsim([matrix], [matrix.diagonal()], .4)
        self.assertEqual((actual != reference).nnz, 0)
        self.assertEqual(repairs, [0])
        masked = matrix.copy()
        masked.setdiag(0)
        masked.eliminate_zeros()
        actual, repairs = safe_pathsim([masked], [matrix.diagonal()], .4)
        self.assertEqual((actual != reference).nnz, 0)
        self.assertEqual(repairs, [3])
        norm = normalized_adj(masked, torch.device('cpu'))
        self.assertTrue(torch.isfinite(norm).all())

    def test_isolated_search_query(self):
        graph = dgl.graph(([0, 1], [1, 0]), num_nodes=3)
        selected, size = optimized_community_search(2, np.eye(3), graph, device='cpu')
        self.assertEqual(selected.tolist(), [2])
        self.assertEqual(size, 1)

    def test_loader_and_model_backward(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            base, masked = root / 'base', root / 'masked'
            base.mkdir()
            masked.mkdir()
            node_types = np.array([0, 0, 0, 0, 1, 1, 1, 2, 2])
            np.save(base / 'node_types.npy', node_types)
            for path in (base, masked):
                np.save(path / 'labels.npy', np.array([0., 0., 1., 1.]))
                sp.save_npz(path / 'p_feat.npz', sp.eye(4, dtype=np.float32))
                sp.save_npz(path / 'a_feat.npz', sp.eye(3, dtype=np.float32))
                for name in ('pap.npz', 'psp.npz'):
                    sp.save_npz(path / name, sp.csr_matrix(np.ones((4, 4), dtype=np.float32)))
            sp.save_npz(base / 'adj.npz', sp.eye(9, dtype=np.float32))
            with (base / 'edge2type.pickle').open('wb') as stream:
                pickle.dump({(i, i): 0 for i in range(9)}, stream)
            np.save(masked / 'edges_deleted.npy', np.array([[0, 1]]))
            data = load_inputs('ACM', 'random', masked, base)
            self.assertEqual(data['relation_adj'].shape, (9, 9))
            positive, _ = safe_pathsim(data['adjs'], data['original_diagonals'], .4)
            features, graph, etypes, adjs = model_inputs(data, torch.device('cpu'))
            model = MEOW([f.shape[1] for f in features], 2, 8, 8, 1., 1., adjs,
                         .3, 0., 'acm', positive, graph, etypes, 2, 8, 8, 1,
                         t_hops=2, t_num_heads=8, t_n_layers=1)
            optimizer = torch.optim.Adam(model.parameters(), lr=.001)
            loss = model(features, adjs)
            self.assertTrue(torch.isfinite(loss))
            loss.backward()
            self.assertTrue(any(p.grad is not None and torch.count_nonzero(p.grad) for p in model.parameters()))
            optimizer.step()
            model.eval()
            with torch.no_grad():
                model(features, adjs)
            self.assertEqual(model.get_embeds().shape, (4, 8))
            # Changed label ordering must fail rather than mix incompatible base versions.
            np.save(masked / 'labels.npy', np.array([1, 0, 1, 1]))
            with self.assertRaises(ValueError):
                load_inputs('ACM', 'random', masked, base)


if __name__ == '__main__':
    unittest.main()
