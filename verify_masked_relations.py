"""Validate the real masked loader without launching training."""
import ast
import json
import os
from types import SimpleNamespace

import numpy as np
import scipy.sparse as sp
import torch
from torch_geometric.data import Data


def main():
    with open('train_ig.py', encoding='utf-8-sig') as handle:
        tree = ast.parse(handle.read())
    compile(tree, 'train_ig.py', 'exec')
    blocks = [node for node in ast.walk(tree)
              if isinstance(node, ast.If)
              and ast.dump(node.test) == ast.dump(ast.parse('data is None', mode='eval').body)
              and any(isinstance(child, ast.ImportFrom) and child.module == 'utils'
                      for child in node.body)]
    assert len(blocks) == 1, 'Expected one raw masked-directory loader'
    args = SimpleNamespace(perturbed_data='data/ACM_masked/random',
                           meta_path='all', sparsify_topk=50, cs_full_graph=True)
    namespace = dict(globals(), args=args, perturbed_dataset_name='ACM')
    exec(compile(ast.Module(body=blocks[0].body, type_ignores=[]),
                 'train_ig.py', 'exec'), namespace)
    data = namespace['data']
    assert data.relation_names == ['pap', 'psp']
    assert data.num_nodes == 4019 and data.num_relations == 2
    expected = None
    training = None
    for name, edges in zip(data.relation_names, data.edge_index_list):
        raw = sp.load_npz(os.path.join(args.perturbed_data, name + '.npz'))
        raw = namespace['_binarize_symmetric'](raw)
        expected = raw if expected is None else expected.maximum(raw)
        rows, cols = edges.numpy()
        assert np.all(np.asarray(raw[rows, cols]).ravel() > 0)
        encoded = sp.csr_matrix((np.ones(len(rows)), (rows, cols)), shape=raw.shape)
        training = encoded if training is None else training.maximum(encoded)
        print(name, 'training directed edges:', edges.size(1))
    assert torch.equal(data.cs_edge_index, namespace['_sparse_to_edge_index'](expected))
    assert torch.equal(data.edge_index, namespace['_sparse_to_edge_index'](training))
    assert data.edge_index.size(1) < data.cs_edge_index.size(1)
    queries = np.loadtxt('acm_masked_random.query', dtype=int)
    assert len(queries) == 150 and queries.min() >= 0 and queries.max() < data.num_nodes
    print('PASS: both masked relations retained; full search graph unchanged; 150 valid queries')
    print('Training/search directed edges:', data.edge_index.size(1), data.cs_edge_index.size(1))


if __name__ == '__main__':
    main()
