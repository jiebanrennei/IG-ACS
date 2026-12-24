"""Execution checks for evaluation; does not alter scores or query ordering."""
import numpy as np
import torch


def resolve_device(request='auto'):
    if request not in ('auto', 'cpu', 'cuda'):
        raise ValueError('device must be auto, cpu or cuda')
    if request == 'cpu':
        return torch.device('cpu')
    available = torch.cuda.is_available()
    if request == 'cuda' and not available:
        raise RuntimeError('CUDA was requested but is unavailable; use --device cpu')
    return torch.device('cuda' if available else 'cpu')


def validate_search_inputs(features, edge_index, edge_weight, queries):
    """Check indices on CPU before query-dependent CUDA gathers; keep duplicates."""
    if features.ndim != 2 or features.size(0) == 0:
        raise ValueError('Expected a nonempty [nodes, features] matrix')
    n = features.size(0)
    q = np.asarray(queries)
    if q.ndim != 1 or not np.issubdtype(q.dtype, np.integer):
        raise ValueError('Queries must be a one-dimensional integer sequence')
    if q.size and (q.min() < 0 or q.max() >= n):
        raise ValueError('Query index is outside the feature matrix')
    if not bool(torch.isfinite(features).all()):
        raise ValueError('Node features contain NaN or infinity')
    edges = list(edge_index) if isinstance(edge_index, (list, tuple)) else [edge_index]
    weights = list(edge_weight) if isinstance(edge_weight, (list, tuple)) else [edge_weight] * len(edges)
    if len(weights) != len(edges):
        raise ValueError('Relation edge lists and weights differ in length')
    for r, (ei, ew) in enumerate(zip(edges, weights)):
        if not torch.is_tensor(ei) or ei.ndim != 2 or ei.size(0) != 2 or ei.dtype != torch.long:
            raise ValueError(f'Relation {r}: edge_index must be a [2, E] int64 tensor')
        indices = ei.detach().cpu()
        if indices.numel() and (int(indices.min()) < 0 or int(indices.max()) >= n):
            raise ValueError(f'Relation {r}: edge endpoint out of bounds')
        if ei.device != features.device:
            raise ValueError(f'Relation {r}: feature and edge devices differ')
        if ew is not None:
            if ew.ndim != 1 or ew.numel() != ei.size(1) or ew.device != features.device:
                raise ValueError(f'Relation {r}: edge weights have incorrect shape or device')
            if not bool(torch.isfinite(ew).all()):
                raise ValueError(f'Relation {r}: edge weights contain NaN or infinity')
    return q  # deliberately do not deduplicate or change the fixed evaluation protocol
