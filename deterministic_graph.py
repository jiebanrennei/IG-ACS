"""Deterministic small-graph GCN aggregation, preserving unnormalized edge sums.
Build adjacency in fixed CPU edge order; dense GPU matmul has deterministic
cuBLAS forward/backward. Duplicate edge weights retain separate gradients.
"""
import numpy as np
import torch
from torch import nn


class _DenseAdjacency(torch.autograd.Function):
    @staticmethod
    def forward(ctx, weights, edges, n):
        indices = edges.detach().cpu().numpy()
        values = weights.detach().cpu().numpy()
        a = np.zeros((n, n), dtype=values.dtype)
        np.add.at(a, (indices[1], indices[0]), values)
        ctx.save_for_backward(edges)
        return torch.from_numpy(a).to(device=weights.device, dtype=weights.dtype)

    @staticmethod
    def backward(ctx, gradient):
        edges, = ctx.saved_tensors
        return gradient[edges[1], edges[0]], None, None


class DeterministicGCN(nn.Module):
    def __init__(self, original):
        super().__init__()
        if original.normalize or original.add_self_loops:
            raise ValueError('DeterministicGCN only supports existing HII unnormalized convolutions')
        self.lin = original.lin
        self.bias = original.bias

    def forward(self, x, edge_index, edge_weight=None):
        if len(x) > 6000:
            raise ValueError('Deterministic dense aggregation limited to 6000 nodes; use a smaller graph')
        if edge_weight is None:
            edge_weight = x.new_ones(edge_index.size(1))
        a = _DenseAdjacency.apply(edge_weight, edge_index, len(x))
        result = a @ self.lin(x)
        return result if self.bias is None else result + self.bias


def enable_deterministic_graph(encoder, identifier):
    from torch_geometric.nn import GCNConv
    for module in list(encoder.modules()):
        for name, child in list(module.named_children()):
            if isinstance(child, GCNConv):
                setattr(module, name, DeterministicGCN(child))
    identifier.deterministic_graph = True
    identifier.edge_importance.deterministic_graph = True


def deterministic_degree(index, n):
    return torch.bincount(index.detach().cpu(), minlength=n).float().to(index.device)
