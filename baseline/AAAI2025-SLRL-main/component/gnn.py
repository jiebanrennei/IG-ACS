import numpy as np
from scipy import sparse as sp

from .graph import Graph
class GraphConv:

    def __init__(self, graph: Graph, k: int = 3, alpha: float = 0.85):
        self.graph = graph
        self.k = k
        self.alpha = alpha
        self.normlized_adj_mat = self._normalize_adj(graph.adj_mat).astype(np.float32)
        self._reset_cache()

    def _reset_cache(self):
        # Cache responses to one-hot columns, not learned parameters. Bounded to 128 MiB.
        n = self.graph.n_nodes
        self._columns = {}
        self._cache_limit = min(n, (128 * 1024 * 1024) // max(4 * n, 1))
        self.cache_hits = 0
        self.cache_misses = 0

    def __repr__(self):
        return f'Conv_{self.k}_{self.alpha}'

    def __str__(self):
        return self.__repr__()

    def __call__(self, *args, **kwargs):
        return self.forward(*args, **kwargs)

    def forward(self, x: sp.spmatrix):
        columns = x.tocsc()
        counts = np.diff(columns.indptr)
        if np.all(counts <= 1) and np.all(columns.data == 1):
            nodes = columns.indices
            missing = sorted(set(map(int, nodes)) - self._columns.keys())
            self.cache_hits += sum(int(node) in self._columns for node in nodes)
            self.cache_misses += len(missing)
            fresh = {}
            # Sparse @ dense is much faster once propagation fills a column.
            for start in range(0, len(missing), 32):
                block = missing[start:start + 32]
                initial = np.zeros((self.graph.n_nodes, len(block)), dtype=np.float32)
                initial[block, np.arange(len(block))] = 1
                values = initial
                for _ in range(self.k):
                    values = self.alpha * (self.normlized_adj_mat @ values) + (1 - self.alpha) * initial
                for j, node in enumerate(block):
                    fresh[node] = values[:, j].copy()
                    if len(self._columns) < self._cache_limit:
                        self._columns[node] = fresh[node]
            result = np.zeros(x.shape, dtype=np.float32)
            for j in np.flatnonzero(counts):
                node = int(columns.indices[columns.indptr[j]])
                result[:, j] = self._columns[node] if node in self._columns else fresh[node]
            return sp.csc_matrix(result)
        return self.forward_uncached(x)

    def forward_uncached(self, x):
        init_val = x
        for _ in range(self.k):
            x = self.alpha * (self.normlized_adj_mat @ x) + (1 - self.alpha) * init_val
        return x

    def updateGraph(self, graph: Graph):
        self.graph = graph
        self.normlized_adj_mat = self._normalize_adj(graph.adj_mat).astype(np.float32)
        self._reset_cache()

    @staticmethod
    def _normalize_adj(adj: sp.spmatrix) -> sp.spmatrix:
        """Symmetrically normalize adjacency matrix."""
        rowsum = np.array(adj.sum(1))
        d_inv_sqrt = np.power(rowsum + 1e-9, -0.5).flatten()
        d_inv_sqrt[np.isinf(d_inv_sqrt)] = 0.
        d_mat_inv_sqrt = sp.diags(d_inv_sqrt)
        return adj.dot(d_mat_inv_sqrt).transpose().dot(d_mat_inv_sqrt)
