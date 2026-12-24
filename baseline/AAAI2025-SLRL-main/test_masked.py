import argparse
import unittest

import numpy as np
import torch
from scipy import sparse as sp

from component.graph import Graph
from component.env import ExpansionEnv
from run_masked import queries_and_communities, training_communities, metrics
from utils import seed_all


class MaskedTest(unittest.TestCase):
    def test_replayed_reward_matches_original_gradient(self):
        import copy
        from component.agent import Agent
        from component.expander import Expander
        graph = Graph(np.array([[0, 1], [1, 2], [2, 3], [3, 0], [0, 2]]), num_nodes=5)
        for sample_seed in (1, 7, 42):
            seed_all(13)
            model = Agent(8)
            torch.nn.init.normal_(model.node_score_layer.weight, std=.1)
            reference = copy.deepcopy(model)
            optimizer = torch.optim.SGD(model.parameters(), lr=.01)
            ref_optimizer = torch.optim.SGD(reference.parameters(), lr=.01)
            actual = Expander(argparse.Namespace(), graph, model, optimizer, torch.device('cpu'), max_size=4)
            old = Expander(argparse.Namespace(), graph, reference, ref_optimizer, torch.device('cpu'), max_size=4)
            seeds, truths = [0, 1, 4], [[0, 1, 2], [1, 2, 3], [4]]
            seed_all(sample_seed)
            trajectories, logps = old.sample_bs_trajectories(seeds)
            rewards = []
            for trajectory, truth in zip(trajectories, truths):
                partial, differences = [trajectory[0]], []
                for node in trajectory[1:]:
                    if node != 'EOS':
                        before = old.eval_scores(partial, truth)[2]
                        partial.append(node)
                        differences.append(old.eval_scores(partial, truth)[2] - before)
                rewards.append([np.sum(differences[i] * (.99 ** np.arange(i, len(differences))))
                                for i in range(len(differences))])
            weights = torch.from_numpy(old.tianchong(rewards, logps)).float()
            lengths = torch.tensor([len(t) for t in trajectories])
            mask = torch.arange(weights.shape[1])[None, :] < (lengths - 1)[:, None]
            (-(weights * logps * mask).sum()).backward()
            ref_optimizer.step()
            seed_all(sample_seed)
            actual.trainReward(seeds, truths)
            for got, expected in zip(model.parameters(), reference.parameters()):
                torch.testing.assert_close(got.grad, expected.grad, rtol=2e-5, atol=1e-7)
                torch.testing.assert_close(got, expected, rtol=2e-5, atol=1e-7)

    def test_streaming_teacher_matches_full_graph_gradient(self):
        import copy
        from component.agent import Agent
        from component.expander import Expander
        graph = Graph(np.array([[0, 1], [1, 2], [2, 3], [3, 0], [0, 2]]), num_nodes=5)
        seed_all(13)
        model = Agent(8)
        # Avoid zero-initialized heads hiding gradient differences.
        torch.nn.init.normal_(model.node_score_layer.weight, std=.1)
        reference = copy.deepcopy(model)
        args = argparse.Namespace()
        optimizer = torch.optim.SGD(model.parameters(), lr=.01)
        ref_optimizer = torch.optim.SGD(reference.parameters(), lr=.01)
        streaming = Expander(args, graph, model, optimizer, torch.device('cpu'), max_size=4)
        old = Expander(args, graph, reference, ref_optimizer, torch.device('cpu'), max_size=4)
        episodes = [[0, 1, 2, 3], [1, 2], [4]]
        env = ExpansionEnv(graph, [[e[0]] for e in episodes], 4)
        seeds, delta = env.reset()
        z_seeds = old.conv(seeds)
        z_nodes = sp.csc_matrix((5, 3), dtype=np.float32)
        retained = []
        while not env.done:
            z_nodes += old.conv(delta)
            valid = env.valid_index
            *inputs, candidates_batch = old._prepare_inputs(valid, env.trajectories, z_nodes, z_seeds, env.boundaries)
            outputs = reference(*inputs)
            actions = []
            for logits, candidates, i in zip(outputs, candidates_batch, valid):
                eligible = set(candidates) & (set(episodes[i]) - set(env.trajectories[i]))
                indices = [j for j, node in enumerate(candidates) if node in eligible]
                action = indices[logits[indices].argmax().item()] if indices else len(candidates)
                retained.append(logits[action])
                actions.append(candidates[action] if action < len(candidates) else 'EOS')
            delta = env.step(actions, valid)
        (-torch.stack(retained).mean()).backward()
        ref_optimizer.step()
        streaming.train_from_sets(episodes)
        for actual, expected in zip(model.parameters(), reference.parameters()):
            torch.testing.assert_close(actual.grad, expected.grad, rtol=2e-5, atol=1e-7)
            torch.testing.assert_close(actual, expected, rtol=2e-5, atol=1e-7)

    def test_cached_propagation_and_invalidation(self):
        from component.gnn import GraphConv
        graph = Graph(np.array([[0, 1], [1, 2], [2, 3], [0, 3]]), num_nodes=5)
        conv = GraphConv(graph)
        x = sp.csc_matrix((np.ones(3, dtype=np.float32), ([0, 0, 4], [0, 1, 2])), shape=(5, 4))
        reference = conv.forward_uncached(x).toarray()
        np.testing.assert_allclose(conv(x).toarray(), reference, rtol=2e-6, atol=1e-7)
        np.testing.assert_allclose(conv(x).toarray(), reference, rtol=2e-6, atol=1e-7)
        self.assertGreater(conv.cache_hits, 0)
        conv.updateGraph(Graph(np.array([[0, 1], [1, 2], [2, 4]]), num_nodes=5))
        self.assertFalse(conv._columns)
        np.testing.assert_allclose(conv(x).toarray(), conv.forward_uncached(x).toarray(), rtol=2e-6, atol=1e-7)
        conv._columns.clear()
        conv._cache_limit = 0
        np.testing.assert_allclose(conv(x).toarray(), conv.forward_uncached(x).toarray(), rtol=2e-6, atol=1e-7)

    def test_incremental_boundary(self):
        graph = Graph(np.array([[0, 1], [1, 2], [2, 3], [0, 3]]), num_nodes=5)
        env = ExpansionEnv(graph, [[0]], 5)
        env.reset()
        for node in [1, 2]:
            env.step([node], [0])
            self.assertEqual(env.boundaries[0], graph.outer_boundary(env.trajectories[0]))
        extended = Graph(np.array([[0, 1], [1, 2], [2, 3], [0, 3], [2, 4]]), num_nodes=5)
        env.updateGraph(extended)
        self.assertEqual(env.boundaries[0], extended.outer_boundary(env.trajectories[0]))

    def test_shortest_path_kernel_equivalence(self):
        from grakel import Graph as KernelGraph
        from grakel.kernels import ShortestPath
        import networkx as nx
        graph = Graph(np.array([[0, 1], [1, 2], [2, 3], [0, 3]]), num_nodes=5)
        communities = [[3, 1, 0], [4], [2, 1, 0, 3]]
        nx_graph = nx.from_scipy_sparse_array(graph.adj_mat)
        old, new = [], []
        for nodes in communities:
            sub = nx.Graph()
            sub.add_nodes_from(nodes)
            sub.add_edges_from(nx_graph.subgraph(nodes).edges())
            old.append(KernelGraph(nx.to_numpy_array(sub)))
            new.append(KernelGraph(graph.adj_mat[nodes][:, nodes].toarray()))
        kernel = ShortestPath(normalize=True, with_labels=False)
        kernel.fit_transform(old)
        expected = kernel.transform(old)
        actual = ShortestPath(normalize=True, with_labels=False).fit_transform(new)
        np.testing.assert_allclose(actual, expected, equal_nan=True)

    def test_isolates_and_subgraph(self):
        graph = Graph(np.array([[0, 1]]), num_nodes=4)
        self.assertEqual(graph.neighbors[3], set())
        sub, mapping = graph.get_k_layer_subgraph_and_mapping([3], 2)
        self.assertEqual(mapping, {3: 0})
        self.assertEqual(sub.adj_mat.shape, (1, 1))
        env = ExpansionEnv(sub, [[0]], 4)
        env.reset()
        self.assertTrue(env.done)

    def test_query_parity_and_holdout(self):
        labels = np.array([0, 0, 1, 1, 2, 2, -1])
        queries, communities = queries_and_communities(labels)
        rng = np.random.RandomState(42)
        reference = [int(rng.choice(np.flatnonzero(labels == rng.choice([0, 1, 2])))) for _ in range(150)]
        self.assertEqual(queries, reference)
        for query in queries:
            train = training_communities(communities, int(labels[query]))
            self.assertEqual(len(train), 2)
            self.assertTrue(set(communities[int(labels[query])]).isdisjoint({v for c in train for v in c}))

    def test_metrics_hand_calculation(self):
        result = metrics([0, 1], [1, 2], np.array([[0, 1], [1, 2]]))
        for key, expected in dict(Precision=.5, Recall=.5, F1=.5, Jaccard=1/3, ARR=.5, DECR=.5, ACS=.4).items():
            self.assertAlmostEqual(result[key], expected)

    def test_native_detector_two_rounds(self):
        from component.detector import Detector
        seed_all(42)
        graph = Graph(np.array([[0, 1], [1, 2], [2, 3], [3, 4], [4, 5], [5, 0]]), num_nodes=7)
        args = argparse.Namespace(dataset='acm', train_size=2, k_ego_subG=1,
                                  device='cpu', hidden_size=8, g_lr=.001, epochs=1,
                                  g_batch_size=2, k=2, resfileName='sp_cluster', ablation=0)
        detector = Detector(args, 0, 0, loaded_data=(graph, [[2, 3], [4, 5]]))
        result = detector.detect()
        self.assertEqual(result[:2], [0, 0])
        self.assertIn(0, result[2])
        self.assertTrue(all(0 <= node < 7 for node in result[2]))
        isolated = Detector(args, 6, 0, loaded_data=(graph, [[2, 3], [4, 5]]))
        self.assertEqual(isolated.detect(), [6, 0, [6]])


if __name__ == '__main__':
    unittest.main()
