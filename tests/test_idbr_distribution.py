import copy
import ast
import io
import os
import random
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import torch
from torch import nn
from idbr_distribution import (FixedIntentDistribution, build_cache, graph_identity,
    neighborhood_distributions, observed_matrices, validate_config)
from intent_prototypes import build_query_intent
from multi_relation_fusion import MultiRelationEncoder
from eval import _set_feedback_query


class DistributionTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(11)
        self.x = torch.randn(18, 6)
        a = torch.arange(18)
        self.edges = [torch.stack([a, (a+1)%18]), torch.stack([a, (a+5)%18])]
        self.edges = [torch.cat([e, e.flip(0)], 1) for e in self.edges]
        self.weights = [torch.ones(e.shape[1]) for e in self.edges]
        self.encoder = MultiRelationEncoder(6, 8, nn.PReLU(), 8, 2,
            num_layers=2, heads=2, icra_heads=2, icra_dim=8)
        self.generator = build_query_intent(6, 8)

    def build(self):
        return build_cache(self.encoder, self.generator, self.x, self.edges,
                           self.weights, ['r1', 'r2'], 2, 3, 7, 40)

    def test_observed_distribution_duplicate_loop_and_isolate(self):
        e = torch.tensor([[0, 0, 0, 1], [0, 1, 1, 0]])
        matrices = observed_matrices([e], 3)
        d = np.array([[1., 0.], [0., 1.], [.5, .5]], dtype=np.float32)
        p, degree = neighborhood_distributions(d, matrices)
        torch.testing.assert_close(p[0], torch.tensor([[0., 1.], [1., 0.], [.5, .5]]))
        torch.testing.assert_close(degree, torch.tensor([[1., 1., 0.]]))
        cache = FixedIntentDistribution(torch.from_numpy(d), p, degree, {})
        self.assertTrue(torch.equal(cache.query_bias(2, 'cpu', torch.float32, 5), torch.zeros(1, 3)))
        self.assertEqual(float(cache.query_bias(0, 'cpu', torch.float32, 5)[0, 2]), 0.)

    def test_build_preserves_weights_modes_rng_and_query(self):
        self.encoder.train()
        self.encoder.encoders[0].eval()
        self.encoder.set_distribution_query(3)
        modes = [m.training for m in self.encoder.modules()]
        before = copy.deepcopy(self.encoder.state_dict())
        rng = torch.get_rng_state().clone()
        np_state = np.random.get_state()
        cache = self.build()
        self.assertTrue(torch.equal(rng, torch.get_rng_state()))
        self.assertTrue(np.array_equal(np_state[1], np.random.get_state()[1]))
        self.assertEqual(modes, [m.training for m in self.encoder.modules()])
        self.assertEqual(self.encoder.distribution_query, 3)
        self.assertTrue(all(torch.equal(v, self.encoder.state_dict()[k]) for k, v in before.items()))
        self.assertFalse(cache.distributions.requires_grad)
        second = self.build()
        torch.testing.assert_close(cache.distributions, second.distributions, rtol=0, atol=0)

    def test_real_fusion_zero_switch_query_effect_gradient_and_reload(self):
        self.encoder.eval()
        intent = self.generator(self.x[0])
        old, old_alpha = self.encoder.encode_per_relation(self.x, self.edges, self.weights, intent)[1:]
        cache = self.build()
        self.encoder.intent_distribution = cache
        _set_feedback_query(self.encoder, 0)
        zero = self.encoder(self.x, self.edges, self.weights, intent)
        torch.testing.assert_close(old, zero, rtol=0, atol=0)
        self.encoder.distribution_scale = .5
        new, alpha = self.encoder.encode_per_relation(self.x, self.edges, self.weights, intent)[1:]
        self.assertGreater(float((alpha-old_alpha).abs().max()), 1e-7)
        new.square().sum().backward()
        self.assertTrue(torch.isfinite(self.encoder.fusion.W_k.weight.grad).all())
        self.assertGreater(float(self.encoder.fusion.W_k.weight.grad.norm()), 0.)
        bias0 = cache.query_bias(0, 'cpu', torch.float32, 5).clone()
        bias1 = cache.query_bias(1, 'cpu', torch.float32, 5)
        self.assertFalse(torch.equal(bias0, bias1))
        stream = io.BytesIO()
        torch.save(cache.export(), stream)
        stream.seek(0)
        self.encoder.intent_distribution = FixedIntentDistribution.restore(
            torch.load(stream), cache.metadata['graph_identity'])
        restored = self.encoder(self.x, self.edges, self.weights, intent)
        torch.testing.assert_close(new, restored, rtol=0, atol=0)
        self.encoder.set_distribution_query(None)
        torch.testing.assert_close(old, self.encoder(self.x, self.edges, self.weights, intent), rtol=0, atol=0)

    def test_cache_identity_and_config_guard(self):
        cache = self.build()
        matrices = observed_matrices(self.edges, len(self.x))
        for x, names in [(self.x.flip(0), ['r1','r2']), (self.x, ['r2','r1'])]:
            identity = graph_identity(x, matrices, names)
            with self.assertRaises(ValueError):
                FixedIntentDistribution.restore(cache.export(), identity)
        validate_config({}, {})
        with self.assertRaises(ValueError):
            validate_config({}, dict(idbr_fusion=True))
        with self.assertRaises(ValueError):
            validate_config(dict(idbr_fusion=True), dict(idbr_fusion=True, idbr_strength=.7))

    def test_production_checkpoint_save_load(self):
        self._checkpoint_roundtrip(False)

    def test_production_semantic_checkpoint_save_load(self):
        self._checkpoint_roundtrip(True)

    def _checkpoint_roundtrip(self, semantic):
        from idbr_distribution import DEFAULTS
        from ig_model import IntentContrastiveModel
        from intent_prototypes import validate_intent_checkpoint
        cache = self.build()
        self.encoder.intent_distribution = cache
        self.encoder.distribution_scale = .025
        config = dict(DEFAULTS, idbr_fusion=True, idbr_clusters=2, idbr_pca_dim=3, eval_only=True, pathsim_feedback=False,
            evidence_feedback=False, minmax_mode='legacy', importance_degree_mode='legacy',
            feedback_policy='legacy', feedback_min_support=.6, feedback_margin=.1,
            intent_training='legacy', no_intent_loss=True)
        model = IntentContrastiveModel(self.encoder, 8, 8, 8, lambda_intent=0.)
        if semantic:
            from intent_semantic_aggregation import IntentSemanticAggregation
            config.update(idbr_fusion=False, semantic_mode='two', semantic_strength=.1, semantic_rho=.5)
            self.encoder.distribution_scale=0.
            self.encoder.semantic_scale=.05
            self.encoder.semantic_aggregation=IntentSemanticAggregation(cache,self.edges,'two')
            model.eval()
            expected=model(self.x,self.edges,self.weights,self.generator(self.x[0])).detach()
        identifier = nn.Linear(8, 1)
        optimizer = torch.optim.Adam(model.parameters())
        scope = dict(torch=torch, np=np, random=random, os=os, osp=os.path,
            args=SimpleNamespace(**config), encoder=self.encoder, contrastive_model=model,
            suspicious_identifier=identifier, adv_model=model, optimizer_train=optimizer,
            optimizer_adv=optimizer, intent_generator=self.generator,
            rng_q=torch.Generator().manual_seed(0), validate_intent_checkpoint=validate_intent_checkpoint,
            data=SimpleNamespace(x=self.x, edge_index_list=self.edges,
                num_nodes=len(self.x), num_relations=2, relation_names=['r1','r2']))
        tree = ast.parse(Path('train_ig.py').read_text(encoding='utf-8-sig'))
        funcs = [n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef)
                 and n.name in ('_save_ckpt', '_load_ckpt')]
        exec(compile(ast.Module(body=funcs, type_ignores=[]), 'actual_checkpoint', 'exec'), scope)
        with tempfile.TemporaryDirectory() as directory:
            path = os.path.join(directory, 'check.pt')
            scope['_save_ckpt'](path, 41, 3.5)
            self.encoder.intent_distribution = None
            self.encoder.distribution_scale = 0.
            epoch, elapsed = scope['_load_ckpt'](path)
            self.assertEqual((epoch, elapsed), (42, 3.5))
            self.assertEqual(self.encoder.distribution_scale, 0. if semantic else .025)
            torch.testing.assert_close(cache.distributions, self.encoder.intent_distribution.distributions)
            if semantic:
                self.assertEqual(self.encoder.semantic_scale,.05)
                torch.testing.assert_close(expected,model(self.x,self.edges,self.weights,self.generator(self.x[0])),rtol=0,atol=0)


if __name__ == '__main__':
    unittest.main()
