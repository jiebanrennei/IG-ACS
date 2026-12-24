import ast
import copy
import unittest
import json
import tempfile
from pathlib import Path
from types import SimpleNamespace
import torch
from torch import nn
from torch.nn import functional as F
from ig_model import QueryIntentGenerator, IntentGuidedAdversarialModel, IntentContrastiveModel
from intent_prototypes import build_query_intent, validate_intent_checkpoint
from multi_relation_fusion import MultiRelationEncoder
from minmax_roles import adversary_parameters


class IntentPrototypeTests(unittest.TestCase):
    def test_backbone_rng_base_weights_and_parameter_matched_control(self):
        models, streams = {}, {}
        for kind in ('mlp', 'prototype', 'residual_mlp'):
            torch.manual_seed(31)
            models[kind] = build_query_intent(6, 8, kind)
            streams[kind] = torch.randn(20)
        for kind in ('prototype', 'residual_mlp'):
            self.assertTrue(torch.equal(streams['mlp'], streams[kind]))
            for key, value in models['mlp'].state_dict().items():
                self.assertTrue(torch.equal(value, models[kind].state_dict()[key]))
        count = lambda model: sum(p.numel() for p in model.parameters())
        self.assertEqual(count(models['prototype']), count(models['residual_mlp']))

    def test_probabilities_shapes_zero_features_and_exact_bypass(self):
        g = build_query_intent(6, 8, 'prototype')
        for x in (torch.zeros(6), torch.randn(11, 6)):
            base, residual, p = g.components(x)
            torch.testing.assert_close(p.sum(-1), torch.ones_like(p.sum(-1)))
            self.assertTrue(torch.isfinite(g(x)).all())
            self.assertTrue((residual.norm(dim=-1) <= 1.00001).all())
            torch.testing.assert_close(g(x).norm(dim=-1), torch.ones_like(p.sum(-1)))
        g.strength = 0.
        x = torch.randn(3, 6)
        self.assertTrue(torch.equal(g(x), QueryIntentGenerator.forward(g, x)))

    def test_diagnostics_do_not_change_rng_or_parameters(self):
        g = build_query_intent(6, 8, 'prototype')
        x = torch.randn(20, 6)
        state = torch.get_rng_state().clone()
        before = copy.deepcopy(g.state_dict())
        d = g.diagnostics(x)
        self.assertTrue(torch.equal(state, torch.get_rng_state()))
        for key in before:
            self.assertTrue(torch.equal(before[key], g.state_dict()[key]))
        self.assertGreaterEqual(d['assignment_information'], 0.)
        self.assertEqual(len(d['mean_probabilities']), 8)

    def test_config_roundtrip_and_legacy_compatibility(self):
        validate_intent_checkpoint({}, dict(intent_variant='mlp'))
        for kind in ('mlp', 'prototype', 'residual_mlp'):
            cfg = dict(intent_variant=kind, intent_prototypes=8,
                       intent_temperature=.2, intent_residual_strength=.1)
            validate_intent_checkpoint(cfg, cfg)
            g = build_query_intent(6, 8, kind)
            restored = build_query_intent(6, 8, kind)
            restored.load_state_dict(g.state_dict(), strict=True)
            x = torch.randn(6)
            self.assertTrue(torch.equal(g(x), restored(x)))
        with self.assertRaises(ValueError):
            validate_intent_checkpoint({}, dict(intent_variant='prototype'))
        with self.assertRaises(ValueError):
            validate_intent_checkpoint(dict(intent_variant='prototype'),
                dict(intent_variant='prototype', intent_residual_strength=.3))

    def test_prediction_and_manifest_outputs(self):
        from eval import community_search_greedy_dynamic
        from intent_experiment import save_manifest
        x = torch.tensor([[1., 0.], [.9, .1], [.1, .9]])
        ei = torch.tensor([[0, 1, 1, 2], [1, 0, 2, 1]])
        data = SimpleNamespace(x=x, y=torch.tensor([0, 0, 1]), edge_index=ei)
        with tempfile.TemporaryDirectory() as directory:
            out = str(Path(directory) / 'predictions.json')
            community_search_greedy_dynamic(lambda features, *unused: features,
                lambda row: row, data, None, queries=[0], w_list=[.3],
                mask_info={'edges_deleted':[(0, 1)]}, predictions_output=out)
            saved = json.loads(Path(out).read_text(encoding='utf-8'))
            self.assertEqual(saved['predictions'][0]['query'], 0)
            self.assertNotIn(0, saved['predictions'][0]['nodes'])
            self.assertIn('arr', saved['predictions'][0]['metrics'])
            query = Path(directory) / 'query.txt'
            query.write_text('0\n', encoding='utf-8')
            manifest = str(Path(directory) / 'manifest.json')
            save_manifest(manifest, dict(query_file=str(query)), 'unused.pt',
                          build_query_intent(2, 8), ['pap', 'psp'])
            record = json.loads(Path(manifest).read_text(encoding='utf-8'))
            self.assertIn(str(query.resolve()), record['files'])

    def test_actual_two_phase_views_keep_prototypes_main_only(self):
        self._check_two_phase('prototype', 'legacy')

    def test_actual_two_phase_views_with_geometry_replacement(self):
        self._check_two_phase('mlp', 'attribute_geometry')

    def test_actual_two_phase_views_with_attribute_ranking(self):
        self._check_two_phase('mlp', 'attribute_geometry', ranking=True)

    def test_actual_two_phase_views_with_fixed_idbr(self):
        self._check_two_phase('mlp', 'legacy', idbr=True)

    def test_actual_two_phase_views_with_semantic_aggregation(self):
        self._check_two_phase('mlp', 'legacy', semantic=True)

    def _check_two_phase(self, variant, training, ranking=False, idbr=False, semantic=False):
        torch.manual_seed(7)
        x = torch.randn(7, 6)
        upper = torch.tensor([[0,0,1,2,3,4,5], [1,2,2,3,4,5,6]])
        ei = torch.cat((upper, upper.flip(0)), 1)
        data = SimpleNamespace(x=x, edge_index_list=[ei, ei], num_relations=2)
        encoder = MultiRelationEncoder(6, 8, nn.PReLU(), 8, 2,
            num_layers=2, heads=2, icra_heads=2, icra_dim=8)
        model = IntentContrastiveModel(encoder, 8, 8, 8,
            lambda_intent=0. if training == 'attribute_geometry' else .3)
        adv = IntentGuidedAdversarialModel(encoder, 8, 8, 4,
            num_relations=2, num_cand_per_node=1)
        g = build_query_intent(6, 8, variant, training=training)
        if idbr or semantic:
            from idbr_distribution import build_cache
            model.lambda_intent = 0.
            encoder.intent_distribution = build_cache(encoder, g, x, data.edge_index_list,
                [torch.ones(ei.size(1))]*2, ['r1','r2'], 2, 3, 5, 40)
            encoder.distribution_scale = .5 if idbr else 0.
            encoder.set_distribution_query(0)
            if semantic:
                from intent_semantic_aggregation import IntentSemanticAggregation
                encoder.semantic_aggregation=IntentSemanticAggregation(encoder.intent_distribution, data.edge_index_list, 'two')
                encoder.semantic_scale=.1
        attack = adversary_parameters(adv, strict=False)
        self.assertFalse({id(p) for p in g.parameters()} & {id(p) for p in attack})
        opt_adv = torch.optim.Adam(attack, lr=.001)
        opt_main = torch.optim.Adam(list(model.parameters()) + list(g.parameters()), lr=.001)
        tree = ast.parse(Path('train_ig.py').read_text(encoding='utf-8-sig'))
        funcs = [n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef)
                 and n.name in ('generate_ar_edge_weight', 'build_reconstruction_edges', '_build_views_multi')]
        scope = dict(torch=torch, F=F, data=data, args=SimpleNamespace(adv_temp=1., bias=.0001),
                     ones_list=[torch.ones(ei.size(1))]*2, effective_lambda_cand_bce=0.)
        exec(compile(ast.Module(body=funcs, type_ignores=[]), 'actual_views', 'exec'), scope)
        build = scope['_build_views_multi']
        watched = g.prototypes if variant == 'prototype' else g.mlp[0].weight
        before = watched.detach().clone()
        adv.train(); adv.zero_grad(); model.eval()
        intent = g(x[0]).detach()
        za, zr, reg, fu, fl, _ = build(adv, model, intent)
        loss, _ = model.total_loss(za, zr, intent, reg, edge_fea_adv=fu, edge_fea_rec=fl)
        (-loss).backward(); opt_adv.step()
        self.assertTrue(torch.equal(before, watched))
        self.assertTrue(all(p.grad is None for p in g.parameters()))
        model.train(); opt_main.zero_grad(); adv.eval()
        intent = g(x[0])
        za, zr, reg, fu, fl, _ = build(adv, model, intent)
        loss, _ = model.total_loss(za, zr, intent, reg, edge_fea_adv=fu, edge_fea_rec=fl)
        if ranking:
            from query_attribute_ranking import query_attribute_ranking_loss
            rank_loss,_=query_attribute_ranking_loss(za,zr,x,0,budget=6)
            loss=loss+.1*rank_loss
        loss.backward()
        if training == 'attribute_geometry':
            from intent_geometry import attribute_geometry_loss
            auxiliary, _ = attribute_geometry_loss(g,x,7,seed=99)
            auxiliary.backward()
        self.assertTrue(torch.isfinite(watched.grad).all())
        self.assertGreater(float(watched.grad.norm()), 0.)
        opt_main.step()
        self.assertFalse(torch.equal(before, watched))


if __name__ == '__main__':
    unittest.main()
