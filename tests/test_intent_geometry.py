import unittest
from unittest.mock import patch
import torch
from intent_prototypes import build_query_intent, validate_intent_checkpoint
from intent_geometry import attribute_geometry_loss, intent_geometry_diagnostics
from ig_model import IntentContrastiveModel


class GeometryTests(unittest.TestCase):
    def test_normalization_ablation_matches_geometry_forward(self):
        torch.manual_seed(3)
        scaled = build_query_intent(12, 8, training='normalized_input')
        geometry = build_query_intent(12, 8, training='attribute_geometry')
        geometry.load_state_dict(scaled.state_dict())
        x = torch.rand(6, 12)
        torch.testing.assert_close(scaled(x), geometry(x))
        with self.assertRaises(ValueError):
            validate_intent_checkpoint(dict(intent_training='normalized_input'),
                dict(intent_training='normalized_input', no_intent_loss=True))

    def test_scale_invariance_and_rng_isolation(self):
        torch.manual_seed(1)
        old = build_query_intent(12, 8)
        old_rng = torch.get_rng_state()
        torch.manual_seed(1)
        new = build_query_intent(12, 8, training='attribute_geometry')
        self.assertTrue(torch.equal(old_rng, torch.get_rng_state()))
        for k,v in old.state_dict().items():
            self.assertTrue(torch.equal(v,new.state_dict()[k]))
        x = torch.rand(6,12)
        torch.testing.assert_close(new(x),new(x*torch.arange(1,7).float()[:,None]))
        self.assertTrue(torch.isfinite(new(torch.zeros(12))).all())

    def test_loss_optimizes_and_no_input_gradient_or_rng_change(self):
        torch.manual_seed(12)
        x = torch.rand(32,40)
        x[x < .8] = 0
        x.requires_grad_(True)
        g = build_query_intent(40,16,training='attribute_geometry')
        opt = torch.optim.Adam(g.parameters(),lr=.005)
        before,_ = attribute_geometry_loss(g,x,32,seed=7)
        initial = float(before.detach())
        state = torch.get_rng_state().clone()
        for _ in range(40):
            opt.zero_grad()
            loss,_ = attribute_geometry_loss(g,x,32,seed=7)
            loss.backward()
            opt.step()
        self.assertLess(float(loss),initial*.7)
        self.assertIsNone(x.grad)
        self.assertTrue(torch.equal(state,torch.get_rng_state()))
        self.assertLess(intent_geometry_diagnostics(g,x)['intent_cosine'],.95)
        none,stats=attribute_geometry_loss(g,torch.zeros(3,40))
        self.assertIsNone(none)

    def test_old_checkpoints_cannot_silently_use_new_normalization(self):
        with self.assertRaises(ValueError):
            validate_intent_checkpoint({},dict(intent_training='attribute_geometry'))
        validate_intent_checkpoint({},dict(intent_training='legacy'))

    def test_zero_weight_skips_global_intent_computation(self):
        model=IntentContrastiveModel(torch.nn.Identity(),8,8,8,lambda_intent=0.)
        za=torch.randn(6,8,requires_grad=True)
        zr=torch.randn(6,8,requires_grad=True)
        with patch.object(model,'intent_consistency_loss',side_effect=AssertionError('must not run')):
            loss,stats=model.total_loss(za,zr,torch.randn(8),torch.tensor(0.))
            loss.backward()
        self.assertEqual(stats['intent'],0.)


if __name__=='__main__':
    unittest.main()
