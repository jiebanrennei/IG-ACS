import io
import inspect
import copy
import unittest
import torch
from torch import nn
from evidence_feedback import QueryEvidenceFeedback
from multi_relation_fusion import MultiRelationEncoder


class FeedbackTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(12)
        self.x = torch.randn(12, 6)
        self.zs = [torch.randn(12, 8), torch.randn(12, 8)]
        self.fused = torch.randn(12, 8, requires_grad=True)
        self.intent = torch.randn(4, requires_grad=True)
        self.module = QueryEvidenceFeedback(6, 8, 4, .25, .2)

    def test_bypass_and_budget(self):
        self.assertTrue(torch.equal(self.module(self.x, self.zs, self.fused, self.intent), self.fused))
        self.assertTrue(torch.equal(self.module(self.x, self.zs, self.fused, self.intent, 0, 0), self.fused))
        result = self.module(self.x, self.zs, self.fused, self.intent, 0)
        changed = (result != self.fused).any(-1)
        self.assertLessEqual(int(changed.sum()), 3)
        self.assertFalse(bool(changed[0]))
        self.assertTrue(torch.all((result-self.fused).norm(dim=-1) <= .2*self.fused.norm(dim=-1)+1e-6))

    def test_gradients(self):
        self.module(self.x, self.zs, self.fused, self.intent, 2).square().mean().backward()
        for name, p in self.module.named_parameters():
            self.assertIsNotNone(p.grad, name)
            self.assertTrue(torch.isfinite(p.grad).all(), name)
        self.assertGreater(float(self.module.gate.weight.grad.abs().sum()), 0)
        self.assertGreater(float(self.intent.grad.abs().sum()), 0)

    def test_encoder_training_and_save(self):
        edges = torch.tensor([[0,1,1,2,2,3,3,0],[1,0,2,1,3,2,0,3]])
        model = MultiRelationEncoder(6,8,nn.PReLU(),4,2,heads=2,icra_heads=2,icra_dim=8, evidence_feedback=True)
        model.set_feedback_query(1)
        opt = torch.optim.Adam(model.parameters(), lr=.01)
        before = model.feedback.gate.weight.detach().clone()
        output = model(self.x, [edges,edges.flip(0)], None, self.intent)
        output.square().mean().backward()
        opt.step()
        self.assertFalse(torch.equal(before,model.feedback.gate.weight))
        model.eval()
        expected = model(self.x,[edges,edges],None,self.intent).detach()
        buffer = io.BytesIO()
        torch.save(model.state_dict(),buffer); buffer.seek(0)
        kwargs = {'weights_only':False} if 'weights_only' in inspect.signature(torch.load).parameters else {}
        model.load_state_dict(torch.load(buffer,**kwargs))
        torch.testing.assert_close(model(self.x,[edges,edges],None,self.intent),expected)

    def test_invalid_config(self):
        with self.assertRaises(ValueError):
            QueryEvidenceFeedback(6,8,4,0,.2)

    def test_optional_feedback_preserves_backbone_initialization(self):
        def build(enabled):
            torch.manual_seed(123)
            encoder = MultiRelationEncoder(6,8,nn.PReLU(),4,2,heads=2,
                icra_heads=2,icra_dim=8,evidence_feedback=enabled)
            downstream = nn.Linear(8,4)
            return encoder, downstream, torch.get_rng_state().clone()
        base, base_head, base_rng = build(False)
        feedback, feedback_head, feedback_rng = build(True)
        for name, value in base.state_dict().items():
            self.assertTrue(torch.equal(value,feedback.state_dict()[name]), name)
        for name, value in base_head.state_dict().items():
            self.assertTrue(torch.equal(value,feedback_head.state_dict()[name]), name)
        self.assertTrue(torch.equal(base_rng,feedback_rng))
        edges = torch.tensor([[0,1,1,2],[1,0,2,1]])
        base.eval(); feedback.eval()
        feedback.set_feedback_query(2)
        feedback.feedback_scale = 0
        torch.testing.assert_close(base(self.x,[edges,edges],None,self.intent),
                                   feedback(self.x,[edges,edges],None,self.intent),rtol=0,atol=0)

    def test_checkpoint_gradients_match_direct_forward(self):
        from hii_gnn import HierarchicalIntentInjectedGNN
        edges = torch.tensor([[0,1,1,2,2,3,3,0],[1,0,2,1,3,2,0,3]])
        for layers in (2, 3, 4):
            checkpointed = HierarchicalIntentInjectedGNN(6,8,nn.PReLU(),4, layers,heads=2)
            direct = copy.deepcopy(checkpointed).eval()
            w1 = torch.ones(8,requires_grad=True)
            w2 = w1.detach().clone().requires_grad_()
            i1 = self.intent.detach().clone().requires_grad_()
            i2 = self.intent.detach().clone().requires_grad_()
            a = checkpointed(self.x,edges,w1,i1)
            b = direct(self.x,edges,w2,i2)
            target = torch.randn_like(a)
            (a*target).sum().backward()
            (b*target).sum().backward()
            torch.testing.assert_close(a,b)
            torch.testing.assert_close(i1.grad,i2.grad)
            torch.testing.assert_close(w1.grad,w2.grad)
            for p1,p2 in zip(checkpointed.parameters(),direct.parameters()):
                torch.testing.assert_close(p1.grad,p2.grad)

    def test_two_view_contrastive_update(self):
        from ig_model import IntentContrastiveModel, QueryIntentGenerator
        edges = torch.tensor([[0,1,1,2,2,3,3,0],[1,0,2,1,3,2,0,3]])
        encoder = MultiRelationEncoder(6,8,nn.PReLU(),4,2,heads=2,icra_heads=2,icra_dim=8,evidence_feedback=True)
        model = IntentContrastiveModel(encoder,8,8,4)
        generator = QueryIntentGenerator(6,4)
        encoder.set_feedback_query(2)
        intent = generator(self.x[2])
        za = model(self.x,[edges,edges],[torch.ones(8),torch.ones(8)*.7],intent)
        zr = model(self.x,[edges,edges],[torch.ones(8)*.8,torch.ones(8)],intent)
        loss = model.contrastive_loss(za,zr)
        loss.backward()
        self.assertTrue(torch.isfinite(loss))
        self.assertGreater(float(encoder.feedback.gate.weight.grad.abs().sum()),0)
        self.assertGreater(float(generator.mlp[0].weight.grad.abs().sum()),0)


if __name__ == '__main__':
    unittest.main()
