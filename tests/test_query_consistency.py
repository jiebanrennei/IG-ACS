import unittest
import torch
from torch import nn
from query_consistency import mask_relation, sample_candidates, ranking_kl, query_consistency_loss
from multi_relation_fusion import MultiRelationEncoder
from ig_model import IntentContrastiveModel, QueryIntentGenerator


class ConsistencyTests(unittest.TestCase):
    def test_pair_mask(self):
        e = torch.tensor([[0,1,1,2,2,3,0,0],[1,0,2,1,3,2,0,1]])
        w = torch.arange(8).float()
        a,b = mask_relation(e,w,4,.5,torch.Generator().manual_seed(9))
        pairs = set(map(tuple,a.t().tolist()))
        self.assertTrue(all((v,u) in pairs for u,v in pairs))
        self.assertIn((0,0),pairs)
        self.assertEqual(a.size(1),len(b))
        torch.testing.assert_close(a,e[:,b.long()])
        c,d = mask_relation(e,w,4,.5,torch.Generator().manual_seed(9))
        torch.testing.assert_close(a,c)
        torch.testing.assert_close(b,d)
        self.assertEqual(e.size(1),8)

    def test_sampling_and_kl(self):
        scores = torch.arange(20).float()
        ids = sample_candidates(scores,19,8,torch.Generator().manual_seed(1))
        self.assertEqual(len(ids.unique()),8)
        self.assertNotIn(19,ids.tolist())
        self.assertTrue({15,16,17,18}.issubset(set(ids.tolist())))
        teacher = torch.tensor([.1,.4,.8],requires_grad=True)
        student = torch.tensor([.7,.3,.1],requires_grad=True)
        loss = ranking_kl(student,teacher,.2)
        loss.backward()
        self.assertIsNone(teacher.grad)
        self.assertGreater(float(student.grad.abs().sum()),0)
        self.assertAlmostEqual(float(ranking_kl(teacher,teacher,.2)),0,places=6)

    def test_training_integration_and_restore(self):
        torch.manual_seed(7)
        x = torch.randn(8,6)
        e = torch.tensor([[0,1,1,2,2,3,3,4,4,5,5,6,6,7],[1,0,2,1,3,2,4,3,5,4,6,5,7,6]])
        encoder = MultiRelationEncoder(6,8,nn.PReLU(),4,2,heads=2,icra_heads=2,icra_dim=8,evidence_feedback=True)
        model = IntentContrastiveModel(encoder,8,8,4)
        gen = QueryIntentGenerator(6,4)
        encoder.set_feedback_query(5)
        weights = [torch.ones(e.size(1)),torch.ones(e.size(1))]
        original = e.clone()
        loss,stats = query_consistency_loss(model,gen,x,[e,e],weights,2,rate=.5,budget=6)
        self.assertTrue(model.training and gen.training)
        self.assertEqual(encoder.feedback_query,5)
        torch.testing.assert_close(e,original)
        self.assertGreater(stats['removed_directed'],0)
        loss.backward()
        for p in list(model.parameters())+list(gen.parameters()):
            if p.grad is not None:
                self.assertTrue(torch.isfinite(p.grad).all())
        self.assertGreater(float(gen.mlp[0].weight.grad.abs().sum()),0)
        self.assertGreater(float(encoder.feedback.gate.weight.grad.abs().sum()),0)
        zero,_ = query_consistency_loss(model,gen,x,[e,e],weights,2,rate=0,budget=6)
        self.assertAlmostEqual(float(zero),0,places=6)


if __name__ == '__main__':
    unittest.main()
