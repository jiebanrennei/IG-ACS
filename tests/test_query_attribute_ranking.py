import unittest
import torch
from query_attribute_ranking import query_attribute_ranking_loss
from intent_prototypes import validate_intent_checkpoint


class AttributeRankingTests(unittest.TestCase):
    def test_aligned_views_zero_and_misaligned_views_have_gradient(self):
        torch.manual_seed(19)
        x=torch.rand(20,8)
        loss,stats=query_attribute_ranking_loss(x,x,x,0,budget=19)
        self.assertLess(abs(float(loss)),1e-6)
        za=torch.randn(20,8,requires_grad=True)
        zr=torch.randn(20,8,requires_grad=True)
        bad,_=query_attribute_ranking_loss(za,zr,x,0,budget=19)
        self.assertGreater(float(bad),.01)
        bad.backward()
        for z in (za,zr):
            self.assertTrue(torch.isfinite(z.grad).all())
            self.assertGreater(float(z.grad[0].norm()),0.)

    def test_deterministic_local_rng_and_detached_target(self):
        torch.manual_seed(20)
        x=torch.rand(30,8,requires_grad=True)
        za=torch.randn(30,8,requires_grad=True)
        state=torch.get_rng_state().clone()
        a,sa=query_attribute_ranking_loss(za,za,x,3,budget=12,seed=3)
        b,sb=query_attribute_ranking_loss(za,za,x,3,budget=12,seed=3)
        self.assertEqual(sa,sb)
        self.assertTrue(torch.equal(a,b))
        self.assertTrue(torch.equal(state,torch.get_rng_state()))
        a.backward()
        self.assertIsNone(x.grad)

    def test_degenerate_attributes_skip_and_old_checkpoint_rejected(self):
        x=torch.ones(8,4)
        loss,stats=query_attribute_ranking_loss(x,x,x,0)
        self.assertIsNone(loss)
        loss,stats=query_attribute_ranking_loss(x,x,torch.zeros_like(x),0)
        self.assertIsNone(loss)
        with self.assertRaises(ValueError):
            validate_intent_checkpoint({},dict(lambda_attribute_ranking=.1))


if __name__=='__main__':
    unittest.main()
