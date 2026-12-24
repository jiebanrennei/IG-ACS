import unittest
import torch
from types import SimpleNamespace
from intent_semantic_aggregation import build_multihop, leave_self_out, IntentSemanticAggregation
from multi_relation_fusion import MultiRelationEncoder
from ig_model import IntentGuidedAdversarialModel


class SemanticTests(unittest.TestCase):
    def test_hand_computed_hops_isolated_and_return_walk(self):
        edges = torch.tensor([[0,1,1,2], [1,0,2,1]])
        d = torch.tensor([[1.,0.],[0.,1.],[1.,0.],[.5,.5]])
        p1,p2,valid,cov = build_multihop(d,[edges])
        torch.testing.assert_close(p1[0],torch.tensor([[0.,1.],[1.,0.],[0.,1.],[0.,0.]]))
        torch.testing.assert_close(p2[0],torch.tensor([[1.,0.],[0.,1.],[1.,0.],[0.,0.]]))
        self.assertEqual(valid.tolist(),[[True,True,True,False]])
        torch.testing.assert_close(cov,torch.tensor([[1.,1.,1.,0.]]))

    def test_explicit_operator_and_cross_node_gradients(self):
        p=torch.tensor([[.9,.1],[.2,.8],[.6,.4]],dtype=torch.double)
        h=torch.randn(3,4,dtype=torch.double,requires_grad=True)
        valid=torch.ones(3,dtype=torch.bool)
        result,ok=leave_self_out(h,p,valid)
        a=(p/p.sum(0))@p.t()
        a.fill_diagonal_(0)
        a=a/a.sum(1,keepdim=True)
        torch.testing.assert_close(result,a@h)
        grad=torch.autograd.grad(result[0].sum(),h)[0]
        torch.testing.assert_close(grad[0],torch.zeros(4,dtype=torch.double),atol=1e-12,rtol=0)
        self.assertGreater(float(grad[2].abs().sum()),0.)
        self.assertTrue(ok.all())
        isolated,_=leave_self_out(h,torch.eye(3,dtype=torch.double),valid)
        torch.testing.assert_close(isolated,torch.zeros_like(h))

    def test_real_encoder_raw_boundary_zero_budget_and_reload(self):
        torch.manual_seed(6)
        x=torch.randn(5,6)
        e=torch.tensor([[0,1,1,2,2,3],[1,0,2,1,3,2]])
        edges=[e,e.flip(0)]
        weights=[torch.ones(e.shape[1])]*2
        encoder=MultiRelationEncoder(6,8,torch.nn.PReLU(),8,2,heads=2,icra_heads=2,icra_dim=8).eval()
        intent=torch.randn(8)
        raw,base,_=encoder.encode_per_relation(x,edges,weights,intent)
        cache=SimpleNamespace(assignments=torch.softmax(torch.randn(5,3),dim=-1))
        for mode in ('self','one','two'):
            agg=IntentSemanticAggregation(cache,edges,mode)
            encoder.semantic_aggregation=agg
            encoder.semantic_scale=0.
            torch.testing.assert_close(base,encoder(x,edges,weights,intent),rtol=0,atol=0)
            encoder.semantic_scale=.1
            after,new,_=encoder.encode_per_relation(x,edges,weights,intent)
            for a,b in zip(raw,after): torch.testing.assert_close(a,b,rtol=0,atol=0)
            self.assertGreater(float((new-base).abs().max()),1e-6)
            for h,out in zip(raw,agg.apply(raw,.1)):
                self.assertTrue(((out-h).norm(dim=-1)<=.100001*h.norm(dim=-1)+1e-7).all())
                torch.testing.assert_close(h[4],out[4])
            encoder.semantic_aggregation=IntentSemanticAggregation(cache,edges,mode)
            torch.testing.assert_close(new,encoder(x,edges,weights,intent),rtol=0,atol=0)
        adv=IntentGuidedAdversarialModel(encoder,8,8,4,num_relations=2,num_cand_per_node=1).eval()
        # Edges must not call the enhanced fusion pathway at all.
        from unittest.mock import patch
        with patch.object(encoder,'encode_per_relation',side_effect=AssertionError('edge path used semantic fusion')):
            infos=adv.forward_multi(x,edges,weights,intent)
            adv.refresh_candidate_edges_multi(x,edges,weights,intent)
        self.assertEqual(len(infos),2)

if __name__=='__main__': unittest.main()
