import unittest
import numpy as np
import torch

from idbr_semantic_loss import RelationSemanticTargets, _sample_pairs
from idbr_distribution import observed_matrices


class IDBRSemanticLossTests(unittest.TestCase):
    def _targets(self):
        q=torch.tensor([
            [[1.,0.],[.9,.1],[0.,1.],[.1,.9]],
            [[1.,0.],[.8,.2],[0.,1.],[.2,.8]],
        ])
        valid=torch.ones((2,4),dtype=torch.bool)
        src=torch.tensor([0,1,2,3])
        cand=torch.tensor([[1,2],[0,3],[3,0],[2,1]])
        pairs=[(src,cand),(src,cand)]
        return RelationSemanticTargets(q,valid,pairs,{'version':1,'relations':['pap','psp']},.2)

    def test_soft_targets_gradient_and_checkpoint(self):
        target=self._targets()
        h1=torch.tensor([[1.,0.],[.9,.1],[0.,1.],[.1,.9]],requires_grad=True)
        h2=torch.randn(4,2,requires_grad=True)
        loss,stats=target.loss([h1,h2])
        self.assertEqual(stats['relations'],2)
        self.assertEqual(len(stats['target_entropy']),2)
        loss.backward()
        self.assertGreater(float(h1.grad.abs().sum()),0.)
        self.assertGreater(float(h2.grad.abs().sum()),0.)
        restored=RelationSemanticTargets.restore(target.export(),['pap','psp'],.2)
        again,_=restored.loss([h1.detach(),h2.detach()])
        torch.testing.assert_close(loss.detach(),again)

    def test_pair_sampler_excludes_anchor_and_is_repeatable(self):
        e=torch.tensor([[0,1,1,2,2,3,3,0],[1,0,2,1,3,2,0,3]])
        mats=observed_matrices([e,e.flip(0)],4)
        a=_sample_pairs(mats,4,8,123)
        b=_sample_pairs(mats,4,8,123)
        for (src,cand),(src2,cand2) in zip(a,b):
            self.assertTrue(np.array_equal(src,src2))
            self.assertTrue(np.array_equal(cand,cand2))
            self.assertTrue((cand != src[:,None]).all())

    def test_relation_specific_gmm_targets_build_from_masked_graph(self):
        torch.manual_seed(7)
        n=40
        z1=torch.cat([torch.randn(20,5)*.2-1,torch.randn(20,5)*.2+1])
        z2=torch.cat([torch.randn(20,5)*.2+1,torch.randn(20,5)*.2-1])
        src=[]; dst=[]
        for group in (range(20),range(20,40)):
            nodes=list(group)
            for i,u in enumerate(nodes):
                v=nodes[(i+1)%len(nodes)]
                src += [u,v]; dst += [v,u]
        e=torch.tensor([src,dst])
        targets=RelationSemanticTargets.build([z1,z2],[e,e.flip(0)],['pap','psp'],
            clusters=2,pca_dim=3,anchors=8,candidates=8,temperature=.2,seed=19,
            x=torch.randn(n,4))
        self.assertEqual(targets.distributions.shape,(2,n,2))
        self.assertEqual(targets.valid.shape,(2,n))
        self.assertEqual(targets.metadata['clusters'],[2,2])
        loss,stats=targets.loss([z1.requires_grad_(),z2.requires_grad_()])
        loss.backward()
        self.assertTrue(torch.isfinite(loss))
        self.assertGreater(float(z1.grad.abs().sum()),0.)


if __name__=='__main__':
    unittest.main()
