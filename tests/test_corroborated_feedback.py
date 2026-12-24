import tempfile
import unittest
from pathlib import Path
import numpy as np
import scipy.sparse as sp
import torch
from evidence_feedback import corroborated_conflict, QueryEvidenceFeedback
from pathsim_evidence import ObservedPathEvidence


class CorroboratedTests(unittest.TestCase):
    def setUp(self):
        self.attr = torch.tensor([1., .9, .8, .7, .6, .5])
        self.model = torch.tensor([1., .1, .9, .5, .4, .3])
        self.path = torch.tensor([[0.,0.,0.], [.9,.9,1.],
            [0.,0.,1.], [.9,0.,1.], [.9,.9,1.], [.9,.9,1.]])

    def test_missing_support_is_not_negative_evidence(self):
        conflict, support, model, eligible = corroborated_conflict(
            self.attr,self.model,self.path,0)
        self.assertGreater(float(conflict[1]),0)
        self.assertEqual(torch.nonzero(conflict).flatten().tolist(),[1])
        self.assertFalse(bool(eligible[2]))  # strong model, absent structure
        self.assertFalse(bool(eligible[3]))  # direct support without seed support
        self.assertFalse(bool(eligible[4]))  # weak attribute support
        self.assertEqual(float(conflict[0]),0)

    def test_missing_relation_does_not_dilute_other_support(self):
        a = corroborated_conflict(self.attr,self.model,self.path,0)[0]
        doubled = torch.cat([self.path,torch.zeros_like(self.path)],dim=1)
        b = corroborated_conflict(self.attr,self.model,doubled,0)[0]
        torch.testing.assert_close(a,b)

    def test_abstains_when_tied_or_unavailable(self):
        conflict = corroborated_conflict(torch.ones(6),self.model,self.path,0)[0]
        self.assertEqual(float(conflict.sum()),0)
        conflict = corroborated_conflict(self.attr,self.model,torch.zeros_like(self.path),0)[0]
        self.assertEqual(float(conflict.sum()),0)

    def test_margin_removes_small_disagreement(self):
        low = corroborated_conflict(self.attr,self.model,self.path,0,margin=0)[0]
        high = corroborated_conflict(self.attr,self.model,self.path,0,margin=.8)[0]
        self.assertGreater(float(low.sum()),0)
        self.assertEqual(float(high.sum()),0)

    def test_real_provider_training_and_legacy_parameters(self):
        with tempfile.TemporaryDirectory() as root:
            torch.manual_seed(23)
            n=40
            b=np.random.RandomState(3).randint(0,2,(n,12)).astype(float)
            sp.save_npz(Path(root)/'r.npz',sp.csr_matrix(b@b.T))
            provider=ObservedPathEvidence(root,['r'],n,seeds=4)
            x=torch.randn(n,6)
            zs=[torch.randn(n,8),torch.randn(n,8)]
            fused=torch.randn(n,8,requires_grad=True)
            intent=torch.randn(4,requires_grad=True)
            torch.manual_seed(5)
            old=QueryEvidenceFeedback(6,8,4,path_provider=provider)
            torch.manual_seed(5)
            new=QueryEvidenceFeedback(6,8,4,path_provider=provider,policy='corroborated',
                                      min_support=.4,margin=0)
            for key,value in old.state_dict().items():
                self.assertTrue(torch.equal(value,new.state_dict()[key]))
            result=new(x,zs,fused,intent,0)
            self.assertGreater(new.last_stats['selected'],0)
            self.assertLessEqual(new.last_stats['selected'],8)
            self.assertEqual(new.last_stats['high_model_low_evidence'],0)
            result.square().mean().backward()
            self.assertGreater(float(new.gate.weight.grad.abs().sum()),0)
            self.assertTrue(torch.isfinite(intent.grad).all())
            self.assertTrue(torch.all((result-fused).norm(dim=-1)<=.2*fused.norm(dim=-1)+1e-6))
            self.assertTrue(torch.equal(result[0],fused[0]))


if __name__ == '__main__':
    unittest.main()
