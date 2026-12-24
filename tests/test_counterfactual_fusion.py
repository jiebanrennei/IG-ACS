import unittest
import numpy as np
import scipy.sparse as sp
import torch
from counterfactual_fusion import edit_relation, evidence_features, CandidateCorrection, margin_consistency


class CounterfactualTests(unittest.TestCase):
    def test_interventions_exact_and_deterministic(self):
        a=sp.csr_matrix(np.eye(8,dtype=np.int64))
        for kind in ('delete','insert'):
            b,edits=edit_relation(a,.25,kind,31)
            again,other=edit_relation(a,.25,kind,31)
            self.assertEqual((b!=again).nnz,0)
            np.testing.assert_array_equal(edits,other)
            self.assertEqual(len(edits),2)
            self.assertEqual(b.nnz,6 if kind=='delete' else 10)
            self.assertEqual(a.nnz,8)
            if kind=='insert': self.assertEqual(a[edits[:,0],edits[:,1]].sum(),0)
            else: self.assertEqual(a[edits[:,0],edits[:,1]].sum(),2)

    def test_prior_parity_mask_and_gradient(self):
        torch.manual_seed(4)
        scores=torch.randn(7,3,12); degree=torch.ones_like(scores)*4
        features=evidence_features(scores,torch.rand(12),degree)
        prior=torch.tensor([.7,-.2,.1]); target={'positive':[1,3],'negative':[2,4,6]}
        expected=((.8*prior.softmax(0)+.2/3)[None,:,None]*scores).sum(1)
        for mode in ('A','A_plus','B','C','D'):
            torch.manual_seed(0); head=CandidateCorrection(prior,mode)
            result,w,delta=head(scores,features)
            torch.testing.assert_close(result,expected)
            torch.testing.assert_close(w.sum(1),torch.ones(7,12))
            if mode in ('B','C','D'):
                optimizer=torch.optim.Adam(head.parameters(),lr=.01)
                (result[:,1]-result[:,2]).square().mean().backward()
                self.assertGreater(head.readout.weight.grad.abs().sum().item(),0)
                optimizer.step(); optimizer.zero_grad()
                changed=head(scores,features)[0]; changed.square().mean().backward()
                self.assertGreater(head.body[0].weight.grad.abs().sum().item(),0)
                altered=features.clone(); altered[...,6:]+=4
                other=head(scores,altered)[0]
                if mode=='B': torch.testing.assert_close(changed,other,rtol=0,atol=0)
                else: self.assertGreater((changed-other).abs().max().item(),1e-6)
                self.assertIsNone(head.prior.grad)
        identical=scores[0].mean(0).repeat(7,1).requires_grad_()
        self.assertLess(margin_consistency(identical,target).item(),1e-12)
        altered=identical.detach().clone(); altered[1,1]+=1; altered.requires_grad_()
        loss=margin_consistency(altered,target); self.assertGreater(loss.item(),0)
        loss.backward(); self.assertGreater(altered.grad.abs().sum().item(),0)

    def test_views_equivariant_and_missing_finite(self):
        scores=torch.randn(7,3,10); degrees=torch.zeros_like(scores); attr=torch.rand(10)
        f=evidence_features(scores,attr,degrees)
        order=torch.tensor([3,0,1,6,5,2,4])
        torch.testing.assert_close(evidence_features(scores[order],attr,degrees[order]),f[order])
        self.assertTrue(torch.isfinite(f).all())
        self.assertTrue((f[...,5]==1).all())


if __name__=='__main__': unittest.main()
