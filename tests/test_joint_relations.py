import unittest
import numpy as np
import scipy.sparse as sp
import torch
from joint_relation_training import JointRelationModel,make_targets,ranking_loss,joint_loss
from idbr_distribution import parameter_identity

class JointTests(unittest.TestCase):
    def test_targets_exclude_self_and_uncertain(self):
        x=np.repeat(np.eye(2),5,axis=0)
        m=sp.csr_matrix(np.ones((10,10))-np.eye(10))
        t,a=make_targets(x,[m,m],range(10),neighbors=3,seed=0)
        self.assertTrue(t)
        for q,v in t.items():
            self.assertNotIn(q,v['positive']+v['negative'])
            self.assertFalse(set(v['positive'])&set(v['negative']))
            self.assertTrue(all(np.dot(x[q],x[p])>0 for p in v['positive']))
        empty,_=make_targets(np.zeros_like(x),[m],range(10),neighbors=3)
        self.assertFalse(empty)

    def test_paired_initialization_and_joint_gradients(self):
        identities=[]
        x=torch.rand(8,5);p=torch.tensor([[0,1,2,3,4,5,6],[1,2,3,4,5,6,7]])
        edges=[torch.cat([p,p.flip(0)],1)]*2
        for mode in ['equal','static','query']:
            torch.manual_seed(9)
            m=JointRelationModel(5,2,hidden=8,intent_dim=8,layers=1,heads=2,mode=mode)
            identities.append(parameter_identity(m.encoders,m.intent))
            a=m(x,edges,0);b=m(x,edges,0)
            loss,_,branch=joint_loss(a,b,dict(positive=[1,2],negative=[6,7]),torch.arange(8))
            loss.backward()
            for encoder in m.encoders:
                self.assertGreater(sum(float(p.grad.abs().sum()) for p in encoder.parameters() if p.grad is not None),0)
            self.assertGreater(sum(float(p.grad.abs().sum()) for p in m.intent.parameters() if p.grad is not None),0)
            if m.attention is not None:
                self.assertGreater(sum(float(p.grad.abs().sum()) for p in m.attention.parameters() if p.grad is not None),0)
            self.assertTrue(torch.isfinite(branch).all())
        self.assertEqual(len(set(identities)),1)

    def test_rank_gradient_direction(self):
        s=torch.tensor([10.,0.,0.,0.],requires_grad=True)
        ranking_loss(s,dict(positive=[1],negative=[2])).backward()
        self.assertEqual(float(s.grad[0]),0)
        self.assertLess(float(s.grad[1]),0)
        self.assertGreater(float(s.grad[2]),0)
        self.assertEqual(float(s.grad[3]),0)

if __name__=='__main__':unittest.main()
