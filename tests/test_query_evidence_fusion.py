import unittest
import torch
from query_evidence_fusion import EvidenceFusion,extract_evidence,CachedFusion
from joint_relation_training import JointRelationModel,ranking_loss

class EvidenceTests(unittest.TestCase):
    def test_equal_initialization_floor_and_query_dependence(self):
        torch.manual_seed(4)
        a=torch.randn(2,5);q=torch.randn(2,3,8);i=torch.randn(2,6);e=torch.randn(2,3,6)
        for mode in ['static','query']:
            head=EvidenceFusion(3,5,8,6,mode,.2)
            torch.testing.assert_close(head(a,q,i,e),torch.full((2,3),1/3))
            opt=torch.optim.Adam(head.parameters(),lr=.03)
            for _ in range(20):
                opt.zero_grad();w=head(a,q,i,e)
                loss=-w[0,0]-w[1,1];loss.backward();opt.step()
            w=head(a,q,i,e)
            self.assertTrue((w>=.2/3).all())
            torch.testing.assert_close(w.sum(1),torch.ones(2))
            if mode=='static':torch.testing.assert_close(w[0],w[1])
            else:self.assertGreater(float((w[0]-w[1]).abs().sum()),.1)

    def test_cache_control_and_frozen_gradient(self):
        torch.manual_seed(3)
        model=JointRelationModel(5,2,hidden=8,intent_dim=6,layers=1,heads=2,mode='equal')
        model.eval();x=torch.rand(8,5)
        p=torch.tensor([[0,1,2,3,4,5,6],[1,2,3,4,5,6,7]])
        edges=[torch.cat([p,p.flip(0)],1)]*2
        item=extract_evidence(model,x,edges,0)
        self.assertTrue(all(not v.requires_grad for v in item.values()))
        wrapped=CachedFusion({0:item},None,'equal','cpu')
        torch.testing.assert_close(wrapped(None,None,0)[0],model(x,edges,0)[0])
        head=EvidenceFusion(2,5,8,6)
        loss=ranking_loss(CachedFusion({0:item},head,'query','cpu')(None,None,0)[0],
                          dict(positive=[1,2],negative=[6,7]))
        loss.backward()
        self.assertTrue(all(p.grad is None for p in model.parameters()))
        self.assertTrue(any(p.grad is not None and p.grad.abs().sum()>0 for p in head.parameters()))

if __name__=='__main__':unittest.main()
