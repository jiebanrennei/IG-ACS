import unittest
import numpy as np
import scipy.sparse as sp
import torch
from torch import nn
from relation_recovery import recovery_batch,recovery_loss,add_bounded_auxiliary_gradients
from multi_relation_fusion import MultiRelationEncoder
from ig_model import IntentContrastiveModel,QueryIntentGenerator


class RecoveryTests(unittest.TestCase):
    def fixture(self):
        n=20
        a=np.zeros((n,n),dtype=np.uint8)
        for i in range(n):
            for offset in (1,2):
                a[i,(i+offset)%n]=a[(i+offset)%n,i]=1
        e=torch.tensor(np.array(np.nonzero(a)),dtype=torch.long)
        # Observed edge omitted by sparsification must still be excluded.
        a[0,10]=a[10,0]=1
        return e,sp.csr_matrix(a)

    def test_targets_and_no_leak(self):
        e,a=self.fixture()
        original=e.clone()
        m,w,p,n=recovery_batch(e,torch.ones(e.size(1)),a,10,4)
        edges=set(map(tuple,m.t().tolist()))
        self.assertGreater(p.size(1),0)
        for u,v in p.t().tolist():
            self.assertNotIn((u,v),edges); self.assertNotIn((v,u),edges)
            self.assertEqual(a[u,v],1)
        for u,v in n.t().tolist():
            self.assertNotEqual(u,v); self.assertEqual(a[u,v],0)
        self.assertTrue(all((v,u) in edges for u,v in edges))
        torch.testing.assert_close(original,e)
        again=recovery_batch(e,torch.ones(e.size(1)),a,10,4)
        torch.testing.assert_close(p,again[2])

    def test_gradient_cap(self):
        p=nn.Parameter(torch.tensor([1.,2.]))
        p.square().sum().backward()
        main=p.grad.clone()
        stats=add_bounded_auxiliary_gradients(100*p.sum(),[p],1.,.1)
        self.assertLessEqual(float((p.grad-main).norm()/main.norm()),.10001)
        self.assertLessEqual(stats['gradient_ratio'],.10001)

    def test_small_graph_learning(self):
        torch.manual_seed(12)
        torch.set_num_threads(1)
        e,a=self.fixture()
        x=torch.randn(20,6)
        enc=MultiRelationEncoder(6,8,nn.PReLU(),4,2,heads=2,icra_heads=2,icra_dim=8)
        model=IntentContrastiveModel(enc,8,8,4)
        gen=QueryIntentGenerator(6,4)
        params=list(model.parameters())+list(gen.parameters())
        opt=torch.optim.Adam(params,lr=.01)
        values=[]
        for step in range(25):
            opt.zero_grad()
            # Fixed task is intentional: a learnability check, not evaluation.
            loss,stats=recovery_loss(model,gen,x,[e,e],[None,None],[a,a],0,budget=10,seed=5)
            values.append(float(loss.detach()))
            loss.backward()
            self.assertTrue(torch.isfinite(gen.mlp[0].weight.grad).all())
            opt.step()
        print('Synthetic fixed-batch recovery loss:',values[0],'->',values[-1])
        self.assertLess(values[-1],values[0]*.8)

    def test_complete_graph_skips(self):
        a=sp.csr_matrix(np.ones((10,10))-np.eye(10))
        e=torch.tensor(np.array(a.nonzero()))
        _,_,p,n=recovery_batch(e,None,a,8,4)
        self.assertEqual(p.size(1),0)
        self.assertEqual(n.size(1),0)

    def test_main_then_auxiliary_checkpoint_backward(self):
        e,a=self.fixture()
        x=torch.randn(20,6)
        enc=MultiRelationEncoder(6,8,nn.PReLU(),4,2,heads=2,icra_heads=2,icra_dim=8)
        model=IntentContrastiveModel(enc,8,8,4)
        gen=QueryIntentGenerator(6,4)
        params=list(model.parameters())+list(gen.parameters())
        out=model(x,[e,e],[None,None],gen(x[0]))
        out.square().mean().backward()
        old=[None if p.grad is None else p.grad.clone() for p in params]
        loss,_=recovery_loss(model,gen,x,[e,e],[None,None],[a,a],0,seed=9)
        stats=add_bounded_auxiliary_gradients(loss,params,.1,.1)
        self.assertLessEqual(stats['gradient_ratio'],.10001)
        self.assertTrue(any(g is not None and not torch.equal(g,p.grad) for p,g in zip(params,old)))


if __name__=='__main__':
    unittest.main()
