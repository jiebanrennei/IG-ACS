import unittest
import numpy as np
import torch
from relation_attention import RelationScoreAttention, calibrated_scores, drop_undirected_pairs, fit_head
from relation_scoring import calibrated_relation_scores


class RelationAttentionTests(unittest.TestCase):
    def test_calibration_matches_reference_and_masks_flat(self):
        a=np.array([[1.,.2,.3,.5],[1.,.4,.2,.1],[1.,.5,.5,.5]])
        z,active=calibrated_scores(a,0)
        self.assertEqual(active.tolist(),[True,True,False])
        np.testing.assert_allclose(z.sum(0)/active.sum(),calibrated_relation_scores(a,0),rtol=1e-6)
        b=a.copy();b[0]=b[0]*2+7
        np.testing.assert_allclose(calibrated_scores(b,0)[0],z,atol=1e-6)

    def test_attention_gradients_masks_and_query_dependence(self):
        torch.manual_seed(7)
        h=RelationScoreAttention(3,5,4,6)
        x=torch.randn(2,5);z=torch.randn(2,3,4);iq=torch.randn(2,6)
        active=torch.tensor([[True,True,False],[True,True,False]])
        a=h(x,z,iq,active)
        torch.testing.assert_close(a,torch.tensor([[.5,.5,0.],[.5,.5,0.]]))
        opt=torch.optim.Adam(h.parameters(),lr=.05)
        for _ in range(5):
            opt.zero_grad();a=h(x,z,iq,active)
            loss=-a[0,0].log()-a[1,1].log();loss.backward();opt.step()
        a=h(x,z,iq,active)
        self.assertFalse(torch.allclose(a[0],a[1]))
        self.assertTrue(torch.isfinite(h(x,z,iq,torch.zeros_like(active))).all())
        restored=RelationScoreAttention(3,5,4,6);restored.load_state_dict(h.state_dict())
        torch.testing.assert_close(restored(x,z,iq,active),a)
        static=RelationScoreAttention(3,5,4,6,mode='static')
        b=static(x,z,iq,active)
        torch.testing.assert_close(b[0],b[1])

    def test_pair_dropout_preserves_symmetry_and_seed(self):
        p=torch.tensor([[0,0,1,2],[1,2,2,3]])
        ei=torch.cat([p,p.flip(0)],1)
        a=drop_undirected_pairs([ei],.5,np.random.RandomState(2))[0]
        b=drop_undirected_pairs([ei],.5,np.random.RandomState(2))[0]
        torch.testing.assert_close(a,b)
        edges=set(map(tuple,a.t().tolist()))
        self.assertEqual(edges,{(v,u) for u,v in edges})
        torch.testing.assert_close(drop_undirected_pairs([ei],0,np.random.RandomState(2))[0],ei)

if __name__=='__main__':unittest.main()
