import copy
import unittest
import numpy as np
import torch
from torch.nn import functional as F
from query_prototype_distribution import (QueryPrototypeDistribution,observed_neighborhoods,
    multi_positive_match_loss,js_divergence,distribution_guided_search,distribution_guided_search_many)
from joint_relation_training import JointRelationModel
from learned_dual_view import LearnedDualView,attribute_proposals,make_dual_optimizers,training_step
from eval import _query_connected


class PrototypeDistributionTests(unittest.TestCase):
    def test_shared_search_matches_independent_search(self):
        rng=np.random.RandomState(73)
        for n in (1,8,31,70):
            for trial in range(12):
                adj=[set() for _ in range(n)]
                for i in range(n):
                    for j in range(i+1,n):
                        if rng.rand()<.25:adj[i].add(j);adj[j].add(i)
                scores=rng.normal(size=n) if trial%2 else rng.randint(-2,3,size=n).astype(float)
                if trial==0:scores[:]=0
                q=trial%n
                together=distribution_guided_search_many(q,scores,adj)
                for w,comm in together.items():
                    self.assertEqual(comm,distribution_guided_search(q,scores,adj,w))

    def fixture(self):
        torch.manual_seed(91)
        x=torch.randn(10,5)
        backbone=JointRelationModel(5,2,hidden=8,intent_dim=8,layers=2,heads=2,mode='equal')
        model=LearnedDualView(backbone,torch.zeros(2),delete_fraction=.3,add_fraction=.2,
            edge_head='directional',search_mode='prototype',observed_rank_weight=.1)
        upper=[torch.tensor([[0,1,2,3,4,5,6,7,8],[1,2,3,4,5,6,7,8,9]]) for _ in range(2)]
        full=[np.arange(9)*10+np.arange(1,10) for _ in range(2)]
        d=np.eye(3,dtype=np.float32)[np.arange(10)%3]*.9+.1/3
        reference=np.random.RandomState(9).normal(size=(10,16)).astype(np.float32)
        model.initialize_intent_search(reference,d,full)
        return model,x,(upper,full,attribute_proposals(x,3))

    def test_shared_probabilities_match_and_gradients(self):
        model,x,graph=self.fixture();head=model.intent_search
        z=[torch.randn(10,8,requires_grad=True) for _ in range(2)]
        a=head(x,z,0);b=head(x,[v*.9+.1 for v in z],0)
        torch.testing.assert_close(a['query'],a['prior'])
        torch.testing.assert_close(a['query'],b['query'],rtol=0,atol=0)
        torch.testing.assert_close(a['nodes'].sum(1),torch.ones(10))
        self.assertTrue(((a['match']>=0)&(a['match']<=1.000001)).all())
        target=dict(positive=[1,2],negative=[7,8],positive_weights=[1.,.5])
        loss=multi_positive_match_loss(a['match'],target)
        loss.backward()
        self.assertGreater(head.query_correction[-1].weight.grad.abs().sum().item(),0)
        self.assertGreater(head.node_projection.weight.grad.abs().sum().item(),0)
        self.assertTrue(all(v.grad.abs().sum()>0 for v in z))
        other=head(x,[v.detach() for v in z],7)
        self.assertFalse(torch.allclose(a['query'],other['query']))
        torch.testing.assert_close(js_divergence(a['nodes'],a['nodes']),torch.zeros(10))

    def test_loss_matches_explicit_weighted_ratio(self):
        scores=torch.tensor([.1,.9,.8,.2,.3],requires_grad=True)
        target=dict(positive=[1,2],negative=[3,4],positive_weights=[2.,1.])
        pos=(torch.exp(scores[[1,2]]/.2)*torch.tensor([2/3,1/3])).sum()
        neg=torch.exp(scores[[3,4]]/.2).mean()
        torch.testing.assert_close(multi_positive_match_loss(scores,target),-torch.log(pos/(pos+neg)))

    def test_observed_neighbor_fallback(self):
        d=np.eye(3,dtype=np.float32)
        n=observed_neighborhoods(d,[np.array([1],dtype=np.int64)])
        np.testing.assert_array_equal(n,np.array([d[1],d[0],d[2]]))

    def test_optimizer_phases_training_and_roundtrip(self):
        model,x,graph=self.fixture();opts=make_dual_optimizers(model)
        groups=model.phase_parameters();ids=[{id(p) for p in g} for g in groups.values()]
        self.assertFalse(any(ids[i]&ids[j] for i in range(3) for j in range(i)))
        initial=copy.deepcopy(model.intent_search.state_dict())
        for phase in ('attack','repair'):
            model.activate(phase)
            self.assertTrue(all(not p.requires_grad for p in model.intent_search.parameters()))
        model.restore()
        for step in (1,2):
            log=training_step(model,opts,x,graph,0,dict(positive=[1,2],negative=[7,8]),step,torch.arange(10))
            self.assertTrue(all(log[p+'_gradient']>0 for p in ('attack','repair','encoder')))
            self.assertTrue(np.isfinite(log['prototype_anchor']))
            self.assertEqual(log['repair_from'],'adversarial' if step==1 else 'observed')
        self.assertFalse(torch.equal(initial['query_correction.2.weight'],model.intent_search.query_correction[-1].weight))
        torch.testing.assert_close(initial['centers'],model.intent_search.centers,rtol=0,atol=0)
        model.eval()
        with torch.no_grad():
            score=model(x,graph,0)[0]
            restored,x2,graph2=self.fixture()
            restored.prepare_intent_search_checkpoint(model.state_dict())
            restored.load_state_dict(model.state_dict(),strict=True);restored.eval()
            torch.testing.assert_close(score,restored(x2,graph2,0)[0],rtol=0,atol=0)
            inputs=model.repair_inputs(x,*graph,[np.empty(0,dtype=np.int64)]*2,q=0)
            edges,weights,_=model.repair_graph(x,0,inputs)
            same,zs,dist=model.encode(x,edges,weights,0,return_distribution=True)
            m=dist['match'];bg=m[1:]
            torch.testing.assert_close(same,(m-bg.mean())/bg.std(unbiased=False).clamp_min(.05))
            torch.testing.assert_close(score,same,rtol=0,atol=0)

    def test_connected_search_isolated_and_constant(self):
        adj=[{1},{0,2},{1,3},{2},set()]
        for scores in (np.array([1.,.8,.6,-1.,2.]),np.zeros(5)):
            for w in (0.,.1,.3,.5):
                c=distribution_guided_search(0,scores,adj,w)
                self.assertTrue(_query_connected(c,adj,0));self.assertNotIn(4,c)
                self.assertEqual(distribution_guided_search(4,scores,adj,w),{4})

    def test_legacy_has_no_new_state_or_rng_change(self):
        torch.manual_seed(17);b=JointRelationModel(5,2,hidden=8,intent_dim=8,layers=2,heads=2,mode='equal')
        state=torch.random.get_rng_state()
        a=LearnedDualView(copy.deepcopy(b),torch.zeros(2))
        after=torch.random.get_rng_state()
        torch.random.set_rng_state(state)
        other=LearnedDualView(copy.deepcopy(b),torch.zeros(2),search_mode='embedding')
        self.assertTrue(torch.equal(after,torch.random.get_rng_state()))
        self.assertFalse(any(k.startswith('intent_search.') for k in a.state_dict()))
        other.load_state_dict(a.state_dict(),strict=True)


if __name__=='__main__':unittest.main()
