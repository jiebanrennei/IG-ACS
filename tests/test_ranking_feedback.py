import copy
import tempfile
import unittest
from pathlib import Path
import torch
from torch import nn
from ranking_feedback import (RelationRankingAdapter, observed_features, fuse,
    stable_pairs, pair_loss, split_queries, run_ranking_stage, load_file)
from multi_relation_fusion import MultiRelationEncoder
from ig_model import IntentContrastiveModel, QueryIntentGenerator


class RankingFeedbackTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(9)
        self.zs = [torch.randn(12,8),torch.randn(12,8)]
        self.alpha = torch.randn(2,12,2).softmax(0)
        self.x = torch.randn(12,6)
        self.edges = [torch.tensor([[0,1,2,3,4],[1,2,3,4,0]])]*2

    def test_identity_bounds_anchor_and_gradient(self):
        m = RelationRankingAdapter(2)
        features = observed_features(self.x,self.zs,self.alpha,self.edges,0)
        before, weights = m(self.zs,self.alpha,features,0)
        torch.testing.assert_close(before,fuse(self.zs,self.alpha))
        before.square().mean().backward()
        self.assertGreater(float(m.net[-1].weight.grad.abs().sum()),0)
        with torch.no_grad(): m.net[-1].weight.fill_(20)
        after, weights = m(self.zs,self.alpha,features,0)
        torch.testing.assert_close(weights.sum(0),torch.ones(12,2))
        torch.testing.assert_close(after[0],fuse(self.zs,self.alpha)[0])
        log_odds = (weights[0]/weights[1]).log()-(self.alpha[0]/self.alpha[1]).log()
        self.assertLessEqual(float(log_odds.abs().max()),.50001)

    def test_pair_direction_and_unstable_exclusion(self):
        teacher = torch.tensor([1.,.8,.2,.1])
        weak = torch.tensor([1.,.75,.1,.2])
        pairs = stable_pairs(teacher,weak,torch.tensor([1,2,3]))
        self.assertEqual(list(zip(pairs[0].tolist(),pairs[1].tolist())),[(1,2),(1,3)])
        scores = torch.tensor([1.,.1,.7,.6],requires_grad=True)
        loss = pair_loss(scores,pairs)
        loss.backward()
        self.assertLess(float(scores.grad[1]),0)
        self.assertGreater(float(scores.grad[2]),0)
        self.assertLess(float(pair_loss(teacher,pairs).abs()),1e-6)

    def test_features_use_supplied_edges_and_split_excludes_test(self):
        f = observed_features(self.x,self.zs,self.alpha,self.edges,0)
        empty = [torch.empty(2,0,dtype=torch.long)]*2
        g = observed_features(self.x,self.zs,self.alpha,empty,0)
        self.assertGreater(float(f[:,:,3].sum()),0)
        self.assertEqual(float(g[:,:,3].sum()),0)
        self.assertFalse(f.requires_grad)
        train,val=split_queries(20,[0,1,2],4,8,4)
        self.assertFalse(set(train)&set(val))
        self.assertFalse((set(train)|set(val))&{0,1,2})

    def test_full_stage_freezes_source_and_serializes(self):
        edges=torch.combinations(torch.arange(12),r=2).t()
        edges=torch.cat([edges,edges.flip(0)],dim=1)
        second=edges[:,(edges[0]+edges[1])%3!=0]
        relations=[edges,second]
        weights=[torch.ones(e.size(1)) for e in relations]
        encoder=MultiRelationEncoder(6,8,nn.PReLU(),4,2,heads=2,icra_heads=2,icra_dim=8)
        model=IntentContrastiveModel(encoder,8,8,4)
        generator=QueryIntentGenerator(6,4)
        source_state=copy.deepcopy(model.state_dict())
        generator_state=copy.deepcopy(generator.state_dict())
        with tempfile.TemporaryDirectory() as root:
            root=Path(root)
            source=root/'source.pt'; query=root/'test.query'; output=root/'adapter.pt'
            torch.save(source_state,source); query.write_text('0\n1\n')
            run_ranking_stage(model,generator,self.x,relations,weights,
                source,query,output,steps=2,train_count=2,val_count=2)
            for k,v in source_state.items():
                torch.testing.assert_close(v,model.state_dict()[k],rtol=0,atol=0)
            for k,v in generator_state.items():
                torch.testing.assert_close(v,generator.state_dict()[k],rtol=0,atol=0)
            self.assertTrue(all(not p.requires_grad for n,p in model.named_parameters()
                                if 'rank_adapter' not in n))
            saved=load_file(output)
            self.assertFalse(set(saved['train_queries'])&set(saved['val_queries']))
            encoder.set_feedback_query(3)
            expected=model(self.x,relations,weights,generator(self.x[3])).detach()
            encoder.rank_adapter=None
            run_ranking_stage(model,generator,self.x,relations,weights,
                source,query,output,steps=2,train_count=2,val_count=2,load_only=True)
            torch.testing.assert_close(model(self.x,relations,weights,generator(self.x[3])),expected)
            # Explicitly exercise accepted attachment/load as well as rejection.
            saved['accepted']=True
            torch.save(saved,output)
            encoder.rank_adapter=None
            run_ranking_stage(model,generator,self.x,relations,weights,
                source,query,output,steps=2,train_count=2,val_count=2,load_only=True)
            self.assertIsNotNone(encoder.rank_adapter)
            actual=model(self.x,relations,weights,generator(self.x[3]))
            self.assertTrue(torch.isfinite(actual).all())
            query.write_text('0\n2\n')
            with self.assertRaises(ValueError):
                run_ranking_stage(model,generator,self.x,relations,weights,
                    source,query,output,steps=2,train_count=2,val_count=2,load_only=True)


if __name__=='__main__': unittest.main()
