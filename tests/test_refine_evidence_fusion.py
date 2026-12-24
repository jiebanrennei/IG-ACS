import sys,unittest
from pathlib import Path
import torch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from joint_relation_training import JointRelationModel,joint_loss
from query_evidence_fusion import EvidenceFusion,JointEvidenceFusion,CachedFusion,extract_evidence
from refine_evidence_fusion import snapshot,improved_state,make_optimizer

class RefinementTests(unittest.TestCase):
    def fixture(self):
        torch.manual_seed(8)
        backbone=JointRelationModel(5,2,hidden=8,intent_dim=6,layers=1,heads=2,mode='equal')
        head=EvidenceFusion(2,5,8,6)
        with torch.no_grad():head.readout.weight.normal_(std=.1)
        x=torch.rand(10,5)
        p=torch.tensor([[0,1,2,3,4,5,6,7,8],[1,2,3,4,5,6,7,8,9]])
        edges=[torch.cat([p,p.flip(0)],1),torch.cat([p[:,::2],p[:,::2].flip(0)],1)]
        return backbone,head,x,edges

    def test_live_matches_frozen_and_updates_all_components(self):
        backbone,head,x,edges=self.fixture()
        cache={q:extract_evidence(backbone,x,edges,q) for q in [0,4,9]}
        cached=CachedFusion(cache,head,'query','cpu')
        live=JointEvidenceFusion(backbone,head);live.eval()
        for q in cache:
            torch.testing.assert_close(live(x,edges,q)[0],cached(None,None,q)[0])
            torch.testing.assert_close(live(x,edges,q)[1],cached(None,None,q)[1])
        before=snapshot(live);optimizer=make_optimizer(live,1e-5,1e-4)
        self.assertEqual([g['lr'] for g in optimizer.param_groups],[1e-5,1e-4])
        ids=[id(p) for g in optimizer.param_groups for p in g['params']]
        self.assertEqual(len(ids),len(set(ids)))
        self.assertEqual(set(ids),{id(p) for p in live.parameters()})
        live.train();optimizer.zero_grad()
        value,_,_=joint_loss(live(x,edges,0),live(x,edges,0),
                            dict(positive=[1,2],positive_weights=[1.,.5],negative=[7,8]),torch.arange(10))
        value.backward()
        for module in [*backbone.encoders,backbone.intent,head]:
            gradients=[p.grad for p in module.parameters() if p.grad is not None]
            self.assertTrue(all(torch.isfinite(g).all() for g in gradients))
            self.assertGreater(sum(float(g.abs().sum()) for g in gradients),0)
        optimizer.step();after=snapshot(live)
        for prefix in ['backbone.encoders.','backbone.intent.','head.']:
            self.assertTrue(any(not torch.equal(before[k],after[k]) for k in before if k.startswith(prefix)))

    def test_initial_is_kept_when_validation_does_not_improve(self):
        module=torch.nn.Linear(2,1);initial=snapshot(module)
        with torch.no_grad():module.weight.add_(1)
        for value in [1.,2.]:
            best,state,step=improved_state(value,1.,10,module,initial,0)
            self.assertEqual(step,0);self.assertEqual(best,1.)
            torch.testing.assert_close(state['weight'],initial['weight'])
        best,state,step=improved_state(.9,1.,10,module,initial,0)
        self.assertEqual(step,10)
        torch.testing.assert_close(state['weight'],module.weight)
        with self.assertRaises(RuntimeError):improved_state(float('nan'),1.,10,module,initial,0)

if __name__=='__main__':unittest.main()
