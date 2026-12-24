import unittest
import torch
import numpy as np
from joint_relation_training import JointRelationModel
from learned_dual_view import SharedQueryFusion, LearnedDualView, attribute_proposals, training_step, make_dual_optimizers


class SharedFusionTests(unittest.TestCase):
    def test_prior_permutation_and_variable_relation_count(self):
        torch.manual_seed(43)
        head=SharedQueryFusion(8,12)
        for count in (1,2,3,5):
            intent=torch.randn(12);nodes=torch.randn(count,8);bg=torch.randn(count,9)
            prior=torch.arange(1,count+1).float();prior/=prior.sum()
            torch.testing.assert_close(head(intent,nodes,bg,prior),prior)
        with torch.no_grad():head.scorer[-1].weight.normal_()
        alpha=head(intent,nodes,bg,prior);permutation=torch.tensor([3,0,4,1,2])
        torch.testing.assert_close(head(intent,nodes[permutation],bg[permutation],prior[permutation]),alpha[permutation])
        self.assertGreater(float((alpha-head(-intent,nodes,bg,prior)).abs().max()),1e-5)
        self.assertAlmostEqual(float(alpha.sum()),1.,places=6)
        self.assertTrue(bool((alpha>0).all()))

    def test_paired_initialization_and_optimizer_isolation(self):
        torch.manual_seed(8);x=torch.randn(10,5)
        models=[];rng_states=[]
        for fusion in ('fixed','adaptive'):
            torch.manual_seed(17)
            backbone=JointRelationModel(5,2,hidden=8,intent_dim=8,layers=2,heads=2,mode='equal')
            models.append(LearnedDualView(backbone,torch.zeros(2),fusion=fusion))
            rng_states.append(torch.get_rng_state())
        torch.testing.assert_close(rng_states[0],rng_states[1],rtol=0,atol=0)
        old,new=models
        for k,v in old.state_dict().items():torch.testing.assert_close(v,new.state_dict()[k],rtol=0,atol=0)
        # Different relation structures avoid a degenerate identical-branch task.
        upper=[torch.tensor([[0,1,2,3,4,5,6,7,8],[1,2,3,4,5,6,7,8,9]]),
               torch.tensor([[0,0,0,0,1,2,3,4],[2,3,4,5,6,7,8,9]])]
        full=[(e[0]*10+e[1]).numpy() for e in upper]
        pool=attribute_proposals(x,3);graph=(upper,full,pool)
        old.eval();new.eval()
        torch.testing.assert_close(old(x,graph,0)[0],new(x,graph,0)[0],rtol=0,atol=0)
        groups=new.phase_parameters();all_ids=[id(p) for group in groups.values() for p in group]
        self.assertEqual(len(all_ids),len(set(all_ids)))
        self.assertEqual(set(all_ids),{id(p) for p in new.parameters()})
        opts=make_dual_optimizers(new,encoder_lr=.001,generator_lr=.001,fusion_lr=.003)
        self.assertEqual([g['lr'] for g in opts['encoder'].param_groups],[.001,.003])
        self.assertEqual({id(p) for p in opts['encoder'].param_groups[1]['params']},
                         {id(p) for p in new.relation_fusion.parameters()})
        self.assertEqual(len(make_dual_optimizers(new)['encoder'].param_groups),1)
        updates={k:0 for k in opts}
        for phase,opt in opts.items():
            original=opt.step
            def checked(*args,phase=phase,original=original,**kwargs):
                before={k:[p.detach().clone() for p in group] for k,group in groups.items()}
                for k,group in groups.items():
                    if k!=phase:self.assertTrue(all(p.grad is None for p in group))
                result=original(*args,**kwargs);updates[phase]+=1
                for k,group in groups.items():
                    if k!=phase:self.assertTrue(all(torch.equal(a,b) for a,b in zip(before[k],group)))
                return result
            opt.step=checked
        before=[p.detach().clone() for p in new.relation_fusion.parameters()]
        for step in (1,2):
            training_step(new,opts,x,graph,0,{'positive':[1,2],'negative':[7,8]},step,torch.arange(10))
        self.assertTrue(any(not torch.equal(a,b) for a,b in zip(before,new.relation_fusion.parameters())))
        self.assertEqual(updates,{'attack':2,'repair':2,'encoder':2})
        new.eval();scores,alpha,zs=new(x,graph,0)
        inputs=new.repair_inputs(x,upper,full,pool,[np.empty(0,dtype=np.int64)]*2)
        edges,weights,_=new.repair_graph(x,0,inputs)
        expected,_,returned=new.encode(x,edges,weights,0,return_weights=True)
        torch.testing.assert_close(scores,expected);torch.testing.assert_close(alpha,returned)
        clone=LearnedDualView(JointRelationModel(5,2,hidden=8,intent_dim=8,layers=2,heads=2,mode='equal'),
                              torch.zeros(2),fusion='adaptive')
        clone.load_state_dict(new.state_dict(),strict=True);clone.eval()
        torch.testing.assert_close(scores,clone(x,graph,0)[0],rtol=0,atol=0)


if __name__=='__main__':unittest.main()
