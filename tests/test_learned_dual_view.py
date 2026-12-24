import unittest
import numpy as np
import torch
from joint_relation_training import JointRelationModel
from learned_dual_view import (LearnedDualView,deletion_weights,addition_weights,
    attribute_proposals,reconstruction_candidates,training_step,recovery_auxiliary,QueryEdgeHead,InteractionEdgeHead,DirectionalAdversarialHead)


class DualViewTests(unittest.TestCase):
    def test_directional_adversary_is_symmetric_query_conditioned_and_differentiable(self):
        torch.manual_seed(101)
        x=torch.randn(12,6);edges=torch.tensor([[0,2,4,6,8],[1,3,5,7,9]])
        degree=torch.arange(12).float()+1;head=DirectionalAdversarialHead(6,3)
        f,r=head.directional_logits(x,0,edges,degree,1)
        fr,rr=head.directional_logits(x,0,edges.flip(0),degree,1)
        torch.testing.assert_close(torch.sigmoid(f)-torch.sigmoid(r),torch.sigmoid(rr)-torch.sigmoid(fr))
        qf,qr=head.directional_logits(x,10,edges,degree,1)
        self.assertGreater(float(((torch.sigmoid(f)-torch.sigmoid(r)).abs()-
                                  (torch.sigmoid(qf)-torch.sigmoid(qr)).abs()).std()),1e-7)
        score=(torch.sigmoid(f)-torch.sigmoid(r)).abs().sum();score.backward()
        self.assertGreater(float(head.scorer[-1].weight.grad.abs().sum()),0)
        self.assertGreater(float(head.query.weight.grad.abs().sum()),0)

    def test_directional_adversary_respects_one_view_budget_and_training(self):
        torch.manual_seed(103);x=torch.randn(10,5)
        backbone=JointRelationModel(5,2,hidden=8,intent_dim=8,layers=2,heads=2,mode='equal')
        model=LearnedDualView(backbone,torch.zeros(2),delete_fraction=.3,add_fraction=.2,edge_head='directional')
        upper=[torch.tensor([[0,1,2,3,4,5,6,7,8],[1,2,3,4,5,6,7,8,9]]) for _ in range(2)]
        full=[np.arange(9)*10+np.arange(1,10) for _ in range(2)]
        weights,hidden=model.attack_graph(x,upper,full,0)
        self.assertEqual([len(a) for a in hidden],[2,2])
        self.assertEqual(len(weights),2)
        for edge,w,deleted in zip(upper,weights,hidden):
            np.testing.assert_allclose(w.detach().cpu().numpy().sum(),edge.shape[1]-2,atol=1e-6)
            self.assertEqual(len(np.unique(deleted)),2)
        modules={'attack':model.adversary,'repair':model.reconstructor,'encoder':model.backbone}
        opts={k:torch.optim.Adam(m.parameters(),lr=.001) for k,m in modules.items()}
        target={'positive':[1,2],'negative':[7,8]}
        row=training_step(model,opts,x,(upper,full,attribute_proposals(x,3)),0,target,1,torch.arange(10))
        self.assertGreater(row['attack_gradient'],0)
        self.assertTrue(all(item['after_generator_update'] is not None for item in row['attack_view']))
    def test_interaction_symmetry_query_and_constant_control(self):
        torch.manual_seed(19)
        x=torch.randn(10,5);e=torch.tensor([[0,2,4,6],[1,3,5,7]]);d=torch.arange(10).float()
        head=InteractionEdgeHead(5,2);constant=InteractionEdgeHead(5,2,constant_query=True)
        constant.load_state_dict(head.state_dict(),strict=True)
        a=head(x,0,e,d,1);b=head(x,8,e,d,1)
        torch.testing.assert_close(a,head(x,0,e.flip(0),d,1))
        # Query changes relative edge preference, not only a common offset.
        self.assertGreater(float((a-b).std()),1e-5)
        torch.testing.assert_close(constant(x,0,e,d,1),constant(x,8,e,d,1),rtol=0,atol=0)
        torch.testing.assert_close(a,head(x*torch.arange(1,11)[:,None],0,e,d,1))
        a.sum().backward();self.assertGreater(float(head.project.weight.grad.abs().sum()),0)

    def test_random_attack_and_uniform_mass_control(self):
        torch.manual_seed(23)
        x=torch.randn(10,5)
        backbone=JointRelationModel(5,2,hidden=8,intent_dim=8,layers=2,heads=2,mode='equal')
        model=LearnedDualView(backbone,torch.zeros(2),delete_fraction=.3,add_fraction=.2,
            edge_head='interaction',attack_policy='random',policy_seed=7)
        upper=[torch.tensor([[0,1,2,3,4,5,6,7,8],[1,2,3,4,5,6,7,8,9]]) for _ in range(2)]
        full=[np.arange(9)*10+np.arange(1,10) for _ in range(2)]
        pool=attribute_proposals(x,3);graph=(upper,full,pool)
        _,hidden=model.attack_graph(x,upper,full,0)
        _,again=model.attack_graph(x,upper,full,0)
        for a,b in zip(hidden,again):
            np.testing.assert_array_equal(a,b);self.assertEqual(len(a),2)
        inputs=model.repair_inputs(x,upper,full,pool,hidden)
        _,learned,_=model.repair_graph(x,0,inputs)
        model.repair_policy='uniform'
        _,uniform,_=model.repair_graph(x,0,inputs)
        for a,b,item in zip(learned,uniform,inputs):
            n=item['base'].shape[1]
            torch.testing.assert_close(a[n:].sum(),b[n:].sum())
            torch.testing.assert_close(b[n:],b[n:].mean().expand_as(b[n:]))
        modules={'attack':model.adversary,'repair':model.reconstructor,'encoder':model.backbone}
        opts={k:torch.optim.Adam(m.parameters(),lr=.001) for k,m in modules.items()}
        initial=[p.detach().clone() for p in model.adversary.parameters()]
        row=training_step(model,opts,x,graph,0,{'positive':[1,2],'negative':[7,8]},1,torch.arange(10))
        self.assertEqual(row['attack_gradient'],0)
        self.assertTrue(all(torch.equal(a,b) for a,b in zip(initial,model.adversary.parameters())))
        self.assertTrue(np.isfinite(row['encoder_loss']))

    def test_budget_candidates_and_symmetry(self):
        logits=torch.arange(10,dtype=torch.float32,requires_grad=True)
        weights,removed=deletion_weights(logits,.2)
        self.assertEqual(set(removed),{8,9})
        torch.testing.assert_close(weights.detach(),torch.tensor([1.]*8+[0.,0.]))
        weights.sum().backward();self.assertGreater(logits.grad.abs().sum().item(),0)
        self.assertLessEqual(addition_weights(logits,2).sum().item(),2.000001)
        candidates=reconstruction_candidates(np.array([1,2,3]),np.array([1,4]))
        np.testing.assert_array_equal(candidates,[2,3])
        loss,covered=recovery_auxiliary(torch.zeros(2,requires_grad=True),candidates,np.array([5]))
        self.assertEqual(covered,0);self.assertEqual(loss.item(),0)
        x=torch.randn(6,5);e=torch.tensor([[0,2],[1,4]]);head=QueryEdgeHead(5,1)
        torch.testing.assert_close(head(x,0,e,torch.ones(6),0),head(x,0,e.flip(0),torch.ones(6),0))

    def test_three_phases_and_two_repair_inputs(self):
        self.check_three_phases('legacy')

    def test_interaction_three_phases(self):
        self.check_three_phases('interaction')

    def test_constant_three_phases(self):
        self.check_three_phases('constant')

    def test_visible_candidates_three_phases(self):
        self.check_three_phases('legacy',candidate_policy='visible_sparse')

    def check_three_phases(self,edge_head,candidate_policy='legacy'):
        torch.manual_seed(7)
        x=torch.randn(10,5)
        backbone=JointRelationModel(5,2,hidden=8,intent_dim=8,layers=2,heads=2,mode='equal')
        model=LearnedDualView(backbone,torch.zeros(2),delete_fraction=.3,add_fraction=.2,edge_head=edge_head,
            candidate_policy=candidate_policy,candidate_topk=3)
        upper=[torch.tensor([[0,1,2,3,4,5,6,7,8],[1,2,3,4,5,6,7,8,9]]) for _ in range(2)]
        full=[np.arange(9)*10+np.arange(1,10) for _ in range(2)]
        pool=attribute_proposals(x,3);graph=(upper,full,pool)
        modules={'attack':model.adversary,'repair':model.reconstructor,'encoder':model.backbone}
        opts={k:torch.optim.Adam(m.parameters(),lr=.001) for k,m in modules.items()}
        snapshots={k:[p.detach().clone() for p in m.parameters()] for k,m in modules.items()}
        # Hooks on actual optimizer.step verify inactive parameters never move.
        for key,opt in opts.items():
            original=opt.step
            def checked(*args,key=key,original=original,**kwargs):
                for name,m in modules.items():
                    if name!=key:
                        self.assertTrue(all(p.grad is None for p in m.parameters()))
                before={name:[p.detach().clone() for p in m.parameters()] for name,m in modules.items()}
                result=original(*args,**kwargs)
                for name,m in modules.items():
                    if name!=key:
                        self.assertTrue(all(torch.equal(a,b) for a,b in zip(before[name],m.parameters())))
                return result
            opt.step=checked
        target={'positive':[1,2],'negative':[7,8],'positive_weights':[1.,.5]}
        for step in (1,2):
            row=training_step(model,opts,x,graph,0,target,step,torch.arange(10))
            self.assertEqual(row['repair_from'],'adversarial' if step==1 else 'observed')
            self.assertTrue(all(row[k+'_gradient']>0 for k in modules))
        for k,m in modules.items():
            self.assertTrue(any(not torch.equal(a,b) for a,b in zip(snapshots[k],m.parameters())))
        inputs=model.repair_inputs(x,upper,full,pool,[np.array([1]),np.array([1])])
        for item in inputs:
            self.assertEqual(item['degree'][0].item(),0)
            self.assertNotIn(1,(item['base'][0]*10+item['base'][1]).tolist())
            self.assertEqual(len(item['codes']),item['candidate_audit']['matched_budget'])
        model.eval()
        with torch.no_grad():
            score=model(x,graph,0)[0]
            model.candidate_cache.entries.clear()
            torch.testing.assert_close(score,model(x,graph,0)[0],rtol=0,atol=0)

if __name__=='__main__':unittest.main()
