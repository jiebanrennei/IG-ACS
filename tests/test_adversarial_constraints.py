import unittest
import numpy as np
import torch
from adversarial_constraints import constrained_deletion_weights, cross_relation_audit
from learned_dual_view import LearnedDualView, attribute_proposals, training_step, make_dual_optimizers
from joint_relation_training import JointRelationModel


class ConstrainedAttackTests(unittest.TestCase):
    def test_star_cannot_isolate_leaves_even_if_budget_unused(self):
        edges=torch.tensor([[0,0,0,0],[1,2,3,4]])
        score=torch.arange(4,dtype=torch.float,requires_grad=True)
        weights,selected,audit=constrained_deletion_weights(score,edges,5,.5,.5)
        self.assertEqual(len(selected),0)
        self.assertEqual(audit['budget_shortfall'],2)
        torch.testing.assert_close(weights,torch.ones(4))
        weights.sum().backward()
        torch.testing.assert_close(score.grad,torch.zeros(4))

    def test_cap_and_canonical_ties_and_gradient(self):
        edges=torch.tensor([[0,0,0,1,1,2],[1,2,3,2,3,3]])
        scores=torch.ones(6,requires_grad=True)
        weights,selected,audit=constrained_deletion_weights(scores,edges,4,.9,.5)
        self.assertEqual(selected.tolist(),[0,5])
        self.assertEqual(audit['actual_deletions'],2)
        self.assertEqual(audit['newly_isolated_nodes'],0)
        self.assertLessEqual(audit['max_node_deleted_fraction'],.5)
        torch.testing.assert_close(weights.detach(),torch.tensor([0.,1.,1.,1.,1.,0.]))
        weights.sum().backward()
        self.assertGreater(float(scores.grad.abs().sum()),0)
        permutation=torch.tensor([5,3,2,0,4,1])
        perm_edges=edges.flip(0)[:,permutation]
        _,other,_=constrained_deletion_weights(scores.detach()[permutation],perm_edges,4,.9,.5)
        self.assertEqual(set(permutation[other].tolist()),set(selected.tolist()))

    def test_zero_budget_empty_and_invalid(self):
        edge=torch.tensor([[0],[1]])
        _,selected,audit=constrained_deletion_weights(torch.ones(1),edge,2,.05,.5)
        self.assertEqual(audit['requested_deletions'],0)
        self.assertEqual(len(selected),0)
        w,_,_=constrained_deletion_weights(torch.empty(0),torch.empty((2,0),dtype=torch.long),3,.1,.5)
        self.assertEqual(len(w),0)
        with self.assertRaises(ValueError):
            constrained_deletion_weights(torch.ones(2),edge.repeat(1,2),2,.5,.5)

    def test_overlap_distinguishes_union_loss_from_one_relation_removal(self):
        edges=[torch.tensor([[0,1],[1,2]]),torch.tensor([[0,0],[1,2]])]
        audit=cross_relation_audit(edges,[np.array([1]),np.array([2])],3)
        self.assertEqual(audit['unique_deleted_pairs'],2)
        self.assertEqual(audit['union_edges_lost'],1)
        self.assertEqual(audit['pairs_deleted_in_multiple_relations'],0)
        audit=cross_relation_audit(edges,[np.array([1]),np.array([1])],3)
        self.assertEqual(audit['unique_deleted_pairs'],1)
        self.assertEqual(audit['pairs_deleted_in_multiple_relations'],1)
        self.assertEqual(audit['union_edges_lost'],1)

    def test_random_diagnostics_are_real_disagreement_and_training_anchor(self):
        torch.manual_seed(21)
        x=torch.randn(8,5)
        edges=torch.combinations(torch.arange(8),r=2).T
        upper=[edges,edges.clone()]; full=[(edges[0]*8+edges[1]).numpy() for _ in upper]
        backbone=JointRelationModel(5,2,hidden=8,intent_dim=8,layers=2,heads=2,mode='equal')
        model=LearnedDualView(backbone,torch.zeros(2),edge_head='directional',attack_policy='random',
            delete_fraction=.2,node_delete_fraction=.5,observed_rank_weight=.1)
        _,hidden=model.attack_graph(x,upper,full,0)
        for r,codes in enumerate(hidden):
            f,b=model.adversary.directional_logits(x,0,edges,torch.full((8,),7.),r)
            selected=np.isin(full[r],codes)
            expected=float((f.sigmoid()-b.sigmoid()).abs()[selected].mean())
            self.assertAlmostEqual(model.last_attack_diagnostics[r]['selected_mean_abs_disagreement'],expected)
        row=training_step(model,make_dual_optimizers(model),x,(upper,full,attribute_proposals(x,3)),
            0,{'positive':[1,2],'negative':[6,7]},1,torch.arange(8))
        self.assertGreater(row['observed_rank'],0)
        expected=row['encoder_rank']+.1*row['observed_rank']+.1*row['contrast']+.01*row['branch']
        self.assertAlmostEqual(row['encoder_loss'],expected,places=5)
        self.assertEqual(row['cross_relation_attack']['union_newly_isolated_nodes'],0)

    def test_no_legal_attack_skips_optimizer_including_weight_decay(self):
        torch.manual_seed(9)
        x=torch.randn(8,5)
        edges=torch.stack([torch.zeros(7,dtype=torch.long),torch.arange(1,8)])
        upper=[edges,edges.clone()];full=[np.arange(1,8) for _ in upper]
        backbone=JointRelationModel(5,2,hidden=8,intent_dim=8,layers=2,heads=2,mode='equal')
        model=LearnedDualView(backbone,torch.zeros(2),edge_head='directional',
            delete_fraction=.5,node_delete_fraction=.5,observed_rank_weight=.1)
        before=[p.detach().clone() for p in model.adversary.parameters()]
        row=training_step(model,make_dual_optimizers(model),x,(upper,full,attribute_proposals(x,3)),
            0,{'positive':[1,2],'negative':[6,7]},1,torch.arange(8))
        self.assertTrue(row['attack_update_skipped'])
        self.assertEqual(row['deleted_edges'],[0,0])
        self.assertEqual(row['attack_gradient'],0)
        self.assertTrue(all(torch.equal(a,b) for a,b in zip(before,model.adversary.parameters())))

if __name__=='__main__': unittest.main()
