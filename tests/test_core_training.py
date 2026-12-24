import ast
import copy
import unittest
from pathlib import Path
from types import SimpleNamespace
import torch
from torch import nn
from torch.nn import functional as F
from edge_importance import AdversarialCommunityAwareEdgeImportance, SuspiciousNodeIdentifier
from multi_relation_fusion import MultiRelationEncoder
from ig_model import IntentContrastiveModel, IntentGuidedAdversarialModel, QueryIntentGenerator
from minmax_roles import MinMaxRoles, adversary_parameters


class CoreTrainingTests(unittest.TestCase):
    def test_global_degree_chunk_and_order_invariance(self):
        torch.manual_seed(5)
        upper=torch.tensor([[0,0,0,0,1,1,2,3],[1,2,3,4,2,3,3,4]])
        edges=torch.cat([upper,upper.flip(0)],dim=1)
        x=torch.randn(5,8); intent=torch.randn(4)
        model=AdversarialCommunityAwareEdgeImportance(8,4,drop_p=0,degree_mode='global')
        model.chunk_size=3
        first=model(x,edges,intent,5)
        model.chunk_size=100
        second=model(x,edges,intent,5)
        torch.testing.assert_close(first,second)
        order=torch.randperm(edges.size(1))
        model.chunk_size=2
        permuted=model(x,edges[:,order],intent,5)
        torch.testing.assert_close(permuted,second[order])
        first.sum().backward()
        self.assertTrue(all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None))
        empty=model(x,edges[:,:0],intent,5)
        self.assertEqual(empty.numel(),0)

    def test_legacy_default_and_state_compatibility(self):
        torch.manual_seed(4)
        default=SuspiciousNodeIdentifier(8,4)
        torch.manual_seed(4)
        legacy=SuspiciousNodeIdentifier(8,4,degree_mode='legacy')
        corrected=SuspiciousNodeIdentifier(8,4,degree_mode='global')
        corrected.load_state_dict(default.state_dict(),strict=True)
        for key,value in default.state_dict().items():
            self.assertTrue(torch.equal(value,legacy.state_dict()[key]))

    def test_actual_two_phase_views_update_only_owner(self):
        torch.manual_seed(17)
        x=torch.randn(8,6)
        upper=torch.tensor([[0,0,1,1,2,3,4,5,6],[1,2,2,3,3,4,5,6,7]])
        edges=torch.cat([upper,upper.flip(0)],dim=1)
        data=SimpleNamespace(x=x,edge_index_list=[edges,edges],num_relations=2)
        encoder=MultiRelationEncoder(6,8,nn.PReLU(),4,2,num_layers=3,heads=2,icra_heads=2,icra_dim=8)
        model=IntentContrastiveModel(encoder,8,8,4)
        adv=IntentGuidedAdversarialModel(encoder,8,4,4,num_relations=2,num_cand_per_node=1)
        identifier=SuspiciousNodeIdentifier(8,4,degree_mode='global')
        generator=QueryIntentGenerator(6,4)
        roles=MinMaxRoles(model,adv,identifier,generator)
        main_opt=torch.optim.Adam(roles.main,lr=.001)
        adv_opt=torch.optim.Adam(roles.attack,lr=.001)
        self.assertFalse({id(p) for p in roles.main}&{id(p) for p in roles.attack})
        self.assertTrue({id(p) for p in model.parameters()}&
                        {id(p) for p in adversary_parameters(adv,strict=False)})
        # Execute the actual production view construction, not a test copy.
        tree=ast.parse(Path('train_ig.py').read_text(encoding='utf-8-sig'))
        funcs=[n for n in ast.walk(tree) if isinstance(n,ast.FunctionDef) and
               n.name in ('generate_ar_edge_weight','build_reconstruction_edges','_build_views_multi')]
        scope=dict(torch=torch,F=F,data=data,args=SimpleNamespace(adv_temp=1.,bias=.0001),
                   ones_list=[torch.ones(edges.size(1))]*2,effective_lambda_cand_bce=0.)
        exec(compile(ast.Module(body=funcs,type_ignores=[]),'production_views','exec'),scope)
        build=scope['_build_views_multi']
        def snapshot(ps): return [p.detach().clone() for p in ps]
        def changed(before,ps): return any(not torch.equal(a,p) for a,p in zip(before,ps))
        for _ in range(2):
            roles.activate(attack=True)
            self.assertFalse(encoder.training)
            self.assertTrue(adv.edge_model_adv[0].training)
            main_before=snapshot(roles.main); attack_before=snapshot(roles.attack)
            za,zr,reg,fu,fl,_=build(adv,model,generator(x[0]).detach())
            loss,_=model.total_loss(za,zr,generator(x[0]).detach(),reg,edge_fea_adv=fu,edge_fea_rec=fl)
            (-loss).backward()
            self.assertTrue(all(p.grad is None for p in roles.main))
            self.assertGreater(sum(float(p.grad.abs().sum()) for p in roles.attack if p.grad is not None),0)
            adv_opt.step()
            self.assertFalse(changed(main_before,roles.main))
            self.assertTrue(changed(attack_before,roles.attack))
            roles.activate(attack=False)
            self.assertTrue(encoder.training)
            self.assertFalse(adv.edge_model_adv[0].training)
            main_before=snapshot(roles.main); attack_before=snapshot(roles.attack)
            intent=generator(x[0])
            za,zr,reg,fu,fl,_=build(adv,model,intent)
            loss,_=model.total_loss(za,zr,intent,reg,edge_fea_adv=fu,edge_fea_rec=fl)
            _,score=identifier(zr.detach(),edges,intent.detach())
            (loss+.1*score.square().mean()).backward()
            self.assertTrue(all(p.grad is None for p in roles.attack))
            self.assertGreater(sum(float(p.grad.abs().sum()) for p in generator.parameters()),0)
            main_opt.step()
            self.assertTrue(changed(main_before,roles.main))
            self.assertFalse(changed(attack_before,roles.attack))
            roles.restore()
            self.assertTrue(all(p.requires_grad for p in roles.main+roles.attack))


if __name__=='__main__': unittest.main()
