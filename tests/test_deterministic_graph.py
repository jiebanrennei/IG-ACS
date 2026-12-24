import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
import unittest
import copy
import torch
from torch_geometric.nn import GCNConv
from deterministic_graph import DeterministicGCN, enable_deterministic_graph
from edge_importance import SuspiciousNodeIdentifier
from multi_relation_fusion import MultiRelationEncoder
from ig_model import IntentContrastiveModel, IntentGuidedAdversarialModel, QueryIntentGenerator
import ast
from pathlib import Path
from types import SimpleNamespace

class DeterministicTests(unittest.TestCase):
    def test_value_and_edge_gradients_with_duplicates(self):
        torch.manual_seed(1)
        original = GCNConv(4, 3, normalize=False, add_self_loops=False).double()
        replacement = DeterministicGCN(copy.deepcopy(original))
        x = torch.randn(5,4,dtype=torch.double,requires_grad=True)
        edges = torch.tensor([[0,0,1,2,3],[1,1,2,3,0]])
        w = torch.rand(5,dtype=torch.double,requires_grad=True)
        a = original(x,edges,w); b = replacement(x,edges,w)
        torch.testing.assert_close(a,b,atol=1e-6,rtol=1e-6)
        ga = torch.autograd.grad(a.square().sum(), (x,w))
        gb = torch.autograd.grad(b.square().sum(), (x,w))
        for u,v in zip(ga,gb): torch.testing.assert_close(u,v,atol=1e-6,rtol=1e-6)

    @unittest.skipUnless(torch.cuda.is_available(), 'CUDA required')
    def test_two_phase_cuda_repeat_exact(self):
        torch.use_deterministic_algorithms(True, warn_only=False)
        torch.backends.cuda.matmul.allow_tf32=False
        def run():
            torch.manual_seed(8); torch.cuda.manual_seed_all(8)
            x=torch.randn(12,6,device='cuda')
            a=torch.arange(12,device='cuda'); ei=torch.stack([a,(a+1)%12])
            ei=torch.cat([ei,ei.flip(0)],1)
            data=SimpleNamespace(x=x,edge_index_list=[ei,ei])
            encoder=MultiRelationEncoder(6,8,torch.nn.PReLU(),8,2,heads=2,icra_heads=2,icra_dim=8).cuda()
            identifier=SuspiciousNodeIdentifier(8,8,top_k=4).cuda()
            enable_deterministic_graph(encoder,identifier)
            model=IntentContrastiveModel(encoder,8,8,8,lambda_intent=0.).cuda()
            adv=IntentGuidedAdversarialModel(encoder,8,8,4,num_relations=2,num_cand_per_node=1).cuda()
            gen=QueryIntentGenerator(6,8).cuda()
            tree=ast.parse(Path('train_ig.py').read_text(encoding='utf-8-sig'))
            funcs=[n for n in ast.walk(tree) if isinstance(n,ast.FunctionDef) and n.name in ('generate_ar_edge_weight','build_reconstruction_edges','_build_views_multi')]
            scope=dict(torch=torch,F=torch.nn.functional,data=data,args=SimpleNamespace(adv_temp=1.,bias=.0001),ones_list=[torch.ones(ei.size(1),device='cuda')]*2,effective_lambda_cand_bce=0.)
            exec(compile(ast.Module(body=funcs,type_ignores=[]),'views','exec'),scope)
            opt1=torch.optim.Adam(adv.parameters(),lr=.001)
            opt2=torch.optim.Adam(list(model.parameters())+list(gen.parameters())+list(identifier.parameters()),lr=.001)
            losses=[]
            for epoch in range(2):
                adv.train(); model.eval(); opt1.zero_grad()
                intent=gen(x[0]).detach()
                za,zr,reg,fu,fl,_=scope['_build_views_multi'](adv,model,intent)
                loss,_=model.total_loss(za,zr,intent,reg,edge_fea_adv=fu,edge_fea_rec=fl)
                (-loss).backward(); opt1.step()
                model.train(); adv.eval(); opt2.zero_grad()
                intent=gen(x[0])
                za,zr,reg,fu,fl,_=scope['_build_views_multi'](adv,model,intent)
                idx,score=identifier(zr.detach(),ei,intent.detach())
                loss,_=model.total_loss(za,zr,intent,reg,edge_fea_adv=fu,edge_fea_rec=fl,suspicious_idx=idx)
                loss=loss+score.square().mean()
                loss.backward(); opt2.step(); losses.append(float(loss))
            return losses,[p.detach().clone() for p in list(model.parameters())+list(gen.parameters())+list(identifier.parameters())]
        try:
            a,pa=run(); b,pb=run()
            self.assertEqual(a,b)
            self.assertTrue(all(torch.equal(x,y) for x,y in zip(pa,pb)))
        finally:
            torch.use_deterministic_algorithms(True,warn_only=True)

if __name__=='__main__': unittest.main()
