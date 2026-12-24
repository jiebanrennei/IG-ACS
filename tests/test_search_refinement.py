import unittest
import numpy as np
import tempfile
import json
from pathlib import Path
from search_refinement import refine_community, connected, evidence_scores

class RefinementTests(unittest.TestCase):
    def test_swap_size_query_and_connectivity(self):
        adj=[{1,2,3},{0,2},{0,1,3},{0,2}]
        base={0,1,2}
        new,stats=refine_community(0,base,adj,np.array([1.,.1,.5,.9]),swaps=2)
        self.assertEqual(new,{0,2,3})
        self.assertEqual(len(new),len(base))
        self.assertTrue(connected(new,adj,0))
        self.assertEqual(stats['swaps'],1)
        self.assertEqual(base,{0,1,2})
    def test_bridge_not_removed(self):
        adj=[{1},{0,2,3},{1},{1}]
        new,_=refine_community(0,{0,1,2},adj,[1.,0.,.8,.9],swaps=1)
        self.assertEqual(new,{0,1,3})
    def test_skips_and_off(self):
        adj=[{1},{0},set()]
        new,info=refine_community(0,{0,2},adj,[0.,1.,0.])
        self.assertEqual(new,{0,2})
        self.assertIn('skipped',info['status'])
        new,_=refine_community(0,{0,1},adj,[0.,1.,0.],swaps=0)
        self.assertEqual(new,{0,1})
    def test_tied_evidence_no_id_bias(self):
        score=evidence_scores([1,1,1],[0,0,0],[[1,1,1]],.5)
        np.testing.assert_allclose(score,score[0])
    def test_dynamic_integration_preserves_original(self):
        import torch
        from torch import nn
        from torch_geometric.data import Data
        from multi_relation_fusion import MultiRelationEncoder
        from ig_model import IntentContrastiveModel, QueryIntentGenerator
        from eval import community_search_greedy_dynamic
        torch.manual_seed(5)
        e=torch.tensor([[0,1,1,2,2,3,3,4,4,5],[1,0,2,1,3,2,4,3,5,4]])
        data=Data(x=torch.randn(6,4),y=torch.tensor([0,0,0,1,1,1]),edge_index=e,cs_edge_index=e)
        enc=MultiRelationEncoder(4,8,nn.PReLU(),4,2,heads=2,icra_heads=2,icra_dim=8)
        model=IntentContrastiveModel(enc,8,8,4).eval()
        gen=QueryIntentGenerator(4,4).eval()
        kw=dict(queries=[0,3],edge_index=[e,e],w_list=[.2],include_query_in_pred=True)
        original=community_search_greedy_dynamic(model,gen,data,[None,None],**kw)
        with tempfile.TemporaryDirectory() as td:
            output=str(Path(td)/'result.json')
            config=dict(output=output,weight=.2,swaps=2,pool=4,min_gain=.01)
            same=community_search_greedy_dynamic(model,gen,data,[None,None],search_refine=config,**kw)
            self.assertEqual(original,same)
            rows=json.loads(Path(output).read_text())['queries']
            self.assertEqual(len(rows),2)
            for row in rows:
                self.assertEqual(len(row['original']),len(row['refined']))
            config.update(mode='prototype', prototype_seeds=2,prototype_weight=.3,
                          output=str(Path(td)/'prototype.json'))
            same=community_search_greedy_dynamic(model,gen,data,[None,None],search_refine=config,**kw)
            self.assertEqual(original,same)
            rows=json.loads(Path(config['output']).read_text())['queries']
            for row in rows:
                self.assertEqual(len(row['original']),len(row['refined']))
                self.assertIn(row['query'],row['refined'])

if __name__=='__main__':
    unittest.main()
