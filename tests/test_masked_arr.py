import ast
from pathlib import Path
import unittest

import numpy as np

from eval import _deleted_endpoint_arr


class MaskedARRTests(unittest.TestCase):
    def test_dynamic_search_metrics_against_saved_members(self):
        import json
        import tempfile
        from types import SimpleNamespace
        import torch
        from eval import community_search_dynamic, community_search_greedy_dynamic
        data = SimpleNamespace(
            x=torch.tensor([[1.,0.],[.9,.1],[.2,.8],[0.,1.]]),
            y=torch.tensor([0,0,1,1]),
            edge_index=torch.tensor([[0,1,1,2,2,3],[1,0,2,1,3,2]]))
        args=dict(encoder_fn=lambda x,edges,weights,intent:x,
                  intent_generator=lambda row:row, data=data, edge_weight=None,
                  queries=[0,3], mask_info=dict(
                      mask_name='raw_multi_mixed_del05_add05',edges_deleted=[(0,1)]))
        ranked=community_search_dynamic(**args,topk=[1])[1]
        self.assertEqual(ranked['f1'],100.)
        self.assertEqual(ranked['arr'],100.)
        self.assertEqual(ranked['arr_valid_queries'],1)
        with tempfile.TemporaryDirectory() as folder:
            output=str(Path(folder)/'predictions.json')
            result=community_search_greedy_dynamic(**args,w_list=[.3],predictions_output=output)[.3]
            records=json.loads(Path(output).read_text(encoding='utf-8'))['predictions']
        expected=[]
        for row in records:
            q=row['query']
            truth=set(np.flatnonzero(data.y.numpy()==int(data.y[q])).tolist())-{q}
            pred=set(row['nodes'])-{q}
            hits=len(pred & truth)
            expected.append([hits/len(pred) if pred else 0., hits/len(truth),
                             2*hits/(len(pred)+len(truth)), hits/len(pred|truth)])
            self.assertNotIn('acs',row['metrics'])
            if q==3:
                self.assertIsNone(row['metrics']['arr'])
        for name,value in zip(('precision','recall','f1','jaccard'),np.mean(expected,axis=0)*100):
            self.assertAlmostEqual(result[name],value)
        self.assertEqual(result['arr_valid_queries'],1)
        self.assertNotIn('mdr',result)
        self.assertNotIn('acs',result)

    def test_raw_mixed_empty_targets_and_unsupported_scores(self):
        from eval import _append_mask_metrics, _finish_mask_metrics, format_mask_metrics
        info=dict(mask_name='raw_multi_mixed_del05_add05',edges_deleted=[(1,2)])
        self.assertIsNone(_deleted_endpoint_arr({3},{3,4},info))
        self.assertEqual(_deleted_endpoint_arr({1},{1,2},info),.5)
        accum={'ARR':[],'MDR':[],'ACS':[],'F':[.5,.5]}
        _append_mask_metrics(accum,None,.5,info)
        _append_mask_metrics(accum,.5,.5,info)
        result={'mdr':0.,'acs':0.}
        _finish_mask_metrics(result,accum,info)
        self.assertEqual(result['arr'],50.)
        self.assertEqual(result['arr_valid_queries'],1)
        self.assertNotIn('acs',result)
        self.assertNotIn('mdr',result)
        self.assertIn('valid=1/2',format_mask_metrics(result,info))

    def test_empty_s_plus_does_not_zero_recovery(self):
        info = dict(S_plus_set=set(), edges_deleted=[(1, 2), (2, 3), (2, 1)],
                    edges_added=[(4, 5)])
        self.assertEqual(_deleted_endpoint_arr({1, 4}, {1, 2, 4}, info), .5)
        self.assertEqual(_deleted_endpoint_arr({1, 2}, {1, 2, 4}, info), 1.)

    def test_empty_target(self):
        self.assertEqual(_deleted_endpoint_arr({1}, {1}, dict(edges_deleted=[])), 0.)
        self.assertEqual(_deleted_endpoint_arr({1}, {1}, dict(edges_deleted=[(2, 3)])), 0.)
        self.assertEqual(_deleted_endpoint_arr(set(), {1}, dict(edges_deleted=[(1, 2)])), 0.)

    def test_all_existing_arr_branches_use_same_definition(self):
        tree = ast.parse(Path('eval.py').read_text(encoding='utf-8-sig'))
        for name in ('community_search_greedy', 'community_search_dynamic',
                     'community_search_greedy_dynamic'):
            fn = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == name)
            calls = [n for n in ast.walk(fn) if isinstance(n, ast.Call)
                     and isinstance(n.func, ast.Name) and n.func.id == '_deleted_endpoint_arr']
            self.assertEqual(len(calls), 1, name)

    def test_real_acm_targets(self):
        source = Path('data/ACM_masked/random')
        labels = np.load(source / 'labels.npy')
        deleted = np.load(source / 'edges_deleted.npy')
        endpoints = set(deleted.reshape(-1).tolist())
        info = dict(S_plus_set=set(), edges_deleted=deleted)
        for label in np.unique(labels):
            truth = set(np.flatnonzero(labels == label).tolist())
            target = truth & endpoints
            self.assertTrue(target)
            self.assertEqual(_deleted_endpoint_arr(truth, truth, info), 1.)
            self.assertEqual(_deleted_endpoint_arr(set(), truth, info), 0.)
            pred = set(sorted(truth)[::2])
            expected = sum(n in pred for n in target) / len(target)
            self.assertEqual(_deleted_endpoint_arr(pred, truth, info), expected)
            print('ACM class', int(label), 'deleted-edge target nodes:', len(target))


if __name__ == '__main__':
    unittest.main()
