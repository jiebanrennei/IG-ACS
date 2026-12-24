import ast
import json
import os
import pickle
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest

import numpy as np
import scipy.sparse as sp
import torch
from torch_geometric.data import Data
from scripts.generate_raw_mixed_data import (SPECS, generate, global_graph,
                                             metapaths, pairs, perturb_relation)


class RawMixedDataTests(unittest.TestCase):
    def test_degree_selection_and_dice_repeatability(self):
        from scripts.raw_attack_strategies import perturb, PathScorer
        rng=np.random.default_rng(8)
        m=sp.csr_matrix((rng.random((30,20))<.3).astype(np.int64))
        new,d,a,_=perturb(m,42,'degree-mixed')
        degree=np.diff(m.indptr)[:,None]*np.asarray(m.sum(axis=0))
        selected=degree[d[:,0],d[:,1]]
        remaining=pairs(m-new>0)
        self.assertEqual(len(remaining),m.nnz//20)
        scores=degree[m.nonzero()]
        self.assertGreaterEqual(selected.min(),np.sort(scores)[-len(d)])
        rel={'ma':m,'md':m.copy()}
        scorer=PathScorer('IMDB',rel,np.arange(30)%3)
        one=perturb(m,42,'metapath-dice',scorer=scorer,relation='ma')
        two=perturb(m,42,'metapath-dice',scorer=scorer,relation='ma')
        np.testing.assert_array_equal(one[1],two[1])
        np.testing.assert_array_equal(one[2],two[2])
        self.assertFalse(np.asarray(m[one[2][:,0],one[2][:,1]]).any())

    def test_dice_scores_match_full_metapath_reconstruction(self):
        from scripts.raw_attack_strategies import PathScorer
        rng=np.random.default_rng(7)
        labels=np.arange(8)%2
        for name,spec in SPECS.items():
            relations={r:sp.csr_matrix((rng.random((8,8))<.25).astype(np.int64)) for r in spec['relations']}
            for r in spec['replacements']:
                relations[r]=sp.eye(8,format='csr',dtype=np.int64)
            scorer=PathScorer(name,relations,labels)
            before=dict(metapaths(name,relations))
            for rel,m in relations.items():
                u,v=pairs(m)[0]
                w=next(j for j in range(8) if m[u,j]==0)
                for edits in ([(u,v,-1)],[(u,w,1)],[(u,v,-1),(u,w,1)]):
                    after_rel=relations.copy(); changed=m.tolil()
                    for a,b,s in edits: changed[a,b]+=s
                    after_rel[rel]=changed.tocsr()
                    expected=0.
                    for path,after in metapaths(name,after_rel):
                        from scripts.generate_raw_mixed_data import change_report
                        info,d,a,_=change_report(before[path],after)
                        sd=np.sum(labels[d[:,0]]==labels[d[:,1]])
                        sa=np.sum(labels[a[:,0]]==labels[a[:,1]])
                        expected+=(2*sd-len(d)+len(a)-2*sa)/max(1,info['num_edges_original'])
                    self.assertAlmostEqual(scorer.score(rel,edits),expected/len(before),places=12)

    def test_replacement_preserves_every_row_and_changes_destination(self):
        original=sp.csr_matrix((np.ones(100,dtype=np.int64),
                               (np.arange(100),np.arange(100)%7)),shape=(100,7))
        new,deleted,added=perturb_relation(original,42,True)
        self.assertEqual(len(deleted),5)
        np.testing.assert_array_equal(new.sum(axis=1),original.sum(axis=1))
        np.testing.assert_array_equal(deleted[:,0],added[:,0])
        self.assertTrue((deleted[:,1]!=added[:,1]).all())
        with self.assertRaises(ValueError):
            perturb_relation(sp.csr_matrix(np.ones((30,2),dtype=np.int64)),42,True)

    def test_exact_budget_and_no_restoration(self):
        rng = np.random.default_rng(4)
        original = sp.csr_matrix((rng.random((30,20)) < .25).astype(np.int64))
        new, deleted, added = perturb_relation(original,42)
        again, d2, a2 = perturb_relation(original,42)
        self.assertEqual(len(deleted),original.nnz//20)
        self.assertEqual(len(added),len(deleted))
        self.assertEqual(new.nnz,original.nnz)
        self.assertEqual((new!=again).nnz,0)
        np.testing.assert_array_equal(deleted,d2)
        np.testing.assert_array_equal(added,a2)
        self.assertFalse(np.asarray(original[added[:,0],added[:,1]]).any())
        self.assertFalse(set(map(tuple,added)) & set(map(tuple,deleted)))

    def test_dense_relation_insufficient_nonedge_budget(self):
        with self.assertRaises(ValueError):
            perturb_relation(sp.csr_matrix(np.ones((10,10),dtype=np.int64)),42)

    def test_all_datasets_saved_roundtrip_and_actual_training_loader(self):
        tree=ast.parse(Path('train_ig.py').read_text(encoding='utf-8-sig'))
        blocks=[node for node in ast.walk(tree) if isinstance(node,ast.If)
                and ast.dump(node.test)==ast.dump(ast.parse('data is None',mode='eval').body)
                and any(isinstance(c,ast.ImportFrom) and c.module=='utils' for c in node.body)]
        self.assertEqual(len(blocks),1)
        with tempfile.TemporaryDirectory() as tmp:
            for name,spec in SPECS.items():
                with self.subTest(dataset=name):
                    source=Path(tmp)/name; source.mkdir()
                    kinds=sorted({t for pair in spec['relations'].values() for t in pair})
                    types=np.repeat(kinds,24)
                    rng=np.random.default_rng(9)
                    relations={rel:sp.csr_matrix((rng.random((24,24)) < .3).astype(np.int64))
                               for rel in spec['relations']}
                    for rel in spec['replacements']:
                        relations[rel]=sp.csr_matrix((np.ones(24,dtype=np.int64),
                            (np.arange(24),np.arange(24)%5)),shape=(24,24))
                    type_pairs=[(t,t) for t in kinds]
                    for lt,rt in spec['relations'].values(): type_pairs.extend([(lt,rt),(rt,lt)])
                    codes={pair:i for i,pair in enumerate(type_pairs)}
                    adj,edge_types=global_graph(relations,types,spec,codes)
                    sp.save_npz(source/'adj.npz',adj)
                    np.save(source/'node_types.npy',types)
                    with (source/'edge2type.pickle').open('wb') as f: pickle.dump(edge_types,f)
                    for rel,m in relations.items(): np.savetxt(source/(rel+'.txt'),pairs(m),fmt='%d')
                    for path,m in metapaths(name,relations): sp.save_npz(source/(path+'.npz'),m)
                    sp.save_npz(source/spec['feature'],sp.eye(24,format='csr'))
                    np.save(source/'labels.npy',np.arange(24)%3)
                    output=source.parent/(name+'_generated')
                    generate(name,source,output,42,True)
                    self.assertFalse(output.exists())
                    manifest=generate(name,source,output,42)
                    for strategy in ('clean','degree-mixed','metapath-dice'):
                        variant=source.parent/(name+'_'+strategy)
                        report=generate(name,source,variant,42,strategy=strategy)
                        self.assertTrue(report['validated'])
                        from scripts.generate_raw_mixed_data import verify_existing
                        verify_existing(name,source,variant,42,strategy,2)
                        with self.assertRaises(ValueError):
                            verify_existing(name,source,variant,43,strategy,2)
                        for rel,original in relations.items():
                            target=0 if strategy=='clean' else original.nnz//20
                            self.assertEqual(report['raw_relations'][rel]['deleted'],target)
                            self.assertEqual(report['raw_relations'][rel]['added'],target)
                        if strategy=='clean':
                            self.assertEqual(report['union']['num_edges_deleted'],0)
                            self.assertEqual(report['union']['num_edges_added'],0)
                            changed_file=variant/'edges_added.npy'
                            changed_file.write_bytes(b'corrupted')
                            with self.assertRaises(ValueError):
                                verify_existing(name,source,variant,42,strategy,2)
                    self.assertTrue(manifest['validated'])
                    self.assertEqual(set(manifest['perturbed_relations']),set(spec['relations']))
                    for rel, original in relations.items():
                        info=manifest['raw_relations'][rel]
                        self.assertEqual(info['deleted'],original.nnz//20)
                        self.assertEqual(info['added'],info['deleted'])
                        with np.load(output/'evaluation'/('raw_'+rel+'_changes.npz')) as changes:
                            self.assertEqual(len(changes['deleted']),info['deleted'])
                            self.assertFalse(np.asarray(original[changes['added'][:,0],changes['added'][:,1]]).any())
                    args=SimpleNamespace(perturbed_data=str(output),meta_path='all',
                                         sparsify_topk=5,cs_full_graph=True)
                    scope=dict(torch=torch,np=np,os=os,json=json,Data=Data,args=args,perturbed_dataset_name=name)
                    exec(compile(ast.Module(body=blocks[0].body,type_ignores=[]),'real_loader','exec'),scope)
                    data=scope['data']
                    self.assertEqual(data.num_nodes,24)
                    self.assertEqual(data.relation_names,list(spec['paths']))
                    union=sp.csr_matrix((24,24))
                    for path in spec['paths']:
                        union=union.maximum(sp.load_npz(output/(path+'.npz'))>0)
                    expected=scope['_sparse_to_edge_index'](scope['_binarize_symmetric'](union))
                    self.assertTrue(torch.equal(data.cs_edge_index,expected))
                    for key in ('edges_deleted','edges_added'):
                        records=np.load(output/(key+'.npy'))
                        self.assertEqual(records.shape[1],2)
                        self.assertTrue((records>=0).all() and (records<24).all())
                        self.assertEqual(len(scope['mask_info'][key]),len(records))


if __name__ == '__main__':
    unittest.main()
