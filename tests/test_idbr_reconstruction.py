import unittest
import numpy as np
import torch
from idbr_reconstruction import (idbr_semantic_candidates,IDBRReconstructionCache,
    fit_shared_assignments,qidbr_candidates,percentile_rank,QIDBRContextCache)
from learned_dual_view import LearnedDualView
from joint_relation_training import JointRelationModel


class IDBRReconstructionTests(unittest.TestCase):
    def test_average_ranks_preserve_ties(self):
        values=np.array([0.,0.,1.,1.,2.]);codes=np.arange(5)
        expected=np.array([.125,.125,.625,.625,1.])
        np.testing.assert_array_equal(percentile_rank(values,codes,'average'),expected)
        np.testing.assert_array_equal(percentile_rank(values,codes[::-1],'average'),expected)
        np.testing.assert_array_equal(percentile_rank(np.ones(5),codes,'average'),np.full(5,.5))
        np.testing.assert_array_equal(percentile_rank(values,codes),[.25,0.,.75,.5,1.])

    def test_context_cache_equivalence_and_invalidation(self):
        n=len(self.d);x=np.eye(n,dtype=np.float32)
        pool=np.asarray([i*n+j for i in range(n) for j in range(i+1,n)],dtype=np.int64)
        cache=QIDBRContextCache(2)
        def run(q=0,features=x,visible=None,d=None,mode='average'):
            return qidbr_candidates(self.d if d is None else d,self.visible if visible is None else visible,
                pool,features,q,5,semantic_codes=pool,source_balance=True,rank_mode=mode,context_cache=cache)
        a,info=run();self.assertFalse(info['context_cache_hit'])
        b,info=run();self.assertTrue(info['context_cache_hit']);np.testing.assert_array_equal(a,b)
        b,info=run(q=7);self.assertTrue(info['context_cache_hit'])
        cold,_=qidbr_candidates(self.d,self.visible,pool,x,7,5,semantic_codes=pool,source_balance=True,rank_mode='average')
        np.testing.assert_array_equal(b,cold)
        altered=x.copy();altered[0,1]=1
        self.assertFalse(run(features=altered)[1]['context_cache_hit'])
        self.assertFalse(run(visible=self.visible[1:])[1]['context_cache_hit'])
        self.assertFalse(run(d=np.roll(self.d,1,axis=0))[1]['context_cache_hit'])
        self.assertFalse(run(mode='ordinal')[1]['context_cache_hit'])
        self.assertLessEqual(len(cache.entries),2)
        cache.clear();self.assertEqual(len(cache.entries),0)

    def setUp(self):
        # Four prototype groups; edges make 0/1 neighborhoods semantically alike
        # despite those query nodes having no direct edge.
        d=np.eye(4,dtype=np.float32)[[0,0,1,1,2,2,3,3]]
        self.d=d
        self.visible=np.array([0*8+2,0*8+4,1*8+3,1*8+5,
                               2*8+6,2*8+7,3*8+6,3*8+7],dtype=np.int64)

    def test_candidate_generation_exact_budget_excludes_visible_self_and_isolates(self):
        d=np.vstack([self.d,np.array([.25,.25,.25,.25],dtype=np.float32)])
        visible=np.asarray([(int(c//8)*9+int(c%8)) for c in self.visible]+[6*9+7],dtype=np.int64)
        codes,audit=idbr_semantic_candidates(d,visible,5,topk=2,buckets=2)
        self.assertEqual(len(codes),5)
        self.assertEqual(len(np.unique(codes)),5)
        self.assertTrue(np.all(codes//9<codes%9))
        self.assertEqual(len(np.intersect1d(codes,visible)),0)
        self.assertGreaterEqual(audit['pool_size'],5)
        # Node 8 is truly isolated and cannot be a candidate endpoint.
        self.assertFalse(np.any((codes//9==8)|(codes%9==8)))

    def test_visible_mask_changes_cache_and_candidates_are_deterministic(self):
        cache=IDBRReconstructionCache(2)
        a,info=cache.get(self.d,self.visible,5,2)
        self.assertFalse(info['cache_hit'])
        b,info=cache.get(self.d.copy(),self.visible.copy(),5,2)
        self.assertTrue(info['cache_hit']);np.testing.assert_array_equal(a,b)
        altered=np.setdiff1d(self.visible,np.array([0*8+2]))
        c,info=cache.get(self.d,altered,5,2)
        self.assertFalse(info['cache_hit'])
        self.assertEqual(len(np.intersect1d(c,altered)),0)

    def test_endpoint_capped_candidates_match_budget_and_report_relaxed_cap(self):
        # Soft memberships make a broad pool while the visible graph gives
        # every node neighborhood evidence. The final cap must be explicit.
        n=12;d=np.eye(4,dtype=np.float32)[np.arange(n)%4]
        visible=np.asarray([i*n+j for i in range(n) for j in range(i+1,n)
                           if (j-i) not in (1,2)],dtype=np.int64)
        codes,audit=idbr_semantic_candidates(d,visible,20,topk=3,buckets=4,endpoint_cap=True)
        self.assertEqual(len(codes),20)
        self.assertTrue(audit['endpoint_cap_enabled'])
        self.assertGreaterEqual(audit['endpoint_cap_final'],audit['endpoint_cap_initial'])
        self.assertLessEqual(audit['endpoint_cap_final'],audit['endpoint_cap_initial']+2)
        degree=np.bincount(np.r_[codes//n,codes%n],minlength=n)
        self.assertLessEqual(int(degree.max()),audit['endpoint_cap_final'])
        self.assertEqual(audit['max_candidate_degree'],int(degree.max()))

    def test_qidbr_is_query_conditioned_nonedge_and_degree_capped(self):
        n=len(self.d);x=np.eye(n,dtype=np.float32)
        attrs=np.asarray([i*n+j for i in range(n) for j in range(i+1,n)
                          if (i,j) not in {(0,1),(2,3),(4,5)}],dtype=np.int64)
        visible=np.asarray([0*n+1,2*n+3,4*n+5,0*n+2,1*n+3,4*n+6,5*n+7],dtype=np.int64)
        a,aa=qidbr_candidates(self.d,visible,attrs,x,0,5,topk=2)
        b,ab=qidbr_candidates(self.d,visible,attrs,x,7,5,topk=2)
        self.assertEqual(len(a),5);self.assertEqual(len(b),5)
        self.assertFalse(np.any(np.isin(a,visible)));self.assertFalse(np.any(np.isin(b,visible)))
        self.assertEqual(aa['query'],0);self.assertEqual(ab['query'],7)
        self.assertIn('query-intent',aa['score'])
        self.assertLessEqual(aa['max_candidate_degree'],aa['endpoint_cap_final'])
        self.assertGreater(len(np.setxor1d(a,b)),0)

    def test_qidbr_balanced_reports_adaptive_source_evidence_and_budget(self):
        n=len(self.d);x=np.eye(n,dtype=np.float32)
        attrs=np.asarray([i*n+j for i in range(n) for j in range(i+1,n)
                          if (i,j) not in {(0,1),(2,3),(4,5)}],dtype=np.int64)
        visible=np.asarray([0*n+1,2*n+3,4*n+5,0*n+2,1*n+3,4*n+6,5*n+7],dtype=np.int64)
        semantic,_=idbr_semantic_candidates(self.d,visible,15,topk=2,return_pool=True)
        codes,audit=qidbr_candidates(self.d,visible,attrs,x,0,5,topk=2,
            semantic_codes=semantic,source_balance=True)
        self.assertEqual(len(codes),5)
        self.assertTrue(audit['source_balance_enabled'])
        self.assertGreaterEqual(audit['attribute_weight'],.35)
        self.assertLessEqual(audit['attribute_weight'],.65)
        self.assertLessEqual(audit['max_candidate_degree'],audit['endpoint_cap_final'])

    def test_shared_gmm_assignments_are_normalized_and_deterministic(self):
        rng=np.random.default_rng(7)
        x=np.r_[rng.normal(-2,.1,(20,4)),rng.normal(2,.1,(20,4))].astype(np.float32)
        a,meta=fit_shared_assignments(x,clusters=2,pca_dim=3,seed=3)
        b,_=fit_shared_assignments(x,clusters=2,pca_dim=3,seed=3)
        self.assertEqual(a.shape,(40,2));self.assertTrue(np.isfinite(a).all())
        np.testing.assert_allclose(a.sum(1),1,atol=1e-6)
        np.testing.assert_allclose(a,b,atol=0,rtol=0)
        self.assertGreaterEqual(meta['effective_clusters'],1.9)

    def test_model_requires_prototypes_for_idbr_policy(self):
        x=torch.randn(8,5)
        backbone=JointRelationModel(5,2,hidden=8,intent_dim=8,layers=2,heads=2,mode='equal')
        model=LearnedDualView(backbone,torch.zeros(2),candidate_policy='idbr_semantic',candidate_topk=2)
        edges=[torch.tensor([[0],[1]]) for _ in range(2)]
        full=[np.array([1]),np.array([1])]
        with self.assertRaises(RuntimeError):
            model.repair_inputs(x,edges,full,np.array([2,3]),[np.empty(0,dtype=np.int64)]*2)

    def test_capped_policy_requires_and_restores_prototypes(self):
        x=torch.randn(8,5)
        backbone=JointRelationModel(5,2,hidden=8,intent_dim=8,layers=2,heads=2,mode='equal')
        model=LearnedDualView(backbone,torch.zeros(2),candidate_policy='idbr_semantic_capped',candidate_topk=2)
        with self.assertRaises(ValueError):model.restore_reconstruction_state(None)

    def test_qidbr_balanced_model_routes_through_query_candidates(self):
        x=torch.randn(10,5);backbone=JointRelationModel(5,2,hidden=8,intent_dim=8,layers=2,heads=2,mode='equal')
        model=LearnedDualView(backbone,torch.zeros(2),candidate_policy='qidbr_balanced',candidate_topk=2)
        d=np.eye(4,dtype=np.float32)[np.arange(10)%4]
        model.idbr_assignments=d;model.idbr_metadata={'assignments_sha256':__import__('idbr_reconstruction')._digest(d).hex()}
        edges=[torch.tensor([[0,2,4,6],[1,3,5,7]]) for _ in range(2)]
        proposals=np.asarray([0*10+8,1*10+9,2*10+7,3*10+6],dtype=np.int64)
        full=np.asarray([i*10+j for i in range(10) for j in range(i+1,10)
                         if (i,j) not in {(0,8),(1,9),(2,7),(3,6)}],dtype=np.int64)
        full=[full.copy(),full.copy()]
        model.qidbr_semantic_pools=[dict(visible_codes=a.copy(),budget=1) for a in full]
        model.qidbr_pool_cache={}
        a=model.repair_inputs(x,edges,full,proposals,[np.empty(0,dtype=np.int64)]*2,q=0)
        b=model.repair_inputs(x,edges,full,proposals,[np.empty(0,dtype=np.int64)]*2,q=9)
        self.assertEqual(a[0]['candidate_audit']['policy'],'qidbr_balanced')
        self.assertTrue(a[0]['candidate_audit']['source_balance_enabled'])
        self.assertEqual(b[0]['candidate_audit']['query'],9)
        self.assertEqual(len(a[0]['codes']),len(b[0]['codes']))

if __name__=='__main__':unittest.main()
