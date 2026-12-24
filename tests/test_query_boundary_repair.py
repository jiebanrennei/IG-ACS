import unittest
import numpy as np
import scipy.sparse as sp
from query_boundary_repair import repair, core_evidence, boundary_pool, metrics, evidence_variants


class BoundaryTests(unittest.TestCase):
    def setUp(self):
        self.adj=[{1},{0,2,3},{1},{1,4},{3}]
        self.base=np.array([1.,.8,.1,.9,.95])
        self.counts=np.full((2,5),2.)

    def test_zero_budget_exact_bypass(self):
        c={0,1,2}
        out,stats=repair(0,c,self.adj,self.base,np.arange(5.),self.counts,[0],[1,2],[3,4],max_edits=0)
        self.assertEqual(out,c);self.assertEqual(stats['operations'],[])

    def test_add_requires_connection(self):
        e=np.array([1,.2,.2,.1,.9])
        out,stats=repair(0,{0,1,2},self.adj,self.base,e,self.counts,[0],[1,2],[4],mode='add')
        self.assertEqual(out,{0,1,2})

    def test_add_budget_and_query_preservation(self):
        e=np.array([1,.2,.2,.9,.95])
        out,stats=repair(0,{0,1,2},self.adj,self.base,e,self.counts,[0],[1,2],[3,4],max_edits=1,mode='add')
        self.assertEqual(out,{0,1,2,3});self.assertEqual(len(stats['operations']),1)

    def test_remove_cannot_cut_articulation(self):
        e=np.array([1,0,.9,.8,.9]);base=np.array([1.,0,.8,.9,.9])
        out,_=repair(0,{0,1,2},self.adj,base,e,self.counts,[0],[1,2],[3,4],mode='remove')
        self.assertIn(1,out)

    def test_remove_leaf_and_allow_no_op(self):
        e=np.array([1,.7,0,.9,.9])
        out,_=repair(0,{0,1,2},self.adj,self.base,e,self.counts,[0,1],[1,2],[3,4],mode='remove')
        self.assertEqual(out,{0,1})
        out,_=repair(0,{0,1,2},self.adj,self.base,np.ones(5),self.counts,[0],[1,2],[3,4])
        self.assertEqual(out,{0,1,2})

    def test_disconnected_baseline_skipped(self):
        out,stats=repair(0,{0,2},self.adj,self.base,np.ones(5),self.counts,[0],[2],[3,4])
        self.assertEqual(stats['status'],'skipped_disconnected_baseline')

    def test_evidence_can_add_weak_structure_node_without_core_links(self):
        base=np.array([1.,.8,.7,.01,.02])
        evidence=np.array([1.,.2,.2,.9,.1])
        args=(0,{0,1,2},self.adj,base,evidence,np.zeros((2,5)),[0],[1,2],[3,4])
        old,_=repair(*args,mode='add')
        new,stats=repair(*args,mode='add',policy='evidence')
        self.assertEqual(old,{0,1,2})
        self.assertEqual(new,{0,1,2,3})
        self.assertEqual(stats['gates']['eligible'],1)

    def test_evidence_removes_high_base_leaf_but_preserves_core(self):
        base=np.array([1.,.9,.95,.1,.1])
        evidence=np.array([1.,0.,0.,.9,.9])
        args=(0,{0,1,2},self.adj,base,evidence,self.counts,[0,1],[1,2],[3,4])
        old,_=repair(*args,mode='remove')
        new,stats=repair(*args,mode='remove',policy='evidence')
        self.assertEqual(old,{0,1,2})
        self.assertEqual(new,{0,1})
        self.assertEqual(stats['gates']['protected_rejected'],1)

    def test_evidence_still_rejects_disconnection_and_ties(self):
        args=(0,{0,1,2},self.adj,self.base,np.array([1.,.2,.2,.1,.9]),
              self.counts,[0],[1,2],[4])
        out,stats=repair(*args,mode='add',policy='evidence')
        self.assertEqual(out,{0,1,2})
        self.assertEqual(stats['gates']['connectivity_rejected'],1)
        out,_=repair(0,{0,1,2},self.adj,self.base,np.ones(5),self.counts,
                     [0],[1,2],[3,4],policy='evidence')
        self.assertEqual(out,{0,1,2})

    def test_pseudo_core_no_self_support_isolate(self):
        a=sp.csr_matrix([[0,1,0],[1,0,0],[0,0,0]])
        core,f,c,d=core_evidence({0,1,2},0,np.array([1,.8,.2]),[a],2)
        self.assertEqual(core,[0,1]);np.testing.assert_array_equal(c,[[1,1,0]])
        self.assertEqual(f[0,2],0)

    def test_pool_disjoint_and_query_excluded(self):
        inside,outside,_=boundary_pool(0,{0,1,2},self.base,self.base,self.base,2)
        self.assertNotIn(0,inside);self.assertFalse(set(inside)&set(outside))
        self.assertEqual(set(outside),{3,4})

    def test_metrics_exclude_query(self):
        self.assertEqual(metrics({0,1},[0,0,1],0)['f1'],1.)

    def test_evidence_cluster_permutation_invariant(self):
        d=np.array([[1.,0],[.8,.2],[0,1],[.1,.9],[.5,.5]])
        p=np.stack([d,d]);degree=np.ones((2,5));fractions=np.zeros((2,5))
        a,_=evidence_variants(self.base,fractions,degree,d,p,0,2)
        b,_=evidence_variants(self.base,fractions,degree,d[:,::-1],p[:,:,::-1],0,2)
        np.testing.assert_allclose(a['distribution'],b['distribution'])
        self.assertFalse(np.allclose(a['distribution'],a['mismatch']))


if __name__=='__main__': unittest.main()
