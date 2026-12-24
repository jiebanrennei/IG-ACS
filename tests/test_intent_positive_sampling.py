import unittest
import numpy as np
import scipy.sparse as sp
import torch
from intent_positive_sampling import (pathsim, make_target_groups, row_normalize,
                                      stable_semantic, attribute_evidence, cosine_rows)
from joint_relation_training import ranking_loss


class SamplingTests(unittest.TestCase):
    def test_pathsim_uses_true_self_counts(self):
        b=sp.csr_matrix([[1.,1.,0.],[1.,0.,0.],[0.,0.,0.]])
        s=pathsim(b).toarray()
        self.assertAlmostEqual(s[0,1],2/3)
        self.assertTrue(np.all(np.diag(s)==0))
        self.assertTrue(np.all(s[2]==0))

    def test_semantic_positives_need_no_path_and_controls_are_matched(self):
        # Two semantic groups; each structural graph consists only of isolated pairs.
        n=24; b=np.zeros((n,n//2))
        for i in range(n):b[i,i//2]=1
        d=np.repeat(np.eye(2),n//2,axis=0)
        groups,audit=make_target_groups([pathsim(sp.csr_matrix(b))],[[d,d.copy()]],
            range(n),.5,neighbors=12,extra=3,negatives=4,seed=3)
        self.assertTrue(groups['pathsim'])
        self.assertGreater(sum(a['intent_without_path'] for a in audit['queries']),0)
        for q,base in groups['pathsim'].items():
            real,shuffle=groups['intent'][q],groups['shuffle'][q]
            self.assertEqual(real['negative'],base['negative'])
            self.assertEqual(shuffle['negative'],base['negative'])
            self.assertEqual(len(real['semantic']),len(shuffle['semantic']))
            self.assertEqual(real['positive_weights'],shuffle['positive_weights'])
            for t in (base,real,shuffle):
                self.assertNotIn(q,t['positive']+t['negative'])
                self.assertFalse(set(t['positive'])&set(t['negative']))
        again,_=make_target_groups([pathsim(sp.csr_matrix(b))],[[d,d.copy()]],
            range(n),.5,neighbors=12,extra=3,negatives=4,seed=3)
        self.assertEqual(groups,again)

    def test_confidence_gradient_and_missing_distribution(self):
        scores=torch.zeros(4,requires_grad=True)
        ranking_loss(scores,dict(positive=[0,1],positive_weights=[1.,.5],negative=[2])).backward()
        self.assertAlmostEqual(float(scores.grad[0]/scores.grad[1]),2.)
        self.assertEqual(float(scores.grad[3]),0.)
        self.assertTrue(np.isfinite(row_normalize(np.zeros((2,3)))).all())

    def test_uninformative_evidence_is_not_confident(self):
        d=np.ones((8,2))
        _,support,confidence=stable_semantic([[d,d.copy()]],7,confidence=True)
        self.assertGreater(support.nnz,0)
        self.assertTrue(np.allclose(confidence.toarray(),0,atol=1e-5))
        self.assertTrue(np.all(attribute_evidence(cosine_rows(d),0,[1,2])==0))
        self.assertTrue(np.all(attribute_evidence(np.zeros((8,2)),0,[1,2])==0))

    def test_confidence_preserves_v1_and_matched_controls(self):
        n=24;b=np.zeros((n,n//2))
        for i in range(n):b[i,i//2]=1
        d=np.repeat(np.eye(2),n//2,axis=0)
        paths=[pathsim(sp.csr_matrix(b))]; distributions=[[d,d.copy()]]
        settings=dict(neighbors=12,extra=3,negatives=4,seed=3)
        old,_=make_target_groups(paths,distributions,range(n),.5,**settings)
        new,audit=make_target_groups(paths,distributions,range(n),.5,
                                    attributes=d,confidence=True,**settings)
        for variant in old: self.assertEqual(old[variant],new[variant])
        positive_mass=0
        for q in old['intent']:
            real=new['intent_confidence'][q];shuffle=new['shuffle_confidence'][q]
            self.assertEqual(real['positive'],old['intent'][q]['positive'])
            self.assertEqual(shuffle['positive'],old['shuffle'][q]['positive'])
            self.assertEqual(real['negative'],shuffle['negative'])
            self.assertEqual(real['positive_weights'],shuffle['positive_weights'])
            base=len(real['structural']);w=np.array(real['positive_weights'][base:])
            self.assertTrue(((w>=0)&(w<=.5)).all())
            self.assertTrue((np.array(real['positive_weights'][:base])==1).all())
            positive_mass+=w.sum()
        self.assertGreater(positive_mass,0)
        zero,_=make_target_groups(paths,distributions,range(n),.5,
                                 attributes=np.zeros_like(d),confidence=True,**settings)
        for q,t in zero['intent_confidence'].items():
            scores=torch.linspace(-1,1,n,requires_grad=True)
            loss=ranking_loss(scores,t); loss.backward()
            self.assertAlmostEqual(float(loss),float(ranking_loss(scores,old['pathsim'][q])),places=6)
            self.assertTrue(torch.all(scores.grad[t['semantic']]==0))
        with self.assertRaises(ValueError):
            make_target_groups(paths,distributions,range(n),.5,confidence=True,**settings)

    def test_zero_weights_and_invalid_weights(self):
        scores=torch.zeros(3,requires_grad=True)
        ranking_loss(scores,dict(positive=[0,1],positive_weights=[1.,0.],negative=[2])).backward()
        self.assertEqual(float(scores.grad[1]),0.)
        for weights in ([0.,0.],[1.,-1.],[1.,float('nan')]):
            with self.assertRaises(ValueError):
                ranking_loss(scores,dict(positive=[0,1],positive_weights=weights,negative=[2]))

if __name__=='__main__':unittest.main()
