import unittest
from unittest.mock import patch
import numpy as np
import scipy.sparse as sp
import torch
import run_raw as r

class RawAdapterTests(unittest.TestCase):
    def test_metrics_exclude_query_and_empty_recovery_target(self):
        with patch.object(r,'optimized_community_search',side_effect=[(np.array([0,1,3]),3),(np.array([3,4]),2)]):
            result=r.evaluate(np.eye(5),np.array([0,0,0,1,1]),np.array([0,3]),sp.eye(5),np.array([[0,1]]),.2,torch.device('cpu'))
        self.assertEqual(result['results']['f1'],75.)
        self.assertEqual(result['results']['arr'],100.)
        self.assertEqual(result['results']['arr_valid_queries'],1)
        self.assertIsNone(result['predictions'][1]['metrics']['arr'])
        self.assertNotIn(0,result['predictions'][0]['nodes'])

    def test_observed_imdb_counts_restore_pathsim(self):
        b=sp.csr_matrix([[1.,1.,0.],[1.,0.,1.],[0.,0.,0.]])
        full=b@b.T;off=full.copy();off.setdiag(0);off.eliminate_zeros()
        expected,_=r.safe_pathsim([full],[full.diagonal()],.4)
        actual,_=r.safe_pathsim([off],[np.asarray(b.sum(1)).ravel()],.4)
        self.assertEqual((expected!=actual).nnz,0)
        self.assertEqual(actual.nnz,2)

    def test_actual_relation_view_uses_perturbed_source(self):
        data,labels,queries,source=r.observed_data('ACM','random-mixed')
        observed=sp.load_npz(source/'adj.npz')
        clean=sp.load_npz(r.ROOT/'datasets/acm/adj.npz')
        self.assertEqual((data['relation_adj']!=observed).nnz,0)
        self.assertGreater((data['relation_adj']!=clean).nnz,0)
        self.assertEqual(len(set(queries)),150)

if __name__=='__main__':unittest.main()
