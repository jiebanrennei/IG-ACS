import unittest
from unittest.mock import patch
import numpy as np
import torch
import run_raw


class RawAdapterTests(unittest.TestCase):
    def test_query_macro_metrics_exclude_query_and_empty_arr(self):
        labels=np.array([0,0,0,1,1])
        with patch.object(run_raw,'GlobalSearch',side_effect=[[0,1,3],[3,4]]):
            result=run_raw.evaluate(np.eye(5),labels,np.array([0,3]),np.array([[0,1]]))
        summary=result['results']
        self.assertAlmostEqual(summary['precision'],75.)
        self.assertAlmostEqual(summary['recall'],75.)
        self.assertAlmostEqual(summary['f1'],75.)
        self.assertAlmostEqual(summary['jaccard'],(1/3+1)*50)
        self.assertEqual(summary['arr'],100.)
        self.assertEqual(summary['arr_valid_queries'],1)
        self.assertIsNone(result['predictions'][1]['metrics']['arr'])
        self.assertNotIn(0,result['predictions'][0]['nodes'])
        self.assertNotIn('acs',summary)

    def test_vectorized_hops_and_dense_mask_match_native_sparse(self):
        torch.manual_seed(0)
        a=torch.tensor([[0.,1.,0.,0.],[1.,0.,1.,0.],[0.,1.,0.,0.],[0.,0.,0.,0.]])
        x=torch.randn(4,3);s=a.to_sparse()
        native=run_raw.utils.re_features(s,x,2)
        torch.testing.assert_close(native,torch.stack([x,a@x,a@a@x],dim=1))
        torch.testing.assert_close(run_raw.utils.conductance_hop(s,2),run_raw.utils.conductance_hop(a,2))


if __name__=='__main__':unittest.main()
