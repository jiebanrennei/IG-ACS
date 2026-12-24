import copy
import unittest
from unittest.mock import patch
import numpy as np
import torch
import run_raw as r

class RawAdapterTests(unittest.TestCase):
    def test_chunked_adversary_values_and_gradients_match_native(self):
        torch.manual_seed(4)
        enc=r.models.Encoder(3,4,torch.nn.PReLU(),num_layers=2)
        native=r.models.AdversarialModel(enc,4,8,3)
        chunked=r.ChunkedAdversary(copy.deepcopy(enc),4,8,3)
        chunked.load_state_dict(native.state_dict())
        upper=torch.tensor([[0,1,2],[1,2,3]])
        ei=torch.cat((upper,upper.flip(0)),dim=1);x=torch.randn(4,3);w=torch.ones(6)
        a=native(x,ei,w);b=chunked(x,ei,w)
        for key in ('upper_edge_logits','lower_edge_logits'):torch.testing.assert_close(a[key],b[key])
        mse=torch.nn.functional.mse_loss(a['upper_edge_fea'],a['lower_edge_fea'])
        torch.testing.assert_close(mse,b['edge_mse'])
        (a['upper_edge_logits'].sum()+a['lower_edge_logits'].sum()+mse).backward()
        (b['upper_edge_logits'].sum()+b['lower_edge_logits'].sum()+b['edge_mse']).backward()
        for p,q in zip(native.parameters(),chunked.parameters()):
            if p.grad is not None:torch.testing.assert_close(p.grad,q.grad,rtol=1e-4,atol=1e-6)

    def test_metrics_exclude_query_and_empty_arr(self):
        with patch.object(r.search,'community_search',side_effect=[[0,1,3],[3,4]]):
            result=r.evaluate(torch.eye(5),np.array([0,0,0,1,1]),np.array([0,3]),np.array([[0,1]]),.2)
        self.assertEqual(result['results']['f1'],75.)
        self.assertEqual(result['results']['arr'],100.)
        self.assertEqual(result['results']['arr_valid_queries'],1)
        self.assertIsNone(result['predictions'][1]['metrics']['arr'])
        self.assertNotIn(0,result['predictions'][0]['nodes'])

if __name__=='__main__':unittest.main()
