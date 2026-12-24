import unittest
import numpy as np
import torch
from prototype_search import prototype_scores,connected_order
from search_refinement import connected

class PrototypeTests(unittest.TestCase):
    def test_score_distribution_and_seeds(self):
        x=torch.tensor([[1.,0.],[1.,.1],[.1,1.],[0.,1.]])
        base=np.array([1.,.8,.6,.2])
        scores,seeds=prototype_scores(0,base,x,x,{1,2},2,.3)
        np.testing.assert_array_equal(np.sort(scores),np.sort(base))
        self.assertEqual(seeds,[0,1])
        off,_=prototype_scores(0,base,x,x,{1,2},2,0)
        np.testing.assert_array_equal(base,off)
    def test_all_prefixes_connected_and_budget(self):
        adj=[{1},{0,2,3},{1,4},{1},{2}]
        order=connected_order(0,np.array([1.,.1,.3,.9,.7]),adj,5)
        self.assertEqual(order,[0,1,3,2,4])
        self.assertEqual(len(set(order)),5)
        for k in range(1,6):
            self.assertTrue(connected(set(order[:k]),adj,0))
        self.assertEqual(len(connected_order(0,np.ones(5),adj,2)),2)
    def test_isolated_query(self):
        self.assertEqual(connected_order(0,np.ones(3),[set(),{2},{1}],3),[0])

if __name__=='__main__':
    unittest.main()
