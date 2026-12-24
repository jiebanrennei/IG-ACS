import copy
import tempfile
import unittest
from pathlib import Path

import numpy as np
import scipy.sparse as sp
import torch

from pathsim_evidence import ObservedPathEvidence
from evidence_feedback import QueryEvidenceFeedback


class PathEvidenceTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        # Two shared intermediate nodes give M01=2, M00=3, M11=2.
        b = np.array([[1,1,1], [1,1,0], [0,1,0], [0,0,0]], dtype=float)
        self.counts = b @ b.T
        sp.save_npz(self.root/'counts.npz', sp.csr_matrix(self.counts))
        binary = (self.counts > 0).astype(float)
        np.fill_diagonal(binary, 0)
        sp.save_npz(self.root/'binary.npz', sp.csr_matrix(binary))
        self.x = torch.tensor([[1.,0], [.9,.1], [.7,.3], [0.,1]])

    def test_exact_pathsim_and_isolated_node(self):
        p = ObservedPathEvidence(self.root, ['counts'], 4, seeds=2)
        expected = np.zeros((4,4))
        for i in range(4):
            for j in range(4):
                denominator = self.counts[i,i]+self.counts[j,j]
                if denominator: expected[i,j] = 2*self.counts[i,j]/denominator
        np.testing.assert_allclose(p.rows(0, np.arange(4)), expected)
        self.assertAlmostEqual(p.rows(0, [0])[0,1], .8)
        f = p.features(self.x, 0)
        self.assertEqual(tuple(f.shape), (4,3))
        self.assertEqual(float(f[3].sum()), 0)
        self.assertEqual(float(f[0].sum()), 0)
        self.assertEqual(float(p.features(self.x, 3).sum()), 0)

    def test_binary_requires_explicit_proxy(self):
        strict = ObservedPathEvidence(self.root, ['binary'], 4)
        self.assertEqual(strict.kinds, ['unavailable'])
        self.assertEqual(float(strict.features(self.x, 0).sum()), 0)
        proxy = ObservedPathEvidence(self.root, ['binary'], 4, fallback='observed_cosine')
        self.assertEqual(proxy.kinds, ['observed_neighbor_cosine_proxy'])
        a = proxy.rows(0, np.arange(4))
        np.testing.assert_allclose(a, a.T)
        self.assertAlmostEqual(a[0,1], .5)
        self.assertTrue(np.all((a >= 0) & (a <= 1+1e-12)))
        self.assertEqual(float(proxy.features(self.x, 0)[3].sum()), 0)

    def test_seed_self_is_not_support_and_cache_tracks_changes(self):
        p = ObservedPathEvidence(self.root, ['counts'], 4, seeds=1)
        f = p.features(self.x, 0)
        # Only pseudo seed is node 1; no other seed can support itself.
        self.assertEqual(float(f[1].sum()), 0)
        self.assertIs(p.features(self.x, 0), f)
        self.x[1] = torch.tensor([0.,1.])
        updated = p.features(self.x, 0)
        self.assertIsNot(updated, f)
        self.assertFalse(torch.equal(updated, f))

    def test_invalid_graph_and_manifest(self):
        p = ObservedPathEvidence(self.root, ['counts'], 4)
        other = ObservedPathEvidence(self.root, ['counts'], 4)
        self.assertEqual(p.manifest, other.manifest)
        self.counts[0,1] = -1
        sp.save_npz(self.root/'bad.npz', sp.csr_matrix(self.counts))
        with self.assertRaises(ValueError):
            ObservedPathEvidence(self.root, ['bad'], 4)
        with self.assertRaises(ValueError):
            ObservedPathEvidence(self.root, ['counts'], 5)

    def test_feedback_gradients_budget_and_state_roundtrip(self):
        torch.manual_seed(3)
        provider = ObservedPathEvidence(self.root, ['counts','binary'], 4, seeds=2)
        module = QueryEvidenceFeedback(2,8,4,fraction=.5,strength=.2,path_provider=provider)
        fused = torch.randn(4,8, requires_grad=True)
        intent = torch.randn(4, requires_grad=True)
        zs = [torch.randn(4,8), torch.randn(4,8)]
        result = module(self.x,zs,fused,intent,0)
        result.square().mean().backward()
        self.assertGreater(float(module.gate.weight.grad.abs().sum()), 0)
        self.assertTrue(torch.isfinite(intent.grad).all())
        self.assertTrue(torch.equal(result[0], fused[0]))
        self.assertTrue(torch.equal(result[3], fused[3]))
        self.assertLessEqual(module.last_stats['selected'], 2)
        self.assertTrue(torch.all((result-fused).norm(dim=-1) <= .2*fused.norm(dim=-1)+1e-6))
        restored = QueryEvidenceFeedback(2,8,4,fraction=.5,strength=.2,path_provider=provider)
        restored.load_state_dict(copy.deepcopy(module.state_dict()))
        torch.testing.assert_close(restored(self.x,zs,fused,intent,0), result)
        self.assertTrue(torch.equal(module(self.x,zs,fused,intent,0,scale=0), fused))

    def test_integrated_two_view_training(self):
        from multi_relation_fusion import MultiRelationEncoder
        from ig_model import IntentContrastiveModel, QueryIntentGenerator
        torch.manual_seed(7)
        provider = ObservedPathEvidence(self.root, ['counts','binary'], 4,
                                        fallback='observed_cosine', seeds=2)
        encoder = MultiRelationEncoder(2,8,torch.nn.PReLU(),4,2,heads=2,
                    icra_heads=2,icra_dim=8,evidence_feedback=True,path_provider=provider)
        model = IntentContrastiveModel(encoder,8,8,4)
        generator = QueryIntentGenerator(2,4)
        encoder.set_feedback_query(0)
        edges = torch.tensor([[0,1,1,2,0,2],[1,0,2,1,2,0]])
        opt = torch.optim.Adam(list(model.parameters())+list(generator.parameters()),lr=.01)
        before = encoder.feedback.gate.weight.detach().clone()
        intent = generator(self.x[0])
        za = model(self.x,[edges,edges],[torch.ones(6),torch.ones(6)*.7],intent)
        zb = model(self.x,[edges,edges],[torch.ones(6)*.8,torch.ones(6)],intent)
        loss = model.contrastive_loss(za,zb)
        loss.backward()
        self.assertTrue(torch.isfinite(loss))
        self.assertGreater(float(encoder.feedback.gate.weight.grad.abs().sum()),0)
        opt.step()
        self.assertFalse(torch.equal(before,encoder.feedback.gate.weight))


if __name__ == '__main__':
    unittest.main()
