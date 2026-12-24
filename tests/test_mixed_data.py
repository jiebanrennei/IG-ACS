import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
import scipy.sparse as sp

from scripts.generate_mixed_data import binary_graph, generate, perturb, sample_nonedges


class MixedDataTests(unittest.TestCase):
    def graph(self):
        rng = np.random.default_rng(7)
        a = sp.csr_matrix(np.triu(rng.random((30, 30)) < .4, 1))
        return a.maximum(a.T)

    def test_exact_budget_replay_and_original_nonedge_insertion(self):
        a = self.graph()
        x, y, deleted, added = perturb(a, 42)
        _, replay, d2, a2 = perturb(a, 42)
        self.assertEqual(len(deleted), (x.nnz//2)//20)
        self.assertEqual(len(added), len(deleted))
        self.assertEqual(x.nnz, y.nnz)
        self.assertEqual((y != replay).nnz, 0)
        np.testing.assert_array_equal(deleted, d2)
        np.testing.assert_array_equal(added, a2)
        self.assertFalse(np.asarray(x[added[:,0],added[:,1]]).any())
        self.assertFalse(set(map(tuple,added)) & set(map(tuple,deleted)))

    def test_nonedges_exact_complement_dense_and_sparse(self):
        for n in (2, 5, 12):
            for density in (0., .3, .95, 1.):
                rng = np.random.default_rng(17)
                a = binary_graph(sp.csr_matrix(np.triu(rng.random((n,n)) < density, 1)))
                expected = {(u,v) for u in range(n) for v in range(u+1,n) if a[u,v] == 0}
                actual = sample_nonedges(a,len(expected),rng)
                self.assertEqual(set(map(tuple,actual)),expected)
                with self.assertRaises(ValueError):
                    sample_nonedges(a,len(expected)+1,rng)

    def test_saved_relation_and_records_match_and_other_files_preserved(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); source = root/'source'; source.mkdir()
            sp.save_npz(source/'pap.npz', self.graph())
            sp.save_npz(source/'psp.npz', sp.eye(30,format='csr'))
            sp.save_npz(source/'p_feat.npz',sp.eye(30,format='csr'))
            np.save(source/'labels.npy', np.arange(30)%3)
            output = root/'out'
            generate('ACM',source,output,42,True)
            self.assertFalse(output.exists())
            generate('ACM',source,output,42,False)
            info = json.loads((output/'mask_info.json').read_text())
            self.assertTrue(info['validated'])
            for name in ('psp.npz','p_feat.npz','labels.npy'):
                self.assertEqual((source/name).read_bytes(),(output/name).read_bytes())
            self.assertEqual(info['union_edges_deleted'],info['num_edges_deleted'])
            self.assertEqual(info['union_edges_added'],info['num_edges_added'])
            with self.assertRaises(FileExistsError):
                generate('ACM',source,output,42,False)


if __name__ == '__main__':
    unittest.main()
