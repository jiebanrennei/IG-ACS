"""Sparse observed-relation evidence. Never reads clean graph or attack truth."""
from pathlib import Path
import hashlib
import numpy as np
import scipy.sparse as sp
from scipy.stats import rankdata
import torch


class ObservedPathEvidence:
    def __init__(self, directory, names, num_nodes, fallback='unavailable', seeds=8):
        if fallback not in ('unavailable','observed_cosine') or seeds < 1:
            raise ValueError('Invalid evidence options')
        self.matrices, self.kinds, self.manifest, self.valid_nodes = [], [], [], []
        self.seeds = seeds
        for name in names:
            path = Path(directory) / (name+'.npz')
            a = sp.load_npz(path).tocsr().astype(np.float64)
            a.sum_duplicates(); a.eliminate_zeros()
            if a.shape != (num_nodes,num_nodes) or not np.isfinite(a.data).all() or np.any(a.data<0) or (a-a.T).nnz:
                raise ValueError('Invalid symmetric observed relation: '+str(path))
            coo=a.tocoo(); d=a.diagonal()
            # Conservative eligibility: do not silently interpret binarized
            # matrices as path counts. Matrix checks cannot prove provenance.
            counts = bool(a.nnz and np.any(a.data>1) and
                          np.allclose(a.data,np.round(a.data)) and
                          np.all(d[coo.row]>0) and np.all(d[coo.col]>0) and
                          np.all(2*coo.data<=d[coo.row]+d[coo.col]+1e-8))
            if counts:
                values=2*coo.data/(d[coo.row]+d[coo.col])
                matrix=sp.csr_matrix((values,(coo.row,coo.col)),shape=a.shape)
                kind='pathsim_count_compatible'
                valid = d > 0
            elif fallback=='observed_cosine':
                a=a-sp.diags(a.diagonal()); a.eliminate_zeros()
                norm=np.sqrt(np.asarray(a.multiply(a).sum(1)).ravel())
                inv=np.divide(1.,norm,out=np.zeros_like(norm),where=norm>0)
                matrix=sp.diags(inv).dot(a).tocsr()
                kind='observed_neighbor_cosine_proxy'
                valid = norm > 0
            else:
                matrix=sp.csr_matrix(a.shape); kind='unavailable'
                valid = np.zeros(num_nodes, dtype=bool)
            self.matrices.append(matrix); self.kinds.append(kind)
            self.valid_nodes.append(valid)
            self.manifest.append(dict(relation=name,kind=kind,sha256=hashlib.sha256(path.read_bytes()).hexdigest()))
        self.cache=None

    @property
    def dimension(self):
        return 3*len(self.matrices)

    def rows(self, r, nodes):
        a=self.matrices[r]
        if self.kinds[r]=='observed_neighbor_cosine_proxy':
            return (a[nodes]@a.T).toarray()
        return a[nodes].toarray()

    def features(self, x, query):
        # Retain tensor identity and version: allocator address reuse or
        # in-place feature updates must not silently reuse stale evidence.
        key=(int(query),x._version)
        if self.cache is not None and self.cache[0]==key and self.cache[1] is x:
            return self.cache[2]
        q=int(query); n=x.size(0)
        with torch.no_grad():
            xn=torch.nn.functional.normalize(x,dim=-1)
            attr=(xn@xn[q]).cpu().numpy()
        pool=np.arange(n); pool=pool[pool!=q]
        seeds=pool[np.lexsort((pool,-attr[pool]))[:min(self.seeds,n-1)]]
        cols=[]
        for r,kind in enumerate(self.kinds):
            valid = self.valid_nodes[r]
            relation_seeds = seeds[valid[seeds]]
            nodes=np.concatenate(([q],relation_seeds))
            values=self.rows(r,nodes)
            support=np.zeros(n); denominator=np.full(n,len(relation_seeds),dtype=float)
            if len(relation_seeds):
                for i,s in enumerate(relation_seeds):
                    values[i+1,s]=0
                support=values[1:].sum(0)
                denominator[relation_seeds]-=1
                support=np.divide(support,denominator,out=np.zeros(n),where=denominator>0)
            direct=values[0]; direct[q]=0
            # One availability channel covers both direct and seed evidence.
            # Conservatively require both, and never interpret isolation as
            # counter-evidence. Self support is excluded above.
            available=valid & valid[q] & (denominator>0)
            available[q]=False
            direct[~available]=0
            support[~available]=0
            # Zero support remains zero; calibrate positive evidence within
            # relation/query. No arbitrary cross-space cosine subtraction.
            def calibrate(v):
                out=np.zeros(n); pos=v>0
                if pos.any(): out[pos]=rankdata(v[pos],method='average')/pos.sum()
                return out
            cols.extend([calibrate(direct),calibrate(support),available])
        result=torch.as_tensor(np.stack(cols,axis=1),dtype=x.dtype,device=x.device)
        self.cache=(key,x,result)
        return result
