"""Sampled IDBR-style distribution-similarity targets for multi-relation graphs.

Each relation gets its own soft clusters. Neighbor-aggregated distributions
induce a row-wise semantic similarity target; live relation embeddings learn
to reproduce that target with a sampled softmax/KL objective.
"""
import numpy as np
import scipy.sparse as sp
import hashlib
import torch
import torch.nn.functional as F

from idbr_distribution import observed_matrices, parameter_identity, graph_identity


def _sample_pairs(matrices, anchors, candidates, seed):
    rng = np.random.RandomState(int(seed))
    outputs=[]
    for r, a in enumerate(matrices):
        degree=np.asarray(a.sum(1)).ravel()
        valid=np.flatnonzero(degree > 0)
        if len(valid) == 0:
            raise ValueError('IDBR semantic relation has no non-isolated nodes')
        count=min(int(anchors),len(valid))
        src=rng.choice(valid,size=count,replace=False)
        cand=np.empty((count,int(candidates)),dtype=np.int64)
        half=max(1,int(candidates)//2)
        for i,q in enumerate(src):
            nbr=a.indices[a.indptr[q]:a.indptr[q+1]]
            nbr=nbr[nbr != q]
            n=min(len(nbr),half)
            if n:
                cand[i,:n]=rng.choice(nbr,size=n,replace=False)
            remaining=int(candidates)-n
            pool=valid[valid != q]
            cand[i,n:]=rng.choice(pool,size=remaining,replace=len(pool)<remaining)
        outputs.append((src,cand))
    return outputs


class RelationSemanticTargets:
    def __init__(self, distributions, valid, pairs, metadata, temperature):
        self.distributions=distributions.detach().cpu().float()
        self.valid=valid.detach().cpu().bool()
        self.pairs=[(torch.as_tensor(a,dtype=torch.long),torch.as_tensor(b,dtype=torch.long)) for a,b in pairs]
        self.metadata=metadata
        self.temperature=float(temperature)
        self._key=None
        self._device_targets=None

    @classmethod
    @torch.no_grad()
    def build_from_encoder(cls,encoder,generator,x,edges,weights,names,clusters=16,pca_dim=32,
                           anchors=256,candidates=128,temperature=.2,seed=314159,
                           reference_intent=None):
        roots=[encoder] + ([generator] if generator is not None else [])
        modes=[(m,m.training) for root in roots for m in root.modules()]
        old_query=getattr(encoder,'distribution_query',None)
        try:
            encoder.eval(); generator.eval()
            if hasattr(encoder,'set_distribution_query'): encoder.set_distribution_query(None)
            intent=(reference_intent.to(x.device) if reference_intent is not None else
                    (generator(x.mean(0)) if generator is not None else x.new_zeros(1)))
            zs=encoder.encode_raw_relations(x,edges,weights,intent)
            return cls.build(zs,edges,names,clusters,pca_dim,anchors,candidates,temperature,seed,x=x)
        finally:
            if hasattr(encoder,'set_distribution_query'): encoder.set_distribution_query(old_query)
            for module,training in modes: module.training=training

    @classmethod
    @torch.no_grad()
    def build(cls, relation_zs, edges, names, clusters=16, pca_dim=32,
              anchors=256, candidates=128, temperature=.2, seed=314159, x=None):
        from sklearn.decomposition import PCA
        from sklearn.mixture import GaussianMixture
        from threadpoolctl import threadpool_limits
        if not relation_zs or len(relation_zs)!=len(edges) or len(edges)<2:
            raise ValueError('IDBR semantic loss requires one representation per relation')
        n=relation_zs[0].shape[0]
        matrices=observed_matrices(edges,n)
        if not 0 < temperature or anchors < 2 or candidates < 4:
            raise ValueError('Invalid IDBR semantic sampling configuration')
        q_list=[]; valid_list=[]; cluster_counts=[]
        with threadpool_limits(limits=1):
            for r,z in enumerate(relation_zs):
                feat=F.normalize(z.detach(),dim=-1).cpu().numpy()
                dim=min(int(pca_dim),feat.shape[1],len(feat)-1)
                reduced=PCA(n_components=dim,svd_solver='randomized',random_state=int(seed+r)).fit_transform(feat)
                k=min(int(clusters),max(2,len(feat)//20))
                gmm=GaussianMixture(n_components=k,covariance_type='diag',reg_covar=1e-5,
                    max_iter=200,n_init=1,random_state=int(seed+r))
                d=gmm.fit(reduced).predict_proba(reduced).astype(np.float32)
                if not gmm.converged_:
                    raise RuntimeError(f'IDBR relation GMM did not converge: {names[r]}')
                degree=np.asarray(matrices[r].sum(1)).ravel()
                valid=degree>0
                q=np.asarray(matrices[r] @ d)
                q/=np.maximum(degree[:,None],1)
                q[~valid]=0
                q_list.append(torch.from_numpy(q.astype(np.float32)))
                valid_list.append(torch.from_numpy(valid))
                cluster_counts.append(int(k))
        pairs=_sample_pairs(matrices,anchors,candidates,seed+7919)
        if x is None:
            x=relation_zs[0]
        ref=hashlib.sha256()
        for z in relation_zs:
            ref.update(z.detach().cpu().contiguous().numpy().tobytes())
        meta=dict(version=1,relations=list(names),clusters=cluster_counts,pca_dim=int(pca_dim),
            graph_identity=graph_identity(x,matrices,names),
            reference_identity=ref.hexdigest(),anchors=int(anchors),candidates=int(candidates))
        return cls(torch.stack(q_list),torch.stack(valid_list),pairs,meta,temperature)

    def loss(self, relation_zs):
        if len(relation_zs)!=len(self.pairs):
            raise ValueError('Semantic relation count mismatch')
        dev,dtype=relation_zs[0].device,relation_zs[0].dtype
        key=(dev,dtype)
        if key!=self._key:
            targets=[]
            for r,(src,cand) in enumerate(self.pairs):
                q=self.distributions[r].to(device=dev,dtype=dtype)
                s=(q[src.to(dev)][:,None,:]*q[cand.to(dev)]).sum(-1).clamp(0,1)
                targets.append(F.softmax(s/self.temperature,dim=-1).detach())
            self._device_targets=targets; self._key=key
        losses=[]; entropies=[]
        for r,(h,(src,cand)) in enumerate(zip(relation_zs,self.pairs)):
            src=src.to(h.device); cand=cand.to(h.device)
            z=F.normalize(h,dim=-1)
            logits=(z[src,None,:]*z[cand]).sum(-1)/self.temperature
            target=self._device_targets[r]
            losses.append(F.kl_div(F.log_softmax(logits,dim=-1),target,reduction='batchmean'))
            entropies.append(float((-(target*target.clamp_min(1e-12).log()).sum(-1)).mean()))
        return torch.stack(losses).mean(),dict(relations=len(losses),losses=[float(x.detach()) for x in losses],
            target_entropy=entropies,anchors=[len(p[0]) for p in self.pairs])

    def export(self):
        return dict(version=1,distributions=self.distributions,valid=self.valid,pairs=self.pairs,
                    metadata=self.metadata,temperature=self.temperature)

    @classmethod
    def restore(cls,state,relations,temperature,x=None,edges=None):
        if state.get('version')!=1 or state.get('metadata',{}).get('relations')!=list(relations) or state.get('temperature')!=temperature:
            raise ValueError('IDBR semantic target checkpoint config mismatch')
        q=state['distributions']; valid=state['valid']; pairs=state['pairs']
        if q.ndim!=3 or valid.shape!=q.shape[:2] or len(pairs)!=q.shape[0] or not torch.isfinite(q).all() or (q<0).any():
            raise ValueError('Invalid saved IDBR semantic targets')
        if x is not None and edges is not None:
            identity=graph_identity(x,observed_matrices(edges,len(x)),relations)
            if state['metadata'].get('graph_identity')!=identity:
                raise ValueError('IDBR semantic target graph identity mismatch')
        return cls(q,valid,pairs,state['metadata'],temperature)
