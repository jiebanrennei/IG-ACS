"""Sparse IDBR-inspired semantic nonedge proposals for the dual-view repair graph.

Soft prototype memberships are shared across all projected relations. Relation-
specific neighborhood distributions are recomputed from only the currently
visible graph before proposing nonedges. This is an adaptation, not IDBR's
original bipartite interaction reconstruction objective.
"""
from collections import OrderedDict
import hashlib
import numpy as np
import scipy.sparse as sp


def _digest(a):
    a=np.ascontiguousarray(a)
    h=hashlib.sha256();h.update(str((a.shape,a.dtype.str)).encode());h.update(a.tobytes())
    return h.digest()


def _visible_adjacency(codes,n):
    codes=np.asarray(codes,dtype=np.int64)
    if codes.ndim!=1 or (len(codes) and (codes.min()<0 or codes.max()>=n*n)):
        raise ValueError('Invalid visible edge codes')
    u,v=codes//n,codes%n
    if np.any(u>=v) or len(np.unique(codes))!=len(codes):
        raise ValueError('Expected unique canonical non-self edge codes')
    a=sp.csr_matrix((np.ones(len(codes),np.float32),(u,v)),shape=(n,n))
    return a.maximum(a.T)


def idbr_semantic_candidates(assignments,visible_codes,budget,topk=5,buckets=64,endpoint_cap=False,return_pool=False):
    """Build a deterministic, bounded pool from IDBR-style neighbor distributions.

    For each node, p_i is the mean soft assignment of its currently visible
    relation neighbors. Prototype buckets avoid constructing an N x N matrix.
    Candidate edges rank by Bhattacharyya similarity between p_i and p_j.
    Endpoint scores are symmetric. Existing visible edges and self-pairs are
    always excluded. Buckets are an approximate retrieval policy, not exact kNN.
    """
    d=np.asarray(assignments,dtype=np.float32)
    n=len(d)
    if d.ndim!=2 or d.shape[1]<2 or not np.isfinite(d).all() or (d<0).any() or not np.allclose(d.sum(1),1,atol=1e-5):
        raise ValueError('Assignments must be normalized soft memberships')
    if budget<0 or int(budget)!=budget or not 1<=topk<n or buckets<1:
        raise ValueError('Invalid semantic candidate budget/configuration')
    a=_visible_adjacency(visible_codes,n)
    deg=np.asarray(a.sum(1)).ravel()
    p=np.asarray(a@d,dtype=np.float32)/np.maximum(deg[:,None],1)
    valid=deg>0
    # Isolates have no neighborhood evidence and cannot donate candidates.
    p[~valid]=0
    p/=np.maximum(p.sum(1,keepdims=True),1e-12)
    root=np.sqrt(p)
    width=min(n-1,max(2*int(topk),int(np.ceil(2*int(budget)/max(n,1)))))
    if endpoint_cap or return_pool:
        # A wider per-node retrieval pool gives the b-matching selector enough
        # alternative endpoints to meet its global budget without concentrating
        # edges on the same frequent prototypes.
        width=min(n-1,max(width,int(np.ceil(8*int(budget)/max(int(valid.sum()),1)))))
    if budget==0:return np.empty(0,dtype=np.int64),dict(pool_size=0,valid_nodes=int(valid.sum()),isolated_nodes=int((~valid).sum()),candidate_width=width)
    best=None;bucket_size=min(n,max(int(buckets),int(np.ceil(4*budget/max(n*d.shape[1],1)))))
    while True:
        proto_buckets=[]
        for k in range(d.shape[1]):
            order=np.lexsort((np.arange(n),-p[:,k]))
            proto_buckets.append(order[:bucket_size])
        pool={}
        for i in np.flatnonzero(valid):
            proto_order=np.lexsort((np.arange(d.shape[1]),-p[i]))[:min(3,d.shape[1])]
            cand=np.unique(np.concatenate([proto_buckets[k] for k in proto_order]))
            cand=cand[(cand!=i)&valid[cand]]
            if not len(cand):continue
            nbr=a.indices[a.indptr[i]:a.indptr[i+1]]
            cand=cand[~np.isin(cand,nbr,assume_unique=False)]
            if not len(cand):continue
            sim=root[cand]@root[i]
            order=np.lexsort((cand,-sim))[:width]
            for j,score in zip(cand[order],sim[order]):
                code=min(int(i),int(j))*n+max(int(i),int(j))
                if score>pool.get(code,-1):pool[code]=float(score)
        best=pool
        if len(pool)>=budget:break
        if bucket_size>=n:
            if width>=n-1:break
            width=min(n-1,width*2)
        else:bucket_size=min(n,bucket_size*2)
    if best is None or len(best)<budget:
        raise ValueError(f'IDBR semantic candidate pool too small: {0 if best is None else len(best)} < {budget}')
    codes=np.fromiter(best.keys(),dtype=np.int64,count=len(best))
    scores=np.fromiter(best.values(),dtype=np.float64,count=len(best))
    order=np.lexsort((codes,-scores))
    cap_initial=max(1,int(np.ceil(2*int(budget)/max(int(valid.sum()),1))))
    cap=cap_initial
    if return_pool:
        selected=order
    elif endpoint_cap:
        # Greedy b-matching: retain the highest-scoring semantic edges subject
        # to a per-node degree cap. Increase the cap only if the sparse pool
        # cannot fill the exact reconstruction budget.
        selected=[]
        while len(selected)<int(budget):
            degree=np.zeros(n,dtype=np.int64);selected=[]
            for ix in order:
                u,v=divmod(int(codes[ix]),n)
                if degree[u]>=cap or degree[v]>=cap:continue
                selected.append(int(ix));degree[u]+=1;degree[v]+=1
                if len(selected)==int(budget):break
            if len(selected)<int(budget):
                cap+=1
                if cap>int(budget):
                    raise ValueError('Could not satisfy IDBR endpoint-capped reconstruction budget')
        selected=np.asarray(selected,dtype=np.int64)
    else:
        selected=order[:int(budget)]
    result=np.sort(codes[selected])
    incident=np.bincount(np.r_[result//n,result%n],minlength=n)
    entropy=-(p*np.log(np.maximum(p,1e-12))).sum(1)
    candidate_degree=incident[valid]
    audit=dict(pool_size=len(best),selected=len(result),requested_budget=int(budget),valid_nodes=int(valid.sum()),
        isolated_nodes=int((~valid).sum()),candidate_width=width,prototype_buckets=bucket_size,
        mean_normalized_entropy=float(entropy[valid].mean()/np.log(d.shape[1])) if valid.any() else 0.,
        selected_score_min=float(scores[selected].min()),selected_score_max=float(scores[selected].max()),
        selected_endpoint_coverage=int((incident>0).sum()),max_candidate_degree=int(incident.max()),
        candidate_degree_p50=float(np.quantile(candidate_degree,.50)) if len(candidate_degree) else 0.,
        candidate_degree_p90=float(np.quantile(candidate_degree,.90)) if len(candidate_degree) else 0.,
        endpoint_cap_enabled=bool(endpoint_cap),endpoint_cap_initial=cap_initial if endpoint_cap else None,
        endpoint_cap_final=cap if endpoint_cap else None,
        score='Bhattacharyya similarity of visible-neighbor soft prototype distributions',
        assignments_sha256=_digest(d).hex(),visible_sha256=_digest(np.asarray(visible_codes,dtype=np.int64)).hex())
    return result,audit


class IDBRReconstructionCache:
    """Small cache keyed by the exact visible relation graph and memberships."""
    def __init__(self,capacity=4):
        if capacity<1:raise ValueError('Cache capacity must be positive')
        self.capacity=int(capacity);self.entries=OrderedDict()

    def get(self,assignments,visible,budget,topk,endpoint_cap=False):
        d=np.asarray(assignments,dtype=np.float32);v=np.asarray(visible,dtype=np.int64)
        key=(_digest(d),_digest(v),int(budget),int(topk),bool(endpoint_cap))
        hit=key in self.entries
        if hit:
            codes,audit=self.entries.pop(key)
        else:
            codes,audit=idbr_semantic_candidates(d,v,budget,topk=topk,endpoint_cap=endpoint_cap)
            codes.setflags(write=False)
        self.entries[key]=(codes,audit)
        while len(self.entries)>self.capacity:self.entries.popitem(last=False)
        return codes,dict(audit,cache_hit=hit)


def percentile_rank(values,codes,mode='ordinal'):
    """Equal values carry equal evidence in average mode."""
    if mode not in ('ordinal','average'):raise ValueError('Unknown rank mode')
    size=len(values)
    if not size:return np.empty(0,dtype=np.float32)
    order=np.lexsort((codes,-values));ranks=np.empty(size,dtype=np.float32)
    positions=np.arange(size,dtype=np.float32)
    if mode=='average':
        starts=np.r_[0,np.flatnonzero(np.diff(values[order])!=0)+1]
        ends=np.r_[starts[1:],size]
        positions=np.repeat((starts+ends-1)*.5,ends-starts).astype(np.float32)
        if size==1:return np.full(1,.5,dtype=np.float32)
    ranks[order]=positions/max(size-1,1)
    return 1.-ranks


class QIDBRContextCache:
    """Bounded content-keyed cache; never stores query scores or selections."""
    def __init__(self,capacity=6):
        if capacity<1:raise ValueError('Cache capacity must be positive')
        self.capacity=int(capacity);self.entries=OrderedDict()
    def clear(self):self.entries.clear()
    def get(self,key):
        value=self.entries.pop(key,None)
        if value is not None:self.entries[key]=value
        return value
    def put(self,key,value):
        self.entries[key]=value
        while len(self.entries)>self.capacity:self.entries.popitem(last=False)


def qidbr_candidates(assignments,visible_codes,attribute_codes,features,query,budget,topk=5,
                    initial_cap=None,semantic_multiplier=4,semantic_codes=None,source_balance=False,
                    rank_mode='ordinal',context_cache=None):
    """Query-conditioned semantic reconstruction proposals.

    Candidate sources are attribute nonedges and semantic neighbors inferred
    from the current visible graph. Their normalized rank scores are combined
    with query-intent agreement, then a greedy endpoint-capped selection fills
    the exact edge budget. No hidden edge IDs or labels enter this function.
    """
    d=np.asarray(assignments,dtype=np.float32);x=np.asarray(features,dtype=np.float32)
    n=len(d);q=int(query)
    if not 0<=q<n or x.ndim!=2 or len(x)!=n or budget<0 or int(budget)!=budget:
        raise ValueError('Invalid Q-IDBR inputs')
    if not np.isfinite(x).all():raise ValueError('Nonfinite Q-IDBR features')
    visible=np.asarray(visible_codes,dtype=np.int64)
    attr=np.asarray(attribute_codes,dtype=np.int64)
    if len(attr) and (attr.min()<0 or attr.max()>=n*n or np.any(attr//n>=attr%n)):
        raise ValueError('Attribute candidates must be canonical non-self pairs')
    attr=np.setdiff1d(attr,visible,assume_unique=False)
    if budget==0:return np.empty(0,dtype=np.int64),dict(pool_size=0,selected=0,query=int(q))
    if semantic_codes is None:
        semantic_budget=min(max(int(semantic_multiplier)*int(budget),int(budget)),n*(n-1)//2-len(visible))
        semantic,semantic_audit=idbr_semantic_candidates(d,visible,semantic_budget,topk=max(1,min(topk,n-1)),
                                            endpoint_cap=False,return_pool=True)
    else:
        semantic=np.asarray(semantic_codes,dtype=np.int64)
        semantic_audit=dict(pool_size=len(semantic))
    pool=np.union1d(attr,semantic)
    pool=np.setdiff1d(pool,visible,assume_unique=True)
    if len(attr):
        attr=np.intersect1d(attr,pool,assume_unique=True)
    if len(semantic):
        semantic=np.intersect1d(semantic,pool,assume_unique=True)
    if len(pool)<budget:raise ValueError(f'Q-IDBR candidate pool too small: {len(pool)} < {budget}')
    key=(_digest(d),_digest(visible),_digest(x),_digest(pool),rank_mode)
    context=None if context_cache is None else context_cache.get(key)
    cache_hit=context is not None
    u,v=pool//n,pool%n
    # Current relation neighborhood intent distributions.
    if context is None:
        a=_visible_adjacency(visible,n);deg=np.asarray(a.sum(1)).ravel()
        p=np.asarray(a@d,dtype=np.float32)/np.maximum(deg[:,None],1)
        p[deg==0]=d[deg==0]
        p/=np.maximum(p.sum(1,keepdims=True),1e-12)
    else:p,deg=context['p'],context['deg']
    qintent=.5*d[q]+.5*p[q]
    root=np.sqrt(np.maximum(p,0));qr=np.sqrt(np.maximum(qintent,0))
    semantic_score=None if cache_hit else np.sum(root[u]*root[v],axis=1)
    query_score=np.minimum(np.sum(root[u]*qr,axis=1),np.sum(root[v]*qr,axis=1))
    if not cache_hit:
        xn=x/np.maximum(np.linalg.norm(x,axis=1,keepdims=True),1e-12)
        attr_score=np.empty(len(pool),dtype=np.float32)
        for start in range(0,len(pool),4096):
            sl=slice(start,min(start+4096,len(pool)))
            attr_score[sl]=np.sum(xn[u[sl]]*xn[v[sl]],axis=1)
        context=dict(p=p,deg=deg,attr_rank=percentile_rank(attr_score,pool,rank_mode),
                     semantic_rank=percentile_rank(semantic_score,pool,rank_mode))
        if context_cache is not None:context_cache.put(key,context)
    # Rank normalization keeps attributes and prototype scores comparable.
    attr_rank,semantic_rank=context['attr_rank'],context['semantic_rank']
    query_rank=percentile_rank(query_score,pool,rank_mode)
    combined=(attr_rank+semantic_rank+query_rank)/3.
    source_attr=np.isin(pool,attr)
    source_sem=np.isin(pool,semantic)
    # Upper-tail score heuristic, not calibrated source reliability.
    # The bounds prevent either source from disappearing when the evidence
    # distributions disagree, without using labels or dataset names.
    if source_balance:
        def upper_quality(values,mask):
            values=values[mask]
            if not len(values):return 0.5
            return float(np.mean(np.sort(values)[-max(1,len(values)//10):]))
        qa=upper_quality(combined,source_attr); qs=upper_quality(.5*(semantic_rank+query_rank),source_sem)
        total=max(qa+qs,1e-12); attr_weight=float(np.clip(qa/total,.35,.65))
    else:
        qa=qs=attr_weight=None
    order=np.lexsort((pool,-combined))
    cap=(max(1,int(np.ceil(2*budget/max(np.count_nonzero(deg),1))))
         if initial_cap is None else int(initial_cap))
    if cap<1:raise ValueError('Q-IDBR endpoint cap must be positive')
    cap_initial=cap;selected=[]
    attr_quota=int(np.ceil(budget*attr_weight)) if source_balance else 0
    sem_quota=int(budget-attr_quota) if source_balance else 0
    while len(selected)<budget:
        degree=np.zeros(n,dtype=np.int64);selected=[]
        chosen=set()
        if source_balance:
            source_order=(np.flatnonzero(source_attr)[np.argsort(-combined[source_attr],kind='stable')],
                          np.flatnonzero(source_sem)[np.argsort(-combined[source_sem],kind='stable')])
            for indices,quota in zip(source_order,(attr_quota,sem_quota)):
                count=0
                for ix in indices:
                    if count>=quota:break
                    i,j=int(u[ix]),int(v[ix])
                    if ix in chosen or degree[i]>=cap or degree[j]>=cap:continue
                    chosen.add(int(ix));selected.append(int(ix));degree[i]+=1;degree[j]+=1;count+=1
            fill_order=[ix for ix in order if ix not in chosen]
        else:
            fill_order=order
        if len(selected)<budget:
            for ix in fill_order:
                i,j=int(u[ix]),int(v[ix])
                if degree[i]>=cap or degree[j]>=cap:continue
                selected.append(int(ix));degree[i]+=1;degree[j]+=1
                if len(selected)==budget:break
        if len(selected)<budget:
            cap+=1
            if cap>budget:raise ValueError('Q-IDBR could not meet exact candidate budget')
    chosen=np.sort(pool[np.asarray(selected,dtype=np.int64)])
    degree=np.bincount(np.r_[chosen//n,chosen%n],minlength=n)
    selected_attr=int(np.sum(source_attr[np.asarray(selected,dtype=np.int64)]))
    selected_sem=int(np.sum(source_sem[np.asarray(selected,dtype=np.int64)]))
    audit=dict(policy='qidbr_balanced' if source_balance else 'qidbr',query=q,pool_size=int(len(pool)),attribute_pool_size=int(len(attr)),
        semantic_candidate_count=int(len(semantic)),semantic_pool_size=int(semantic_audit['pool_size']),
        selected=int(len(chosen)),query_intent_source='0.5 global + 0.5 visible-neighbor distribution',
        score='mean percentile rank: attribute cosine, semantic Bhattacharyya, query-intent endpoint agreement',
        source_balance_enabled=bool(source_balance),attribute_weight=attr_weight,
        rank_mode=rank_mode,context_cache_hit=cache_hit,
        attribute_score_quality=qa,semantic_query_score_quality=qs,selected_attribute_evidence=selected_attr,
        selected_semantic_evidence=selected_sem,
        selected_endpoint_coverage=int((degree>0).sum()),max_candidate_degree=int(degree.max()),
        endpoint_cap_initial=cap_initial,endpoint_cap_final=cap,
        candidate_degree_p50=float(np.quantile(degree,.5)),candidate_degree_p90=float(np.quantile(degree,.9)),
        assignments_sha256=_digest(d).hex(),visible_sha256=_digest(visible).hex())
    return chosen,audit


def fit_shared_assignments(reference_embeddings,clusters=16,pca_dim=32,seed=0):
    """Fit one shared GMM prototype space from pretrained relation embeddings."""
    from sklearn.decomposition import PCA
    from sklearn.mixture import GaussianMixture
    from threadpoolctl import threadpool_limits
    z=np.asarray(reference_embeddings,dtype=np.float32)
    if int(clusters)<2 or int(pca_dim)<1:raise ValueError('Invalid prototype settings')
    if z.ndim!=2 or not np.isfinite(z).all() or len(z)<3:raise ValueError('Invalid reference embeddings')
    k=min(int(clusters),max(2,len(z)//20))
    dim=min(int(pca_dim),z.shape[1],len(z)-1)
    if dim<1:raise ValueError('Invalid prototype PCA dimension')
    with threadpool_limits(limits=1):
        reduced=PCA(n_components=dim,svd_solver='randomized',random_state=int(seed)).fit_transform(z)
        gmm=GaussianMixture(n_components=k,covariance_type='diag',reg_covar=1e-5,
            max_iter=200,n_init=1,random_state=int(seed))
        d=gmm.fit(reduced).predict_proba(reduced).astype(np.float32)
    if not gmm.converged_:raise RuntimeError('Shared IDBR GMM failed to converge')
    return d,dict(clusters=k,pca_dim=dim,gmm_iterations=int(gmm.n_iter_),
        effective_clusters=float(np.exp(-(d.mean(0)*np.log(np.maximum(d.mean(0),1e-12))).sum())),
        assignments_sha256=_digest(d).hex())
