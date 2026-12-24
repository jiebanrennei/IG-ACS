"""Raw-relation attacks. DICE scores exact single-edit support changes on clean paths."""
import numpy as np
import scipy.sparse as sp
import time


def score_pool(scorer, relation, pool, sign, insert=None):
    values=[]
    start=time.monotonic()
    for i,(u,v) in enumerate(pool):
        edits=[(int(u),int(v),sign)]
        if insert is not None:
            edits.append((int(insert[i,0]),int(insert[i,1]),1))
        values.append(scorer.score(relation,edits))
        if (i+1)%250==0 or i+1==len(pool):
            print('[dice %s %s] %d/%d %.1fs' % (relation,'replace' if insert is not None else sign,
                  i+1,len(pool),time.monotonic()-start),flush=True)
    return np.asarray(values)


def nonedges(matrix, count, rng):
    width = matrix.shape[1]
    r, c = matrix.nonzero()
    occupied = np.sort(r.astype(np.int64)*width+c)
    available = int(np.prod(matrix.shape))-len(occupied)
    if available < count:
        raise ValueError('Insufficient original nonedges')
    ranks = np.sort(rng.choice(available, count, replace=False))
    lo, hi = ranks.copy(), ranks+len(occupied)
    while np.any(lo < hi):
        mid = (lo+hi)//2
        left = mid+1-np.searchsorted(occupied,mid,side='right') < ranks+1
        lo, hi = np.where(left,mid+1,lo), np.where(left,hi,mid)
    return np.column_stack((lo//width,lo%width))


class PathScorer:
    def __init__(self, name, relations, labels):
        self.name, self.rel = name, relations
        self.labels = np.asarray(labels)
        if self.labels.ndim != 1 or np.any(self.labels < 0):
            raise ValueError('DICE requires valid target labels')
        if name == 'DBLP':
            ap = relations['pa'].T.tocsr()
            self.b = {'apa':ap, 'apcpa':ap@relations['pc'], 'aptpa':ap@relations['pt']}
        else:
            paths = {'pa':'pap','ps':'psp'} if name == 'ACM' else {'ma':'mam','md':'mdm'}
            self.b = {paths[r]:m for r,m in relations.items()}
        self.den = {}
        for path,b in self.b.items():
            m=b@b.T
            self.den[path]=max(1,(m.nnz-np.count_nonzero(m.diagonal()))//2)

    def deltas(self, relation, edits):
        out={}
        for path,b in self.b.items():
            rows,cols,values=[],[],[]
            for u,v,sign in edits:
                if self.name != 'DBLP':
                    mapping={'pa':'pap','ps':'psp','ma':'mam','md':'mdm'}
                    if mapping[relation]==path:
                        rows.append(u); cols.append(v); values.append(sign)
                elif relation=='pa':
                    if path=='apa':
                        rows.append(v); cols.append(u); values.append(sign)
                    else:
                        row=self.rel['pc' if path=='apcpa' else 'pt'].getrow(u)
                        rows.extend([v]*row.nnz); cols.extend(row.indices); values.extend(sign*row.data)
                elif path=={'pc':'apcpa','pt':'aptpa'}.get(relation):
                    row=self.rel['pa'].getrow(u)
                    rows.extend(row.indices); cols.extend([v]*row.nnz); values.extend(sign*row.data)
            d=sp.csr_matrix((np.asarray(values,dtype=np.int64),(rows,cols)),shape=b.shape)
            d.eliminate_zeros()
            if d.nnz: out[path]=d
        return out

    def score(self, relation, edits):
        score=0.
        for path,d in self.deltas(relation,edits).items():
            b=self.b[path]
            affected=np.flatnonzero(np.diff(d.indptr))
            before=(b[affected]@b.T).tocsr()
            after=before+d[affected]@b.T+b[affected]@d.T+d[affected]@d.T
            change=(after>0).astype(np.int8)-(before>0).astype(np.int8)
            coo=change.tocoo(); u=affected[coo.row]; v=coo.col
            keep=(u!=v)&(~np.isin(v,affected)|(u<v))
            same=self.labels[u[keep]]==self.labels[v[keep]]
            score+=float(np.sum(coo.data[keep]*np.where(same,-1,1)))/self.den[path]
        return score/len(self.b)


def perturb(matrix, seed, strategy, replacement=False, scorer=None, relation=None, pool_factor=2):
    matrix=matrix.astype(np.int64).tocsr()
    rows,cols=matrix.nonzero(); edges=np.column_stack((rows,cols)).astype(np.int64)
    count=matrix.nnz//20
    if strategy=='clean':
        empty=np.empty((0,2),dtype=np.int64)
        return matrix.copy(),empty,empty,dict(policy='clean')
    if count==0: raise ValueError('Relation too small for 5% budget')
    rng=np.random.default_rng(seed)
    if replacement and (matrix.shape[1]<2 or not np.all(np.diff(matrix.indptr)==1)):
        raise ValueError('Replacement requires one edge per row')
    audit=dict(policy=strategy, pool_factor=pool_factor if strategy=='metapath-dice' else None)
    if strategy=='degree-mixed':
        dl=np.diff(matrix.indptr); dr=np.asarray(matrix.sum(axis=0)).ravel()
        scores=dl[rows].astype(np.float64)*dr[cols]
        selected=np.lexsort((rng.random(len(edges)),-scores))[:count]
        deleted=edges[selected]
        if replacement:
            dest=rng.integers(0,matrix.shape[1]-1,count)
            dest+=dest>=deleted[:,1]
            added=np.column_stack((deleted[:,0],dest))
        else: added=nonedges(matrix,count,rng)
    elif strategy=='metapath-dice':
        candidates=edges[rng.choice(len(edges),min(len(edges),count*pool_factor),replace=False)]
        if replacement:
            dest=rng.integers(0,matrix.shape[1]-1,len(candidates))
            dest+=dest>=candidates[:,1]
            insert=np.column_stack((candidates[:,0],dest))
            scores=score_pool(scorer,relation,candidates,-1,insert)
            order=np.lexsort((rng.random(len(scores)),-scores))[:count]
            deleted,added=candidates[order],insert[order]
            audit['selected_joint_positive']=int(np.sum(scores[order]>0))
            audit['joint_candidates']=len(candidates)
            audit['selected_joint_score_sum']=float(scores[order].sum())
        else:
            outputs=[]
            available=int(np.prod(matrix.shape))-matrix.nnz
            for sign,pool in [(-1,candidates),(1,nonedges(matrix,min(available,count*pool_factor),rng))]:
                if len(pool)<count: raise ValueError('Insufficient candidates for exact budget')
                scores=score_pool(scorer,relation,pool,sign)
                order=np.lexsort((rng.random(len(scores)),-scores))[:count]
                outputs.append(pool[order])
                key='delete' if sign<0 else 'add'
                audit[key+'_candidates']=len(pool)
                audit[key+'_selected_positive']=int(np.sum(scores[order]>0))
                audit[key+'_selected_score_sum']=float(scores[order].sum())
            deleted,added=outputs
        audit['scoring']='exact single-edit binary metapath support delta on clean graph; per-path clean-edge normalization; static candidate ranking; nonpositive edits allowed to fill budget'
    else: raise ValueError(strategy)
    modified=matrix.copy().tolil()
    modified[deleted[:,0],deleted[:,1]]=0
    modified[added[:,0],added[:,1]]=1
    modified=modified.tocsr(); modified.eliminate_zeros()
    deleted=deleted[np.lexsort((deleted[:,1],deleted[:,0]))]
    added=added[np.lexsort((added[:,1],added[:,0]))]
    if modified.nnz!=matrix.nnz: raise ValueError('Budget mismatch')
    return modified,deleted,added,audit
