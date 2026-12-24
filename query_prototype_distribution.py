"""Shared prototype matching for training and connected community search.

Reference memberships, prototype centers and observed-neighborhood evidence are
fixed buffers. They never use community labels or benchmark edit records.
"""
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from idbr_reconstruction import _visible_adjacency


def observed_neighborhoods(assignments, full_codes):
    d=np.asarray(assignments,dtype=np.float32)
    if not full_codes:raise ValueError('No observed relations')
    distributions=[]
    for codes in full_codes:
        a=_visible_adjacency(codes,len(d));degree=np.asarray(a.sum(1)).ravel()
        p=np.asarray(a@d)/np.maximum(degree[:,None],1)
        p[degree==0]=d[degree==0]
        distributions.append(p)
    return np.mean(distributions,axis=0).astype(np.float32)


def js_divergence(p,q):
    p=p.clamp_min(1e-8);q=q.clamp_min(1e-8)
    p=p/p.sum(-1,keepdim=True);q=q/q.sum(-1,keepdim=True);m=(p+q)*.5
    return .5*((p*(p.log()-m.log())).sum(-1)+(q*(q.log()-m.log())).sum(-1))


def multi_positive_match_loss(match,target,temperature=.2):
    """Weighted positive log-mean versus negative log-mean; no self positives."""
    pos=match[target['positive']]/temperature;neg=match[target['negative']]/temperature
    if not len(pos) or not len(neg):raise ValueError('Empty pseudo target')
    w=pos.new_tensor(target.get('positive_weights',[1.]*len(pos)))
    if w.shape!=pos.shape or not torch.isfinite(w).all() or (w<0).any() or w.sum()<=0:
        raise ValueError('Invalid positive weights')
    w=w/w.sum()
    return F.softplus(torch.logsumexp(neg,0)-np.log(len(neg))-
                      torch.logsumexp(pos+w.clamp_min(1e-12).log(),0))


class QueryPrototypeDistribution(nn.Module):
    def __init__(self,features,centers,assignments,neighborhoods):
        super().__init__()
        centers=torch.as_tensor(centers,dtype=torch.float32).detach().clone()
        d=torch.as_tensor(assignments,dtype=torch.float32).detach().clone()
        n=torch.as_tensor(neighborhoods,dtype=torch.float32).detach().clone()
        if (centers.ndim!=2 or d.ndim!=2 or d.shape!=n.shape or
            centers.shape[0]!=d.shape[1] or d.shape[1]<2 or
            not all(torch.isfinite(t).all() for t in (centers,d,n)) or
            (d<0).any() or (n<0).any() or
            not torch.allclose(d.sum(1),torch.ones_like(d[:,0]),atol=1e-5) or
            not torch.allclose(n.sum(1),torch.ones_like(n[:,0]),atol=1e-5)):
            raise ValueError('Invalid prototype reference')
        self.register_buffer('centers',F.normalize(centers,dim=-1))
        self.register_buffer('assignments',d)
        self.register_buffer('neighborhoods',n)
        k,dim=centers.shape
        self.query_features=nn.Linear(features,32)
        self.query_correction=nn.Sequential(nn.Linear(32+2*k,32),nn.Tanh(),nn.Linear(32,k))
        nn.init.zeros_(self.query_correction[-1].weight);nn.init.zeros_(self.query_correction[-1].bias)
        self.node_projection=nn.Linear(dim,dim,bias=False)
        nn.init.eye_(self.node_projection.weight)

    def query_distribution(self,x,q):
        d=self.assignments[q];n=self.neighborhoods[q]
        prior=(.5*(d+n)+1e-6);prior=prior/prior.sum()
        f=torch.tanh(self.query_features(F.normalize(x[q],dim=-1)))
        delta=self.query_correction(torch.cat([f,d,n]))
        return (prior.log()+delta).softmax(-1),prior

    def forward(self,x,zs,q):
        pi,prior=self.query_distribution(x,q)
        h=torch.cat([F.normalize(z,dim=-1) for z in zs],dim=-1)
        logits=F.normalize(self.node_projection(h),dim=-1)@self.centers.T/.2
        p=logits.softmax(-1)
        match=(p.clamp_min(1e-8).sqrt()*pi.clamp_min(1e-8).sqrt()).sum(-1)
        return dict(query=pi,prior=prior,nodes=p,log_nodes=logits.log_softmax(-1),match=match)

    def regularizers(self,a,b,sample):
        target=self.assignments[sample]
        anchor=.5*(F.kl_div(a['log_nodes'][sample],target,reduction='batchmean')+
                    F.kl_div(b['log_nodes'][sample],target,reduction='batchmean'))
        consistency=js_divergence(a['nodes'][sample],b['nodes'][sample]).mean()
        query=js_divergence(a['query'],a['prior'])
        return anchor,consistency,query


def distribution_guided_search(q,scores,adj,w):
    """Existing scalar objective, consistent expansion stop/prune, connected output.

The input is the trained prototype-match score (possibly standardized), not a
post-hoc prototype reranking. No community-distribution penalty is used in v1.
    """
    from eval import _greedy_expand_trace,select_and_prune_community
    avg=float(np.mean(scores))
    trace=_greedy_expand_trace(q,scores,adj,len(scores),early_stop_w=w,
                              early_stop_avg=avg,balance_alpha=.15)
    return select_and_prune_community(q,trace,scores,adj,avg,w,balance_alpha=.15,
                                      consistent_pruning=True)


def distribution_guided_search_many(q,scores,adj,weights=(0.,.1,.3,.5)):
    """Share the fixed-score frontier traversal; retain each w's first-drop prefix.

    Same set frontier/tie order and accumulation as the reference implementation.
    No heap tie-policy changes, score approximation, or checkpoint changes.
    """
    from eval import _search_objective,select_and_prune_community
    weights=tuple(dict.fromkeys(weights))
    if not weights:return {}
    q=int(q);avg=float(np.mean(scores));visited={q};frontier=set(adj[q])-{q}
    order=[q];cumulative=[float(scores[q])];total=cumulative[0]
    best={w:float(_search_objective(total,1.,avg,w,.15)) for w in weights}
    stops={}
    while frontier and len(stops)<len(weights) and len(order)<len(scores):
        candidates=np.array(list(frontier))
        v=int(candidates[np.argmax(scores[candidates])])
        visited.add(v);frontier.discard(v);frontier.update(adj[v]-visited)
        total+=float(scores[v]);order.append(v);cumulative.append(total)
        for w in weights:
            if w in stops:continue
            value=float(_search_objective(total,float(len(order)),avg,w,.15))
            if value>best[w]:best[w]=value
            else:stops[w]=len(order)
    sums=np.asarray(cumulative,dtype=np.float64)
    return {w:select_and_prune_community(q,(order[:stops.get(w,len(order))],
        sums[:stops.get(w,len(order))]),scores,adj,avg,w,balance_alpha=.15,
        consistent_pruning=True) for w in weights}
