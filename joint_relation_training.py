"""Joint query-ranking training with independent metapath regularization.
No community labels or attack-edit records are accepted by the training API.
"""
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from hii_gnn import HierarchicalIntentInjectedGNN
from ig_model import QueryIntentGenerator
from relation_attention import RelationScoreAttention
from deterministic_graph import enable_deterministic_graph


class JointRelationModel(nn.Module):
    def __init__(self, features, relations, hidden=128, intent_dim=256, layers=2,
                 heads=4, mode='query', attention_temperature=1., score_floor=.05):
        super().__init__()
        if mode not in ('equal','static','query') or score_floor <= 0:
            raise ValueError('Invalid fusion mode or calibration floor')
        self.mode, self.score_floor = mode, score_floor
        self.intent = QueryIntentGenerator(features,intent_dim)
        self.encoders = nn.ModuleList([HierarchicalIntentInjectedGNN(
            features,hidden,nn.PReLU(),intent_dim,num_layers=layers,heads=heads)
            for _ in range(relations)])
        # Keep backbone RNG identical across modes. There is no unused ICRA head.
        with torch.random.fork_rng(devices=[]):
            self.attention = None if mode=='equal' else RelationScoreAttention(
                relations,features,hidden,intent_dim,mode=mode,temperature=attention_temperature)
        # The helper only sets flags on this temporary identifier; no parameters added.
        class Flags:
            def __init__(self): self.edge_importance=type('Flags',(),{})()
        enable_deterministic_graph(self,Flags())

    def forward(self,x,edges,q):
        intent=self.intent(x[q])
        zs=[encoder(x,ei,x.new_ones(ei.shape[1]),intent) for encoder,ei in zip(self.encoders,edges)]
        norm=[F.normalize(z,dim=-1) for z in zs]
        raw=torch.stack([z@z[q] for z in norm])
        bg=torch.cat([raw[:,:q],raw[:,q+1:]],dim=1)
        # Smooth floor prevents amplification of numerically flat initial embeddings.
        scores=(raw-bg.mean(1,keepdim=True))/bg.std(1,unbiased=False,keepdim=True).clamp_min(self.score_floor)
        if self.attention is None:
            alpha=x.new_full((len(zs),),1/len(zs))
        else:
            alpha=self.attention(x[q:q+1],torch.stack([z[q] for z in zs]).unsqueeze(0),
                intent.unsqueeze(0),torch.ones((1,len(zs)),device=x.device,dtype=torch.bool))[0]
        return (alpha[:,None]*scores).sum(0),alpha,zs


def make_targets(attributes,matrices,anchors,neighbors=32,negatives=32,seed=0):
    """Conservative observed-data pseudo pairs, NOT true community memberships.
    Positives: mutual attribute top-k plus at least one observed path connection.
    Negatives: lower-quartile attribute score and <= median count in every path.
    Uncertain candidates do not enter the ranking objective. Self is always excluded.
    """
    x=np.asarray(attributes,dtype=np.float64)
    x=x/np.maximum(np.linalg.norm(x,axis=1,keepdims=True),1e-12)
    n=len(x); k=min(neighbors,n-1)
    if n<3 or k<1 or negatives<1: raise ValueError('Insufficient nodes or candidate budget')
    # Blocks limit peak matrix memory; node-id tie breaking is deterministic.
    tops=[]
    for start in range(0,n,128):
        sims=x[start:start+128]@x.T
        for i,row in enumerate(sims):
            row[start+i]=-np.inf
            order=np.lexsort((np.arange(n),-row))[:k]
            tops.append(set(order.tolist()))
    rng=np.random.RandomState(seed); targets={}; audit=[]
    for q in map(int,anchors):
        attr=x@x[q]; ids=np.arange(n); other=ids!=q
        paths=np.stack([np.asarray(m.getrow(q).toarray()).reshape(-1) for m in matrices])
        positive=[v for v in sorted(tops[q]) if q in tops[v] and attr[v]>0 and (paths[:,v]>0).any()]
        weak=(paths<=np.median(paths[:,other],axis=1,keepdims=True)).all(0)
        negative=ids[other & (attr<=np.quantile(attr[other],.25)) & weak]
        negative=np.setdiff1d(negative,np.array(positive,dtype=np.int64))
        if len(negative)>negatives:negative=rng.choice(negative,negatives,replace=False)
        status='usable' if len(positive)>=2 and len(negative)>=2 else 'insufficient_evidence'
        audit.append(dict(query=q,positives=len(positive),negatives=len(negative),status=status))
        if status=='usable':
            targets[q]=dict(positive=positive,negative=sorted(negative.tolist()))
    return targets,audit


def ranking_loss(scores,target,temperature=1.):
    pos=torch.as_tensor(target['positive'],device=scores.device)
    neg=torch.as_tensor(target['negative'],device=scores.device)
    losses=F.softplus((scores[neg][None,:]-scores[pos][:,None])/temperature).mean(1)
    if 'positive_weights' not in target:
        return losses.mean()
    weights=torch.as_tensor(target['positive_weights'],device=scores.device,dtype=scores.dtype)
    if weights.shape!=losses.shape or not torch.isfinite(weights).all() or (weights<0).any() or weights.sum()<=0:
        raise ValueError('Invalid positive confidence weights')
    return (losses*weights).sum()/weights.sum()


def branch_regularizer(a,b):
    """VICReg-style variance/covariance regularization: no other node is a negative."""
    invariance=F.mse_loss(a,b)
    variance=(F.relu(1-torch.sqrt(a.var(0,unbiased=False)+1e-4)).mean()+
              F.relu(1-torch.sqrt(b.var(0,unbiased=False)+1e-4)).mean())*.5
    def covloss(z):
        z=z-z.mean(0);cov=z.T@z/max(1,len(z)-1)
        off=cov-torch.diag(torch.diag(cov))
        return off.square().sum()/z.shape[1]
    return invariance+variance+.01*(covloss(a)+covloss(b))*.5


def joint_loss(view_a,view_b,target,node_sample,branch_weight=.1):
    sa,_,za=view_a;sb,_,zb=view_b
    rank=(ranking_loss(sa,target)+ranking_loss(sb,target))*.5
    per_branch=torch.stack([branch_regularizer(a[node_sample],b[node_sample]) for a,b in zip(za,zb)])
    # Independent branch term is never weighted by attention.
    return rank+branch_weight*per_branch.mean(),rank,per_branch
