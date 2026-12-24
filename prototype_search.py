"""Query-neighborhood prototype ranking and connected heap expansion."""
import heapq
import numpy as np
import torch
from torch.nn import functional as F
from scipy.stats import rankdata


def prototype_scores(query, base, embeddings, features, neighbors, seeds=8, weight=.3):
    if seeds < 1 or not 0 <= weight <= 1:
        raise ValueError('Invalid prototype seed count or weight')
    q=int(query)
    base=np.asarray(base,dtype=float)
    if not np.isfinite(base).all():
        raise ValueError('Nonfinite base score')
    pool=sorted(set(map(int,neighbors))-{q}, key=lambda v:(-base[v],v))
    chosen=[q]+pool[:max(0,seeds-1)]
    if weight == 0 or len(chosen)==1:
        return base.copy(),chosen
    with torch.no_grad():
        z=F.normalize(embeddings,dim=-1)
        x=F.normalize(features,dim=-1)
        # Query anchored centroid: query retains half the weight.
        zp=F.normalize(.5*z[q]+.5*z[chosen[1:]].mean(0),dim=0)
        xp=F.normalize(.5*x[q]+.5*x[chosen[1:]].mean(0),dim=0)
        zs=(z@zp).cpu().numpy()
        xs=(x@xp).cpu().numpy()
    def ranks(v):
        return rankdata(v,method='average')/len(v)
    fused=(1-weight)*ranks(base)+weight*(.5*ranks(zs)+.5*ranks(xs))
    # Preserve score distribution, change only ranking. Deterministic ties.
    order=np.lexsort((np.arange(len(base)),fused))
    result=np.empty_like(base)
    result[order]=np.sort(base)
    return result,chosen


def connected_order(query, scores, adj, limit):
    q=int(query)
    visited={q}; queued={q}; order=[q]; heap=[]
    def push(u):
        for v in adj[u]:
            if v not in queued:
                queued.add(v)
                heapq.heappush(heap,(-float(scores[v]),int(v)))
    push(q)
    while heap and len(order)<limit:
        _,v=heapq.heappop(heap)
        visited.add(v); order.append(v); push(v)
    return order
