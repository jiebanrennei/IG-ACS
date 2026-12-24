"""Label-free, size-preserving community refinement on the observed graph."""
import numpy as np
from scipy.stats import rankdata


def evidence_scores(base, attributes, relation_scores, weight=.2):
    if not 0 <= weight <= 1:
        raise ValueError('refinement weight must be in [0,1]')
    def rank(x):
        x = np.asarray(x, dtype=float)
        if not np.isfinite(x).all():
            raise ValueError('Nonfinite search evidence')
        return (rankdata(x, method='average')-.5)/max(1,len(x))
    base_rank = rank(base)
    if weight == 0:
        return base_rank
    evidence = .5*rank(attributes) + .5*np.mean([rank(s) for s in relation_scores],axis=0)
    return (1-weight)*base_rank + weight*evidence


def connected(nodes, adj, query):
    if query not in nodes:
        return False
    seen, stack = {query}, [query]
    while stack:
        for v in adj[stack.pop()] & nodes - seen:
            seen.add(v); stack.append(v)
    return len(seen) == len(nodes)


def refine_community(query, community, adj, scores, swaps=5, pool=32, min_gain=.02):
    """Swap higher-score frontier nodes for lower-score members, checking connectivity.

    No labels, hidden-edge truth, or target community size are accepted.
    Scores are frozen for one refinement pass, making improvement monotonic.
    """
    q = int(query)
    result = set(map(int,community))
    if swaps < 0 or pool < 1 or min_gain < 0:
        raise ValueError('Invalid refinement budget/gain')
    stats = {'swaps':0, 'gain':0., 'status':'ok'}
    if not connected(result,adj,q):
        stats['status']='skipped_disconnected_or_missing_query'
        return result,stats
    for _ in range(swaps):
        boundary=set()
        for v in result:
            boundary.update(adj[v])
        boundary.difference_update(result)
        candidates=sorted(boundary,key=lambda v:(-float(scores[v]),v))[:pool]
        removable=sorted(result-{q},key=lambda v:(float(scores[v]),v))[:pool]
        accepted=False
        for incoming in candidates:
            for outgoing in removable:
                gain=float(scores[incoming]-scores[outgoing])
                if gain <= min_gain:
                    break
                trial=(result-{outgoing})|{incoming}
                if connected(trial,adj,q):
                    result=trial
                    stats['swaps']+=1; stats['gain']+=gain
                    accepted=True
                    break
            if accepted:
                break
        if not accepted:
            break
    return result,stats


def search_metrics(pred, truth, deleted_endpoints):
    inter=len(pred & truth)
    p=inter/len(pred) if pred else 0.
    r=inter/len(truth) if truth else 0.
    target=truth & deleted_endpoints
    return {'precision':100*p, 'recall':100*r,
            'f1':100*2*p*r/(p+r) if p+r else 0.,
            'jaccard':100*inter/len(pred|truth) if pred|truth else 0.,
            'arr':100*len(pred&target)/len(target) if target else 0.}
