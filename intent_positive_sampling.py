"""Frozen, observed-only PathSim / IDBR-inspired positive teachers.
No labels, clean graphs, or attack edit records enter this module.
This is a fixed attribute-context GMM teacher, not IDBR's EM training.
"""
from pathlib import Path
import numpy as np
import scipy.sparse as sp
from sklearn.decomposition import TruncatedSVD
from sklearn.mixture import GaussianMixture
from threadpoolctl import threadpool_limits

VARIANTS = ('pathsim', 'intent', 'shuffle')
THRESHOLDS = {'ACM': .4, 'DBLP': .1, 'IMDB': .8}
RELATIONS = {'ACM': {'pa': (0, 1), 'ps': (0, 2)},
             'DBLP': {'pa': (1, 0), 'pc': (1, 3), 'pt': (1, 2)},
             'IMDB': {'ma': (0, 1), 'md': (0, 2)}}


def row_normalize(x):
    x = np.asarray(x, dtype=np.float64)
    sums = x.sum(1, keepdims=True)
    return np.divide(x, sums, out=np.zeros_like(x), where=sums > 0)


def cosine_rows(x):
    norm = np.linalg.norm(x, axis=1, keepdims=True)
    return np.divide(x, norm, out=np.zeros_like(x), where=norm > 0)


def observed_halves(source, dataset):
    """Reconstruct each symmetric metapath as B B.T from observed raw edges."""
    source = Path(source)
    types = np.load(source/'node_types.npy', allow_pickle=False)
    counts = {int(t): int((types == t).sum()) for t in np.unique(types)}
    relations = {}
    for name, (left, right) in RELATIONS[dataset].items():
        pairs = np.loadtxt(source/(name+'.txt'), dtype=np.int64).reshape(-1, 2)
        shape = (counts[left], counts[right])
        if np.any(pairs < 0) or np.any(pairs >= np.array(shape)):
            raise ValueError('Invalid local raw IDs: '+name)
        b = sp.csr_matrix((np.ones(len(pairs)), (pairs[:, 0], pairs[:, 1])), shape=shape)
        if b.nnz != len(pairs):
            raise ValueError('Duplicate raw edges: '+name)
        relations[name] = b
    if dataset == 'DBLP':
        ap = relations['pa'].T.tocsr()
        halves = {'apa': ap, 'apcpa': ap@relations['pc'], 'aptpa': ap@relations['pt']}
    elif dataset == 'ACM':
        halves = {'pap': relations['pa'], 'psp': relations['ps']}
    else:
        halves = {'mam': relations['ma'], 'mdm': relations['md']}
    for name, b in halves.items():
        rebuilt = (b@b.T).tocsr()
        saved = sp.load_npz(source/(name+'.npz')).astype(np.float64).tocsr()
        if dataset == 'IMDB':
            rebuilt.setdiag(0); rebuilt.eliminate_zeros()
        if (rebuilt != saved).nnz:
            raise ValueError('Raw/metapath count mismatch: '+name)
    return halves


def pathsim(b):
    counts = (b@b.T).tocoo()
    diagonal = np.asarray(b.multiply(b).sum(1)).ravel()
    denom = diagonal[counts.row]+diagonal[counts.col]
    values = np.divide(2*counts.data, denom, out=np.zeros_like(counts.data, dtype=float), where=denom > 0)
    result = sp.csr_matrix((values, (counts.row, counts.col)), shape=counts.shape)
    result.setdiag(0); result.eliminate_zeros()
    return result


def build_teacher(source, dataset, attributes, clusters=16, seed=0):
    """I_phi = RowNorm(B_phi D_phi), with two fixed GMM fits.
    Auxiliary representations are mean target attributes projected by SVD.
    Cluster coordinates are never compared across independent GMM fits.
    """
    halves = observed_halves(source, dataset)
    x = np.asarray(attributes, dtype=np.float64)
    if not np.isfinite(x).all() or clusters < 2:
        raise ValueError('Expected finite attributes and >=2 clusters')
    if x.shape[0] != next(iter(halves.values())).shape[0]:
        raise ValueError('Target feature IDs do not match raw graph')
    # Bound the auxiliary feature dimension before GMM, without target labels.
    with threadpool_limits(limits=1):
        dim = min(32, x.shape[1]-1, len(x)-1)
        projected = TruncatedSVD(n_components=dim, random_state=seed).fit_transform(x) if dim > 0 else x
        similarities, distributions, audits = [], [], []
        for ri, (name, b) in enumerate(halves.items()):
            mass = np.asarray(b.sum(0)).ravel()
            context = np.asarray(b.T@projected)/np.maximum(mass[:, None], 1)
            valid = (mass > 0) & (np.linalg.norm(context, axis=1) > 1e-12)
            # Input features are row normalized; without rescaling, covariance
            # regularization can dominate tiny ACM contexts and collapse GMM fits.
            context = cosine_rows(context)
            k = min(clusters, int(valid.sum()), len(np.unique(context[valid], axis=0)))
            if k < 2:
                raise ValueError('Insufficient auxiliary contexts for '+name)
            fits = []; fit_audit = []
            for repeat in range(2):
                gmm = GaussianMixture(n_components=k, covariance_type='diag', reg_covar=1e-4,
                                      max_iter=200, n_init=1, random_state=seed+ri*31+repeat)
                gmm.fit(context[valid])
                if not gmm.converged_:
                    raise RuntimeError('GMM did not converge for '+name)
                d = np.zeros((b.shape[1], k)); d[valid] = gmm.predict_proba(context[valid])
                intent = row_normalize(b@d)
                occupancy = intent.mean(0); occupancy /= max(occupancy.sum(), 1e-12)
                effective = float(np.exp(-np.sum(occupancy*np.log(occupancy+1e-12))))
                fits.append(intent)
                fit_audit.append(dict(effective_clusters=effective, iterations=int(gmm.n_iter_),
                                      cluster_mass=occupancy.tolist()))
            semantic_valid = all(a['effective_clusters'] >= 1.5 for a in fit_audit)
            if not semantic_valid:
                # Keep PathSim evidence but do not treat a collapsed distribution
                # as evidence that all nodes share the same community.
                fits = [np.zeros_like(v) for v in fits]
                print('[positive-teacher] %s semantic evidence unavailable: collapsed occupancy'%name,flush=True)
            similarities.append(pathsim(b)); distributions.append(fits)
            audits.append(dict(relation=name, auxiliary_nodes=b.shape[1], valid_auxiliary=int(valid.sum()),
                               clusters=k, semantic_valid=semantic_valid, valid_targets=int((fits[0].sum(1)>0).sum()), fits=fit_audit))
            print('[positive-teacher] %s clusters=%d valid_auxiliary=%d'%(name,k,valid.sum()), flush=True)
    if not any(a['semantic_valid'] for a in audits):
        raise ValueError('No noncollapsed semantic teacher; inspect observed contexts')
    return similarities, distributions, audits


def stable_semantic(distributions, neighbors, permutation=None, threshold=.8, confidence=False):
    """Mutual top-k within at least one relation, high cosine in BOTH GMM fits.
    Dense matrices here are bounded to target-target size (about 4K nodes).
    The same row permutation is used for both fits and all relations.
    """
    n = len(distributions[0][0]); best = np.zeros((n,n), dtype=np.float32)
    supported = sp.csr_matrix((n,n), dtype=bool)
    reliability = sp.csr_matrix((n,n), dtype=np.float32)
    for fits in distributions:
        stable = None
        for intent in fits:
            z = cosine_rows(intent if permutation is None else intent[permutation]).astype(np.float32)
            sim = z@z.T
            stable = sim if stable is None else np.minimum(stable,sim)
        np.fill_diagonal(stable,0)
        best = np.maximum(best,stable)
        rows, cols = [], []
        for q in range(n):
            ids = np.flatnonzero(stable[q] >= threshold)
            ids = ids[np.lexsort((ids,-stable[q,ids]))[:neighbors]]
            rows.extend([q]*len(ids)); cols.extend(ids.tolist())
        directed = sp.csr_matrix((np.ones(len(rows),dtype=bool),(rows,cols)),shape=(n,n))
        mutual = directed.multiply(directed.T).tocsr()
        supported = supported.maximum(mutual)
        if confidence:
            # Compare pair similarities, never coordinates across GMM fits.
            # A uniformly high similarity background must not imply confidence.
            valid = (fits[0].sum(1)>0) & (fits[1].sum(1)>0)
            if permutation is not None: valid = valid[permutation]
            cut = np.full(n, threshold, dtype=np.float32)
            for q in np.flatnonzero(valid):
                peers = valid.copy(); peers[q] = False
                if peers.any(): cut[q] = max(threshold, float(np.median(stable[q,peers])))
            pair = mutual.tocoo(); values = stable[pair.row,pair.col]
            left = np.clip((values-cut[pair.row])/np.maximum(1-cut[pair.row],1e-6),0,1)
            right = np.clip((values-cut[pair.col])/np.maximum(1-cut[pair.col],1e-6),0,1)
            evidence = sp.csr_matrix((np.minimum(left,right),(pair.row,pair.col)),shape=(n,n))
            reliability = reliability.maximum(evidence)
    if confidence: return best, supported.tocsr(), reliability
    return best, supported.tocsr()


def attribute_evidence(normalized, query, candidates):
    """Above-median attribute agreement using tie-aware background ranks.

    Missing/constant attributes give zero evidence. This is a corroborating
    measurement, not statistically independent of the attribute-based teacher.
    """
    candidates = np.asarray(candidates, dtype=np.int64)
    if not len(candidates): return np.empty(0)
    valid = np.linalg.norm(normalized,axis=1)>0
    if not valid[query]: return np.zeros(len(candidates))
    valid[query] = False
    if not valid.any(): return np.zeros(len(candidates))
    similarity = normalized@normalized[query]
    background = np.sort(similarity[valid])
    values = similarity[candidates]
    ranks = (np.searchsorted(background,values,'left') +
             np.searchsorted(background,values,'right'))/(2*len(background))
    return np.clip(2*ranks-1,0,1)*(np.linalg.norm(normalized[candidates],axis=1)>0)


def make_target_groups(paths, distributions, anchors, threshold, neighbors=32, extra=16,
                       negatives=32, semantic_threshold=.8, seed=0, attributes=None,
                       confidence=False):
    """Matched three-way trial: identical base pairs, negatives, anchor eligibility.
    Intent and shuffled extensions have exactly the same count per anchor.
    Structure-only positives retain unit weight in ALL groups to isolate additions.
    """
    n = paths[0].shape[0]
    if confidence:
        if attributes is None: raise ValueError('Confidence sampling requires observed attributes')
        attributes = np.asarray(attributes,dtype=np.float64)
        if attributes.ndim!=2 or len(attributes)!=n or not np.isfinite(attributes).all():
            raise ValueError('Invalid confidence attributes')
        attributes = cosine_rows(attributes)
    if not 0 < threshold <= 1 or not 0 < semantic_threshold <= 1 or min(neighbors,extra,negatives)<1:
        raise ValueError('Invalid positive sampling settings')
    avg = sum(paths)/len(paths)
    # Preserve missing-evidence patterns during the shuffle control.
    signatures = np.stack([f[0].sum(1)>0 for f in distributions],axis=1)
    permutation = np.arange(n); rng = np.random.RandomState(seed+173)
    for signature in np.unique(signatures,axis=0):
        ids = np.flatnonzero((signatures==signature).all(1)); permutation[ids] = rng.permutation(ids)
    with threadpool_limits(limits=1):
        result = stable_semantic(distributions,neighbors,threshold=semantic_threshold,confidence=confidence)
        real, real_support = result[:2]
        reliability = result[2] if confidence else None
        shuffled, shuffled_support = stable_semantic(distributions,neighbors,permutation,semantic_threshold)
    groups = {v:{} for v in VARIANTS}; audit = []
    if confidence: groups.update(intent_confidence={},shuffle_confidence={})
    for q in map(int,anchors):
        s = avg.getrow(q).toarray().ravel()
        base_all = np.flatnonzero(s >= threshold); base_all = base_all[base_all!=q]
        base = base_all[np.lexsort((base_all,-s[base_all]))[:neighbors]]
        additions = []
        for sim,support in ((real,real_support),(shuffled,shuffled_support)):
            ids = np.setdiff1d(support.getrow(q).indices,np.r_[base_all,q])
            additions.append(ids[np.lexsort((ids,-sim[q,ids]))])
        count = min(extra,*(len(ids) for ids in additions))
        chosen = [ids[:count] for ids in additions]
        if confidence:
            semantic_evidence = reliability.getrow(q).toarray().ravel()[chosen[0]]
            with threadpool_limits(limits=1):
                attr_evidence = attribute_evidence(attributes,q,chosen[0])
            extra_weights = (.5*semantic_evidence*attr_evidence).tolist()
        # Exclude all plausible positives, including ones removed by the sample cap.
        forbidden = np.unique(np.r_[q,base_all,real_support.getrow(q).indices,shuffled_support.getrow(q).indices])
        weak = np.ones(n,dtype=bool)
        for path in paths:
            weak &= path.getrow(q).toarray().ravel() < threshold*.5
        # Absolute cosine cutoffs are not comparable across GMM occupancy profiles.
        # Use the lower half of each query's background, not 'all unselected' nodes.
        other = np.arange(n)!=q
        real_cut = min(semantic_threshold,float(np.quantile(real[q,other],.5)))
        shuffle_cut = min(semantic_threshold,float(np.quantile(shuffled[q,other],.5)))
        weak &= (real[q] <= real_cut) & (shuffled[q] <= shuffle_cut)
        weak &= (real[q] < semantic_threshold) & (shuffled[q] < semantic_threshold)
        weak &= signatures.any(1) & signatures[q].any()
        weak[forbidden] = False
        pool = np.flatnonzero(weak)
        # Half the negatives from the hardest admissible pool, half random.
        hardness = np.maximum(real[q,pool],shuffled[q,pool])+s[pool]
        hard = pool[np.lexsort((pool,-hardness))[:min(negatives//2,len(pool))]]
        rest = np.setdiff1d(pool,hard)
        qrng = np.random.RandomState(seed+q)
        neg = np.sort(np.r_[hard,qrng.choice(rest,min(negatives-len(hard),len(rest)),replace=False)])
        usable = len(base)>0 and len(neg)>=2
        connected = np.zeros(n,dtype=bool)
        for path in paths: connected[path.getrow(q).indices] = True
        audit.append(dict(query=q,structural=len(base),extra=count,real_available=len(additions[0]),
                          shuffle_available=len(additions[1]),negative=len(neg),usable=usable,
                          intent_without_path=int((~connected[chosen[0]]).sum()),
                          shuffle_without_path=int((~connected[chosen[1]]).sum()),
                          negative_semantic_cutoffs=[real_cut,shuffle_cut]))
        if not usable: continue
        for variant in VARIANTS:
            add = [] if variant=='pathsim' else chosen[0 if variant=='intent' else 1].tolist()
            # Identical extra weights in intent/shuffle: semantic selection is the treatment.
            groups[variant][q] = dict(positive=base.tolist()+add,negative=neg.tolist(),
                positive_weights=[1.]*len(base)+[.5]*len(add),structural=base.tolist(),semantic=add)
        if confidence:
            for variant,original in (('intent_confidence','intent'),('shuffle_confidence','shuffle')):
                groups[variant][q] = dict(groups[original][q],
                    positive_weights=[1.]*len(base)+extra_weights,
                    weight_source='intent candidate rank; transferred unchanged to shuffle control')
            groups['intent_confidence'][q]['semantic_evidence'] = semantic_evidence.tolist()
            groups['intent_confidence'][q]['attribute_evidence'] = attr_evidence.tolist()
            audit[-1].update(confidence_weight_sum=float(sum(extra_weights)),
                             confidence_nonzero=int(np.count_nonzero(extra_weights)))
    return groups, dict(queries=audit,permutation=permutation.tolist(),
        eligible=sum(a['usable'] for a in audit),total=len(audit),
        anchors_with_additions=sum(a['usable'] and a['extra']>0 for a in audit),
        confidence_rule='0.5 * supported-relation background margin * above-median attribute rank' if confidence else None,
        protocol='fixed average PathSim base + matched-count mutual stable intent additions; shared negatives')
