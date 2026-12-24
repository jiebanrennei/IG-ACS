"""Experimental label-free boundary evidence and bounded connected edits.
Scores are heuristic evidence, never calibrated membership/attack probabilities.
"""
import numpy as np
from intent_conflict_diagnostic import percentile
from search_refinement import connected


def ordered(nodes, scores, reverse=False):
    return sorted(map(int, nodes), key=lambda v: ((-1 if reverse else 1)*float(scores[v]), v))


def boundary_pool(query, community, base, attribute, distribution, pool=64):
    """One fixed pool shared across evidence ablations. No label access."""
    if pool < 1 or query not in community:
        raise ValueError('Invalid boundary pool inputs')
    inside = ordered(set(community)-{query}, base)[:pool]
    outside = set(range(len(base)))-set(community)
    sources = {name: ordered(outside, score, True)[:pool]
               for name, score in [('structure_score', base), ('attribute', attribute),
                                   ('distribution', distribution)]}
    return inside, sorted(set().union(*map(set, sources.values()))), sources


def core_evidence(community, query, base, matrices, core_size=32):
    """Pseudo-core from frozen baseline; zero diagonals exclude self support."""
    if core_size < 1 or query not in community:
        raise ValueError('Invalid core configuration')
    core = [query]+ordered(set(community)-{query}, base, True)[:core_size-1]
    n = len(base)
    indicator = np.zeros(n); indicator[core] = 1
    fractions, counts, degrees = [], [], []
    for a in matrices:
        if a.shape != (n, n) or np.any(a.diagonal() != 0):
            raise ValueError('Expected observed adjacency without self loops')
        count = np.asarray(a @ indicator).ravel()
        degree = np.asarray(a.sum(1)).ravel()
        fractions.append(count/np.maximum(degree, 1))
        counts.append(count); degrees.append(degree)
    return core, np.stack(fractions), np.stack(counts), np.stack(degrees)


def evidence_variants(attribute, fractions, degree, d, neighbors, query, mismatch):
    # Equal relation contributions avoid degree-weighted domination by PSP.
    confidence = degree/(degree+5.)
    topology = np.mean([percentile(f)*c for f, c in zip(fractions, confidence)], axis=0)
    plain = .5*percentile(attribute)+.5*topology
    variants = {'attribute_topology': plain}
    raw = {'attribute': attribute, 'topology': topology}
    for name, assignments, context, anchor in (
        ('distribution', d, neighbors, query),
        ('mismatch', d, neighbors, mismatch)):
        sem = assignments @ assignments[anchor]
        ctx = np.stack([p @ assignments[anchor] for p in context])
        ctx_rank = np.mean([percentile(v)*c for v,c in zip(ctx,confidence)], axis=0)
        semantic = .5*percentile(sem)+.5*ctx_rank
        variants[name] = .5*plain+.5*semantic
        raw[name+'_self'] = sem
        for r in range(len(ctx)):
            raw[name+'_neighbor_%d'%r] = ctx[r]
    return variants, raw


def repair(query, community, adj, base, evidence, counts, core, inside, outside,
           max_edits=10, margin=.05, mode='both', policy='legacy'):
    """Fixed reference thresholds, no forced quota; connectivity checked per edit.

Add: evidence exceeds inside Q75; base rank >= inside Q25; >=2 core links
in one relation. Remove: evidence below outside Q25; base <= outside Q75.
These are predeclared heuristic rules; labels never enter this function.
The evidence policy removes only the base-score and core-link vetoes.
Evidence thresholds, candidate pools, protected core and edit budget stay fixed.
"""
    if (max_edits < 0 or margin < 0 or mode not in ('both', 'add', 'remove')
            or policy not in ('legacy', 'evidence')):
        raise ValueError('Invalid repair settings')
    result = set(community)
    stats = dict(status='ok', policy=policy, operations=[], gates=dict(
        add_candidates=0, remove_candidates=0, evidence_rejected=0,
        base_rejected=0, core_links_rejected=0, protected_rejected=0,
        eligible=0, connectivity_rejected=0, budget_deferred=0))
    gates = stats['gates']
    if not connected(result, adj, query):
        stats['status'] = 'skipped_disconnected_baseline'
        return result, stats
    if not inside or not outside or max_edits == 0:
        stats['status'] = 'no_edits'
        return result, stats
    base_rank = percentile(base)
    upper = float(np.quantile(evidence[inside], .75))
    lower = float(np.quantile(evidence[outside], .25))
    add_floor = float(np.quantile(base_rank[inside], .25))
    remove_ceiling = float(np.quantile(base_rank[outside], .75))
    stats['thresholds'] = dict(add_evidence=upper, remove_evidence=lower,
        add_base=add_floor, remove_base=remove_ceiling, margin=margin)
    choices = []
    if mode in ('both','add'):
        for v in outside:
            gates['add_candidates'] += 1
            gain = float(evidence[v]-upper)
            if gain <= margin:
                gates['evidence_rejected'] += 1
            elif policy == 'legacy' and base_rank[v] < add_floor:
                gates['base_rejected'] += 1
            elif policy == 'legacy' and counts[:,v].max() < 2:
                gates['core_links_rejected'] += 1
            else:
                choices.append((gain, 'add', int(v)))
    if mode in ('both','remove'):
        for v in inside:
            gates['remove_candidates'] += 1
            gain = float(lower-evidence[v])
            if v == query or v in core:
                gates['protected_rejected'] += 1
            elif gain <= margin:
                gates['evidence_rejected'] += 1
            elif policy == 'legacy' and base_rank[v] > remove_ceiling:
                gates['base_rejected'] += 1
            else:
                choices.append((gain, 'remove', int(v)))
    gates['eligible'] = len(choices)
    for index, (gain, action, v) in enumerate(sorted(choices, key=lambda t: (-t[0], t[1], t[2]))):
        if len(stats['operations']) >= max_edits:
            gates['budget_deferred'] = len(choices) - index
            break
        trial = result|{v} if action == 'add' else result-{v}
        if connected(trial, adj, query):
            result = trial
            stats['operations'].append(dict(action=action, node=v, evidence_margin=gain))
        else:
            gates['connectivity_rejected'] += 1
    return result, stats


def metrics(community, labels, query):
    pred = set(community)-{query}
    truth = set(np.flatnonzero(np.asarray(labels)==labels[query]))-{query}
    hits = len(pred & truth)
    return dict(precision=hits/max(1,len(pred)), recall=hits/max(1,len(truth)),
        f1=2*hits/max(1,len(pred)+len(truth)), jaccard=hits/max(1,len(pred|truth)),
        size=len(pred), tp=hits, fp=len(pred)-hits, fn=len(truth)-hits)
