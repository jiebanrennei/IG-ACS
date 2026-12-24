"""Perturb raw typed relations: delete 5%, insert 5%, rebuild all metapaths.
Defaults: ALL relation types, seed 42, data/raw_mixed_v2/{dataset}/seed_42.
PS/PC replace associations while retaining exactly one relation per paper.
Evaluation truth is stored separately from model inputs; no training is run.
"""
import argparse
import hashlib
import json
from pathlib import Path
import pickle
import shutil

import numpy as np
import scipy.sparse as sp

ROOT = Path(__file__).resolve().parents[1]
# Relation tuple = left node type, right node type (local IDs in text files).
SPECS = {
    'ACM': dict(directory='acm', replacements=('ps',), relations={'pa':(0,1), 'ps':(0,2)},
                feature='p_feat.npz', paths=('pap','psp'), zero_diagonal=False),
    'DBLP': dict(directory='dblp', replacements=('pc',), relations={'pa':(1,0), 'pc':(1,3), 'pt':(1,2)},
                 feature='a_feat.npz', paths=('apa','apcpa','aptpa'), zero_diagonal=False),
    'IMDB': dict(directory='imdb_new', replacements=(), relations={'ma':(0,1), 'md':(0,2)},
                 feature='m_feat.npz', paths=('mam','mdm'), zero_diagonal=True),
}


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(1024*1024), b''):
            h.update(block)
    return h.hexdigest()


def pairs(matrix):
    row, col = matrix.nonzero()
    order = np.lexsort((col, row))
    return np.column_stack((row[order], col[order])).astype(np.int64).reshape(-1, 2)


def perturb_relation(matrix, seed, replace_associations=False):
    """Sample unique raw edges/nonedges, never recreate an originally present edge."""
    edges = pairs(matrix)
    count = len(edges)//20
    if not count:
        raise ValueError('5% budget rounds to zero; source relation is too small')
    width = matrix.shape[1]
    if replace_associations and (width < 2 or not np.all(np.diff(matrix.tocsr().indptr) == 1)):
        raise ValueError('Association replacement requires exactly one edge per row and at least two destinations')
    occupied = edges[:,0]*width + edges[:,1]
    available = int(matrix.shape[0])*width - len(edges)
    if available < count:
        raise ValueError('Insufficient original nonedges for exact insertion budget')
    rng = np.random.default_rng(seed)
    removed_indices = np.sort(rng.choice(len(edges), count, replace=False))
    deleted = edges[removed_indices]
    if replace_associations:
        destinations = rng.integers(0, width-1, size=count)
        destinations += destinations >= deleted[:,1]
        added = np.column_stack((deleted[:,0], destinations)).astype(np.int64)
    else:
        # Uniform ranks in the complement, without an NxN allocation.
        ranks = np.sort(rng.choice(available, count, replace=False))
        lo, hi = ranks.copy(), ranks + len(edges)
        while np.any(lo < hi):
            mid = (lo+hi)//2
            left = mid+1-np.searchsorted(occupied, mid, side='right') < ranks+1
            lo = np.where(left, mid+1, lo)
            hi = np.where(left, hi, mid)
        added = np.column_stack((lo//width, lo%width)).astype(np.int64)
    keep = np.ones(len(edges), dtype=bool); keep[removed_indices] = False
    new_edges = np.concatenate((edges[keep], added))
    modified = sp.csr_matrix((np.ones(len(new_edges), dtype=np.int64),
                            (new_edges[:,0],new_edges[:,1])), shape=matrix.shape)
    delta = modified-matrix
    if (set(map(tuple,pairs(delta < 0))) != set(map(tuple,deleted)) or
            set(map(tuple,pairs(delta > 0))) != set(map(tuple,added))):
        raise ValueError('Raw perturbation records do not match matrix changes')
    return modified, deleted, added


def metapaths(name, relations):
    if name == 'ACM':
        left = {'pap':relations['pa'], 'psp':relations['ps']}
    elif name == 'DBLP':
        ap = relations['pa'].T.tocsr()
        left = {'apa':ap, 'apcpa':ap@relations['pc'], 'aptpa':ap@relations['pt']}
    else:
        left = {'mam':relations['ma'], 'mdm':relations['md']}
    for path, b in left.items():
        a = (b@b.T).tocsr()  # int64 counts; never multiply uint8 adjacency
        if SPECS[name]['zero_diagonal']:
            a.setdiag(0)
        a.eliminate_zeros(); a.sort_indices()
        yield path, a


def global_graph(relations, types, spec, type_codes):
    ids = {int(t):np.flatnonzero(types == t) for t in np.unique(types)}
    rows, cols, codes = [], [], []
    for name, matrix in relations.items():
        lt, rt = spec['relations'][name]
        e = pairs(matrix); u, v = ids[lt][e[:,0]], ids[rt][e[:,1]]
        rows.extend((u,v)); cols.extend((v,u))
        codes.extend((np.full(len(e),type_codes[lt,rt]),np.full(len(e),type_codes[rt,lt])))
    for t, nodes in ids.items():
        rows.append(nodes); cols.append(nodes); codes.append(np.full(len(nodes),type_codes[t,t]))
    row, col, code = np.concatenate(rows), np.concatenate(cols), np.concatenate(codes)
    adj = sp.csr_matrix((np.ones(len(row),dtype=np.uint8),(row,col)),shape=(len(types),len(types)))
    edge_types = {(int(u),int(v)):int(c) for u,v,c in zip(row,col,code)}
    return adj, edge_types


def load_source(name, source):
    spec = SPECS[name]
    types = np.load(source/'node_types.npy', allow_pickle=False)
    if types.ndim != 1:
        raise ValueError('Expected one-dimensional node types')
    sizes = {int(t):int(sum(types == t)) for t in np.unique(types)}
    relations = {}
    for rel, (lt,rt) in spec['relations'].items():
        edges = np.loadtxt(source/(rel+'.txt'),dtype=np.int64).reshape(-1,2)
        shape = (sizes[lt],sizes[rt])
        if len(edges) == 0 or (edges < 0).any() or (edges >= np.array(shape)).any():
            raise ValueError('Out-of-range local relation IDs: '+rel)
        if len(np.unique(edges,axis=0)) != len(edges):
            raise ValueError('Duplicate source relation pairs: '+rel)
        relations[rel] = sp.csr_matrix((np.ones(len(edges),dtype=np.int64),
                                       (edges[:,0],edges[:,1])),shape=shape)
    with (source/'edge2type.pickle').open('rb') as f:
        old_codes = pickle.load(f)  # Existing trusted local dataset format
    type_codes = {}
    for (u,v), code in old_codes.items():
        key = (int(types[u]),int(types[v]))
        if key in type_codes and type_codes[key] != code:
            raise ValueError('Multiple codes for node-type pair')
        type_codes[key] = code
    adj, codes = global_graph(relations, types, spec, type_codes)
    if (adj != (sp.load_npz(source/'adj.npz') > 0)).nnz or codes != old_codes:
        raise ValueError('Raw relations do not reconstruct source heterogeneous graph')
    for path, rebuilt in metapaths(name, relations):
        if (rebuilt != sp.load_npz(source/(path+'.npz'))).nnz:
            raise ValueError('Raw relations do not reconstruct exact source counts: '+path)
    if (sp.load_npz(source/spec['feature']).shape[0] != sizes[0] or
            np.load(source/'labels.npy').shape != (sizes[0],)):
        raise ValueError('Target features/labels disagree with node IDs')
    return relations, types, type_codes


def binary_no_loops(a):
    a = (a > 0).astype(np.int8).tocsr()
    a.setdiag(0); a.eliminate_zeros()
    return a


def change_report(before, after):
    delta = after-before
    delta.eliminate_zeros()
    support_delta = binary_no_loops(after)-binary_no_loops(before)
    deleted = pairs(sp.triu(support_delta < 0,k=1,format='csr'))
    added = pairs(sp.triu(support_delta > 0,k=1,format='csr'))
    common = sp.triu((before > 0).multiply(after > 0).multiply(delta != 0),k=1)
    info = dict(num_edges_original=binary_no_loops(before).nnz//2,
                num_edges_masked=binary_no_loops(after).nnz//2,
                num_edges_deleted=len(deleted),num_edges_added=len(added),
                surviving_pairs_with_changed_count=common.nnz,
                diagonal_counts_changed=int(np.count_nonzero(delta.diagonal())))
    return info, deleted, added, delta


def generate(name, source, output, seed, dry_run=False, strategy='random-mixed', pool_factor=2):
    spec = SPECS[name]
    relations, types, type_codes = load_source(name, source)
    if output.exists() and not dry_run:
        raise FileExistsError('Refusing to overwrite '+str(output))
    scorer = None
    if strategy != 'random-mixed':
        try:
            from .raw_attack_strategies import perturb, PathScorer
        except ImportError:
            from raw_attack_strategies import perturb, PathScorer
        if strategy == 'metapath-dice':
            scorer = PathScorer(name, relations, np.load(source/'labels.npy'))
    new_relations, changes, relation_info = {}, {}, {}
    for rel, original in relations.items():
        # Stable independent streams; changing iteration order does not change a relation.
        stream_id = int.from_bytes(hashlib.sha256((name+':'+rel).encode()).digest()[:4], 'little')
        stream = np.random.SeedSequence([seed, stream_id])
        replacement = rel in spec['replacements']
        print('[%s/%s] selecting %s changes' % (name,rel,strategy),flush=True)
        if strategy == 'random-mixed':
            modified, deleted, added = perturb_relation(original, stream, replacement)
            audit = {}
        else:
            modified, deleted, added, audit = perturb(original, stream, strategy, replacement,
                scorer, rel, pool_factor)
        new_relations[rel] = modified
        changes[rel] = (deleted, added)
        relation_info[rel] = dict(local_id_types=list(spec['relations'][rel]),
            original_edges=original.nnz, deleted=len(deleted), added=len(added),
            actual_each_ratio=len(deleted)/original.nnz, rng_stream_id=stream_id,
            policy='one_per_row_replacement' if replacement else 'uniform_deletion_insertion',
            evaluation_file='evaluation/raw_'+rel+'_changes.npz')
        if audit:
            relation_info[rel].update(audit)
        print('[%s] raw %s: original=%d delete=%d add=%d (each %.5f%%; %s)' %
              (name,rel,original.nnz,len(deleted),len(added),100*len(deleted)/original.nnz,
               relation_info[rel]['policy']),flush=True)
    raw_count = sum(m.nnz for m in relations.values())
    delete_count = sum(len(d) for d,a in changes.values())
    add_count = sum(len(a) for d,a in changes.values())
    copy_files = sorted(set(source.glob('*_feat.npz')) | {source/'labels.npy',source/'node_types.npy'})
    if (source/'movie_text.tsv').exists():
        copy_files.append(source/'movie_text.tsv')
    source_files = copy_files + [source/(r+'.txt') for r in relations] + [
        source/(p+'.npz') for p in spec['paths']] + [source/'adj.npz',source/'edge2type.pickle']
    fingerprints = {p.name:sha256(p) for p in source_files}
    manifest = dict(schema='raw-relations-mixed-v2',dataset=name,seed=seed,
        numpy_version=np.__version__,perturbed_relations=list(relations),raw_relations=relation_info,
        raw_num_edges_original=raw_count,raw_num_edges_deleted=delete_count,raw_num_edges_added=add_count,
        requested_delete_ratio=.05,requested_add_ratio=.05,actual_each_ratio=delete_count/raw_count,
        budget='floor(M_r/20) each per relation; M_r = original unique edges of relation r',
        sampling='independent per-relation streams; original type-compatible nonedges; PS/PC one-per-row replacement; no labels',
        features='fixed observed attributes copied unchanged; no feature perturbation or recomputation',
        source=str(source),source_sha256=fingerprints,generator_sha256=sha256(__file__),
        node_id_mapping='local index within sorted global IDs of each node type in node_types.npy',
        metapaths={},evaluation_root_edges='target-node pairs: changes in the UNION of all configured metapaths')
    manifest['strategy'] = strategy
    if strategy != 'random-mixed':
        manifest['schema'] = 'raw-relations-strategies-v3'
        manifest['strategy_implementation_sha256'] = sha256(Path(__file__).with_name('raw_attack_strategies.py'))
        manifest['sampling'] = ('clean copy' if strategy == 'clean' else
            'per-relation independent streams; original legal nonedges; one-per-row PS/PC replacements; '+
            ('clean degree-product deletion, uniform insertion; no labels' if strategy == 'degree-mixed' else
             'label-aware static candidate ranking on clean paths; approximate DICE-style attack, not standard DICE'))
        manifest['labels_used_for_attack'] = strategy == 'metapath-dice'
        if strategy == 'clean':
            manifest.update(requested_delete_ratio=0.,requested_add_ratio=0.,budget='zero edits',perturbed_relations=[])
    if not dry_run:
        output.mkdir(parents=True,exist_ok=False)
        (output/'evaluation').mkdir()
        for f in copy_files:
            shutil.copy2(f,output/f.name)
        for rel, matrix in new_relations.items():
            np.savetxt(output/(rel+'.txt'),pairs(matrix),fmt='%d',delimiter='	')
        for rel, (deleted,added) in changes.items():
            np.savez_compressed(output/'evaluation'/('raw_'+rel+'_changes.npz'),deleted=deleted,added=added)
        adj, edge_types = global_graph(new_relations,types,spec,type_codes)
        sp.save_npz(output/'adj.npz',adj)
        with (output/'edge2type.pickle').open('wb') as f:
            pickle.dump(edge_types,f)
    n = int(sum(types == 0))
    old_union = sp.csr_matrix((n,n),dtype=np.int8); new_union = old_union.copy()
    for path, after in metapaths(name,new_relations):
        before = sp.load_npz(source/(path+'.npz')).astype(np.int64)
        info, d, a, delta = change_report(before,after)
        if scorer is not None:
            labels=scorer.labels
            same_d=int(np.sum(labels[d[:,0]]==labels[d[:,1]]))
            same_a=int(np.sum(labels[a[:,0]]==labels[a[:,1]]))
            info['attack_effect'] = dict(same_deleted=same_d,cross_deleted=len(d)-same_d,
                same_added=same_a,cross_added=len(a)-same_a,
                normalized_net_score=(2*same_d-len(d)+len(a)-2*same_a)/max(1,info['num_edges_original']))
        manifest['metapaths'][path] = info
        old_union = old_union.maximum(binary_no_loops(before))
        new_union = new_union.maximum(binary_no_loops(after))
        print('  %s: projected delete=%d add=%d surviving_count_changes=%d' %
              (path,len(d),len(a),info['surviving_pairs_with_changed_count']),flush=True)
        if not dry_run:
            sp.save_npz(output/(path+'.npz'),after)
            sp.save_npz(output/'evaluation'/(path+'_count_delta.npz'),delta)
            np.savez_compressed(output/'evaluation'/(path+'_changes.npz'),deleted=d,added=a)
            if (sp.load_npz(output/(path+'.npz')) != after).nnz:
                raise ValueError('Saved metapath differs from rebuilt graph')
            if (before + sp.load_npz(output/'evaluation'/(path+'_count_delta.npz')) != after).nnz:
                raise ValueError('Count changes cannot reconstruct saved metapath')
    union_info, union_d, union_a, _ = change_report(old_union,new_union)
    manifest['union'] = union_info
    print('  UNION: delete=%d add=%d -> %s' % (len(union_d),len(union_a),output),flush=True)
    if dry_run:
        return manifest
    sp.save_npz(output/'meta_adj.npz',new_union)
    # Existing ARR code requires TARGET node IDs, not raw bipartite pairs.
    np.save(output/'edges_deleted.npy',union_d); np.save(output/'edges_added.npy',union_a)
    np.savez_compressed(output/'evaluation'/'union_changes.npz',deleted=union_d,added=union_a)
    mask_info = dict(dataset=name,mask_name='raw_multi_mixed_del05_add05',num_nodes=n,
        S_plus=None,S_plus_size=0,edge_record_scope='union of all metapaths; target local node IDs',
        seed=seed,**union_info)
    mask_info['strategy'] = strategy
    mask_info['metric_protocol'] = 'raw_union_v1'
    if strategy != 'random-mixed':
        mask_info['mask_name'] = 'raw_multi_'+strategy
    (output/'mask_info.json').write_text(json.dumps(mask_info,indent=2),encoding='utf-8')
    (output/'pert_info.json').write_text(json.dumps(dict(dataset=name,type='raw_multirelation_mixed',strategy=strategy,
        seed=seed,edge_noise_ratio=add_count/raw_count,edge_drop_ratio=delete_count/raw_count,
        feature_noise_std=0.,ratio_scope='all raw relation types',relations=relation_info),indent=2),encoding='utf-8')
    # Verify all generated relation text, heterogeneous graph and exact path counts together.
    replay, _, _ = load_source(name,output)
    for rel in relations:
        if (replay[rel] != new_relations[rel]).nnz:
            raise ValueError('Saved raw relation mismatch: '+rel)
        if rel in spec['replacements'] and not np.all(np.diff(replay[rel].indptr) == 1):
            raise ValueError('One-per-row constraint violated: '+rel)
        with np.load(output/'evaluation'/('raw_'+rel+'_changes.npz')) as raw:
            raw_delta = replay[rel]-relations[rel]
            for key, actual in [('deleted',pairs(raw_delta < 0)),('added',pairs(raw_delta > 0))]:
                np.testing.assert_array_equal(raw[key],actual)
    for f in copy_files:
        if sha256(output/f.name) != fingerprints[f.name]:
            raise ValueError('Copied attribute file changed: '+f.name)
    if any(sha256(source/file) != digest for file,digest in fingerprints.items()):
        raise ValueError('Source files changed during generation')
    manifest['validated'] = True
    manifest['output_sha256'] = {p.relative_to(output).as_posix():sha256(p)
                                for p in sorted(output.rglob('*')) if p.is_file()}
    (output/'perturbation_manifest.json').write_text(json.dumps(manifest,indent=2),encoding='utf-8')
    print('  [verified] raw relations, heterogeneous graph, metapath counts and records agree',flush=True)
    return manifest


def verify_existing(name, source, output, seed, strategy, pool_factor):
    manifest_path = output/'perturbation_manifest.json'
    if not manifest_path.is_file():
        raise ValueError('Incomplete dataset (missing manifest), preserved: '+str(output))
    manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
    schema = 'raw-relations-mixed-v2' if strategy == 'random-mixed' else 'raw-relations-strategies-v3'
    if (manifest.get('schema') != schema or manifest.get('validated') is not True
            or manifest.get('dataset') != name or manifest.get('seed') != seed
            or manifest.get('strategy','random-mixed') != strategy):
        raise ValueError('Existing dataset protocol mismatch: '+str(output))
    if strategy == 'metapath-dice' and any(
            r.get('pool_factor') != pool_factor for r in manifest['raw_relations'].values()):
        raise ValueError('Existing DICE pool-factor mismatch: '+str(output))
    for root, key in ((source,'source_sha256'),(output,'output_sha256')):
        hashes = manifest.get(key)
        if not hashes:
            raise ValueError('Missing dataset fingerprints: '+str(manifest_path))
        for filename, expected in hashes.items():
            path = root/filename
            if not path.is_file() or sha256(path) != expected:
                raise ValueError('Dataset file missing or changed: '+str(path))
    print('[skip verified] '+str(output),flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset',choices=['all',*SPECS],default='all')
    parser.add_argument('--seed',type=int,default=42)
    parser.add_argument('--data-dir',type=Path,default=ROOT/'datasets')
    parser.add_argument('--strategy',choices=['random-mixed','clean','degree-mixed','metapath-dice','new'],default='random-mixed',
                        help='new generates clean, degree-mixed and metapath-dice; leaves existing random data alone')
    parser.add_argument('--pool-factor',type=int,default=2,help='DICE candidate pool size / edit budget (>=1)')
    parser.add_argument('--output-dir',type=Path,default=None)
    parser.add_argument('--skip-existing',action='store_true',
                        help='Verify completed dataset manifests/hashes and skip; incomplete outputs still fail')
    parser.add_argument('--dry-run',action='store_true',help='Validate and calculate changes without writing datasets')
    args = parser.parse_args()
    if args.seed < 0:
        parser.error('Seed must be nonnegative')
    if args.pool_factor < 1:
        parser.error('pool-factor must be >=1')
    strategies = ['clean','degree-mixed','metapath-dice'] if args.strategy=='new' else [args.strategy]
    output_root = args.output_dir or ROOT/'data'/('raw_mixed_v2' if args.strategy=='random-mixed' else 'raw_attacks_v3')
    names = list(SPECS) if args.dataset == 'all' else [args.dataset]
    jobs = []
    for name in names:
        spec = SPECS[name]; source=(args.data_dir/spec['directory']).resolve()
        required = [spec['feature'],'labels.npy','node_types.npy','adj.npz','edge2type.pickle']
        required += [r+'.txt' for r in spec['relations']] + [p+'.npz' for p in spec['paths']]
        for file in required:
            if not (source/file).is_file():
                raise FileNotFoundError(source/file)
        for strategy in strategies:
            parent=output_root if strategy=='random-mixed' else output_root/strategy
            output=(parent/name/('seed_'+str(args.seed))).resolve()
            if output == source or source in output.parents:
                raise ValueError('Output cannot be inside raw source directory')
            if output.exists() and args.skip_existing:
                verify_existing(name,source,output,args.seed,strategy,args.pool_factor)
                continue
            if output.exists() and not args.dry_run:
                raise FileExistsError('Refusing to overwrite '+str(output)+
                                      '; use --skip-existing to verify and skip completed data')
            jobs.append((name,source,output,strategy))
    for name,source,output,strategy in jobs:
        generate(name,source,output,args.seed,args.dry_run,strategy,args.pool_factor)
    print('[done] '+('preview only; no datasets written' if args.dry_run else str(output_root.resolve())))


if __name__ == '__main__':
    main()
