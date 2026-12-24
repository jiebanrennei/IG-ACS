"""Evaluate initial/best prototype checkpoints on the same saved queries; no fitting."""
import argparse
import json
import sys
from datetime import datetime
from pathlib import Path
from time import perf_counter
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import numpy as np
import scipy.sparse as sp
import torch
from experiment_runtime import configure_runtime,write_json
from evaluation_runtime import resolve_device
from shared.raw_baseline_protocol import load_inputs,SPECS,digest
from joint_relation_training import JointRelationModel
from learned_dual_view import LearnedDualView,pair_codes
from utils import _sparsify_topk,_binarize_symmetric,_sparse_to_edge_index
from train_joint_relations import evaluate
from query_prototype_distribution import distribution_guided_search,distribution_guided_search_many
from eval import _build_adj_list


def read(path):return json.loads(Path(path).read_text(encoding='utf-8'))


def load_model(ck,device):
    a=ck['arguments']
    if a.get('search_mode')!='prototype':raise ValueError('Expected prototype checkpoint')
    backbone=JointRelationModel(**ck['architecture'],mode='equal').to(device)
    model=LearnedDualView(backbone,ck['static_logits'].to(device),ck['floor'],
        a['delete_fraction'],a['add_fraction'],a['edge_head'],a['attack_policy'],
        a['repair_policy'],a['seed'],a['fusion'],a.get('candidate_policy','legacy'),
        a.get('candidate_topk',5),candidate_rank=a.get('candidate_rank','ordinal'),
        search_mode='prototype').to(device)
    model.prepare_intent_search_checkpoint(ck['state_dict'])
    model.load_state_dict(ck['state_dict'],strict=True)
    model.restore_reconstruction_state(ck.get('reconstruction_state'))
    return model.eval()


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run',type=Path,required=True)
    parser.add_argument('--device',choices=['cpu','cuda'],default='cuda')
    parser.add_argument('--max-queries',type=int,default=0)
    parser.add_argument('--search-only',action='store_true',help='Replay saved scores: exact search parity and timing; no model forward')
    args=parser.parse_args()
    if args.max_queries<0:parser.error('--max-queries must be nonnegative')
    configure_runtime(0);torch.use_deterministic_algorithms(True)
    output=ROOT/'records'/('prototype_checkpoint_comparison_'+datetime.now().strftime('%Y%m%d_%H%M%S_%f'))
    output.mkdir();print('[output]',output,flush=True)
    report=dict(source=str(args.run.resolve()),search_only=args.search_only,conditions={},
        code_sha256={name:digest(ROOT/name) for name in ('query_prototype_distribution.py',
            'scripts/train_joint_relations.py','scripts/compare_prototype_checkpoints.py')})
    for attack in read(args.run/'aggregate.json')['conditions']:
        run=args.run/attack;manifest=read(run/'manifest.json');a=manifest['arguments']
        if a.get('search_mode')!='prototype':raise ValueError('Expected prototype run')
        full,x,labels,canonical,observed,provenance=load_inputs(a['dataset'],attack)
        if provenance!=manifest['provenance']:raise ValueError('Input provenance mismatch')
        queries=np.asarray(manifest['eval_queries'],dtype=np.int64)
        if not set(queries).issubset(set(canonical)):raise ValueError('Query mismatch')
        if args.max_queries:queries=queries[:args.max_queries]
        dest=output/attack;dest.mkdir()
        result=dict(dataset=a['dataset'],queries=queries.tolist(),
            partial=len(queries)!=len(manifest['eval_queries']) or manifest.get('smoke',False))
        stored=np.load(run/'scores.npz',allow_pickle=False)
        if args.search_only:
            adj=_build_adj_list(_sparse_to_edge_index(full),len(x))
            saved={(int(row['query']),float(row['w'])):set(row['nodes'])
                for row in (json.loads(line) for line in (run/'communities.jsonl').read_text().splitlines())}
            slow_seconds=fast_seconds=0.;checks=0
            for i,q in enumerate(queries):
                score=stored['scores'][int(np.flatnonzero(stored['queries']==q)[0])]
                def slow():return {w:distribution_guided_search(int(q),score,adj,w) for w in (0.,.1,.3,.5)}
                def fast():return distribution_guided_search_many(int(q),score,adj)
                # Alternate order to avoid assigning all warmup effects to one path.
                values={}
                for name,fn in ([('slow',slow),('fast',fast)] if i%2==0 else [('fast',fast),('slow',slow)]):
                    start=perf_counter();values[name]=fn();elapsed=perf_counter()-start
                    if name=='slow':slow_seconds+=elapsed
                    else:fast_seconds+=elapsed
                for w,comm in values['fast'].items():
                    if comm!=values['slow'][w] or comm-{int(q)}!=saved[int(q),w]:
                        raise AssertionError(f'Search changed for query {q}, w={w}')
                    checks+=1
                if (i+1)%10==0 or i+1==len(queries):print('[parity]',i+1,'/',len(queries),flush=True)
            result.update(exact_community_checks=checks,reference_search_seconds=slow_seconds,
                shared_search_seconds=fast_seconds,search_speedup=slow_seconds/max(fast_seconds,1e-12),
                timing_scope='search only; includes pruning; excludes model and candidate generation')
        else:
            device=resolve_device(args.device);upper=[];codes=[]
            topk=int(read(ROOT/'configs'/(a['dataset'].lower()+'_raw_mixed.json'))['train']['sparsify_topk'])
            for name in SPECS[a['dataset']][1]:
                raw=sp.load_npz(observed/(name+'.npz')).tocsr();ei=_sparse_to_edge_index(raw)
                codes.append(pair_codes(ei[:,ei[0]!=ei[1]],len(x)))
                sparse=_sparsify_topk(raw,topk) if raw.nnz/len(x)>topk else _binarize_symmetric(raw)
                ei=_sparse_to_edge_index(sparse);upper.append(ei[:,ei[0]<ei[1]].to(device))
            x=x.to(device);graph=(upper,codes,np.load(run/'proposal_codes.npy',allow_pickle=False))
            deleted=set(np.load(observed/'edges_deleted.npy',allow_pickle=False).reshape(-1).tolist())
            if digest(run/'best.pt')!=read(run/'complete.json')['best_sha256']:raise ValueError('Best checksum mismatch')
            for name in ('initial','best'):
                ck=torch.load(run/(name+'.pt'),map_location=device);model=load_model(ck,device)
                if ck['arguments']!=a:raise ValueError('Checkpoint arguments differ from run manifest')
                if name=='initial' and ck['step']!=0:raise ValueError('Initial checkpoint must be step zero')
                target=dest/name;target.mkdir();model.evaluation_tag='prototype_'+name
                evaluate(model,x,graph,queries,full,labels,deleted,target)
                summary=read(target/'summary.json')
                result[name]=dict(step=ck['step'],sha256=digest(run/(name+'.pt')),results=summary['results'])
                if name=='best':
                    current=np.load(target/'scores.npz',allow_pickle=False)
                    indices=[int(np.flatnonzero(stored['queries']==q)[0]) for q in queries]
                    np.testing.assert_allclose(current['scores'],stored['scores'][indices],atol=2e-5,rtol=2e-5)
                    result['stored_score_parity']=True
                del model,ck
            result['delta_best_minus_initial']=[dict(w=b['w'],**{k:b[k]-i[k] if b[k] is not None and i[k] is not None else None
                for k in ('F1','AP','ARR_union')}) for i,b in zip(result['initial']['results'],result['best']['results'])]
        report['conditions'][attack]=result;write_json(output/'comparison.json',report)
        print('[result]',json.dumps(result if args.search_only else result['delta_best_minus_initial']),flush=True)
    print('[done]',output,flush=True)


if __name__=='__main__':main()
