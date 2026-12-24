"""Frozen DBLP backbone + observed-relation intervention evidence.

A: fixed static1000; A_plus: continued static fitting; B: local correction;
C: B with intervention response; D: C with margin consistency.
All fitted controls use the same seven views and query schedule.
"""
import argparse
import hashlib
import json
import sys
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np
import scipy.sparse as sp
import torch
from torch.nn import functional as F
from experiment_runtime import configure_runtime, write_json
from shared.raw_baseline_protocol import load_inputs, digest
from evaluation_runtime import resolve_device
from query_evidence_fusion import extract_evidence
from joint_relation_training import JointRelationModel, ranking_loss
from counterfactual_fusion import edit_relation, CandidateCorrection, CorrectionEvaluation, margin_consistency
from refine_evidence_fusion import validate_sources, read, snapshot, improved_state, ATTACKS
from generate_raw_mixed_data import metapaths
from train_joint_relations import evaluate
from utils import _sparsify_topk, _binarize_symmetric, _sparse_to_edge_index

STATIC_RUNS = {0:'20261206_184212_303524', 1:'20261206_190659_016825',
               2:'20261206_191411_470175'}
MODES = ['A', 'A_plus', 'B', 'C', 'D']


def raw_relations(observed):
    types = np.load(observed/'node_types.npy', allow_pickle=False)
    result = {}
    for name, left, right in [('pa',1,0), ('pc',1,3), ('pt',1,2)]:
        pairs = np.loadtxt(observed/(name+'.txt'), dtype=np.int64, ndmin=2)
        result[name] = sp.csr_matrix((np.ones(len(pairs), dtype=np.int64),
                         (pairs[:,0], pairs[:,1])), shape=(int((types==left).sum()), int((types==right).sum())))
    return result


def encode_graph(relations, device, topk, expected=None):
    edges, degrees = [], []
    for name, raw in metapaths('DBLP', relations):
        if expected is not None and (raw != sp.load_npz(expected/(name+'.npz'))).nnz:
            raise ValueError('Raw reconstruction differs: '+name)
        support = raw.copy(); support.setdiag(0); support.eliminate_zeros()
        degrees.append(torch.from_numpy(np.diff(support.indptr).copy()).float())
        sparse = _sparsify_topk(raw, topk) if raw.nnz/raw.shape[0] > topk else _binarize_symmetric(raw)
        ei = _sparse_to_edge_index(sparse); up = ei[:,ei[0]<ei[1]]
        edges.append(torch.cat([up, up.flip(0)], 1).to(device))
    return edges, torch.stack(degrees)


def interventions(observed, fraction, seed, device, topk, out):
    relations = raw_relations(observed)
    graphs, degrees, records = [], [], []
    graph, deg = encode_graph(relations, device, topk, expected=observed)
    graphs.append(graph); degrees.append(deg)
    records.append(dict(name='observed', edit_count=0))
    for index, name in enumerate(('pa','pc','pt')):
        for offset, kind in enumerate(('delete','insert')):
            local_seed = seed+100*index+offset
            changed, edits = edit_relation(relations[name], fraction, kind, local_seed)
            view = dict(relations); view[name] = changed
            graph, deg = encode_graph(view, device, topk)
            graphs.append(graph); degrees.append(deg)
            filename = name+'_'+kind+'_synthetic_edits.npy'
            np.save(out/filename, edits, allow_pickle=False)
            records.append(dict(name=name+'_'+kind, seed=local_seed, edit_count=len(edits),
                                edits_file=filename, edits_sha256=digest(out/filename)))
    return graphs, torch.stack(degrees), records


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--seed', type=int, choices=[0,1,2], default=0)
    p.add_argument('--attack', choices=['all','both',*ATTACKS], default='all')
    p.add_argument('--modes', nargs='+', choices=MODES, default=MODES)
    p.add_argument('--steps', type=int, default=500)
    p.add_argument('--fraction', type=float, default=.02)
    p.add_argument('--intervention-seed', type=int, default=7301)
    p.add_argument('--learning-rate', type=float, default=.001)
    p.add_argument('--consistency', type=float, default=.1)
    p.add_argument('--shrinkage', type=float, default=.01)
    p.add_argument('--bound', type=float, default=.5)
    p.add_argument('--save-every', type=int, default=100)
    p.add_argument('--max-queries', type=int, default=0)
    p.add_argument('--smoke', action='store_true', help='only 4 training, 2 validation and 2 evaluation queries; nonresearch run')
    p.add_argument('--cache-root', type=Path, help='reuse a previous run cache after exact provenance validation')
    p.add_argument('--device', choices=['cpu','cuda'], default='cuda')
    p.add_argument('--timeout-minutes', type=float, default=60)
    p.add_argument('--check-only', action='store_true')
    args = p.parse_args()
    if (min(args.steps,args.save_every)<1 or args.max_queries<0 or not 0<args.fraction<1
            or not all(np.isfinite(v) and v>0 for v in [args.learning_rate,args.bound,args.timeout_minutes])
            or not all(np.isfinite(v) and v>=0 for v in [args.consistency,args.shrinkage])
            or args.intervention_seed<0 or len(set(args.modes))!=len(args.modes)):
        p.error('Invalid settings')
    attacks = ATTACKS if args.attack=='all' else ATTACKS[:2] if args.attack=='both' else [args.attack]
    sources = validate_sources(args.seed, attacks)
    static_sources = {}
    for attack in attacks:
        static = ROOT/'runs'/('refine_fusion_static_'+STATIC_RUNS[args.seed])/attack
        done = read(static/'complete.json')
        if (done['evaluated_queries']!=150 or not done['strict_roundtrip'] or
                not done['backbone_frozen'] or digest(static/'best.pt')!=done['best_sha256']):
            raise ValueError('Invalid static1000 source')
        static_sources[attack] = static
    if args.check_only:
        print('[check] original checkpoints, splits, targets, static1000 checksums verified', flush=True)
        return
    configure_runtime(args.seed); torch.use_deterministic_algorithms(True)
    device = resolve_device(args.device); started = time.monotonic()
    def deadline():
        if time.monotonic()-started > 60*args.timeout_minutes:
            raise TimeoutError('Counterfactual experiment hard timeout')
    folder = ROOT/'runs'/('counterfactual_fusion_'+datetime.now().strftime('%Y%m%d_%H%M%S_%f'))
    folder.mkdir(); print('[output]', folder, flush=True)
    files = ['counterfactual_fusion.py','scripts/train_counterfactual_fusion.py',
             'scripts/generate_raw_mixed_data.py','query_evidence_fusion.py','joint_relation_training.py',
             'hii_gnn.py','utils.py','scripts/train_joint_relations.py','eval.py']
    code = {f:digest(ROOT/f) for f in files}
    write_json(folder/'plan.json', dict(arguments={k:str(v) if isinstance(v,Path) else v for k,v in vars(args).items()},
        code_sha256=code, smoke=args.smoke, primary='four-condition mean F1 at w=.3; AP secondary',
        protocol='frozen backbone and targets; all fitted groups see all seven views; observed pseudo validation selects checkpoint',
        limitations=['observed graph is not clean truth','pc insertion allows multiple venues as a stress intervention',
                     'synthetic views are fixed and shared across query splits; independent intervention generalization not tested']))
    aggregate = {}
    for attack, (fusion, source, manifest, _) in sources.items():
        deadline(); condition_started=time.monotonic(); out = folder/attack; out.mkdir()
        full,x,labels,queries,observed,prov = load_inputs('DBLP',attack)
        if prov != manifest['provenance'] or queries.tolist()!=manifest['eval_queries']:
            raise ValueError('Source provenance changed')
        train, valid = manifest['train_queries'], manifest['validation_queries']
        eval_ids = queries[:args.max_queries] if args.max_queries else queries
        if args.smoke:
            train, valid, eval_ids = train[:4], valid[:2], eval_ids[:2]
        targets = read(source/'targets_intent.json'); arch = manifest['architecture']
        static = static_sources[attack]
        prior = torch.load(static/'best.pt', map_location='cpu')
        if prior['stage']!='static' or prior['architecture']!=arch or prior['step']!=1000:
            raise ValueError('Expected registered static1000')
        if prior['source']['backbone_sha256'] != digest(source/'intent/model.pt'):
            raise ValueError('Static backbone mismatch')
        logits = prior['state_dict']['head.logits']; floor = prior['floor']
        ids = list(dict.fromkeys(train+valid+eval_ids.tolist()))
        topk = int(read(ROOT/'configs/dblp_raw_mixed.json')['train']['sparsify_topk'])
        identity = dict(backbone_sha256=digest(source/'intent/model.pt'), provenance=prov,
                        ids=ids, fraction=args.fraction, intervention_seed=args.intervention_seed, topk=topk,
                        code_sha256=code)
        identity_hash = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
        cache_path = (args.cache_root/attack/'response_cache.pt') if args.cache_root else out/'response_cache.pt'
        if args.cache_root:
            cache_meta = read(args.cache_root/attack/'cache_manifest.json')
            if cache_meta['identity_hash']!=identity_hash or digest(cache_path)!=cache_meta['cache_sha256']:
                raise ValueError('Cache provenance mismatch; do not mix smoke/full or code versions')
            payload = torch.load(cache_path, map_location='cpu')
            cache, degree, views = payload['cache'], payload['degree'], payload['views']
            write_json(out/'cache_manifest.json',dict(**cache_meta,reused_from=str(cache_path)))
        else:
            graphs, degree, views = interventions(observed,args.fraction,args.intervention_seed,device,topk,out)
            backbone = JointRelationModel(**arch, mode='equal').to(device)
            saved = torch.load(source/'intent/model.pt',map_location=device)
            backbone.load_state_dict(saved['state_dict'],strict=True); backbone.eval()
            for parameter in backbone.parameters(): parameter.requires_grad_(False)
            x = x.to(device); xn = F.normalize(x,dim=-1); cache = {}
            original_cache = torch.load(fusion/'frozen_cache.pt',map_location='cpu')
            for i,q in enumerate(ids):
                deadline(); scores = []
                for graph in graphs:
                    deadline(); scores.append(extract_evidence(backbone,x,graph,int(q))['scores'])
                torch.testing.assert_close(scores[0],original_cache[int(q)]['scores'],atol=2e-5,rtol=2e-5)
                cache[int(q)] = dict(scores=torch.stack(scores),attribute_cosine=(xn@xn[int(q)]).cpu())
                if (i+1)%10==0 or i+1==len(ids):
                    print('[cache %s] %d/%d (7 views)'%(attack,i+1,len(ids)),flush=True)
            torch.save(dict(cache=cache,degree=degree,views=views),cache_path)
            write_json(out/'cache_manifest.json',dict(identity=identity,identity_hash=identity_hash,
                cache_sha256=digest(cache_path),initial_branch_score_match=True,views=views))
            del backbone,saved,graphs,original_cache,xn
        x=x.to(device); degree=degree.to(device)
        cache_seconds=time.monotonic()-condition_started
        write_json(out/'manifest.json',dict(train_queries=train,validation_queries=valid,eval_queries=eval_ids.tolist(),
            provenance=prov,static_source=str(static),static_sha256=digest(static/'best.pt'),
            targets_sha256=digest(source/'targets_intent.json'),cache_path=str(cache_path),
            cache_identity=identity_hash,backbone_frozen=True,smoke=args.smoke))
        baseline = np.load(static/'scores.npz',allow_pickle=False)
        schedule = np.concatenate([np.random.RandomState(args.seed+j).permutation(train)
                                   for j in range((args.steps+len(train)-1)//len(train))])[:args.steps]
        aggregate[attack] = {}
        for mode in args.modes:
            deadline(); fit_started=time.monotonic(); dest=out/mode; dest.mkdir(); torch.manual_seed(args.seed)
            head=CandidateCorrection(logits,mode,floor,bound=args.bound).to(device)
            model=CorrectionEvaluation(cache,head,degree,device)
            for q in eval_ids:
                with torch.no_grad(): score=model(None,None,int(q))[0].cpu().numpy()
                idx=int(np.flatnonzero(baseline['queries']==q)[0])
                np.testing.assert_allclose(score,baseline['scores'][idx],atol=2e-5,rtol=2e-5)
            def validation():
                head.eval()
                with torch.no_grad():
                    return float(np.mean([float(ranking_loss(model(None,None,q)[0],targets[str(q)])) for q in valid]))
            initial=snapshot(head); best=validation(); state=snapshot(head); selected=0
            history=[dict(step=0,validation=best)]
            optimizer=None if mode=='A' else torch.optim.Adam([v for v in head.parameters() if v.requires_grad],
                lr=args.learning_rate,weight_decay=1e-4)
            def save(path,step,weights,with_optimizer=False):
                torch.save(dict(state_dict=weights,step=step,mode=mode,logits=logits,floor=floor,bound=args.bound,
                    cache_identity=identity_hash,static_sha256=digest(static/'best.pt'),
                    optimizer=optimizer.state_dict() if with_optimizer and optimizer else None),path)
            save(dest/'initial.pt',0,initial)
            for step,q in enumerate(schedule if optimizer else [],1):
                deadline(); head.train(); optimizer.zero_grad(); target=targets[str(q)]
                all_scores,weights,delta=head(*model.inputs(int(q)))
                rank=torch.stack([ranking_loss(s,target) for s in all_scores]).mean()
                consistency=margin_consistency(all_scores,target) if mode=='D' else rank.new_zeros(())
                loss=rank+args.shrinkage*delta.square().mean()+args.consistency*consistency
                if not torch.isfinite(loss): raise RuntimeError('Nonfinite loss')
                loss.backward()
                if any(v.grad is not None and not torch.isfinite(v.grad).all() for v in head.parameters()):
                    raise RuntimeError('Nonfinite gradients')
                torch.nn.utils.clip_grad_norm_(head.parameters(),5.); optimizer.step()
                row=dict(step=step,query=int(q),loss=float(loss.detach()),rank=float(rank.detach()),
                         consistency=float(consistency.detach()),mean_abs_delta=float(delta.detach().abs().mean()))
                if step==1 or step%10==0 or step==args.steps:
                    value=validation(); row['validation']=value
                    best,state,selected=improved_state(value,best,step,head,state,selected)
                    print('[%s/%s] step=%d rank=%.5f val=%.5f best_step=%d'%(attack,mode,step,row['rank'],value,selected),flush=True)
                history.append(row)
                if step%args.save_every==0:
                    save(dest/('step_%04d.pt'%step),step,snapshot(head),True)
                if step%10==0: write_json(dest/'training.json',history)
            final=snapshot(head)
            changed=any(not torch.equal(initial[k],final[k]) for k in initial)
            if optimizer and not changed: raise RuntimeError('No update in '+mode)
            if mode not in ('A_plus',) and not torch.equal(initial['prior'],final['prior']):
                raise RuntimeError('Static prior changed unexpectedly')
            save(dest/'final.pt',args.steps if optimizer else 0,final,True)
            save(dest/'best.pt',selected,state); write_json(dest/'training.json',history)
            head.load_state_dict(state,strict=True); head.eval()
            with torch.no_grad(): reference=model(None,None,valid[0])[0].clone()
            head.load_state_dict(torch.load(dest/'best.pt',map_location=device)['state_dict'],strict=True)
            with torch.no_grad(): torch.testing.assert_close(model(None,None,valid[0])[0],reference,rtol=0,atol=0)
            fit_seconds=time.monotonic()-fit_started
            # Original edit metadata is used ONLY by the unchanged evaluator.
            deadline(); deleted=set(np.load(observed/'edges_deleted.npy',allow_pickle=False).reshape(-1).tolist())
            eval_started=time.monotonic()
            evaluate(model,x,None,eval_ids,full,labels,deleted,dest); deadline()
            primary=next(r for r in read(dest/'summary.json')['results'] if r['w']==.3)
            aggregate[attack][mode]={k:primary[k] for k in ['F1','AP']}
            aggregate[attack][mode]['selected_step']=selected
            write_json(dest/'complete.json',dict(evaluated_queries=len(eval_ids),selected_step=selected,
                parameters_updated=changed,strict_roundtrip=True,initial_score_match=True,backbone_frozen=True,
                best_sha256=digest(dest/'best.pt'),smoke=args.smoke,cache_seconds=cache_seconds,
                fit_seconds=fit_seconds,evaluation_seconds=time.monotonic()-eval_started,
                trainable_parameters=sum(v.numel() for v in head.parameters() if v.requires_grad)))
            write_json(folder/'aggregate.json',dict(conditions=aggregate,complete=False,smoke=args.smoke))
        del cache,degree,x
        if device.type=='cuda': torch.cuda.empty_cache()
    means={m:{k:float(np.mean([aggregate[a][m][k] for a in attacks])) for k in ['F1','AP']} for m in args.modes}
    write_json(folder/'aggregate.json',dict(conditions=aggregate,means=means,complete=True,smoke=args.smoke))
    print('[aggregate]',json.dumps(means),flush=True); print('[done]',folder,flush=True)


if __name__=='__main__':
    main()
