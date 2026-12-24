"""Query-conditioned learned adversarial/reconstruction two-view training."""
import argparse
import csv
import hashlib
import json
import sys
import time
from datetime import datetime
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import numpy as np
import scipy.sparse as sp
import torch
from experiment_runtime import configure_runtime,write_json
from shared.raw_baseline_protocol import load_inputs,SPECS,digest
from evaluation_runtime import resolve_device
from joint_relation_training import JointRelationModel,ranking_loss
from learned_dual_view import LearnedDualView,attribute_proposals,pair_codes,training_step,make_dual_optimizers
from idbr_reconstruction import fit_shared_assignments,idbr_semantic_candidates
from refine_evidence_fusion import validate_sources,read,snapshot,improved_state,ATTACKS
from train_joint_relations import evaluate
from utils import _sparsify_topk,_binarize_symmetric,_sparse_to_edge_index
STATIC_RUNS={0:'20261206_184212_303524',1:'20261206_190659_016825',2:'20261206_191411_470175'}

def configured_sources(path,dataset,seed,attacks,smoke=False):
    """Explicit reusable inputs for any supported dataset; never guess runs."""
    entries=read(path);result={}
    for attack in attacks:
        entry=entries[attack];source=Path(entry['source'])
        if not source.is_absolute():source=ROOT/source
        manifest=read(source/'manifest.json')
        if manifest['arguments']['dataset']!=dataset or manifest['arguments']['seed']!=seed:
            raise ValueError('Configured dataset/seed mismatch')
        if manifest['arguments'].get('mode')!='equal':raise ValueError('Expected equal-fusion source')
        variant=entry.get('variant','intent');checkpoint=source/variant/'model.pt'
        done=read(source/variant/'complete.json')
        if not done['strict_roundtrip'] or digest(checkpoint)!=done['checkpoint_sha256']:
            raise ValueError('Configured source integrity failed')
        if not smoke and (done.get('evaluated_queries')!=150 or manifest['arguments'].get('max_queries',0)
                          or manifest['arguments'].get('smoke',False)):
            raise ValueError('Partial/smoke source requires --smoke; use a complete source for experiments')
        train,valid,evaluation=[manifest[k] for k in ('train_queries','validation_queries','eval_queries')]
        if not train or not valid or not evaluation:raise ValueError('Empty source split')
        if set(train)&set(valid) or (set(train)|set(valid))&set(evaluation):raise ValueError('Split overlap')
        target=source/entry.get('targets','targets_intent.json')
        if not target.is_file():raise FileNotFoundError(target)
        result[attack]=(None,source,manifest,dict(checkpoint=checkpoint,targets=target,variant=variant))
        print('[source]',dataset,attack,checkpoint,flush=True)
    return result


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dataset',choices=list(SPECS),default='DBLP')
    p.add_argument('--source-map',type=Path,help='JSON condition -> source,variant,targets; equal-fusion initialization')
    p.add_argument('--edge-head',choices=['legacy','interaction','constant','directional'],default='legacy')
    p.add_argument('--fusion',choices=['fixed','adaptive'],default='fixed')
    p.add_argument('--attack-policy',choices=['learned','random'],default='learned')
    p.add_argument('--repair-policy',choices=['learned','uniform'],default='learned')
    p.add_argument('--seed',type=int,choices=[0,1,2],default=0)
    p.add_argument('--attack',choices=['all','both',*ATTACKS],default='random-mixed')
    p.add_argument('--steps',type=int,default=200)
    p.add_argument('--delete-fraction',type=float,default=.05)
    p.add_argument('--node-delete-fraction',type=float,default=.5,
                   help='per-node sparse encoding degree deletion cap; budget may underfill')
    p.add_argument('--observed-rank-weight',type=float,default=.1,
                   help='observed graph ranking anchor; 0 disables')
    p.add_argument('--add-fraction',type=float,default=.05)
    p.add_argument('--candidate-topk',type=int,default=5)
    p.add_argument('--search-mode',choices=['embedding','prototype'],default='embedding',
                   help='prototype: train and search with the same query/node distribution match')
    p.add_argument('--prototype-anchor-weight',type=float,default=.1)
    p.add_argument('--prototype-consistency-weight',type=float,default=.1)
    p.add_argument('--query-prior-weight',type=float,default=.01)
    p.add_argument('--candidate-rank',choices=['ordinal','average'],default='ordinal',
                   help='Q-IDBR percentile ties: average gives equal evidence to equal scores')
    p.add_argument('--candidate-policy',choices=['legacy','visible_sparse','idbr_semantic','idbr_semantic_capped','qidbr','qidbr_balanced'],default='legacy',
                   help='qidbr_balanced adds label-free adaptive attribute/semantic source quotas')
    p.add_argument('--idbr-clusters',type=int,default=16)
    p.add_argument('--idbr-pca-dim',type=int,default=32)
    p.add_argument('--encoder-lr',type=float,default=1e-5)
    p.add_argument('--fusion-lr',type=float,default=None,help='adaptive head LR; omitted preserves encoder LR')
    p.add_argument('--generator-lr',type=float,default=1e-3)
    p.add_argument('--recovery-weight',type=float,default=.1)
    p.add_argument('--contrast-weight',type=float,default=.1)
    p.add_argument('--branch-weight',type=float,default=.01)
    p.add_argument('--save-every',type=int,default=20)
    p.add_argument('--max-queries',type=int,default=0)
    p.add_argument('--smoke',action='store_true')
    p.add_argument('--check-only',action='store_true')
    p.add_argument('--device',choices=['cpu','cuda'],default='cuda')
    p.add_argument('--timeout-minutes',type=float,default=60)
    args=p.parse_args()
    if args.search_mode=='prototype' and args.fusion!='fixed':
        p.error('--search-mode prototype requires --fusion fixed')
    if args.fusion_lr is not None and (not np.isfinite(args.fusion_lr) or args.fusion_lr<=0 or args.fusion!='adaptive'):
        p.error('--fusion-lr must be positive and requires --fusion adaptive')
    if (min(args.steps,args.save_every,args.candidate_topk)<1 or args.max_queries<0
        or ((args.search_mode=='prototype' or args.candidate_policy in ('idbr_semantic','idbr_semantic_capped','qidbr','qidbr_balanced')) and (args.idbr_clusters<2 or args.idbr_pca_dim<1))
        or not 0<args.delete_fraction<1 or not 0<args.add_fraction<1
        or not 0<args.node_delete_fraction<1
        or not np.isfinite(args.observed_rank_weight) or args.observed_rank_weight<0
        or not all(np.isfinite(v) and v>0 for v in [args.encoder_lr,args.generator_lr,args.timeout_minutes])
        or not all(np.isfinite(v) and v>=0 for v in [args.recovery_weight,args.contrast_weight,args.branch_weight,
            args.prototype_anchor_weight,args.prototype_consistency_weight,args.query_prior_weight])):
        p.error('Invalid settings')
    attacks=ATTACKS if args.attack=='all' else ATTACKS[:2] if args.attack=='both' else [args.attack]
    if args.dataset!='DBLP' and not args.source_map:p.error('Other datasets require explicit --source-map')
    if args.fusion=='adaptive' and not args.source_map:
        p.error('Adaptive experiments require explicit --source-map for a common equal initialization on every dataset')
    sources=(configured_sources(args.source_map,args.dataset,args.seed,attacks,args.smoke) if args.source_map else validate_sources(args.seed,attacks))
    for attack in ([] if args.source_map else attacks):
        static=ROOT/'runs'/('refine_fusion_static_'+STATIC_RUNS[args.seed])/attack
        done=read(static/'complete.json')
        if (digest(static/'best.pt')!=done['best_sha256'] or not done['strict_roundtrip']
            or not done['backbone_frozen'] or done['evaluated_queries']!=150):
            raise ValueError('Static source checksum/roundtrip failed')
    if args.check_only:
        print('[check] sources verified; head=%s attack=%s repair=%s'%(args.edge_head,args.attack_policy,args.repair_policy)); return
    configure_runtime(args.seed);torch.use_deterministic_algorithms(True)
    device=resolve_device(args.device);started=time.monotonic()
    def deadline():
        if time.monotonic()-started>args.timeout_minutes*60: raise TimeoutError('Dual-view timeout')
    folder=ROOT/'runs'/('learned_dual_view_'+datetime.now().strftime('%Y%m%d_%H%M%S_%f'));folder.mkdir()
    print('[output]',folder,flush=True)
    code={f:digest(ROOT/f) for f in ['learned_dual_view.py','scripts/train_learned_dual_view.py',
        'joint_relation_training.py','hii_gnn.py','deterministic_graph.py','scripts/train_joint_relations.py','eval.py',
        'recovery_candidates.py','adversarial_constraints.py','idbr_reconstruction.py','query_prototype_distribution.py']}
    arguments={k:str(v) if isinstance(v,Path) else v for k,v in vars(args).items()}
    write_json(folder/'plan.json',dict(arguments=arguments,code_sha256=code,
        protocol='adversarial/reconstruction views with constrained deletions and observed ranking anchor',
        budget_policy='floor per-relation budget; floor per-node encoding degree cap; report unused budget',
        overlap_scope='projected node pairs; raw typed-edge provenance unavailable',
        input_scope='metapath encoding graph interventions; not raw typed edge recovery',
        inference='repair observed graph; encode repaired view; search original observed full graph'))
    aggregate={}
    for attack,(fusion,source,manifest,source_config) in sources.items():
        deadline();out=folder/attack;out.mkdir()
        full,x,labels,queries,observed,prov=load_inputs(args.dataset,attack)
        if prov!=manifest['provenance']: raise ValueError('Provenance mismatch')
        if queries.tolist()!=manifest['eval_queries'] and not (args.source_map and args.smoke):raise ValueError('Eval query mismatch')
        train,valid=manifest['train_queries'],manifest['validation_queries']
        eval_ids=queries[:args.max_queries] if args.max_queries else queries
        if args.smoke: train,valid,eval_ids=train[:4],valid[:2],eval_ids[:2]
        target_path=source_config['targets'] if args.source_map else source/'targets_intent.json'
        checkpoint=source_config['checkpoint'] if args.source_map else source/'intent/model.pt'
        targets=read(target_path); arch=manifest['architecture']
        if args.source_map:
            static=source/source_config['variant']
            baseline_label='source_equal'
            saved_static=dict(state_dict={'head.logits':torch.zeros(arch['relations'])},floor=.2)
            static_hash=digest(checkpoint)
        else:
            static=ROOT/'runs'/('refine_fusion_static_'+STATIC_RUNS[args.seed])/attack
            baseline_label='static1000'
            saved_static=torch.load(static/'best.pt',map_location='cpu');static_hash=digest(static/'best.pt')
        if not args.source_map and (saved_static['architecture']!=arch or saved_static['source']['backbone_sha256']!=digest(checkpoint)
            or saved_static['stage']!='static' or saved_static['step']!=1000):
            raise ValueError('Initialization mismatch')
        torch.manual_seed(args.seed)
        backbone=JointRelationModel(**arch,mode='equal').to(device)
        pretrained=torch.load(checkpoint,map_location=device)
        if pretrained.get('mode')!='equal':raise ValueError('Expected equal backbone source')
        backbone.load_state_dict(pretrained['state_dict'],strict=True)
        model=LearnedDualView(backbone,saved_static['state_dict']['head.logits'].to(device),saved_static['floor'],
            args.delete_fraction,args.add_fraction,args.edge_head,args.attack_policy,args.repair_policy,args.seed,args.fusion,
            args.candidate_policy,args.candidate_topk,args.node_delete_fraction,
            args.observed_rank_weight,candidate_rank=args.candidate_rank,search_mode=args.search_mode,
            prototype_anchor_weight=args.prototype_anchor_weight,
            prototype_consistency_weight=args.prototype_consistency_weight,query_prior_weight=args.query_prior_weight).to(device)
        upper=[];full_codes=[];topk=int(read(ROOT/'configs'/(args.dataset.lower()+'_raw_mixed.json'))['train']['sparsify_topk'])
        for name in SPECS[args.dataset][1]:
            raw=sp.load_npz(observed/(name+'.npz')).tocsr()
            ei=_sparse_to_edge_index(raw);full_codes.append(pair_codes(ei[:,ei[0]!=ei[1]],len(x)))
            m=_sparsify_topk(raw,topk) if raw.nnz/len(x)>topk else _binarize_symmetric(raw)
            ei=_sparse_to_edge_index(m);upper.append(ei[:,ei[0]<ei[1]].to(device))
        proposals=attribute_proposals(x,args.candidate_topk);np.save(out/'proposal_codes.npy',proposals,allow_pickle=False)
        x=x.to(device);graph=(upper,full_codes,proposals)
        idbr_prototype_meta=None
        if args.search_mode=='prototype' or args.candidate_policy in ('idbr_semantic','idbr_semantic_capped','qidbr','qidbr_balanced'):
            backbone.eval()
            with torch.no_grad(),torch.random.fork_rng():
                prototype_intent=backbone.intent(x.mean(0))
                reference=[]
                for encoder,edge in zip(backbone.encoders,upper):
                    bidirected=torch.cat([edge,edge.flip(0)],1)
                    z=encoder(x,bidirected,x.new_ones(bidirected.shape[1]),prototype_intent)
                    reference.append(torch.nn.functional.normalize(z,dim=-1))
                reference_embeddings=torch.cat(reference,dim=-1).cpu().numpy()
            assignments,idbr_prototype_meta=fit_shared_assignments(reference_embeddings,
                clusters=args.idbr_clusters,pca_dim=args.idbr_pca_dim,seed=args.seed)
            if args.search_mode=='prototype':
                model.initialize_intent_search(reference_embeddings,assignments,full_codes)
            model.idbr_assignments=assignments
            model.idbr_metadata=dict(idbr_prototype_meta,reference='pretrained equal backbone; global mean-feature intent',
                relation_order=list(SPECS[args.dataset][1]),freeze='fixed for this training run',
                backbone_sha256=digest(checkpoint),provenance=prov,
                masking_scope='current neighborhood aggregation excludes masked edges; reference embeddings saw the pre-mask observed graph')
            np.save(out/'idbr_assignments.npy',assignments,allow_pickle=False)
            write_json(out/'idbr_prototypes.json',model.idbr_metadata)
            if args.candidate_policy in ('qidbr','qidbr_balanced'):
                model.qidbr_semantic_pools=[]
                for visible_rel in full_codes:
                    budget=len(np.setdiff1d(proposals,visible_rel,assume_unique=True))
                    model.qidbr_semantic_pools.append(dict(visible_codes=visible_rel.copy(),budget=budget))
                np.savez_compressed(out/'qidbr_semantic_pools.npz',
                    **{'relation_%d'%r:np.empty(0,dtype=np.int64) for r in range(len(model.qidbr_semantic_pools))})
        model.eval();baseline=np.load(static/'scores.npz',allow_pickle=False)
        if args.smoke:
            eval_ids=np.asarray([q for q in eval_ids if q in set(baseline['queries'].tolist())],dtype=np.int64)
        parity_ids=[int(q) for q in eval_ids if q in set(baseline['queries'].tolist())]
        if not parity_ids or len(parity_ids)!=len(eval_ids):raise ValueError('Missing source scores')
        for q in parity_ids:
            deadline()
            with torch.no_grad(): score=model.encode(x,upper,[x.new_ones(e.shape[1]) for e in upper],int(q),apply_search=False)[0]
            index=int(np.flatnonzero(baseline['queries']==q)[0])
            np.testing.assert_allclose(score.cpu().numpy(),baseline['scores'][index],atol=2e-5,rtol=2e-5)
        groups=model.phase_parameters()
        sets=[{id(p) for p in params} for params in groups.values()]
        if any(sets[i]&sets[j] for i in range(3) for j in range(i)): raise RuntimeError('Optimizer overlap')
        optimizers=make_dual_optimizers(model,args.encoder_lr,args.generator_lr,args.fusion_lr)
        write_json(out/'manifest.json',dict(arguments=arguments,architecture=arch,provenance=prov,
            backbone_sha256=digest(checkpoint),static_sha256=static_hash,baseline_label=baseline_label,
            targets_sha256=digest(target_path),proposal_sha256=digest(out/'proposal_codes.npy'),
            idbr_prototype_sha256=(digest(out/'idbr_assignments.npy') if idbr_prototype_meta else None),
            idbr_prototype_metadata=idbr_prototype_meta,
            train_queries=train,validation_queries=valid,eval_queries=eval_ids.tolist(),optimizer_overlap=0,
            observation_score_parity=True,parity_scope='original embedding scorer before training',
            parity_queries=parity_ids,search_graph='full observed metapath union',smoke=args.smoke,
            search_mode=args.search_mode))
        def validation():
            model.eval()
            with torch.no_grad():
                values=[]
                for q in valid:
                    deadline();values.append(float(ranking_loss(model(x,graph,int(q))[0],targets[str(q)])))
                return float(np.mean(values))
        initial=snapshot(model);best=validation();state=snapshot(model);selected=0
        history=[dict(step=0,validation=best)]
        def save(path,step,weights,optimizer=False):
            torch.save(dict(state_dict=weights,step=step,architecture=arch,arguments=arguments,
                floor=saved_static['floor'],static_logits=saved_static['state_dict']['head.logits'],
                reconstruction_state=model.export_reconstruction_state(),
                optimizers={k:o.state_dict() for k,o in optimizers.items()} if optimizer else None,
                source=str(source),static_source=str(static)),path)
        save(out/'initial.pt',0,initial)
        schedule=np.concatenate([np.random.RandomState(args.seed+j).permutation(train)
                 for j in range((args.steps+len(train)-1)//len(train))])[:args.steps]
        rng=np.random.RandomState(args.seed+900)
        for step,q in enumerate(schedule,1):
            deadline(); sample=torch.as_tensor(rng.choice(len(x),min(256,len(x)),replace=False),device=device,dtype=torch.long)
            row=training_step(model,optimizers,x,graph,int(q),targets[str(q)],step,sample,
                args.recovery_weight,args.contrast_weight,args.branch_weight)
            row.update(step=step,query=int(q))
            if step==1 or step%10==0 or step==args.steps:
                value=validation();row['validation']=value
                best,state,selected=improved_state(value,best,step,model,state,selected)
                print('[%s] step=%d adv=%.5f rec=%.5f obs=%.5f val=%.5f best=%d deleted=%s hidden_covered=%s'%(
                    attack,step,row['attack_rank'],row['repair_rank'],row['observed_rank'],value,selected,
                    row['deleted_edges'],row['hidden_candidate_coverage']),flush=True)
            history.append(row);write_json(out/'training.json',history)
            if step%args.save_every==0: save(out/('step_%04d.pt'%step),step,snapshot(model),True)
        final=snapshot(model)
        changes={prefix:any(not torch.equal(initial[k],final[k]) for k in initial if k.startswith(prefix+'.'))
                 for prefix in ('adversary','reconstructor','backbone','relation_fusion','intent_search')}
        attack_updated=any(not r.get('attack_update_skipped',False) for r in history[1:])
        expected=['reconstructor','backbone']+(['adversary'] if args.attack_policy=='learned' and attack_updated else [])+(['relation_fusion'] if args.fusion=='adaptive' else [])
        if args.search_mode=='prototype':expected.append('intent_search')
        if not all(changes[k] for k in expected): raise RuntimeError('Inactive module: '+str(changes))
        save(out/'final.pt',args.steps,final,True);save(out/'best.pt',selected,state)
        model.load_state_dict(state,strict=True);model.eval()
        with torch.no_grad(): reference=model(x,graph,int(valid[0]))[0].clone()
        restored=torch.load(out/'best.pt',map_location=device)
        model.load_state_dict(restored['state_dict'],strict=True)
        model.idbr_assignments=None;model.idbr_metadata=None
        model.qidbr_semantic_pools=None
        model.restore_reconstruction_state(restored.get('reconstruction_state'))
        # Rebuild deterministic candidates on cold cache; never validate only a warm cache.
        model.candidate_cache.entries.clear()
        model.idbr_candidate_cache.entries.clear()
        with torch.no_grad(): torch.testing.assert_close(model(x,graph,int(valid[0]))[0],reference,rtol=0,atol=0)
        # Labels and true edit metadata are evaluator-only.
        deleted=set(np.load(observed/'edges_deleted.npy',allow_pickle=False).reshape(-1).tolist())
        evaluate(model,x,graph,eval_ids,full,labels,deleted,out);deadline()
        primary=next(r for r in read(out/'summary.json')['results'] if r['w']==.3)
        aggregate[attack]={k:primary[k] for k in ['F1','AP','ARR_union','arr_valid_queries']}
        aggregate[attack]['search_mode']=args.search_mode
        aggregate[attack]['selected_step']=selected
        with (static/'per_query.csv').open(encoding='utf-8-sig') as stream:
            rows=[r for r in csv.DictReader(stream) if float(r['w'])==.3 and int(r['query']) in set(eval_ids.tolist())]
        if len(rows)!=len(eval_ids) or {int(r['query']) for r in rows}!=set(eval_ids.tolist()):
            raise ValueError('Baseline query subset mismatch')
        aggregate[attack]['baseline_label']=baseline_label
        aggregate[attack]['baseline_queries']=[int(r['query']) for r in rows]
        aggregate[attack]['baseline']={k:float(np.mean([float(r[k]) for r in rows])) for k in ['F1','AP']}
        if baseline_label=='static1000':aggregate[attack]['static1000']=aggregate[attack]['baseline']
        inference_audit=[];inference_candidate_audit=[]
        with torch.no_grad():
            for q in eval_ids:
                inputs=model.repair_inputs(x,upper,full_codes,proposals,
                    [np.empty(0,dtype=np.int64) for _ in upper],q=int(q))
                _,weights,_=model.repair_graph(x,int(q),inputs)
                inference_audit.append(dict(query=int(q),candidate_count=[len(i['codes']) for i in inputs],
                    candidate_sha256=[hashlib.sha256(np.ascontiguousarray(i['codes']).tobytes()).hexdigest() for i in inputs],
                    added_mass=[float(w[i['base'].shape[1]:].sum()) for w,i in zip(weights,inputs)]))
                inference_candidate_audit.extend(dict(i['candidate_audit'],query=int(q),relation=r)
                    for r,i in enumerate(inputs))
                if int(q)==int(eval_ids[0]):
                    write_json(out/'inference_candidate_audit.json',[i['candidate_audit'] for i in inputs])
                    np.savez_compressed(out/'inference_candidate_codes.npz',
                        **{'relation_%d'%r:i['codes'] for r,i in enumerate(inputs)})
        write_json(out/'inference_candidate_audit.json',inference_candidate_audit)
        write_json(out/'inference_repair_audit.json',inference_audit)
        write_json(out/'complete.json',dict(evaluated_queries=len(eval_ids),selected_step=selected,
            search_mode=args.search_mode,
            strict_roundtrip=True,optimizer_overlap=0,parameters_updated=changes,
            best_sha256=digest(out/'best.pt'),smoke=args.smoke,attack_policy=args.attack_policy,repair_policy=args.repair_policy,
            edge_head=args.edge_head,fusion=args.fusion,candidate_policy=args.candidate_policy,
            inference_candidates_sha256=digest(out/'inference_candidate_codes.npz')))
        write_json(folder/'aggregate.json',dict(conditions=aggregate,complete=False,smoke=args.smoke))
        del model,backbone,optimizers,groups,x,state,initial,final
        if device.type=='cuda':torch.cuda.empty_cache()
    means={k:float(np.mean([r[k] for r in aggregate.values()])) for k in ['F1','AP']}
    baseline_means={k:float(np.mean([r['baseline'][k] for r in aggregate.values()])) for k in ['F1','AP']}
    write_json(folder/'aggregate.json',dict(conditions=aggregate,means=means,baseline_means=baseline_means,complete=True,smoke=args.smoke))
    print('[done]',folder,flush=True)


if __name__=='__main__':main()
