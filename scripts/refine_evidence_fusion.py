"""DBLP static-head convergence check or low-LR joint query fusion fine-tuning."""
import argparse,copy,json,sys,time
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
from utils import _sparsify_topk,_binarize_symmetric,_sparse_to_edge_index
from joint_relation_training import JointRelationModel,ranking_loss,joint_loss
from query_evidence_fusion import EvidenceFusion,CachedFusion,JointEvidenceFusion
from relation_attention import drop_undirected_pairs
from train_joint_relations import evaluate

ATTACKS=['clean','random-mixed','degree-mixed','metapath-dice']
FUSION_RUNS={
 0:{a:'20261206_151556_369473' for a in ATTACKS},
 1:dict(clean='20261206_154746_471118',**{'random-mixed':'20261206_154746_471118',
        'degree-mixed':'20261206_163953_335566','metapath-dice':'20261206_165603_616817'}),
 2:dict(clean='20261206_155914_155806',**{'random-mixed':'20261206_155914_155806',
        'degree-mixed':'20261206_164910_303169','metapath-dice':'20261206_170204_225493'})}

def read(path):return json.loads(path.read_text(encoding='utf-8'))

def snapshot(module):
    return {k:v.detach().cpu().clone() for k,v in module.state_dict().items()}

def improved_state(value,best,step,module,state,selected):
    # Strict improvement keeps the unmodified starting checkpoint on ties.
    if not np.isfinite(value):raise RuntimeError('Nonfinite validation loss')
    return (value,snapshot(module),step) if value<best else (best,state,selected)

def make_optimizer(model,backbone_lr,head_lr):
    return torch.optim.Adam([{'params':model.backbone.parameters(),'lr':backbone_lr},
                             {'params':model.head.parameters(),'lr':head_lr}],weight_decay=1e-4)

def validate_sources(seed,attacks):
    result={}
    for attack in attacks:
        fusion=ROOT/'runs'/('evidence_fusion_dblp_'+FUSION_RUNS[seed][attack])/attack
        manifest=read(fusion/'manifest.json');source=Path(manifest['source_run'])
        original=read(source/'manifest.json');plan=read(fusion.parent/'plan.json')
        if original['arguments']['seed']!=seed or original['arguments']['dataset']!='DBLP':
            raise ValueError('Wrong original dataset/seed')
        if plan['arguments'].get('seed',0)!=seed:raise ValueError('Wrong fusion seed')
        for filename,key in [('intent/model.pt','checkpoint_sha256'),('targets_intent.json','target_sha256')]:
            if digest(source/filename)!=manifest[key]:raise ValueError('Changed source '+filename)
        for mode in ('equal','static','query'):
            done=read(fusion/mode/'complete.json')
            if done['evaluated_queries']!=150 or not done['control_score_match'] or not done['backbone_frozen']:
                raise ValueError('Incomplete source experiment')
            if mode!='equal' and not done['strict_roundtrip']:raise ValueError('Missing source roundtrip')
        train,valid,queries=[manifest[k] for k in ['train_queries','validation_queries','eval_queries']]
        if set(train)&set(valid) or (set(train)|set(valid))&set(queries) or len(set(queries))!=150:
            raise ValueError('Invalid source query split')
        if any(original[k]!=manifest[k] for k in ['train_queries','validation_queries','eval_queries']):
            raise ValueError('Original/fusion split mismatch')
        result[attack]=(fusion,source,manifest,plan)
        print('[source] seed=%d %s %s'%(seed,attack,fusion),flush=True)
    return result

def make_head(arch,mode,floor,device):
    return EvidenceFusion(arch['relations'],arch['features'],arch['hidden'],arch['intent_dim'],mode,floor).to(device)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--stage',choices=['static','joint'],default='joint')
    p.add_argument('--seed',type=int,choices=[0,1,2],default=0)
    p.add_argument('--attack',choices=['all','both',*ATTACKS],default='all')
    p.add_argument('--steps',type=int,default=None,help='default: static 1000, joint 100')
    p.add_argument('--backbone-lr',type=float,default=1e-5)
    p.add_argument('--head-lr',type=float,default=1e-4,help='joint stage only; static reuses original lr')
    p.add_argument('--save-every',type=int,default=20)
    p.add_argument('--max-queries',type=int,default=0)
    p.add_argument('--device',choices=['cpu','cuda'],default='cuda')
    p.add_argument('--check-only',action='store_true')
    p.add_argument('--timeout-minutes',type=float,default=30)
    args=p.parse_args()
    if args.steps is None:args.steps=1000 if args.stage=='static' else 100
    if min(args.steps,args.save_every)<1 or args.max_queries<0 or not all(np.isfinite(v) and v>0 for v in [args.backbone_lr,args.head_lr,args.timeout_minutes]):
        p.error('Invalid training settings')
    attacks=ATTACKS if args.attack=='all' else (ATTACKS[:2] if args.attack=='both' else [args.attack])
    sources=validate_sources(args.seed,attacks)
    if args.check_only:return
    configure_runtime(args.seed);torch.use_deterministic_algorithms(True);device=resolve_device(args.device)
    started=time.monotonic()
    def deadline():
        if time.monotonic()-started>60*args.timeout_minutes:raise TimeoutError('Refinement timeout')
    folder=ROOT/'runs'/('refine_fusion_'+args.stage+'_'+datetime.now().strftime('%Y%m%d_%H%M%S_%f'));folder.mkdir()
    print('[output]',folder,flush=True)
    write_json(folder/'plan.json',dict(arguments=vars(args),
        protocol='fixed original intent targets; validation-only selection with starting checkpoint eligible',
        primary='mean F1(w=.3) over requested conditions; AP secondary',
        code_sha256={f:digest(ROOT/f) for f in ['scripts/refine_evidence_fusion.py','query_evidence_fusion.py',
            'joint_relation_training.py','scripts/train_joint_relations.py','hii_gnn.py','relation_attention.py','eval.py']}))
    aggregate={}
    for attack,(fusion,source,manifest,plan) in sources.items():
        deadline();out=folder/attack;out.mkdir()
        full,x,labels,queries,observed,prov=load_inputs('DBLP',attack)
        if prov!=manifest['provenance']:raise ValueError('Changed observed data provenance')
        if queries.tolist()!=manifest['eval_queries']:raise ValueError('Changed eval queries')
        eval_ids=queries[:args.max_queries] if args.max_queries else queries
        targets=read(source/'targets_intent.json');train=manifest['train_queries'];valid=manifest['validation_queries']
        arch=manifest['architecture'];original=read(source/'manifest.json')['arguments']
        head_saved=torch.load(fusion/'query/head.pt',map_location='cpu')
        if head_saved['mode']!='query' or head_saved['architecture']!=arch:raise ValueError('Wrong head architecture')
        x=x.to(device);edges=[]
        cfg=read(ROOT/'configs/dblp_raw_mixed.json')['train']
        for name in SPECS['DBLP'][1]:
            raw=sp.load_npz(observed/(name+'.npz')).tocsr();k=int(cfg['sparsify_topk'])
            m=_sparsify_topk(raw,k) if raw.nnz/len(x)>k else _binarize_symmetric(raw)
            ei=_sparse_to_edge_index(m);up=ei[:,ei[0]<ei[1]];edges.append(torch.cat([up,up.flip(0)],1).to(device))
        cache=None
        if args.stage=='static':
            cache=torch.load(fusion/'frozen_cache.pt',map_location='cpu')
            torch.manual_seed(args.seed)
            head=make_head(arch,'static',plan['arguments']['floor'],device)
            model=CachedFusion(cache,head,'static_extended',device)
            optimizer=torch.optim.Adam(head.parameters(),lr=plan['arguments']['learning_rate'],weight_decay=1e-4)
            baseline_modes=['equal','static','query']
            # Verify frozen cache before fitting; labels never enter this check.
            prior=np.load(fusion/'equal/scores.npz',allow_pickle=False)
            for q in queries:
                idx=int(np.flatnonzero(prior['queries']==q)[0])
                np.testing.assert_allclose(cache[int(q)]['scores'].mean(0).numpy(),prior['scores'][idx],rtol=2e-5,atol=2e-5)
        else:
            backbone=JointRelationModel(**arch,mode='equal').to(device)
            saved=torch.load(source/'intent/model.pt',map_location=device)
            backbone.load_state_dict(saved['state_dict'],strict=True)
            head=make_head(arch,'query',head_saved['floor'],device)
            head.load_state_dict(head_saved['state_dict'],strict=True)
            model=JointEvidenceFusion(backbone,head).to(device)
            optimizer=make_optimizer(model,args.backbone_lr,args.head_lr)
            baseline_modes=['query']
            model.eval();prior=np.load(fusion/'query/scores.npz',allow_pickle=False)
            for i,q in enumerate(eval_ids):
                deadline()
                with torch.no_grad():score=model(x,edges,int(q))[0].cpu().numpy()
                idx=int(np.flatnonzero(prior['queries']==q)[0])
                np.testing.assert_allclose(score,prior['scores'][idx],rtol=2e-5,atol=2e-5)
                if (i+1)%20==0 or i+1==len(eval_ids):print('[initial parity %s] %d/%d'%(attack,i+1,len(eval_ids)),flush=True)
        initial=snapshot(model)
        def validation():
            model.eval()
            with torch.no_grad():return float(np.mean([float(ranking_loss(model(x,edges,int(q))[0],targets[str(q)])) for q in valid]))
        best=validation();state=snapshot(model);selected=0;history=[dict(step=0,validation=best)]
        rng=np.random.RandomState(args.seed+900)
        schedule=np.concatenate([np.random.RandomState(args.seed+j).permutation(train)
            for j in range((args.steps+len(train)-1)//len(train))])[:args.steps]
        provenance=dict(fusion_source=str(fusion),original_source=str(source),
            backbone_sha256=digest(source/'intent/model.pt'),query_head_sha256=digest(fusion/'query/head.pt'),
            targets_sha256=digest(source/'targets_intent.json'))
        if cache is not None:provenance['cache_sha256']=digest(fusion/'frozen_cache.pt')
        write_json(out/'manifest.json',dict(arguments=vars(args),architecture=arch,source=provenance,provenance=prov,
            train_queries=train,validation_queries=valid,eval_queries=eval_ids.tolist(),
            static_kl_decay_steps=max(1,plan['arguments']['epochs']//2),
            original_drop=original['drop'],original_branch_weight=original['branch_weight'],initial_score_match=True))
        def save(path,step,weights,with_optimizer=False):
            payload=dict(state_dict=weights,step=step,stage=args.stage,architecture=arch,
                floor=head.floor,arguments=vars(args),source=provenance)
            if with_optimizer:payload.update(optimizer=optimizer.state_dict(),numpy_rng=rng.get_state(),
                torch_rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state_all() if device.type=='cuda' else [])
            torch.save(payload,path)
        save(out/'initial.pt',0,initial)
        old_history={r['step']:r for r in read(fusion/'static/training.json')} if args.stage=='static' else {}
        for step,q in enumerate(schedule,1):
            deadline();q=int(q);model.train();optimizer.zero_grad()
            if args.stage=='joint':
                views=[drop_undirected_pairs(edges,original['drop'],rng) for _ in range(2)]
                sample=torch.as_tensor(rng.choice(len(x),min(256,len(x)),replace=False),device=device,dtype=torch.long)
                loss,rank,_=joint_loss(model(x,views[0],q),model(x,views[1],q),targets[str(q)],sample,original['branch_weight'])
            else:
                scores,weights,_=model(x,edges,q);rank=ranking_loss(scores,targets[str(q)])
                # Preserve the original first 200 updates exactly; do not stretch KL decay.
                strength=plan['arguments']['kl']*max(0,1-step/max(1,plan['arguments']['epochs']//2))
                loss=rank+strength*(weights*(weights*len(weights)).log()).sum()
            if not torch.isfinite(loss):raise RuntimeError('Nonfinite loss')
            loss.backward()
            if any(p.grad is not None and not torch.isfinite(p.grad).all() for p in model.parameters()):raise RuntimeError('Nonfinite gradient')
            torch.nn.utils.clip_grad_norm_(model.parameters(),5.);optimizer.step()
            row=dict(step=step,query=q,loss=float(loss.detach()),rank=float(rank.detach()))
            if step==1 or step%10==0 or step==args.steps:
                value=validation();row['validation']=value
                best,state,selected=improved_state(value,best,step,model,state,selected)
                if step in old_history and 'validation' in old_history[step]:
                    if not np.isclose(value,old_history[step]['validation'],rtol=2e-5,atol=2e-6):
                        raise RuntimeError('Static replay deviated from original trajectory')
                print('[%s/%s] step=%d rank=%.5f val=%.5f best_step=%d'%(attack,args.stage,step,row['rank'],value,selected),flush=True)
            if step%args.save_every==0 or step==args.steps:
                save(out/('step_%04d.pt'%step),step,snapshot(model),True)
            history.append(row)
        final=snapshot(model)
        changed=any(not torch.equal(initial[k],final[k]) for k in initial)
        if not changed:raise RuntimeError('No parameters updated')
        if args.stage=='joint':
            for prefix in ['backbone.encoders.','backbone.intent.','head.']:
                if not any(not torch.equal(initial[k],final[k]) for k in initial if k.startswith(prefix)):
                    raise RuntimeError('No update for '+prefix)
        save(out/'final.pt',args.steps,final,True);save(out/'best.pt',selected,state)
        write_json(out/'training.json',history)
        model.load_state_dict(state,strict=True);model.eval()
        with torch.no_grad():reference=model(x,edges,int(valid[0]))[0].detach().clone()
        model.load_state_dict(torch.load(out/'best.pt',map_location=device)['state_dict'],strict=True)
        with torch.no_grad():torch.testing.assert_close(model(x,edges,int(valid[0]))[0],reference,rtol=0,atol=0)
        deleted=set(np.load(observed/'edges_deleted.npy',allow_pickle=False).reshape(-1).tolist())
        evaluate(model,x,edges,eval_ids,full,labels,deleted,out)
        results=read(out/'summary.json')['results'];primary=next(r for r in results if r['w']==.3)
        # Historical baselines use exactly the same requested query subset.
        baselines={}
        import csv
        for mode in baseline_modes:
            with (fusion/mode/'per_query.csv').open(encoding='utf-8-sig') as stream:
                rows=[r for r in csv.DictReader(stream) if float(r['w'])==.3 and int(r['query']) in set(eval_ids.tolist())]
            if len(rows)!=len(eval_ids):raise ValueError('Baseline subset mismatch')
            baselines[mode]={k:float(np.mean([float(r[k]) for r in rows])) for k in ['F1','AP']}
        aggregate[attack]=dict(F1=primary['F1'],AP=primary['AP'],selected_step=selected,baselines=baselines)
        write_json(out/'complete.json',dict(evaluated_queries=len(eval_ids),selected_step=selected,
            initial_score_match=True,strict_roundtrip=True,parameters_updated=changed,
            backbone_frozen=args.stage=='static',best_sha256=digest(out/'best.pt')))
        write_json(folder/'aggregate.json',dict(conditions=aggregate,complete=False))
        del model,optimizer,state,initial,final,cache
        if args.stage=='joint':del backbone,saved
        del x,edges,head
        if device.type=='cuda':torch.cuda.empty_cache()
    means={k:float(np.mean([r[k] for r in aggregate.values()])) for k in ['F1','AP']}
    baseline_means={mode:{k:float(np.mean([r['baselines'][mode][k] for r in aggregate.values()]))
                         for k in ['F1','AP']} for mode in baseline_modes}
    write_json(folder/'aggregate.json',dict(conditions=aggregate,means=means,baseline_means=baseline_means,complete=True))
    print('[aggregate]',json.dumps(dict(result=means,baselines=baseline_means)),flush=True)
    print('[done]',folder,flush=True)

if __name__=='__main__':main()
