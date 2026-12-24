"""Unified frozen-backbone metapath attention experiment for ACM/DBLP/IMDB."""
import argparse
import csv
import json
import sys
from datetime import datetime
from pathlib import Path
from time import perf_counter
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from experiment_runtime import load_frozen, configure_runtime, validate_baseline_config, write_json
from shared.raw_baseline_protocol import load_inputs, digest, SPECS
from evaluation_runtime import resolve_device
from relation_attention import RelationScoreAttention, calibrated_scores, drop_undirected_pairs, fit_head
from idbr_distribution import parameter_identity
from utils import _sparse_to_edge_index
from eval import _build_adj_list, _greedy_expand_trace, select_and_prune_community, _boost_multiplier, _apply_query_boost
import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import average_precision_score


def resolve_checkpoint(dataset, attack, explicit=None):
    if explicit:
        p=Path(explicit)
        return p if p.is_absolute() else ROOT/p
    candidates=[]
    for p in (ROOT/'runs').glob('*/state.json'):
        s=json.loads(p.read_text(encoding='utf-8'))
        c=s.get('config',{})
        if (c.get('train',{}).get('dataset')==dataset and c.get('attack','random-mixed')==attack
            and int(c['train'].get('seed',-1))==0 and c.get('train_only')
            and s.get('stages',{}).get('train',{}).get('status')=='complete'
            and (p.parent/'model.pt').is_file()):
            candidates.append(p.parent/'model.pt')
    if len(candidates)!=1:
        raise ValueError('Expected one completed seed0 checkpoint; use --checkpoint. Found: '+str(candidates))
    return candidates[0]


def encode(model,generator,x,edges,q):
    with torch.no_grad():
        intent=generator(x[q])
        zs=model.encoder.encode_raw_relations(x,edges,[x.new_ones(e.size(1)) for e in edges],intent)
        return zs,intent


def build_pairs(model,generator,x,edges,anchors,drop,seed):
    rng=np.random.RandomState(seed)
    rows=[]
    start=perf_counter()
    for i,q in enumerate(anchors):
        views=[drop_undirected_pairs(edges,drop,rng) for _ in range(2)]
        za,intent=encode(model,generator,x,views[0],int(q))
        zb,_=encode(model,generator,x,views[1],int(q))
        for src,dst in ((za,zb),(zb,za)):
            raw=np.stack([(F.normalize(a,dim=-1)[q]@F.normalize(b,dim=-1).t()).cpu().numpy()
                          for a,b in zip(src,dst)])
            calibrated,active=calibrated_scores(raw,int(q))
            rows.append(dict(query=int(q),scores=torch.from_numpy(calibrated),active=torch.from_numpy(active),
                relation_queries=torch.stack([z[q].cpu() for z in src]),intent=intent.cpu()))
        if (i+1)%8==0 or i+1==len(anchors):
            print('[pair-cache] %d/%d %.1fs'%(i+1,len(anchors),perf_counter()-start),flush=True)
    return {k:torch.tensor([r[k] for r in rows]) if k=='query' else torch.stack([r[k] for r in rows]) for k in rows[0]}


def evaluate(model,generator,identifier,x,edges,weights,merged,heads,queries,full,labels,deleted,c,folder):
    adj=_build_adj_list(_sparse_to_edge_index(full),len(x))
    balance=c.get('greedy_balance_alpha',.15)
    with torch.no_grad():
        iq=generator(x.mean(0)); z=model(x,edges,weights,iq)
        _,prior=identifier(z,merged,iq)
        boost=_boost_multiplier(prior,c['suspicious_boost'],len(x))
    cache=[]
    for i,q in enumerate(queries):
        q=int(q)
        with torch.no_grad():
            zs,intent=encode(model,generator,x,edges,q)
            fused,_=model.encoder.fusion(zs,intent)
            nz=F.normalize(fused,dim=-1)
            original=_apply_query_boost((nz[q]@nz.t()).cpu().numpy(),boost,q,c['suspicious_boost_mode'])
            raw=np.stack([(F.normalize(z,dim=-1)[q]@F.normalize(z,dim=-1).t()).cpu().numpy() for z in zs])
            scores,active=calibrated_scores(raw,q)
            inputs=(x[q:q+1],torch.stack([z[q] for z in zs]).unsqueeze(0),intent.unsqueeze(0),
                    torch.from_numpy(active).to(x.device).unsqueeze(0))
            alpha={name:head(*inputs)[0].cpu().numpy() for name,head in heads.items()}
        cache.append(dict(query=q,scores=scores,active=active,alpha=alpha,original=original))
        if (i+1)%10==0 or i+1==len(queries):print('[encode-eval] %d/%d'%(i+1,len(queries)),flush=True)
    np.savez_compressed(folder/'evaluation_scores.npz',queries=queries,
        scores=np.stack([v['scores'] for v in cache]),active=np.stack([v['active'] for v in cache]),
        original=np.stack([v['original'] for v in cache]),
        static=np.stack([v['alpha']['static'] for v in cache]),query=np.stack([v['alpha']['query'] for v in cache]))
    rows=[]; weights_out=[]
    with (folder/'communities.jsonl').open('w',encoding='utf-8') as pf:
        for i,item in enumerate(cache):
            q=item['query']; s=item['scores']; active=item['active']
            # Permute only query-head preferences; keep current query scores and mask.
            wrong=cache[(i+1)%len(cache)]['alpha']['query']*active
            wrong=wrong/wrong.sum() if wrong.sum()>0 else active/max(1,active.sum())
            variants={'original':item['original'],'equal':s.sum(0)/max(1,int(active.sum())),
                **{name:(a[:,None]*s).sum(0) for name,a in item['alpha'].items()},
                'query_mismatch':(wrong[:,None]*s).sum(0)}
            weights_out.append(dict(query_id=q,weights={k:v.tolist() for k,v in item['alpha'].items()}))
            truth=set(np.flatnonzero(labels==labels[q]).tolist())-{q}
            ids=np.flatnonzero(np.arange(len(x))!=q)
            for name,score in variants.items():
                avg=float(score.mean())
                trace=_greedy_expand_trace(q,score,adj,10000,early_stop_w=0.,early_stop_avg=avg,balance_alpha=balance)
                order=ids[np.lexsort((ids,-score[ids]))]
                rank={f'P{k}':100*float(np.mean(labels[order[:k]]==labels[q])) for k in (50,200,500)}
                rank['AP']=100*float(average_precision_score(labels[ids]==labels[q],score[ids]))
                for w in (0.,.1,.3,.5):
                    comm=select_and_prune_community(q,trace,score,adj,avg,w,balance_alpha=balance)
                    pred=comm-{q}; hit=len(pred&truth); target=truth&deleted
                    precision=hit/max(1,len(pred)); recall=hit/max(1,len(truth))
                    rows.append(dict(query=q,variant=name,w=w,P=100*precision,R=100*recall,
                        F1=200*precision*recall/max(1e-30,precision+recall),Jaccard=100*hit/max(1,len(pred|truth)),
                        size=len(comm),ARR_union=100*len(pred&target)/len(target) if target else None,**rank))
                    pf.write(json.dumps(dict(query=q,variant=name,w=w,nodes=sorted(pred)))+'\n')
            if (i+1)%10==0 or i+1==len(cache):print('[search] %d/%d'%(i+1,len(cache)),flush=True)
    with (folder/'per_query.csv').open('w',encoding='utf-8-sig',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    results=[]
    for name in variants:
        for w in (0.,.1,.3,.5):
            rr=[r for r in rows if r['variant']==name and r['w']==w]
            valid=[r['ARR_union'] for r in rr if r['ARR_union'] is not None]
            results.append(dict(variant=name,w=w,ARR_union=float(np.mean(valid)) if valid else None,
                arr_valid_queries=len(valid),**{k:float(np.mean([r[k] for r in rr])) for k in ['P','R','F1','Jaccard','size','P50','P200','P500','AP']}))
    write_json(folder/'summary.json',dict(queries=queries.tolist(),results=results,weights=weights_out))
    print('variant             w      AP      F1   Jaccard    size',flush=True)
    for r in results:
        if r['w']>0:print('%-17s %.1f %7.2f %7.2f %7.2f %7.1f'%(r['variant'],r['w'],r['AP'],r['F1'],r['Jaccard'],r['size']),flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dataset',choices=list(SPECS),default='DBLP')
    p.add_argument('--attack',choices=['clean','random-mixed','degree-mixed','metapath-dice','both'],default='both')
    p.add_argument('--checkpoint')
    p.add_argument('--device',choices=['cuda','cpu','auto'],default='cuda')
    p.add_argument('--seed',type=int,default=0)
    p.add_argument('--epochs',type=int,default=100)
    p.add_argument('--train-queries',type=int,default=64)
    p.add_argument('--validation-queries',type=int,default=16)
    p.add_argument('--max-queries',type=int,default=0)
    p.add_argument('--drop',type=float,default=.05)
    p.add_argument('--learning-rate',type=float,default=.001)
    p.add_argument('--attention-temperature',type=float,default=1.)
    p.add_argument('--score-temperature',type=float,default=1.)
    args=p.parse_args()
    if min(args.epochs,args.train_queries,args.validation_queries)<1 or args.max_queries<0 or args.max_queries==1 or not 0<args.drop<1 or min(args.learning_rate,args.attention_temperature,args.score_temperature)<=0:
        p.error('Invalid counts, temperatures or dropout; use >=2 evaluation queries')
    if args.checkpoint and args.attack=='both':p.error('Explicit checkpoint requires one attack')
    configure_runtime(args.seed)
    device=resolve_device(args.device)
    folder=ROOT/'runs'/('relation_attention_'+args.dataset.lower()+'_'+datetime.now().strftime('%Y%m%d_%H%M%S_%f'))
    folder.mkdir()
    code={f:digest(ROOT/f) for f in ['scripts/train_relation_attention.py','relation_attention.py','experiment_runtime.py','eval.py','multi_relation_fusion.py']}
    for attack in (['clean','random-mixed'] if args.attack=='both' else [args.attack]):
        output=folder/attack;output.mkdir()
        checkpoint=resolve_checkpoint(args.dataset,attack,args.checkpoint)
        state=json.loads((checkpoint.parent/'state.json').read_text(encoding='utf-8'))
        if digest(checkpoint)!=state['stages']['train']['files']['model.pt']:raise ValueError('Changed checkpoint')
        full,x_cpu,labels,eval_queries,source,prov=load_inputs(args.dataset,attack)
        if prov['dataset_manifest_sha256']!=state['data_manifest_sha256'] or prov['query_sha256']!=state['query_sha256']:raise ValueError('Source provenance mismatch')
        c,root,x,edges,weights,merged,generator,model,identifier=load_frozen(checkpoint,device)
        validate_baseline_config(c,boundary=True)
        if c.get('greedy_balance_alpha',.15)!=.15 or c.get('include_query_in_pred',False):raise ValueError('Unsupported search protocol')
        if root.resolve()!=source.resolve() or not torch.equal(x.cpu(),x_cpu):raise ValueError('Data/checkpoint mismatch')
        torch.use_deterministic_algorithms(True,warn_only=not c.get('deterministic_graph',False))
        before=parameter_identity(model,generator,identifier)
        available=np.setdiff1d(np.arange(len(x)),eval_queries)
        rng=np.random.RandomState(args.seed)
        available=rng.permutation(available)
        if args.train_queries+args.validation_queries>len(available):raise ValueError('Too many anchors')
        train_ids=available[:args.train_queries];val_ids=available[args.train_queries:args.train_queries+args.validation_queries]
        architecture=dict(relations=len(edges),feature_dim=x.shape[1],hidden_dim=c['num_hidden'],intent_dim=c['intent_dim'],temperature=args.attention_temperature)
        cfg=dict(seed=args.seed,epochs=args.epochs,batch_size=16,learning_rate=args.learning_rate,weight_decay=1e-4,score_temperature=args.score_temperature)
        write_json(output/'manifest.json',dict(arguments=vars(args),checkpoint=str(checkpoint),checkpoint_sha256=digest(checkpoint),
            provenance=prov,code_sha256=code,train_queries=train_ids.tolist(),validation_queries=val_ids.tolist(),
            eval_queries=eval_queries.tolist(),architecture=architecture,training=cfg,
            scope='transductive development; labels/edit truth used only in evaluation; seed controls heads and added views',
            augmentation='independent 5%-default undirected edge dropout on each observed Top-k metapath; not raw attack regeneration'))
        print('[start]',args.dataset,attack,checkpoint,flush=True)
        train=build_pairs(model,generator,x,edges,train_ids,args.drop,args.seed+100)
        valid=build_pairs(model,generator,x,edges,val_ids,args.drop,args.seed+200)
        torch.save(dict(train=train,validation=valid),output/'training_pairs.pt')
        heads={}
        for mode in ('static','query'):
            torch.manual_seed(args.seed)
            head=RelationScoreAttention(**architecture,mode=mode).to(device)
            history,best=fit_head(head,train,valid,x_cpu,cfg,device)
            torch.save(dict(architecture=architecture,mode=mode,state_dict=best,source_sha256=digest(checkpoint)),output/(mode+'.pt'))
            write_json(output/(mode+'_training.json'),history)
            # Evaluate the exact saved and strictly reloaded weights.
            saved=torch.load(output/(mode+'.pt'),map_location='cpu')
            restored=RelationScoreAttention(**saved['architecture'],mode=saved['mode']).to(device)
            restored.load_state_dict(saved['state_dict'],strict=True);restored.eval()
            heads[mode]=restored
        queries=eval_queries[:args.max_queries] if args.max_queries else eval_queries
        deleted=set(np.load(source/'edges_deleted.npy',allow_pickle=False).reshape(-1).tolist())
        evaluate(model,generator,identifier,x,edges,weights,merged,heads,queries,full,labels,deleted,c,output)
        if before!=parameter_identity(model,generator,identifier):raise RuntimeError('Frozen backbone changed')
        write_json(output/'complete.json',dict(frozen_backbone_unchanged=True,evaluated_queries=len(queries)))
        del model,generator,identifier,heads,train,valid
        if device.type=='cuda':torch.cuda.empty_cache()
    print('[done]',folder,flush=True)
if __name__=='__main__':main()
