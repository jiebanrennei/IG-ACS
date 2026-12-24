"""From-scratch paired equal/static/query training; one flow for three datasets."""
import argparse,csv,json,sys
from pathlib import Path
from datetime import datetime
from time import perf_counter
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from experiment_runtime import configure_runtime,write_json
from shared.raw_baseline_protocol import load_inputs,SPECS,digest
from utils import _sparsify_topk,_binarize_symmetric,_sparse_to_edge_index
from relation_attention import drop_undirected_pairs
from joint_relation_training import JointRelationModel,make_targets,joint_loss,ranking_loss
from evaluation_runtime import resolve_device
from idbr_distribution import parameter_identity
from eval import _build_adj_list,_greedy_expand_trace,select_and_prune_community
import scipy.sparse as sp
import numpy as np
import torch
from sklearn.metrics import average_precision_score


def audit_objective(model,x,edges,ids,targets):
    """Relation-wise proxy-task audit only; never use community labels."""
    model.eval();losses=[];weights=[]
    with torch.no_grad():
        for q in ids:
            q=int(q);_,alpha,zs=model(x,edges,q)
            raw=torch.stack([torch.nn.functional.normalize(z,dim=-1)@torch.nn.functional.normalize(z,dim=-1)[q] for z in zs])
            bg=torch.cat([raw[:,:q],raw[:,q+1:]],dim=1)
            scores=(raw-bg.mean(1,keepdim=True))/bg.std(1,unbiased=False,keepdim=True).clamp_min(model.score_floor)
            losses.append([float(ranking_loss(s,targets[q])) for s in scores]);weights.append(alpha.cpu().tolist())
    return dict(queries=list(map(int,ids)),per_relation_loss=np.mean(losses,axis=0).tolist(),mean_weights=np.mean(weights,axis=0).tolist())


def evaluate(model,x,edges,queries,full,labels,deleted,folder):
    tag=getattr(model,'evaluation_tag',model.mode)
    prototype_search=getattr(model,'search_mode','embedding')=='prototype'
    query_distributions=[]
    model.eval();adj=_build_adj_list(_sparse_to_edge_index(full),len(x));rows=[];cache=[];alphas=[]
    start=perf_counter()
    with (folder/'communities.jsonl').open('w',encoding='utf-8') as f:
        for i,q in enumerate(queries):
            q=int(q)
            with torch.no_grad():score,alpha,_=model(x,edges,q)
            s=score.cpu().numpy();cache.append(s);alphas.append(alpha.cpu().tolist())
            truth=set(np.flatnonzero(labels==labels[q]).tolist())-{q};ids=np.flatnonzero(np.arange(len(x))!=q)
            order=ids[np.lexsort((ids,-s[ids]))]
            rank={f'P{k}':100*float(np.mean(labels[order[:k]]==labels[q])) for k in (50,200,500)}
            rank['AP']=100*float(average_precision_score(labels[ids]==labels[q],s[ids]))
            avg=float(s.mean())
            if prototype_search:
                from query_prototype_distribution import distribution_guided_search_many
                prototype_communities=distribution_guided_search_many(q,s,adj)
                query_distributions.append(dict(query=q,distribution=model.last_query_distribution))
            else:
                trace=_greedy_expand_trace(q,s,adj,10000,early_stop_w=0.,early_stop_avg=avg,balance_alpha=.15)
            for w in (0.,.1,.3,.5):
                comm=(prototype_communities[w] if prototype_search else
                      select_and_prune_community(q,trace,s,adj,avg,w,balance_alpha=.15))
                pred=comm-{q};hits=len(pred&truth);p=hits/max(1,len(pred));r=hits/max(1,len(truth));target=truth&deleted
                rows.append(dict(query=q,w=w,P=100*p,R=100*r,F1=200*p*r/max(1e-30,p+r),
                    Jaccard=100*hits/max(1,len(pred|truth)),size=len(comm),ARR_union=100*len(pred&target)/len(target) if target else None,**rank))
                f.write(json.dumps(dict(query=q,w=w,nodes=sorted(pred)))+'\n')
            if (i+1)%10==0 or i+1==len(queries):print('[eval %s] %d/%d %.1fs'%(tag,i+1,len(queries),perf_counter()-start),flush=True)
    np.savez_compressed(folder/'scores.npz',queries=queries,scores=np.stack(cache),weights=np.asarray(alphas))
    with (folder/'per_query.csv').open('w',encoding='utf-8-sig',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    results=[]
    for w in (0.,.1,.3,.5):
        rr=[r for r in rows if r['w']==w];valid=[r['ARR_union'] for r in rr if r['ARR_union'] is not None]
        results.append(dict(w=w,ARR_union=float(np.mean(valid)) if valid else None,arr_valid_queries=len(valid),
            **{k:float(np.mean([r[k] for r in rr])) for k in ['P','R','F1','Jaccard','size','P50','P200','P500','AP']}))
    write_json(folder/'summary.json',dict(mode=model.mode,variant=tag,queries=queries.tolist(),weights=alphas,results=results,
        search_mode=getattr(model,'search_mode','embedding')))
    if prototype_search:write_json(folder/'query_intent_distributions.json',query_distributions)
    for r in results:
        if r['w']>0:
            arr='N/A' if r['ARR_union'] is None else '%.2f'%r['ARR_union']
            print('[%s] w=%.1f P=%.2f R=%.2f F1=%.2f J=%.2f size=%.1f AP=%.2f ARR_union=%s(valid=%d/%d)'%(tag,r['w'],r['P'],r['R'],r['F1'],r['Jaccard'],r['size'],r['AP'],arr,r['arr_valid_queries'],len(queries)),flush=True)


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dataset',choices=list(SPECS),default='DBLP')
    p.add_argument('--attack',choices=['clean','random-mixed','degree-mixed','metapath-dice','both'],default='both')
    p.add_argument('--mode',choices=['equal','static','query','all'],default='all')
    p.add_argument('--epochs',type=int,default=200)
    p.add_argument('--train-queries',type=int,default=64)
    p.add_argument('--validation-queries',type=int,default=16)
    p.add_argument('--max-queries',type=int,default=0)
    p.add_argument('--seed',type=int,default=0)
    p.add_argument('--device',choices=['cuda','cpu'],default='cuda')
    p.add_argument('--learning-rate',type=float,default=.0003)
    p.add_argument('--drop',type=float,default=.05)
    p.add_argument('--branch-weight',type=float,default=.1)
    p.add_argument('--neighbors',type=int,default=32)
    p.add_argument('--negative-count',type=int,default=32)
    p.add_argument('--score-floor',type=float,default=.05)
    p.add_argument('--attention-temperature',type=float,default=1.)
    p.add_argument('--sampler',choices=['legacy','all','confidence','pathsim','intent','shuffle',
                                      'intent_confidence','shuffle_confidence'],default='legacy')
    p.add_argument('--clusters',type=int,default=16)
    p.add_argument('--positive-threshold',type=float,default=None)
    p.add_argument('--semantic-threshold',type=float,default=.8)
    p.add_argument('--extra-positives',type=int,default=16)
    args=p.parse_args(argv)
    if args.sampler!='legacy' and args.mode!='equal':
        p.error('Positive sampling comparisons require --mode equal')
    if args.clusters<2 or args.extra_positives<1 or not 0<args.semantic_threshold<=1 or (args.positive_threshold is not None and not 0<args.positive_threshold<=1):
        p.error('Invalid teacher settings')
    if min(args.epochs,args.train_queries,args.validation_queries,args.neighbors,args.negative_count)<1 or args.max_queries<0 or args.seed<0 or not 0<args.drop<1 or min(args.learning_rate,args.branch_weight,args.score_floor,args.attention_temperature)<=0:p.error('Invalid training settings')
    configure_runtime(args.seed);device=resolve_device(args.device)
    torch.use_deterministic_algorithms(True)
    folder=ROOT/'runs'/('joint_relation_'+args.dataset.lower()+'_'+datetime.now().strftime('%Y%m%d_%H%M%S_%f'));folder.mkdir()
    code={f:digest(ROOT/f) for f in ['scripts/train_joint_relations.py','joint_relation_training.py','intent_positive_sampling.py','relation_attention.py','hii_gnn.py','deterministic_graph.py','eval.py']}
    cfg=json.loads((ROOT/'configs'/(args.dataset.lower()+'_raw_mixed.json')).read_text(encoding='utf-8'))['train']
    for attack in (['clean','random-mixed'] if args.attack=='both' else [args.attack]):
        output=folder/attack;output.mkdir()
        full,x_cpu,labels,queries,source,prov=load_inputs(args.dataset,attack)
        raw=[sp.load_npz(source/(name+'.npz')).tocsr() for name in SPECS[args.dataset][1]]
        edges=[]
        for matrix in raw:
            k=int(cfg['sparsify_topk']);m=_sparsify_topk(matrix,k) if matrix.nnz/len(x_cpu)>k else _binarize_symmetric(matrix)
            ei=_sparse_to_edge_index(m);up=ei[:,ei[0]<ei[1]];edges.append(torch.cat([up,up.flip(0)],1).to(device))
        available=np.random.RandomState(args.seed).permutation(np.setdiff1d(np.arange(len(x_cpu)),queries))
        if args.train_queries+args.validation_queries>len(available):raise ValueError('Too many anchor queries')
        # Audit a fixed pool before any model is constructed. No target labels passed.
        target_groups=None
        if args.sampler=='legacy':
            targets,audit=make_targets(x_cpu.numpy(),raw,available,neighbors=args.neighbors,negatives=args.negative_count,seed=args.seed)
        else:
            from intent_positive_sampling import build_teacher,make_target_groups,THRESHOLDS
            paths,distributions,teacher_audit=build_teacher(source,args.dataset,x_cpu.numpy(),args.clusters,args.seed)
            threshold=args.positive_threshold if args.positive_threshold is not None else THRESHOLDS[args.dataset]
            target_groups,sampling_audit=make_target_groups(paths,distributions,available,threshold,
                neighbors=args.neighbors,extra=args.extra_positives,negatives=args.negative_count,
                semantic_threshold=args.semantic_threshold,seed=args.seed,
                attributes=x_cpu.numpy(),confidence=args.sampler in ('confidence','intent_confidence','shuffle_confidence'))
            write_json(output/'teacher_audit.json',dict(relations=teacher_audit,pathsim_threshold=threshold,
                teacher='frozen GMM on SVD of observed auxiliary mean attributes; two fits; no EM',
                semantic_threshold=args.semantic_threshold,**sampling_audit))
            np.savez_compressed(output/'teacher.npz',**{'relation_%d_fit_%d'%(r,j):v
                for r,fits in enumerate(distributions) for j,v in enumerate(fits)})
            targets=target_groups['pathsim'];audit=sampling_audit['queries']
            print('[positive-sampling] eligible=%d/%d with_additions=%d'%(sampling_audit['eligible'],len(available),sampling_audit['anchors_with_additions']),flush=True)
            del paths,distributions
        eligible=np.array([q for q in available if int(q) in targets],dtype=np.int64)
        write_json(output/'target_audit.json',dict(protocol='legacy attribute pairs' if target_groups is None else sampling_audit['protocol'],
            coverage=len(eligible)/len(available),queries=audit))
        if len(eligible)<args.train_queries+args.validation_queries:raise ValueError('Insufficient pseudo-target coverage; inspect target_audit.json, no automatic fallback')
        train_ids=eligible[:args.train_queries];val_ids=eligible[args.train_queries:args.train_queries+args.validation_queries]
        if target_groups is None:
            write_json(output/'targets.json',{str(q):targets[int(q)] for q in np.concatenate([train_ids,val_ids])})
        else:
            for variant,t in target_groups.items():
                write_json(output/('targets_'+variant+'.json'),{str(q):t[int(q)] for q in np.concatenate([train_ids,val_ids])})
            if args.sampler!='pathsim' and not any(target_groups['intent'][int(q)]['semantic'] for q in train_ids):
                raise ValueError('No semantic additions in training anchors; inspect teacher_audit.json')
            if 'intent_confidence' in target_groups:
                weights=[w for q in train_ids for w in target_groups['intent_confidence'][int(q)]['positive_weights'][len(target_groups['intent_confidence'][int(q)]['structural']):]]
                print('[positive-confidence] train additions=%d nonzero=%d mean_weight=%.4f (uniform=0.5)'%
                      (len(weights),np.count_nonzero(weights),np.mean(weights)),flush=True)
        arch=dict(features=x_cpu.shape[1],relations=len(edges),hidden=int(cfg['num_hidden']),intent_dim=int(cfg['intent_dim']),
            layers=int(cfg['num_layers']),heads=int(cfg['hii_heads']),score_floor=args.score_floor,attention_temperature=args.attention_temperature)
        write_json(output/'manifest.json',dict(arguments=vars(args),architecture=arch,provenance=prov,code_sha256=code,
            train_queries=train_ids.tolist(),validation_queries=val_ids.tolist(),eval_queries=queries.tolist(),
            objective='pairwise pseudo relevance plus independent branch variance/covariance consistency',
            scope='new from-scratch simplified training protocol; not legacy minmax; all modes share data/objectives',
            limitations='pseudo labels may be wrong and select easy anchors; validation measures pseudo task, not true membership'))
        x=x_cpu.to(device);initial_identity=None
        variants=(['equal','static','query'] if args.mode=='all' else [args.mode]) if target_groups is None else (list(target_groups) if args.sampler=='all' else [args.sampler])
        if args.sampler=='confidence': variants=['pathsim','intent','intent_confidence','shuffle_confidence']
        for variant in variants:
            mode=variant if target_groups is None else 'equal'
            if target_groups is not None:targets=target_groups[variant]
            print('[training-group] '+attack+'/'+variant,flush=True)
            dest=output/variant;dest.mkdir();torch.manual_seed(args.seed)
            model=JointRelationModel(**arch,mode=mode).to(device)
            initial=parameter_identity(model.encoders,model.intent)
            if initial_identity is None:initial_identity=initial
            if initial!=initial_identity:raise RuntimeError('Unpaired backbone initialization')
            optimizer=torch.optim.Adam(model.parameters(),lr=args.learning_rate,weight_decay=1e-4)
            rng=np.random.RandomState(args.seed+900);history=[];best=float('inf');start=perf_counter()
            initial_audit=audit_objective(model,x,edges,val_ids,targets)
            print('[target-audit %s/%s] branch validation losses %s'%(attack,variant,initial_audit['per_relation_loss']),flush=True)
            # 200 optimizer steps, each with a cyclically sampled anchor; matched across modes.
            schedule=np.concatenate([np.random.RandomState(args.seed+j).permutation(train_ids)
                                     for j in range((args.epochs+len(train_ids)-1)//len(train_ids))])[:args.epochs]
            for step,q in enumerate(schedule,1):
                q=int(q);model.train();optimizer.zero_grad()
                views=[drop_undirected_pairs(edges,args.drop,rng) for _ in range(2)]
                sample=torch.as_tensor(rng.choice(len(x),min(256,len(x)),replace=False),device=device,dtype=torch.long)
                va=model(x,views[0],q);vb=model(x,views[1],q)
                loss,rank,branches=joint_loss(va,vb,targets[q],sample,args.branch_weight)
                if not torch.isfinite(loss):raise RuntimeError('Nonfinite joint loss')
                loss.backward()
                norms=[sum(float(p.grad.detach().square().sum()) for p in branch.parameters() if p.grad is not None)**.5 for branch in model.encoders]
                if not all(np.isfinite(norms)) or any(v==0 for v in norms):raise RuntimeError('Missing/nonfinite branch gradient')
                intent_grad=sum(float(p.grad.detach().square().sum()) for p in model.intent.parameters() if p.grad is not None)**.5
                head_grad=(sum(float(p.grad.detach().square().sum()) for p in model.attention.parameters() if p.grad is not None)**.5 if model.attention is not None else None)
                if not np.isfinite(intent_grad) or (head_grad is not None and not np.isfinite(head_grad)):raise RuntimeError('Nonfinite query/fusion gradient')
                torch.nn.utils.clip_grad_norm_(model.parameters(),5.);optimizer.step()
                record=dict(step=step,query=q,loss=float(loss.detach()),rank=float(rank.detach()),branch_losses=branches.detach().cpu().tolist(),gradient_norms=norms,intent_gradient=intent_grad,attention_gradient=head_grad,weights=va[1].detach().cpu().tolist())
                if step==1 or step%10==0 or step==args.epochs:
                    model.eval()
                    with torch.no_grad():validation=float(np.mean([float(ranking_loss(model(x,edges,int(v))[0],targets[int(v)])) for v in val_ids]))
                    record['validation_loss']=validation
                    if validation<best:
                        best=validation
                        torch.save(dict(architecture=arch,mode=mode,sampler=variant if target_groups is not None else 'legacy',state_dict=model.state_dict(),step=step,validation_loss=best,arguments=vars(args),provenance=prov),dest/'model.pt')
                    print('[%s/%s] step=%d loss=%.4f rank=%.4f val=%.4f weights=%s %.1fs'%(attack,variant,step,record['loss'],record['rank'],validation,record['weights'],perf_counter()-start),flush=True)
                history.append(record)
            write_json(dest/'training.json',history)
            if initial==parameter_identity(model.encoders,model.intent):raise RuntimeError('Backbone did not update')
            model.eval()
            with torch.no_grad():reference=model(x,edges,int(val_ids[0]))[0].cpu()
            # Strict round-trip of final state, separately from validation-selected state.
            clone=JointRelationModel(**arch,mode=mode).to(device);clone.load_state_dict(model.state_dict(),strict=True);clone.eval()
            with torch.no_grad():torch.testing.assert_close(clone(x,edges,int(val_ids[0]))[0].cpu(),reference,rtol=0,atol=0)
            saved=torch.load(dest/'model.pt',map_location=device);clone.load_state_dict(saved['state_dict'],strict=True)
            write_json(dest/'objective_audit.json',dict(initial=initial_audit,selected=audit_objective(clone,x,edges,val_ids,targets)))
            del model,optimizer
            eval_ids=queries[:args.max_queries] if args.max_queries else queries
            deleted=set(np.load(source/'edges_deleted.npy',allow_pickle=False).reshape(-1).tolist())
            clone.evaluation_tag=variant
            evaluate(clone,x,edges,eval_ids,full,labels,deleted,dest)
            write_json(dest/'complete.json',dict(backbone_updated=True,initial_backbone_sha256=initial,strict_roundtrip=True,
                selected_step=saved['step'],evaluated_queries=len(eval_ids),checkpoint_sha256=digest(dest/'model.pt')))
            del clone
            if device.type=='cuda':torch.cuda.empty_cache()
    print('[done]',folder,flush=True)
if __name__=='__main__':main()
