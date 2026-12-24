"""Frozen DBLP scoring diagnosis; reuses training checkpoints and the search engine."""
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
from eval import _build_adj_list, _boost_multiplier, _apply_query_boost, _greedy_expand_trace, select_and_prune_community
from utils import _sparse_to_edge_index
from relation_scoring import calibrated_relation_scores
import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import average_precision_score

SOURCES={
 'clean':('dblp_clean_20261203_195729_718498','run_DBLP_20261203_195733.log.communities.json'),
 'random-mixed':('dblp_rawmix_20261203_200924_282663','run_DBLP_20261203_200927.log.communities.json')}

def search(q,scores,adj,c):
    avg=float(scores.mean())
    balance=c.get('greedy_balance_alpha',.15)
    trace=_greedy_expand_trace(q,scores,adj,10000,early_stop_w=0.,early_stop_avg=avg,
        early_stop_patience=c.get('greedy_patience',0),early_stop_min_gain_tol=c.get('greedy_min_gain_tol',0.),
        size_penalty=c.get('greedy_size_penalty',0.),balance_alpha=balance)
    return {w:select_and_prune_community(q,trace,scores,adj,avg,w,
        patience=c.get('greedy_patience',0),min_gain_tol=c.get('greedy_min_gain_tol',0.),
        select_mode=c.get('greedy_select_mode','first_drop'),size_penalty=c.get('greedy_size_penalty',0.),
        balance_alpha=balance) for w in (0.,.1,.3)}

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--attack',choices=['clean','random-mixed','both'],default='both')
    p.add_argument('--max-queries',type=int,default=0)
    p.add_argument('--device',choices=['cuda','cpu','auto'],default='cuda')
    args=p.parse_args()
    if args.max_queries<0:p.error('max-queries must be nonnegative')
    configure_runtime(0)
    device=resolve_device(args.device)
    folder=ROOT/'records'/('dblp_diagnosis_'+datetime.now().strftime('%Y%m%d_%H%M%S_%f'))
    folder.mkdir()
    code_hashes={f:digest(ROOT/f) for f in ['scripts/diagnose_dblp.py','experiment_runtime.py','eval.py','multi_relation_fusion.py','relation_scoring.py']}
    for attack in (['clean','random-mixed'] if args.attack=='both' else [args.attack]):
        start=perf_counter()
        run,log=SOURCES[attack]
        checkpoint=ROOT/'runs'/run/'model.pt'
        state=json.loads((checkpoint.parent/'state.json').read_text(encoding='utf-8'))
        if digest(checkpoint)!=state['stages']['train']['files']['model.pt']:raise ValueError('Changed checkpoint')
        full,x_cpu,labels,queries,source,provenance=load_inputs('DBLP',attack)
        if provenance['dataset_manifest_sha256']!=state['data_manifest_sha256'] or provenance['query_sha256']!=state['query_sha256']:raise ValueError('Changed data/query provenance')
        c,root,x,edges,weights,merged,generator,model,identifier=load_frozen(checkpoint,device)
        validate_baseline_config(c,boundary=True)
        if c.get('greedy_balance_alpha',.15)!=.15 or c.get('include_query_in_pred',False):raise ValueError('Unsupported search settings')
        if not torch.equal(x.cpu(),x_cpu) or root.resolve()!=source.resolve():raise ValueError('Loader mismatch')
        torch.use_deterministic_algorithms(True,warn_only=not c.get('deterministic_graph',False))
        raw=json.loads((ROOT/'log'/log).read_text(encoding='utf-8'))
        expected={(int(r['query']),float(r['w'])):set(r['nodes']) for r in raw['predictions']}
        if args.max_queries:queries=queries[:args.max_queries]
        adj=_build_adj_list(_sparse_to_edge_index(full),len(x))
        names=SPECS['DBLP'][1]
        with torch.no_grad():
            intent=generator(x.mean(0)); emb=model(x,edges,weights,intent)
            _,suspicious=identifier(emb,merged,intent)
            boost=_boost_multiplier(suspicious,c['suspicious_boost'],len(x))
            xn=F.normalize(x,dim=-1)
        rows,diagnostics,predictions=[],[],[]
        # Edit truth is evaluation-only; it never enters a scoring function.
        deleted_endpoints=set(np.load(source/'edges_deleted.npy',allow_pickle=False).reshape(-1).tolist())
        for i,q in enumerate(queries):
            q=int(q)
            with torch.no_grad():
                intent=generator(x[q]); zs,emb,alpha=model.encoder.encode_per_relation(x,edges,weights,intent)
                zn=F.normalize(emb,dim=-1)
                plain=(zn[q]@zn.t()).cpu().numpy()
                relation=[(F.normalize(z,dim=-1)[q]@F.normalize(z,dim=-1).t()).cpu().numpy() for z in zs]
                variants={'original':_apply_query_boost(plain,boost,q,c['suspicious_boost_mode']),
                          'no_boost':plain,**dict(zip(names,relation)),
                          'relation_mean':np.mean(relation,axis=0),
                          'relation_calibrated':calibrated_relation_scores(relation,q),
                          'attribute':(xn[q]@xn.t()).cpu().numpy()}
                diagnostics.append(dict(query=q,alpha=alpha.mean((1,2)).cpu().tolist(),
                    alpha_entropy=float(-(alpha*alpha.clamp_min(1e-20).log()).sum(0).mean()),
                    relation_norm=[float(z.norm(dim=-1).mean()) for z in zs],
                    relation_score_std=[float(np.delete(s,q).std()) for s in relation]))
            for name,scores in variants.items():
                if not np.isfinite(scores).all():raise ValueError('Nonfinite scores')
                communities=search(q,scores,adj,c)
                truth=set(np.flatnonzero(labels==labels[q]).tolist())-{q}
                ids=np.flatnonzero(np.arange(len(x))!=q)
                order=ids[np.lexsort((ids,-scores[ids]))]
                rank={f'P{k}':100*float(np.mean(labels[order[:k]]==labels[q])) for k in (50,200,500)}
                rank['AP']=100*float(average_precision_score(labels[ids]==labels[q],scores[ids]))
                for w,community in communities.items():
                    pred=community-{q}
                    if name=='original' and pred!=expected[(q,w)]:
                        raise RuntimeError('Baseline replay mismatch: query=%d w=%s differing_nodes=%d'%(q,w,len(pred^expected[(q,w)])))
                    hit=len(pred&truth); precision=hit/max(1,len(pred)); recall=hit/max(1,len(truth))
                    target=truth&deleted_endpoints
                    arr=100*len(pred&target)/len(target) if target else None
                    predictions.append(dict(query=q,variant=name,w=w,nodes=sorted(pred)))
                    rows.append(dict(query=q,variant=name,w=w,P=100*precision,R=100*recall,
                        F1=200*precision*recall/max(1e-30,precision+recall),Jaccard=100*hit/max(1,len(pred|truth)),
                        size=len(community),ARR_union=arr,**rank))
            if (i+1)%5==0 or i+1==len(queries):print('[%s] %d/%d %.1fs'%(attack,i+1,len(queries),perf_counter()-start),flush=True)
        with (folder/(attack+'_per_query.csv')).open('w',encoding='utf-8-sig',newline='') as f:
            writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
        summary=[]
        for name in variants:
            for w in (0.,.1,.3):
                rr=[r for r in rows if r['variant']==name and r['w']==w]
                valid=[r['ARR_union'] for r in rr if r['ARR_union'] is not None]
                summary.append(dict(variant=name,w=w,ARR_union=float(np.mean(valid)) if valid else None,arr_valid_queries=len(valid),
                    **{k:float(np.mean([r[k] for r in rr])) for k in ['P','R','F1','Jaccard','size','P50','P200','P500','AP']}))
        write_json(folder/(attack+'_communities.json'),predictions)
        write_json(folder/(attack+'_summary.json'),dict(scope='development diagnostic; no training',queries=queries.tolist(),
            checkpoint=str(checkpoint),checkpoint_sha256=digest(checkpoint),provenance=provenance,
            baseline_exact_sets_verified=True,results=summary,diagnostics=diagnostics,
            code_sha256=code_hashes))
        print('\n'+attack+' (w=0.1) variant P50 AP F1 Jaccard size',flush=True)
        for r in summary:
            if r['w']==.1:print('%-15s %6.2f %6.2f %6.2f %6.2f %7.1f'%(r['variant'],r['P50'],r['AP'],r['F1'],r['Jaccard'],r['size']),flush=True)
        del model,generator,identifier
        if device.type=='cuda':torch.cuda.empty_cache()
    print('[done]',folder,flush=True)
if __name__=='__main__':main()
