"""CLUHCS on raw multirelation perturbations, with both views observed."""
import argparse
import contextlib
from datetime import datetime
import json
import pickle
from pathlib import Path
import random
import sys
import time

import dgl
import numpy as np
import scipy.sparse as sp
import torch

BASE=Path(__file__).resolve().parent
ROOT=BASE.parents[1]
sys.path.insert(0,str(ROOT))
from shared.raw_baseline_protocol import ATTACKS,load_inputs as common_inputs,digest,Tee
sys.path.insert(0,str(BASE/'code_meow'))
from masked_data import CONFIG,read_matrix,model_inputs,safe_pathsim
from run_masked import train
from module.communitySearch import optimized_community_search

def observed_data(dataset,attack):
    union,x,labels,queries,source,prov=common_inputs(dataset,attack)
    cfg=CONFIG[dataset];types=np.load(source/'node_types.npy',allow_pickle=False)
    kinds,counts=np.unique(types,return_counts=True)
    if not np.array_equal(kinds,np.arange(len(cfg['features']))) or not np.array_equal(types,np.repeat(kinds,counts)):
        raise ValueError('Expected contiguous node types with target nodes first')
    if counts[0]!=len(labels):raise ValueError('Target IDs do not match node types')
    features=[]
    for i,filename in enumerate(cfg['features']):
        if i==0:features.append(sp.csr_matrix(x.numpy()));continue
        if filename is None:features.append(None);continue
        feature=read_matrix(source/filename)
        if feature.shape[0]!=counts[i]:raise ValueError('Feature/type shape mismatch')
        if filename!='t_feat.npz':
            sums=np.asarray(feature.sum(1)).ravel()
            inverse=np.divide(1.,sums,out=np.zeros_like(sums),where=sums!=0)
            feature=sp.diags(inverse)@feature
        features.append(feature)
    relation=sp.load_npz(source/'adj.npz').tocsr()
    if relation.shape!=(len(types),len(types)) or (relation!=relation.T).nnz:
        raise ValueError('Invalid observed heterogeneous graph')
    with (source/'edge2type.pickle').open('rb') as stream:mapping=pickle.load(stream)
    coo=relation.tocoo()
    raw_etypes=np.array([mapping[int(u),int(v)] for u,v in zip(coo.row,coo.col)])
    _,etypes=np.unique(raw_etypes,return_inverse=True)
    adjs=[read_matrix(source/path) for path in cfg['paths']]
    diagonals=[a.diagonal() for a in adjs]
    if dataset=='IMDB':
        # MAM/MDM files intentionally remove diagonals. Recover B B^T diagonal
        # from this variant's observed binary movie-actor/director incidence.
        for i,rel in enumerate(('ma','md')):
            edges=np.loadtxt(source/(rel+'.txt'),dtype=np.int64).reshape(-1,2)
            diagonals[i]=np.bincount(edges[:,0],minlength=len(labels)).astype(np.float64)
    manifest=dict(provenance=prov,dataset=dataset,attack=attack,
        protocol='both heterogeneous relation view and metapath view from same observed variant',
        pathsim_denominator='observed self counts; IMDB reconstructed from observed incidence; isolated-node fallback 1',
        type_counts=counts.tolist(),relation_edges=int(relation.nnz),meta_path_nnz=[a.nnz for a in adjs])
    data=dict(features=features,counts=counts,adjs=adjs,original_diagonals=diagonals,
        search_adj=union,relation_adj=relation,etypes=etypes,manifest=manifest)
    return data,labels,queries,source

def evaluate(embeddings,labels,queries,adj,deleted,w,device):
    coo=adj.tocoo();graph=dgl.graph((coo.row.astype(np.int64),coo.col.astype(np.int64)),num_nodes=len(labels))
    endpoints=set(np.asarray(deleted).reshape(-1).tolist());rows=[]
    for i,q in enumerate(queries):
        selected,_=optimized_community_search(int(q),embeddings,graph,w=w,device=str(device))
        pred=set(map(int,selected))-{int(q)};truth=set(np.flatnonzero(labels==labels[q]).tolist())-{int(q)}
        if not truth:raise ValueError('Singleton query truth')
        hit=len(pred&truth);target=truth&endpoints
        metrics=dict(precision=hit/len(pred) if pred else 0.,recall=hit/len(truth),
            f1=2*hit/(len(pred)+len(truth)),jaccard=hit/len(pred|truth),
            arr=len(pred&target)/len(target) if target else None)
        rows.append(dict(query=int(q),nodes=sorted(pred),search_size=len(pred|{int(q)}),metrics=metrics))
        if (i+1)%10==0:print('[search] %d/%d'%(i+1,len(queries)),flush=True)
    summary={k:float(np.mean([r['metrics'][k] for r in rows]))*100 for k in ('precision','recall','f1','jaccard')}
    arr=[r['metrics']['arr'] for r in rows if r['metrics']['arr'] is not None]
    summary.update(arr=float(np.mean(arr))*100 if arr else None,arr_valid_queries=len(arr),evaluated_queries=len(rows),
        avg_size=float(np.mean([r['search_size'] for r in rows])))
    return dict(results=summary,predictions=rows,include_query=False,summary_metric_scale='percent',
        per_query_metric_scale='fraction',search='native optimized_community_search',w=w,
        arr_scope='true community members incident to deleted full-union edges')

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset',choices=['all',*CONFIG],default='ACM')
    parser.add_argument('--attack',choices=['all',*ATTACKS],default='random-mixed')
    parser.add_argument('--seed',type=int,default=0)
    parser.add_argument('--device',default='cuda:0')
    parser.add_argument('--epochs',type=int,default=1000)
    parser.add_argument('--w',type=float,default=.2)
    parser.add_argument('--check',action='store_true')
    args=parser.parse_args()
    if args.epochs<1 or args.seed<0 or not np.isfinite(args.w):parser.error('Invalid epochs, seed or w')
    device=torch.device(args.device)
    if not args.check and device.type=='cuda':
        if not torch.cuda.is_available():raise RuntimeError('CUDA unavailable; activate pyt2 or use --device cpu')
        torch.cuda.set_device(device)
    for dataset in (CONFIG if args.dataset=='all' else [args.dataset]):
        for attack in (ATTACKS if args.attack=='all' else [args.attack]):
            data,labels,queries,source=observed_data(dataset,attack)
            cfg=CONFIG[dataset]
            positive,repairs=safe_pathsim(data['adjs'],data['original_diagonals'],cfg['u'])
            if not positive.nnz:raise ValueError('No positive pairs for '+dataset+'/'+attack)
            print('[input]',dataset,attack,'target nodes',len(labels),'types',data['counts'].tolist(),
                  'positive pairs',positive.nnz,'queries',len(queries),flush=True)
            del positive
            if args.check:continue
            random.seed(args.seed);np.random.seed(args.seed);torch.manual_seed(args.seed)
            if torch.cuda.is_available():torch.cuda.manual_seed_all(args.seed)
            torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
            config=argparse.Namespace(dataset=dataset,hidden_dim=64,dropout=.2,tau=1.,u=cfg['u'],
                t_hops=cfg['hops'],t_n_layers=4,lr=cfg['lr'],weight_decay=cfg['wd'],
                epochs=args.epochs,patience=cfg['patience'])
            folder=ROOT/'runs'/('cluhcs_'+dataset.lower()+'_'+attack+'_'+datetime.now().strftime('%Y%m%d_%H%M%S_%f'))
            folder.mkdir(parents=True,exist_ok=False)
            state=dict(dataset=dataset,attack=attack,config=vars(config),seed=args.seed,w=args.w,device=str(device),
                provenance=data['manifest'],status='running',
                code_sha256={str(p.relative_to(ROOT)):digest(p) for p in
                    [Path(__file__),BASE/'code_meow/run_masked.py',BASE/'code_meow/masked_data.py',
                     ROOT/'shared/raw_baseline_protocol.py',*sorted((BASE/'code_meow/module').glob('*.py'))]})
            statefile=folder/'state.json';statefile.write_text(json.dumps(state,indent=2),encoding='utf-8')
            with (folder/'run.log').open('w',encoding='utf-8') as log,contextlib.redirect_stdout(Tee(sys.stdout,log)):
                print('[run]',folder,flush=True)
                try:
                    train(data,config,folder,device)
                    embeddings=np.load(folder/'PreEmb.npy',allow_pickle=False);started=time.monotonic()
                    result=evaluate(embeddings,labels,queries,data['search_adj'],np.load(source/'edges_deleted.npy'),args.w,device)
                    result['evaluation_seconds']=time.monotonic()-started
                    (folder/'communities.json').write_text(json.dumps(result,indent=2,allow_nan=False),encoding='utf-8')
                    m=result['results'];arr='N/A' if m['arr'] is None else '%.2f'%m['arr']
                    print('[CLUHCS] P=%.2f R=%.2f F1=%.2f Jaccard=%.2f size=%.1f ARR_union=%s(valid=%d/%d)'%
                        (m['precision'],m['recall'],m['f1'],m['jaccard'],m['avg_size'],arr,m['arr_valid_queries'],m['evaluated_queries']),flush=True)
                    state['status']='complete'
                except Exception as exc:state.update(status='failed',error=str(exc));raise
                finally:statefile.write_text(json.dumps(state,indent=2),encoding='utf-8')
                print('[done]',folder,flush=True)

if __name__=='__main__':main()
