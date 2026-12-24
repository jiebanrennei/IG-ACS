"""TransZero on IG-ACS raw-relation datasets; native model/loss/GlobalSearch."""
import argparse
import contextlib
from datetime import datetime
import json
from pathlib import Path
import random
import sys
import time
from types import SimpleNamespace

import numpy as np
import scipy.sparse as sp
import torch
import torch.nn.functional as F

BASE = Path(__file__).resolve().parent
ROOT = BASE.parents[1]
# Local model imports must resolve to TransZero's utils/layer.
sys.path.insert(0,str(BASE))
import utils
from model import PretrainModel
from early_stop import EarlyStopping, Stop_args
from lr import PolynomialDecayLR
from accuracy_globalsearch import GlobalSearch

sys.path.insert(0,str(ROOT))
from shared.raw_baseline_protocol import SPECS, ATTACKS, digest, load_inputs, Tee

def prepare_features(adj,x,config):
    # Same normalized-Laplacian positional encoding, explicit seeded eigensolver.
    degree=np.asarray(adj.sum(1)).ravel().clip(1)
    norm=sp.diags(degree.astype(np.float64)**-.5)
    lap=sp.eye(adj.shape[0])-norm@adj@norm
    val,vec=sp.linalg.eigsh(lap,k=config.pe_dim+1,which='SA',tol=1e-2,
                           v0=np.random.default_rng(config.seed).normal(size=adj.shape[0]))
    pe=vec[:,np.argsort(val)[1:config.pe_dim+1]]
    for j in range(pe.shape[1]):
        if pe[np.argmax(np.abs(pe[:,j])),j]<0:pe[:,j]*=-1
    features=torch.cat((x,torch.from_numpy(pe.copy()).float()),dim=1).to(config.device)
    coo=adj.tocoo()
    sparse=torch.sparse_coo_tensor(torch.tensor(np.vstack((coo.row,coo.col)),dtype=torch.long),
        torch.from_numpy(coo.data),coo.shape).coalesce().to(config.device)
    hops=[features]
    for _ in range(config.hops):hops.append(torch.sparse.mm(sparse,hops[-1]))
    processed=torch.stack(hops,dim=1)
    # Native conductance_hop formula, dense device matmul avoids costly sparse powers.
    indicator=utils.conductance_hop(sparse.to_dense(),config.hops)
    processed=processed*indicator.unsqueeze(-1)
    if not torch.isfinite(processed).all():raise ValueError('Nonfinite multihop features')
    return processed.cpu()

def train_embeddings(adj,x,config,folder):
    start=time.monotonic()
    print('[preprocess] Laplacian PE, native adjacency powers and conductance mask',flush=True)
    processed=prepare_features(adj,x,config)
    model=PretrainModel(processed.shape[2],config).to(config.device)
    optimizer=torch.optim.AdamW(model.parameters(),lr=config.peak_lr,weight_decay=config.weight_decay)
    scheduler=PolynomialDecayLR(optimizer,warmup_updates=config.warmup_updates,
        tot_updates=config.tot_updates,lr=config.peak_lr,end_lr=config.end_lr,power=1.)
    stop=EarlyStopping(model,**Stop_args(patience=config.patience,max_epochs=config.epochs))
    batches=torch.utils.data.DataLoader(processed,batch_size=config.batch_size,shuffle=False)
    history=[];losses=[]
    for epoch in range(config.epochs):
        model.train();epoch_losses=[]
        for index,item in enumerate(batches):
            left=index*config.batch_size;right=left+len(item)
            block=torch.from_numpy(adj[left:right,left:right].toarray()).to(config.device)
            optimizer.zero_grad()
            node,neighbor=model(item.to(config.device))
            loss=model.contrastive_link_loss(node,neighbor,block,1.-block)
            if not torch.isfinite(loss):raise ValueError('Nonfinite training loss')
            loss.backward();optimizer.step();scheduler.step()
            losses.append(loss.item());epoch_losses.append(loss.item())
        history.append(dict(epoch=epoch+1,loss=float(np.mean(epoch_losses)),lr=optimizer.param_groups[0]['lr']))
        print('[train] epoch=%d loss=%.6f elapsed=%.1fs' % (epoch+1,history[-1]['loss'],time.monotonic()-start),flush=True)
        if stop.simple_check(losses):break
    torch.save(model.state_dict(),folder/'model.pt')
    model.eval();embeddings=[]
    with torch.no_grad():
        for item in batches:
            node,neighbor=model(item.to(config.device))
            embeddings.append(torch.cat((node,neighbor),dim=1).cpu())
    embeddings=torch.cat(embeddings).numpy()
    if not np.isfinite(embeddings).all():raise ValueError('Nonfinite embeddings')
    np.save(folder/'embeddings.npy',embeddings)
    (folder/'training.json').write_text(json.dumps(history,indent=2),encoding='utf-8')
    return embeddings,time.monotonic()-start

def evaluate(embeddings,labels,queries,deleted):
    embeddings=torch.as_tensor(embeddings,dtype=torch.float32)
    # Preserve native scoring and GlobalSearch, including its size bound/exponent.
    scores=utils.cosin_similarity(embeddings[queries],embeddings)
    scores=F.normalize(scores,dim=1,p=1).numpy()
    endpoints=set(np.asarray(deleted).reshape(-1).tolist());rows=[]
    for q,score in zip(queries,scores):
        selected=set(map(int,GlobalSearch([int(q)],score.tolist())))
        pred=selected-{int(q)};truth=set(np.flatnonzero(labels==labels[q]).tolist())-{int(q)}
        if not truth:raise ValueError('Singleton query truth')
        hits=len(pred&truth);target=truth&endpoints
        metrics=dict(precision=hits/len(pred) if pred else 0.,recall=hits/len(truth),
                     f1=2*hits/(len(pred)+len(truth)),jaccard=hits/len(pred|truth),
                     arr=len(pred&target)/len(target) if target else None)
        rows.append(dict(query=int(q),nodes=sorted(pred),search_size=len(selected),metrics=metrics))
    summary={k:float(np.mean([r['metrics'][k] for r in rows]))*100
             for k in ('precision','recall','f1','jaccard')}
    arr=[r['metrics']['arr'] for r in rows if r['metrics']['arr'] is not None]
    summary.update(arr=float(np.mean(arr))*100 if arr else None,arr_valid_queries=len(arr),
                   evaluated_queries=len(rows),avg_size=float(np.mean([r['search_size'] for r in rows])))
    return dict(include_query=False,summary_metric_scale='percent',per_query_metric_scale='fraction',
                search='native TransZero GlobalSearch; exponent 0.5; native half-graph bound and query handling',
                arr_scope='recall of true members incident to deleted union edges',results=summary,predictions=rows)

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset',choices=['all',*SPECS],default='ACM')
    parser.add_argument('--attack',choices=['all',*ATTACKS],default='random-mixed')
    parser.add_argument('--seed',type=int,default=0)
    parser.add_argument('--device',default='cuda:0')
    parser.add_argument('--epochs',type=int,default=100)
    parser.add_argument('--batch-size',type=int,default=0,help='0=full graph; changing batch size changes link-loss pairs')
    parser.add_argument('--check',action='store_true',help='Verify input files and queries only; no training or output writes')
    args=parser.parse_args()
    if args.epochs<1 or args.seed<0 or args.batch_size<0:parser.error('Invalid epochs/seed/batch size')
    if not args.check and args.device.startswith('cuda') and not torch.cuda.is_available():
        raise RuntimeError('CUDA unavailable; select --device cpu or activate the correct environment')
    for dataset in (SPECS if args.dataset=='all' else [args.dataset]):
        for attack in (ATTACKS if args.attack=='all' else [args.attack]):
            adj,x,labels,queries,source,provenance=load_inputs(dataset,attack)
            print('[input]',dataset,attack,provenance['nodes'],'nodes',provenance['undirected_edges'],'edges; queries=150',flush=True)
            if args.check:continue
            random.seed(args.seed);np.random.seed(args.seed);torch.manual_seed(args.seed)
            if torch.cuda.is_available():torch.cuda.manual_seed_all(args.seed)
            torch.backends.cudnn.benchmark=False
            torch.backends.cudnn.deterministic=True
            config=SimpleNamespace(seed=args.seed,device=torch.device(args.device),epochs=args.epochs,
                batch_size=args.batch_size or len(labels),hops=5,pe_dim=3,hidden_dim=512,n_layers=1,n_heads=8,
                dropout=.1,attention_dropout=.1,readout='mean',alpha=.1,peak_lr=.01,
                weight_decay=1e-5,warmup_updates=400,tot_updates=1000,end_lr=.0001,patience=50)
            folder=ROOT/'runs'/('transzero_'+dataset.lower()+'_'+attack+'_'+datetime.now().strftime('%Y%m%d_%H%M%S_%f'))
            folder.mkdir(parents=True,exist_ok=False)
            state=dict(dataset=dataset,attack=attack,config={k:str(v) if k=='device' else v for k,v in vars(config).items()},
                provenance=provenance,status='running',feature_preprocessing='row_sum.clamp(min=1), matching IG-ACS',
                graph='binary symmetric union of all observed metapaths, no self loops',
                schedule='TransZero README hyperparameters; native scheduler defaults 400 warmup/1000 total updates',
                code_sha256={p.name:digest(p) for p in [Path(__file__),BASE/'model.py',BASE/'layer.py',BASE/'utils.py',BASE/'accuracy_globalsearch.py',ROOT/'shared/raw_baseline_protocol.py']})
            statefile=folder/'state.json'
            statefile.write_text(json.dumps(state,indent=2),encoding='utf-8')
            with (folder/'run.log').open('w',encoding='utf-8') as log,contextlib.redirect_stdout(Tee(sys.stdout,log)):
                print('[run]',folder,flush=True)
                try:
                    emb,seconds=train_embeddings(adj,x,config,folder)
                    started=time.monotonic()
                    # Attack records are first loaded after training; used only by metrics.
                    result=evaluate(emb,labels,queries,np.load(source/'edges_deleted.npy',allow_pickle=False))
                    result['timing']=dict(training_and_preprocessing_seconds=seconds,evaluation_seconds=time.monotonic()-started)
                    (folder/'communities.json').write_text(json.dumps(result,indent=2,allow_nan=False),encoding='utf-8')
                    m=result['results'];arr='N/A' if m['arr'] is None else '%.2f'%m['arr']
                    print('[TransZero GlobalSearch] P=%.2f R=%.2f F1=%.2f Jaccard=%.2f size=%.1f ARR_union=%s(valid=%d/%d)' %
                        (m['precision'],m['recall'],m['f1'],m['jaccard'],m['avg_size'],arr,m['arr_valid_queries'],m['evaluated_queries']),flush=True)
                    state['status']='complete'
                except Exception as exc:
                    state.update(status='failed',error=str(exc));raise
                finally:statefile.write_text(json.dumps(state,indent=2),encoding='utf-8')
                print('[done]',folder,flush=True)

if __name__=='__main__':main()
