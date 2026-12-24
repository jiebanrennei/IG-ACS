"""EDA-GCL training and repository cosine Top-k search on raw attack datasets."""
import argparse
import contextlib
from datetime import datetime
import importlib.util
import json
import os
from pathlib import Path
import random
import sys
import time

os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
import numpy as np
import scipy.sparse as sp
import torch
import torch.nn.functional as F
from torch_geometric.nn import GCNConv
from torch.utils.checkpoint import checkpoint

BASE=Path(__file__).resolve().parent
ROOT=BASE.parents[1]
sys.path.insert(0,str(ROOT))
from shared.raw_baseline_protocol import SPECS,ATTACKS,digest,load_inputs,Tee

def local_module(name,file):
    spec=importlib.util.spec_from_file_location(name,BASE/file)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    return module

models=local_module('eda_native_model','model.py')
search=local_module('eda_native_search','community_search.py')

def training_graph(source,dataset,topk):
    merged=None;details=[]
    for path in SPECS[dataset][1]:
        raw=sp.load_npz(source/(path+'.npz')).tocsr()
        raw.setdiag(0);raw.eliminate_zeros()
        if topk and raw.nnz/raw.shape[0]>topk:
            rows=[];cols=[]
            for i in range(raw.shape[0]):
                start,end=raw.indptr[i:i+2];ids=raw.indices[start:end];values=raw.data[start:end]
                # Stable tie break by node ID, explicitly recorded.
                selected=ids[np.lexsort((ids,-values))[:topk]]
                rows.extend([i]*len(selected));cols.extend(selected.tolist())
            a=sp.csr_matrix((np.ones(len(rows),dtype=np.float32),(rows,cols)),shape=raw.shape)
        else:a=(raw>0).astype(np.float32)
        a=a.maximum(a.T);a.setdiag(0);a.eliminate_zeros()
        details.append(dict(path=path,original_directed_edges=raw.nnz,training_directed_edges=a.nnz))
        merged=a if merged is None else merged.maximum(a)
    upper=sp.triu(merged,k=1).tocoo()
    ei=torch.from_numpy(np.vstack((upper.row,upper.col))).long()
    return torch.cat((ei,ei.flip(0)),dim=1),details

def generate_weights(info,temperature=1.,bias=.0001):
    # Same stochastic gate equations/order as train_homo.generate_aug_edge_weight.
    logits=info['upper_edge_logits'];shape=logits.size();device=logits.device
    eps=(bias-(1-bias))*torch.rand(shape)+(1-bias)
    up=torch.sigmoid(((torch.log(eps)-torch.log(1-eps)).to(device)+logits)/temperature).reshape(-1)
    eps=(bias-(1-bias))*torch.rand(shape)+(1-bias)
    lo=torch.sigmoid(((torch.log(eps)-torch.log(1-eps)).to(device)+info['lower_edge_logits'])/temperature).reshape(-1)
    reg=F.l1_loss(up,lo);noise=torch.randn_like(up)*1e-7;mask=up+noise>lo+noise
    return torch.where(mask,up,torch.zeros_like(up)),torch.where(~mask,lo,torch.zeros_like(lo)),reg

class ChunkedAdversary(models.AdversarialModel):
    """Exact edge MLP, recomputed in chunks to avoid retaining E x hidden activations."""
    def forward(self,x,edge_index,edge_weight):
        z=self.encoder(x,edge_index,edge_weight);upper=self.filter_upper_edges(edge_index)
        def edge_mlp(embedding,u,v):
            return self.mlp_edge_model(torch.cat((embedding[u],embedding[v]),dim=1))
        def logits(edges):
            return torch.cat([checkpoint(edge_mlp,z,chunk[0],chunk[1])
                              for chunk in edges.split(2048,dim=1)])
        # MSE(concat(z_u,z_v),concat(z_v,z_u)) equals mean((z_u-z_v)^2).
        def mse_part(embedding,u,v):return (embedding[u]-embedding[v]).square().sum()
        mse=sum(checkpoint(mse_part,z,c[0],c[1]) for c in upper.split(2048,dim=1))/(upper.shape[1]*z.shape[1])
        return dict(upper_edge_logits=logits(upper),lower_edge_logits=logits(upper.flip(0)),edge_mse=mse)

def train(x,ei,args,folder):
    device=torch.device(args.device);x=x.to(device);ei=ei.to(device)
    encoder=models.Encoder(x.shape[1],args.hidden,torch.nn.PReLU(),GCNConv,2).to(device)
    model=models.TrainModel(encoder,args.hidden,1024,.4).to(device)
    adv=ChunkedAdversary(encoder,args.hidden,1024,64,.4).to(device)
    opt=torch.optim.Adam(model.parameters(),lr=.001,weight_decay=1e-5)
    opt_adv=torch.optim.Adam(adv.parameters(),lr=.0005,weight_decay=1e-5)
    ones=torch.ones(ei.shape[1],device=device);history=[];start=time.monotonic()
    for epoch in range(1,args.epochs+1):
        adv.train();adv.zero_grad();model.eval()
        info=adv(x,ei,ones);up,lo,reg=generate_weights(info)
        z1=model(x,ei,torch.cat((up,up)));z2=model(x,ei,torch.cat((lo,lo)))
        objective=model.loss(z1,z2)+info['edge_mse']-.5*reg
        if not torch.isfinite(objective):raise ValueError('Nonfinite adversarial objective')
        (-objective).backward();opt_adv.step()
        adv_value=float(objective.detach());del info,up,lo,reg,z1,z2,objective
        model.train();model.zero_grad();adv.eval()
        info=adv(x,ei,ones);up,lo,_=generate_weights(info)
        z1=model(x,ei,torch.cat((up,up)));z2=model(x,ei,torch.cat((lo,lo)))
        loss=model.loss(z1,z2)
        if not torch.isfinite(loss):raise ValueError('Nonfinite training loss')
        loss.backward();opt.step()
        history.append(dict(epoch=epoch,loss=float(loss.detach()),adversarial_objective=adv_value))
        print('[EDA-GCL] epoch=%d loss=%.5f elapsed=%.1fs'%(epoch,history[-1]['loss'],time.monotonic()-start),flush=True)
        del info,up,lo,z1,z2,loss
    model.eval()
    with torch.no_grad():emb=model(x,ei,ones).cpu()
    if not torch.isfinite(emb).all():raise ValueError('Nonfinite embeddings')
    torch.save(dict(train_model=model.state_dict(),adversarial_model=adv.state_dict()),folder/'model.pt')
    torch.save(emb,folder/'embeddings.pt')
    (folder/'training.json').write_text(json.dumps(history,indent=2),encoding='utf-8')
    return emb,time.monotonic()-start

def evaluate(emb,labels,queries,deleted,ratio):
    endpoints=set(np.asarray(deleted).reshape(-1).tolist());rows=[]
    for q in queries:
        pred=set(search.community_search([int(q)],emb,None,topk_ratio=ratio))-{int(q)}
        truth=set(np.flatnonzero(labels==labels[q]).tolist())-{int(q)}
        if not truth:raise ValueError('Singleton query truth')
        hits=len(pred&truth);target=truth&endpoints
        metrics=dict(precision=hits/len(pred) if pred else 0.,recall=hits/len(truth),
            f1=2*hits/(len(pred)+len(truth)),jaccard=hits/len(pred|truth),
            arr=len(pred&target)/len(target) if target else None)
        rows.append(dict(query=int(q),nodes=sorted(pred),search_size=len(pred|{int(q)}),metrics=metrics))
    summary={k:float(np.mean([r['metrics'][k] for r in rows]))*100 for k in ('precision','recall','f1','jaccard')}
    arr=[r['metrics']['arr'] for r in rows if r['metrics']['arr'] is not None]
    summary.update(arr=float(np.mean(arr))*100 if arr else None,arr_valid_queries=len(arr),
        evaluated_queries=len(rows),avg_size=float(np.mean([r['search_size'] for r in rows])))
    return dict(results=summary,predictions=rows,include_query=False,summary_metric_scale='percent',
        per_query_metric_scale='fraction',search='repository community_search.py cosine Top-k',
        topk_ratio=ratio,topk=int(len(labels)*ratio),arr_scope='deleted full-union endpoints within true community')

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset',choices=['all',*SPECS],default='ACM')
    parser.add_argument('--attack',choices=['all',*ATTACKS],default='random-mixed')
    parser.add_argument('--seed',type=int,default=0)
    parser.add_argument('--device',default='cuda:0')
    parser.add_argument('--epochs',type=int,default=200)
    parser.add_argument('--hidden',type=int,default=256)
    parser.add_argument('--topk-ratio',type=float,default=.2)
    parser.add_argument('--sparsify-topk',type=int,default=50,help='0 disables training graph sparsification')
    parser.add_argument('--check',action='store_true')
    args=parser.parse_args()
    if args.epochs<1 or args.hidden<1 or args.seed<0 or args.sparsify_topk<0 or not 0<args.topk_ratio<=1:
        parser.error('Invalid hyperparameters')
    if not args.check and args.device.startswith('cuda') and not torch.cuda.is_available():
        raise RuntimeError('CUDA unavailable; activate pyt2 or use --device cpu')
    for dataset in (SPECS if args.dataset=='all' else [args.dataset]):
        for attack in (ATTACKS if args.attack=='all' else [args.attack]):
            adj,x,labels,queries,source,prov=load_inputs(dataset,attack)
            ei,details=training_graph(source,dataset,args.sparsify_topk)
            print('[input]',dataset,attack,'nodes',len(labels),'full edges',adj.nnz//2,'training edges',ei.shape[1]//2,flush=True)
            if args.check:continue
            random.seed(args.seed);np.random.seed(args.seed);torch.manual_seed(args.seed)
            if torch.cuda.is_available():torch.cuda.manual_seed_all(args.seed)
            torch.use_deterministic_algorithms(True,warn_only=True)
            torch.backends.cudnn.deterministic=True;torch.backends.cudnn.benchmark=False
            folder=ROOT/'runs'/('edagcl_'+dataset.lower()+'_'+attack+'_'+datetime.now().strftime('%Y%m%d_%H%M%S_%f'))
            folder.mkdir(parents=True,exist_ok=False)
            state=dict(dataset=dataset,attack=attack,config=vars(args),provenance=prov,status='running',training_paths=details,
                training_protocol='native shared encoder and overlapping optimizers, no detach; chunked exact edge MLP/MSE',
                preprocessing='row_sum.clamp(min=1); per-path topk by count, node-ID tie break, then symmetric union',
                evaluation_protocol='fixed queries; native cosine Top-k ratio 0.2 default; exclude query; macro metrics',
                code_sha256={p.name:digest(p) for p in [Path(__file__),BASE/'model.py',BASE/'community_search.py',ROOT/'shared/raw_baseline_protocol.py']})
            statefile=folder/'state.json';statefile.write_text(json.dumps(state,indent=2),encoding='utf-8')
            with (folder/'run.log').open('w',encoding='utf-8') as log,contextlib.redirect_stdout(Tee(sys.stdout,log)):
                print('[run]',folder,flush=True)
                try:
                    emb,seconds=train(x,ei,args,folder);started=time.monotonic()
                    result=evaluate(emb,labels,queries,np.load(source/'edges_deleted.npy'),args.topk_ratio)
                    result['timing']=dict(training_seconds=seconds,evaluation_seconds=time.monotonic()-started)
                    (folder/'communities.json').write_text(json.dumps(result,indent=2,allow_nan=False),encoding='utf-8')
                    m=result['results'];arr='N/A' if m['arr'] is None else '%.2f'%m['arr']
                    print('[EDA-GCL CS] P=%.2f R=%.2f F1=%.2f Jaccard=%.2f size=%.1f ARR_union=%s(valid=%d/%d)'%
                        (m['precision'],m['recall'],m['f1'],m['jaccard'],m['avg_size'],arr,m['arr_valid_queries'],m['evaluated_queries']),flush=True)
                    state['status']='complete'
                except Exception as exc:state.update(status='failed',error=str(exc));raise
                finally:statefile.write_text(json.dumps(state,indent=2),encoding='utf-8')
                print('[done]',folder,flush=True)

if __name__=='__main__':main()
