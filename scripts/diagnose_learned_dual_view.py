"""Fixed selected-checkpoint diagnostic; no fitting or checkpoint selection."""
import sys,json,time,csv,argparse
from pathlib import Path
from datetime import datetime
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import numpy as np
import scipy.sparse as sp
import torch
from sklearn.metrics import average_precision_score
from experiment_runtime import configure_runtime,write_json
from shared.raw_baseline_protocol import load_inputs,SPECS,digest
from joint_relation_training import JointRelationModel
from learned_dual_view import LearnedDualView,pair_codes
from train_joint_relations import evaluate
from utils import _sparsify_topk,_binarize_symmetric,_sparse_to_edge_index

class ScoreCache(torch.nn.Module):
    def __init__(self,cache,weights,search_mode='embedding',distributions=None):
        super().__init__();self.cache=cache;self.weights=weights;self.mode='selected_backbone_observed'
        self.search_mode=search_mode;self.distributions=distributions
    def forward(self,x,edges,q):
        weights=self.weights[int(q)] if isinstance(self.weights,dict) else self.weights
        if self.search_mode=='prototype':self.last_query_distribution=self.distributions[int(q)]
        return self.cache[int(q)],weights,[]

def read(p):return json.loads(p.read_text(encoding='utf-8'))

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run',type=Path,default=ROOT/'runs/learned_dual_view_20261207_141716_381930')
    parser.add_argument('--device',choices=['cpu','cuda'],default='cuda')
    options=parser.parse_args()
    configure_runtime(0);torch.use_deterministic_algorithms(True);device=torch.device(options.device)
    source=options.run
    out=ROOT/'records'/('dual_view_diagnostic_'+datetime.now().strftime('%Y%m%d_%H%M%S'));out.mkdir()
    print('[output]',out,flush=True);aggregate={}
    for attack,prior in read(source/'aggregate.json')['conditions'].items():
        dest=out/attack;dest.mkdir();run=source/attack;manifest=read(run/'manifest.json')
        if digest(run/'best.pt')!=read(run/'complete.json')['best_sha256']:raise ValueError('Checkpoint changed')
        ck=torch.load(run/'best.pt',map_location=device);args=ck['arguments']
        backbone=JointRelationModel(**ck['architecture'],mode='equal').to(device)
        model=LearnedDualView(backbone,ck['static_logits'].to(device),ck['floor'],args['delete_fraction'],args['add_fraction'],
            args.get('edge_head','legacy'),args.get('attack_policy','learned'),args.get('repair_policy','learned'),args['seed'],
            args.get('fusion','fixed'),args.get('candidate_policy','legacy'),args.get('candidate_topk',5),
            candidate_rank=args.get('candidate_rank','ordinal'),search_mode=args.get('search_mode','embedding')).to(device)
        model.prepare_intent_search_checkpoint(ck['state_dict'])
        model.load_state_dict(ck['state_dict'],strict=True)
        model.restore_reconstruction_state(ck.get('reconstruction_state'));model.eval()
        dataset=args.get('dataset','DBLP')
        full,x,labels,canonical,observed,prov=load_inputs(dataset,attack)
        queries=np.asarray(manifest['eval_queries'],dtype=np.int64)
        if prov!=manifest['provenance'] or not set(queries).issubset(set(canonical)):raise ValueError('Input changed')
        upper=[];full_codes=[]
        k=int(read(ROOT/'configs'/(dataset.lower()+'_raw_mixed.json'))['train']['sparsify_topk'])
        for name in SPECS[dataset][1]:
            raw=sp.load_npz(observed/(name+'.npz')).tocsr();ei=_sparse_to_edge_index(raw)
            full_codes.append(pair_codes(ei[:,ei[0]!=ei[1]],len(x)))
            sparse=_sparsify_topk(raw,k) if raw.nnz/len(x)>k else _binarize_symmetric(raw)
            ei=_sparse_to_edge_index(sparse);upper.append(ei[:,ei[0]<ei[1]].to(device))
        proposals=np.load(run/'proposal_codes.npy',allow_pickle=False);x=x.to(device)
        stored=np.load(run/'scores.npz',allow_pickle=False);cache={};fusion_cache={};rows=[];query_weights=[[] for _ in upper];query_distributions={}
        with torch.no_grad():
            for index,q in enumerate(queries):
                inputs=model.repair_inputs(x,upper,full_codes,proposals,
                    [np.empty(0,dtype=np.int64) for _ in upper],q=int(q))
                q=int(q);score,_,alpha=model.encode(x,upper,[x.new_ones(e.shape[1]) for e in upper],q,return_weights=True)
                cache[q]=score.cpu()
                if model.search_mode=='prototype':query_distributions[q]=model.last_query_distribution
                fusion_cache[q]=alpha.cpu()
                repaired,weights,_=model.repair_graph(x,q,inputs)
                reconstructed=model.encode(x,repaired,weights,q)[0].cpu().numpy()
                old_index=int(np.flatnonzero(stored['queries']==q)[0])
                np.testing.assert_allclose(reconstructed,stored['scores'][old_index],atol=2e-5,rtol=2e-5)
                uniform=[];stats=[]
                for r,(w,item) in enumerate(zip(weights,inputs)):
                    n=item['base'].shape[1];added=w[n:];uniform.append(torch.cat([w[:n],torch.ones_like(added)*added.mean()]))
                    query_weights[r].append(added.cpu().numpy())
                    if not len(added):
                        stats.append(dict(mean=0.,std=0.,cv=0.,minimum=0.,maximum=0.));continue
                    stats.append(dict(mean=float(added.mean()),std=float(added.std(unbiased=False)),
                        cv=float(added.std(unbiased=False)/added.mean().clamp_min(1e-12)),
                        minimum=float(added.min()),maximum=float(added.max())))
                flat=model.encode(x,repaired,uniform,q)[0].cpu().numpy()
                ids=np.arange(len(x))!=q;truth=labels[ids]==labels[q]
                rows.append(dict(query=q,observed_AP=100*average_precision_score(truth,score.cpu().numpy()[ids]),
                    reconstructed_AP=100*average_precision_score(truth,reconstructed[ids]),
                    uniform_mass_AP=100*average_precision_score(truth,flat[ids]),
                    uniform_score_mae=float(np.abs(flat-reconstructed).mean()),weights=stats))
                if (index+1)%10==0:print('[diagnose %s] %d/%d'%(attack,index+1,len(queries)),flush=True)
        write_json(dest/'per_query_diagnostics.json',rows)
        query_variation=[]
        for weights in query_weights:
            if model.candidate_policy in ('qidbr','qidbr_balanced'):
                query_variation.append(dict(unavailable='Query-dependent candidate identities are not aligned across queries'))
                continue
            a=np.stack(weights)
            if a.shape[1]==0:
                query_variation.append(dict(mean_candidate_query_std=0.,mean_edge_weight=0.,relative_query_std=0.));continue
            query_variation.append(dict(mean_candidate_query_std=float(a.std(0).mean()),
                mean_edge_weight=float(a.mean()),relative_query_std=float(a.std(0).mean()/max(1e-12,a.mean()))))
        deleted=set(np.load(observed/'edges_deleted.npy',allow_pickle=False).reshape(-1).tolist())
        evaluate(ScoreCache(cache,fusion_cache,model.search_mode,query_distributions),x,None,queries,full,labels,deleted,dest)
        primary=next(v for v in read(dest/'summary.json')['results'] if v['w']==.3)
        result=dict(selected_step=ck['step'],checkpoint_sha256=digest(run/'best.pt'),
            baseline=prior.get('baseline',prior.get('static1000')),baseline_label=prior.get('baseline_label','static1000'),
            dataset=dataset,smoke=manifest.get('smoke',False),evaluated_queries=len(queries),
            selected_observed={k:primary[k] for k in ['F1','AP']},
            selected_reconstructed={k:prior[k] for k in ['F1','AP']},
            uniform_mass_AP=float(np.mean([r['uniform_mass_AP'] for r in rows])),
            weight_cv=[float(np.mean([r['weights'][i]['cv'] for r in rows])) for i in range(len(upper))],
            query_variation=query_variation,stored_score_parity=True)
        aggregate[attack]=result;write_json(out/'diagnosis.json',aggregate)
        print('[result]',attack,json.dumps(result),flush=True)
        del model,backbone,x,inputs,cache
        torch.cuda.empty_cache()
    print('[done]',out,flush=True)

if __name__=='__main__':main()
