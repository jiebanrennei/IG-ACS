"""Post-hoc equal-fusion intervention on selected checkpoints; no fitting.
Labels are used only for diagnostic evaluation, never checkpoint selection.
"""
import argparse
import json
import sys
from datetime import datetime
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import numpy as np
import scipy.sparse as sp
import torch
from torch.nn import functional as F
from sklearn.metrics import average_precision_score
from experiment_runtime import configure_runtime,write_json
from shared.raw_baseline_protocol import load_inputs,SPECS,digest
from joint_relation_training import JointRelationModel,ranking_loss
from learned_dual_view import LearnedDualView,pair_codes
from utils import _sparsify_topk,_binarize_symmetric,_sparse_to_edge_index
from train_joint_relations import evaluate
from diagnose_learned_dual_view import ScoreCache

def read(path):return json.loads(Path(path).read_text(encoding='utf-8'))

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--runs',nargs='+',type=Path,required=True)
    args=p.parse_args();configure_runtime(0);torch.use_deterministic_algorithms(True)
    device=torch.device('cuda')
    output=ROOT/'records'/('fusion_intervention_'+datetime.now().strftime('%Y%m%d_%H%M%S'));output.mkdir()
    print('[output]',output,flush=True);results=[]
    for run in args.runs:
        aggregate=read(run/'aggregate.json')
        for condition,metrics in aggregate['conditions'].items():
            folder=run/condition;manifest=read(folder/'manifest.json');done=read(folder/'complete.json')
            if digest(folder/'best.pt')!=done['best_sha256']:raise ValueError('Checkpoint checksum')
            ck=torch.load(folder/'best.pt',map_location=device);a=ck['arguments'];dataset=a['dataset']
            if a.get('search_mode','embedding')=='prototype':
                raise ValueError('Cosine relation-fusion intervention is not defined for prototype matching')
            dest=output/(dataset+'_'+condition);dest.mkdir()
            backbone=JointRelationModel(**ck['architecture'],mode='equal').to(device)
            model=LearnedDualView(backbone,ck['static_logits'].to(device),ck['floor'],a['delete_fraction'],
                a['add_fraction'],a['edge_head'],a['attack_policy'],a['repair_policy'],a['seed'],a['fusion'],
                a.get('candidate_policy','legacy'),a.get('candidate_topk',5),
                candidate_rank=a.get('candidate_rank','ordinal')).to(device)
            model.load_state_dict(ck['state_dict'],strict=True)
            model.restore_reconstruction_state(ck.get('reconstruction_state'));model.eval()
            full,x,labels,queries,observed,provenance=load_inputs(dataset,condition)
            if provenance!=manifest['provenance'] or queries.tolist()!=manifest['eval_queries']:raise ValueError('Input mismatch')
            upper=[];codes=[];topk=int(read(ROOT/'configs'/(dataset.lower()+'_raw_mixed.json'))['train']['sparsify_topk'])
            for name in SPECS[dataset][1]:
                raw=sp.load_npz(observed/(name+'.npz')).tocsr();ei=_sparse_to_edge_index(raw)
                codes.append(pair_codes(ei[:,ei[0]!=ei[1]],len(x)))
                sparse=_sparsify_topk(raw,topk) if raw.nnz/len(x)>topk else _binarize_symmetric(raw)
                ei=_sparse_to_edge_index(sparse);upper.append(ei[:,ei[0]<ei[1]].to(device))
            x=x.to(device);pool=np.load(folder/'proposal_codes.npy',allow_pickle=False)
            stored=np.load(folder/'scores.npz',allow_pickle=False)
            cache={};rows=[];validation=[];target_audit={}
            source=read(Path(a['source_map']))[condition]
            targets=read(Path(source['source'])/source['targets'])
            if digest(Path(source['source'])/source['targets'])!=manifest['targets_sha256']:raise ValueError('Target mismatch')
            # Label purity is a post-hoc proxy audit; no training decisions use it.
            for split in ('train_queries','validation_queries'):
                target_audit[split]=dict(positive_same_label=float(np.mean([
                    np.mean(labels[targets[str(q)]['positive']]==labels[q]) for q in manifest[split]])),
                    negative_same_label=float(np.mean([np.mean(labels[targets[str(q)]['negative']]==labels[q])
                    for q in manifest[split]])))
            with torch.no_grad():
                for q in manifest['validation_queries']+queries.tolist():
                    inputs=model.repair_inputs(x,upper,codes,pool,
                        [np.empty(0,dtype=np.int64) for _ in upper],q=int(q))
                    edges,weights,_=model.repair_graph(x,q,inputs)
                    learned,zs,alpha=model.encode(x,edges,weights,q,return_weights=True)
                    raw=torch.stack([F.normalize(z,dim=-1)@F.normalize(z,dim=-1)[q] for z in zs])
                    bg=torch.cat([raw[:,:q],raw[:,q+1:]],1)
                    branch=(raw-bg.mean(1,keepdim=True))/bg.std(1,unbiased=False,keepdim=True).clamp_min(model.backbone.score_floor)
                    equal=branch.mean(0)
                    if q in manifest['validation_queries']:
                        target=targets[str(q)]
                        validation.append(dict(query=q,adaptive=float(ranking_loss(learned,target)),
                            equal=float(ranking_loss(equal,target)),branches=[float(ranking_loss(s,target)) for s in branch],
                            weights=alpha.cpu().tolist()))
                    else:
                        index=int(np.flatnonzero(stored['queries']==q)[0])
                        np.testing.assert_allclose(learned.cpu().numpy(),stored['scores'][index],atol=2e-5,rtol=2e-5)
                        cache[q]=equal.cpu();mask=np.arange(len(x))!=q;truth=labels[mask]==labels[q]
                        rows.append(dict(query=q,weights=alpha.cpu().tolist(),
                            branch_AP=[100*average_precision_score(truth,s.cpu().numpy()[mask]) for s in branch]))
                        if len(rows)%25==0:print('[intervention]',dataset,len(rows),'/150',flush=True)
            deleted=set(np.load(observed/'edges_deleted.npy',allow_pickle=False).reshape(-1).tolist())
            evaluator=ScoreCache(cache,x.new_full((len(upper),),1/len(upper)));evaluator.mode='same_checkpoint_equal_fusion'
            evaluate(evaluator,x,None,queries,full,labels,deleted,dest)
            primary=next(v for v in read(dest/'summary.json')['results'] if v['w']==.3)
            history=read(folder/'training.json');w=np.array([r['weights'] for r in rows])
            result=dict(dataset=dataset,source=str(run),checkpoint_sha256=digest(folder/'best.pt'),
                selected_step=ck['step'],adaptive={k:metrics[k] for k in ('F1','AP')},
                same_checkpoint_equal={k:primary[k] for k in ('F1','AP')},
                mean_weights=w.mean(0).tolist(),query_weight_std=w.std(0).tolist(),
                branch_AP=np.mean([r['branch_AP'] for r in rows],0).tolist(),
                validation=dict(adaptive=float(np.mean([r['adaptive'] for r in validation])),
                    equal=float(np.mean([r['equal'] for r in validation])),
                    branches=np.mean([r['branches'] for r in validation],0).tolist(),
                    initial=history[0]['validation'],final=history[-1]['validation']),
                target_audit=target_audit,stored_score_parity=True)
            write_json(dest/'query_diagnostics.json',dict(validation=validation,evaluation=rows))
            results.append(result);write_json(output/'results.json',results)
            print('[result]',json.dumps(result),flush=True)
            del model,backbone,x,inputs,cache,zs,branch,raw;torch.cuda.empty_cache()
    print('[done]',output,flush=True)

if __name__=='__main__':main()
