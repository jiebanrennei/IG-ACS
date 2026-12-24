"""Frozen original-intent backbone; equal/static/query evidence fusion trial."""
import argparse,json,sys,copy,time
from pathlib import Path
from datetime import datetime
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import numpy as np
import scipy.sparse as sp
import torch
from experiment_runtime import configure_runtime,write_json
from shared.raw_baseline_protocol import load_inputs,SPECS,digest
from utils import _sparsify_topk,_binarize_symmetric,_sparse_to_edge_index
from joint_relation_training import JointRelationModel,ranking_loss
from query_evidence_fusion import EvidenceFusion,extract_evidence,CachedFusion
from train_joint_relations import evaluate
from evaluation_runtime import resolve_device

SOURCES={
 'clean':'joint_relation_dblp_20261206_091014_438434',
 'random-mixed':'joint_relation_dblp_20261206_092654_108555',
 'degree-mixed':'joint_relation_dblp_20261206_105139_657167',
 'metapath-dice':'joint_relation_dblp_20261206_110643_551718'}
SEED_SOURCES={0:SOURCES,
    1:{'clean':'joint_relation_dblp_20261206_094147_454024',
       'random-mixed':'joint_relation_dblp_20261206_094147_454024',
       'degree-mixed':'joint_relation_dblp_20261206_161320_312059',
       'metapath-dice':'joint_relation_dblp_20261206_162515_775714'},
    2:{'clean':'joint_relation_dblp_20261206_101621_178847',
       'random-mixed':'joint_relation_dblp_20261206_101621_178847',
       'degree-mixed':'joint_relation_dblp_20261206_161923_592621',
       'metapath-dice':'joint_relation_dblp_20261206_163007_503137'}}

def read(p):return json.loads(p.read_text(encoding='utf-8'))

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--attack',choices=['all','both',*SOURCES],default='all')
    parser.add_argument('--seed',type=int,choices=list(SEED_SOURCES),default=0)
    parser.add_argument('--check-only',action='store_true',help='verify source checkpoints without training')
    parser.add_argument('--epochs',type=int,default=200,help='head optimizer updates')
    parser.add_argument('--max-queries',type=int,default=0)
    parser.add_argument('--device',default='cuda',choices=['cuda','cpu'])
    parser.add_argument('--learning-rate',type=float,default=.001)
    parser.add_argument('--floor',type=float,default=.2,help='uniform mixture mass')
    parser.add_argument('--kl',type=float,default=.02,help='early uniform regularization')
    parser.add_argument('--timeout-minutes',type=float,default=30)
    args=parser.parse_args()
    if args.epochs<1 or args.max_queries<0 or not 0<=args.floor<1 or args.learning_rate<=0 or args.kl<0 or args.timeout_minutes<=0:
        parser.error('Invalid experiment settings')
    attacks=list(SOURCES) if args.attack=='all' else (['clean','random-mixed'] if args.attack=='both' else [args.attack])
    sources=SEED_SOURCES[args.seed]
    missing=[a for a in attacks if a not in sources]
    if missing:parser.error('No registered original-intent checkpoint for seed %d: %s.'%(args.seed,missing))
    for attack in attacks:
        source_run=ROOT/'runs'/sources[attack]/attack
        manifest=read(source_run/'manifest.json');done=read(source_run/'intent/complete.json')
        assert manifest['arguments']['seed']==args.seed and manifest['arguments']['dataset']=='DBLP'
        assert done['evaluated_queries']==150 and done['strict_roundtrip']
        assert digest(source_run/'intent/model.pt')==done['checkpoint_sha256']
        for name in ('targets_intent.json','intent/scores.npz'):
            if not (source_run/name).is_file():raise FileNotFoundError(source_run/name)
        print('[source] seed=%d %s %s'%(args.seed,attack,source_run),flush=True)
    if args.check_only:return
    configure_runtime(args.seed);torch.use_deterministic_algorithms(True)
    device=resolve_device(args.device);start=time.monotonic()
    def deadline():
        if time.monotonic()-start>args.timeout_minutes*60:raise TimeoutError('Experiment hard timeout')
    folder=ROOT/'runs'/('evidence_fusion_dblp_'+datetime.now().strftime('%Y%m%d_%H%M%S_%f'));folder.mkdir()
    print('[output]',folder,flush=True)
    write_json(folder/'plan.json',dict(arguments=vars(args),sources={a:sources[a] for a in attacks},
        primary='mean over requested conditions F1 at w=.3; AP secondary; no per-condition model selection',
        protocol='frozen original intent checkpoint; fixed pseudo targets; equal/static/query',
        code_sha256={f:digest(ROOT/f) for f in ['query_evidence_fusion.py','scripts/train_evidence_fusion.py',
            'scripts/train_joint_relations.py','joint_relation_training.py','hii_gnn.py','eval.py']}))
    overall={}
    for attack in attacks:
        deadline();source_run=ROOT/'runs'/sources[attack]/attack;manifest=read(source_run/'manifest.json')
        assert manifest['arguments']['seed']==args.seed
        checkpoint=source_run/'intent/model.pt';done=read(source_run/'intent/complete.json')
        assert digest(checkpoint)==done['checkpoint_sha256']
        saved=torch.load(checkpoint,map_location=device)
        assert saved['mode']=='equal' and saved['sampler']=='intent'
        full,x,labels,queries,source,prov=load_inputs('DBLP',attack)
        assert prov==manifest['provenance']
        target=read(source_run/'targets_intent.json')
        train=manifest['train_queries'];valid=manifest['validation_queries']
        assert not (set(train)|set(valid))&set(queries.tolist()) and not set(train)&set(valid)
        eval_ids=queries[:args.max_queries] if args.max_queries else queries
        cfg=read(ROOT/'configs/dblp_raw_mixed.json')['train'];edges=[]
        for name in SPECS['DBLP'][1]:
            raw=sp.load_npz(source/(name+'.npz')).tocsr();k=int(cfg['sparsify_topk'])
            m=_sparsify_topk(raw,k) if raw.nnz/len(x)>k else _binarize_symmetric(raw)
            ei=_sparse_to_edge_index(m);up=ei[:,ei[0]<ei[1]]
            edges.append(torch.cat([up,up.flip(0)],1).to(device))
        model=JointRelationModel(**saved['architecture'],mode='equal').to(device)
        model.load_state_dict(saved['state_dict'],strict=True);model.eval()
        for parameter in model.parameters():parameter.requires_grad_(False)
        x=x.to(device);cache={};ids=train+valid+eval_ids.tolist()
        for i,q in enumerate(ids):
            deadline();cache[int(q)]=extract_evidence(model,x,edges,int(q))
            if (i+1)%20==0 or i+1==len(ids):print('[cache %s] %d/%d'%(attack,i+1,len(ids)),flush=True)
        # Verify the control reproduces all stored original-intent query scores.
        old=np.load(source_run/'intent/scores.npz',allow_pickle=False)
        for q in eval_ids:
            i=int(np.flatnonzero(old['queries']==q)[0])
            np.testing.assert_allclose(cache[int(q)]['scores'].mean(0).numpy(),old['scores'][i],rtol=2e-5,atol=2e-5)
        out=folder/attack;out.mkdir();torch.save(cache,out/'frozen_cache.pt')
        write_json(out/'manifest.json',dict(source_run=str(source_run),checkpoint_sha256=digest(checkpoint),
            target_sha256=digest(source_run/'targets_intent.json'),provenance=prov,
            train_queries=train,validation_queries=valid,eval_queries=eval_ids.tolist(),
            architecture=saved['architecture'],control_score_match=True,backbone_frozen=True))
        del model,saved
        if device.type=='cuda':torch.cuda.empty_cache()
        overall[attack]={}
        arch=manifest['architecture']
        for mode in ['equal','static','query']:
            deadline();dest=out/mode;dest.mkdir();head=None;history=[];selected=0
            if mode!='equal':
                torch.manual_seed(args.seed)
                head=EvidenceFusion(arch['relations'],arch['features'],arch['hidden'],arch['intent_dim'],mode,args.floor).to(device)
                optimizer=torch.optim.Adam(head.parameters(),lr=args.learning_rate,weight_decay=1e-4)
                wrapped=CachedFusion(cache,head,mode,device)
                def validation():
                    head.eval()
                    with torch.no_grad():return float(np.mean([float(ranking_loss(wrapped(None,None,q)[0],target[str(q)])) for q in valid]))
                best=validation();state=copy.deepcopy(head.state_dict())
                history.append(dict(step=0,validation=best))
                schedule=np.concatenate([np.random.RandomState(args.seed+j).permutation(train)
                    for j in range((args.epochs+len(train)-1)//len(train))])[:args.epochs]
                for step,q in enumerate(schedule,1):
                    deadline();head.train();optimizer.zero_grad()
                    scores,weights,_=wrapped(None,None,int(q))
                    rank=ranking_loss(scores,target[str(q)])
                    penalty=(weights*(weights*len(weights)).log()).sum()
                    strength=args.kl*max(0,1-step/max(1,args.epochs//2))
                    loss=rank+strength*penalty
                    if not torch.isfinite(loss):raise RuntimeError('Nonfinite head loss')
                    loss.backward();torch.nn.utils.clip_grad_norm_(head.parameters(),5.);optimizer.step()
                    row=dict(step=step,rank=float(rank.detach()),loss=float(loss.detach()),weights=weights.detach().cpu().tolist())
                    if step==1 or step%10==0 or step==args.epochs:
                        val=validation();row['validation']=val
                        if val<best:best=val;state=copy.deepcopy(head.state_dict());selected=step
                    history.append(row)
                torch.save(dict(state_dict=head.state_dict(),step=args.epochs),dest/'head_final.pt')
                head.load_state_dict(state);head.eval()
                torch.save(dict(state_dict=state,mode=mode,step=selected,validation=best,
                    floor=args.floor,architecture=arch),dest/'head.pt')
                clone=EvidenceFusion(arch['relations'],arch['features'],arch['hidden'],arch['intent_dim'],mode,args.floor).to(device)
                clone.load_state_dict(torch.load(dest/'head.pt',map_location=device)['state_dict'],strict=True)
                with torch.no_grad():torch.testing.assert_close(CachedFusion(cache,clone,mode,device)(None,None,valid[0])[0],wrapped(None,None,valid[0])[0],rtol=0,atol=0)
                print('[head %s/%s] selected=%d val=%.5f'%(attack,mode,selected,best),flush=True)
            write_json(dest/'training.json',history)
            wrapper=CachedFusion(cache,head,mode,device);deleted=set(np.load(source/'edges_deleted.npy').reshape(-1).tolist())
            evaluate(wrapper,x,edges,eval_ids,full,labels,deleted,dest)
            summary=read(dest/'summary.json');r=next(r for r in summary['results'] if r['w']==.3)
            weights=np.asarray(summary['weights'])
            overall[attack][mode]=dict(F1=r['F1'],AP=r['AP'],selected_step=selected,
                mean_weights=weights.mean(0).tolist(),std_weights=weights.std(0).tolist())
            write_json(dest/'complete.json',dict(backbone_frozen=True,control_score_match=True,
                evaluated_queries=len(eval_ids),selected_step=selected,strict_roundtrip=mode!='equal'))
            write_json(folder/'aggregate.json',dict(conditions=overall))
        del cache,x,edges
    means={mode:{metric:float(np.mean([result[mode][metric] for result in overall.values()]))
                 for metric in ['F1','AP']} for mode in ['equal','static','query']}
    write_json(folder/'aggregate.json',dict(conditions=overall,means=means,complete=True))
    print('[aggregate]',json.dumps(means),flush=True);print('[done]',folder,flush=True)

if __name__=='__main__':main()
