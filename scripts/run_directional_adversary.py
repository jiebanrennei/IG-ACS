"""Paired learned-vs-random single-view directional adversary experiment.

Only the generator's edge selection differs. Both arms retain the reconstruction
view and fixed fusion, share equal pretrained sources and use random-mixed.
"""
import argparse
import sys
from pathlib import Path
from datetime import datetime

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'scripts'))
from run_general_dual_view import execute,read,write,DATASETS
from train_learned_dual_view import configured_sources


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source-dir',type=Path,required=True)
    p.add_argument('--datasets',nargs='+',choices=DATASETS,default=list(DATASETS))
    p.add_argument('--seed',type=int,choices=[0,1,2],default=0)
    p.add_argument('--steps',type=int,default=200)
    p.add_argument('--node-delete-fraction',type=float,default=.5)
    p.add_argument('--observed-rank-weight',type=float,default=.1)
    p.add_argument('--device',choices=['cpu','cuda'],default='cuda')
    p.add_argument('--candidate-policy',choices=['legacy','visible_sparse','idbr_semantic','idbr_semantic_capped','qidbr','qidbr_balanced'],default='legacy')
    p.add_argument('--smoke',action='store_true')
    a=p.parse_args()
    if a.steps<1 or len(set(a.datasets))!=len(a.datasets):p.error('Positive steps and unique datasets required')
    if not 0<a.node_delete_fraction<1 or not 0<=a.observed_rank_weight<float('inf'):
        p.error('Invalid node deletion cap or observed rank weight')
    source_dir=a.source_dir.resolve()
    for dataset in a.datasets:
        configured_sources(source_dir/(dataset+'_sources.json'),dataset,a.seed,['random-mixed'],a.smoke)
    output=ROOT/'runs'/('directional_adversary_'+datetime.now().strftime('%Y%m%d_%H%M%S_%f'))
    output.mkdir()
    write(output/'plan.json',dict(arguments={**vars(a),'source_dir':str(source_dir)},
        effective_steps=2 if a.smoke else a.steps,
        intervention='shared directional head; learned vs random priorities; same edge budget and node caps; fixed fusion',
        note='Actual deletion counts may differ when greedy selection underfills the cap. Inspect budget audit.'))
    result=dict(complete=False,smoke=a.smoke,datasets={});write(output/'results.json',result)
    for dataset in a.datasets:
        arms={}
        for policy in ('learned','random'):
            command=['scripts/train_learned_dual_view.py','--dataset',dataset,
                '--source-map',str(source_dir/(dataset+'_sources.json')),'--attack','random-mixed',
                '--seed',str(a.seed),'--steps',str(2 if a.smoke else a.steps),'--device',a.device,
                '--edge-head','directional','--attack-policy',policy,'--fusion','fixed',
                '--candidate-policy',a.candidate_policy,
                '--node-delete-fraction',str(a.node_delete_fraction),
                '--observed-rank-weight',str(a.observed_rank_weight)]
            if a.smoke:command.append('--smoke')
            run=execute(command,output/(dataset+'_'+policy+'.log'))
            aggregate=read(run/'aggregate.json');done=read(run/'random-mixed/complete.json')
            if not aggregate['complete'] or not done['strict_roundtrip']:raise RuntimeError('Incomplete arm')
            arms[policy]=dict(run=str(run),metrics=aggregate['conditions']['random-mixed'])
        manifests=[read(Path(arms[k]['run'])/'random-mixed/manifest.json') for k in ('learned','random')]
        for key in ('backbone_sha256','static_sha256','targets_sha256','proposal_sha256','idbr_prototype_sha256',
                    'train_queries','validation_queries','eval_queries','architecture','provenance'):
            if manifests[0][key]!=manifests[1][key]:raise RuntimeError('Unpaired inputs: '+key)
        schedules=[read(Path(arms[k]['run'])/'random-mixed/training.json')[1:] for k in ('learned','random')]
        if [r['query'] for r in schedules[0]]!=[r['query'] for r in schedules[1]]:
            raise RuntimeError('Unpaired query schedule')
        counts_match=all(l['deleted_edges']==r['deleted_edges'] for l,r in zip(*schedules))
        result['datasets'][dataset]=dict(arms=arms,delta={m:
            arms['learned']['metrics'][m]-arms['random']['metrics'][m] for m in ('F1','AP')},
            actual_deletion_counts_matched=counts_match,
            budget_shortfall_steps={policy:sum(any(v['after_generator_update'].get('budget_shortfall',0)>0
                for v in row['attack_view']) for row in schedule)
                for policy,schedule in zip(('learned','random'),schedules)})
        write(output/'results.json',result)
    result.update(complete=True,all_datasets=set(a.datasets)==set(DATASETS),
        macro_delta={m:sum(v['delta'][m] for v in result['datasets'].values())/len(result['datasets'])
                     for m in ('F1','AP')},
        interpretation='functional checks only' if a.smoke else 'development evidence; inspect per-dataset deltas')
    write(output/'results.json',result);print('[done]',output,flush=True)


if __name__=='__main__':main()
