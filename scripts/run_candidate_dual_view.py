"""Paired candidate-policy experiment reusing explicit equal pretrained sources.

Both arms keep learned adversarial/reconstruction views and fixed fusion.
Only random-mixed is used; no dataset-specific parameters or automatic tuning.
"""
import argparse
import sys
from pathlib import Path
from datetime import datetime

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'scripts'))
from run_general_dual_view import execute, read, write, DATASETS
from train_learned_dual_view import configured_sources


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source-dir', type=Path, required=True, help='Directory containing DATASET_sources.json')
    p.add_argument('--datasets', nargs='+', choices=DATASETS, default=list(DATASETS))
    p.add_argument('--seed', type=int, choices=[0, 1, 2], default=0)
    p.add_argument('--steps', type=int, default=200)
    p.add_argument('--device', choices=['cpu', 'cuda'], default='cuda')
    p.add_argument('--smoke', action='store_true')
    args = p.parse_args()
    if args.steps < 1 or len(set(args.datasets)) != len(args.datasets):
        p.error('Positive steps and unique datasets required')
    source_dir = args.source_dir.resolve()
    # Check every requested source before starting any training.
    for dataset in args.datasets:
        configured_sources(source_dir/(dataset+'_sources.json'),dataset,args.seed,['random-mixed'],args.smoke)
    output = ROOT/'runs'/('candidate_dual_view_'+datetime.now().strftime('%Y%m%d_%H%M%S_%f'))
    output.mkdir()
    write(output/'plan.json',dict(arguments={**vars(args),'source_dir':str(source_dir)},
        effective_steps=2 if args.smoke else args.steps,
        intervention='legacy, visible_sparse, IDBR semantic, endpoint-capped IDBR and query-conditioned Q-IDBR candidates; fixed fusion; shared source and training settings',
        selection='validation pseudo ranking only; no evaluator-based selection'))
    results = dict(complete=False,smoke=args.smoke,datasets={})
    write(output/'results.json',results)
    for dataset in args.datasets:
        arms = {}
        for policy in ('legacy','visible_sparse','idbr_semantic','idbr_semantic_capped','qidbr','qidbr_balanced'):
            command=['scripts/train_learned_dual_view.py','--dataset',dataset,
                '--source-map',str(source_dir/(dataset+'_sources.json')),'--attack','random-mixed',
                '--seed',str(args.seed),'--steps',str(2 if args.smoke else args.steps),
                '--device',args.device,'--fusion','fixed','--candidate-policy',policy]
            if args.smoke:
                command.append('--smoke')
            run=execute(command,output/(dataset+'_'+policy+'.log'))
            aggregate=read(run/'aggregate.json')
            done=read(run/'random-mixed/complete.json')
            if not aggregate['complete'] or not done['strict_roundtrip']:
                raise RuntimeError('Incomplete candidate arm')
            arms[policy]=dict(run=str(run),metrics=aggregate['conditions']['random-mixed'])
        policies=('legacy','visible_sparse','idbr_semantic','idbr_semantic_capped','qidbr','qidbr_balanced')
        manifests={policy:read(Path(arms[policy]['run'])/'random-mixed/manifest.json') for policy in policies}
        a=manifests['legacy']
        for policy in policies[1:]:
            b=manifests[policy]
            for key in ('backbone_sha256','static_sha256','targets_sha256','proposal_sha256',
                        'train_queries','validation_queries','eval_queries','architecture','provenance'):
                if a[key]!=b[key]:
                    raise RuntimeError('Unpaired inputs for '+policy+': '+key)
        schedules={policy:read(Path(arms[policy]['run'])/'random-mixed/training.json')[1:] for policy in policies}
        for policy in policies[1:]:
            a_schedule,b_schedule=schedules['legacy'],schedules[policy]
            if [r['query'] for r in a_schedule]!=[r['query'] for r in b_schedule]:
                raise RuntimeError('Unpaired query schedule: '+policy)
        # Masks may differ because learned policies co-adapt to representations.
        results['datasets'][dataset]=dict(arms=arms,delta={policy:{k:
            arms[policy]['metrics'][k]-arms['legacy']['metrics'][k] for k in ('F1','AP')}
            for policy in policies[1:]})
        write(output/'results.json',results)
    results.update(complete=True,all_datasets=set(args.datasets)==set(DATASETS),
        macro_delta={policy:{k:sum(r['delta'][policy][k] for r in results['datasets'].values())/len(results['datasets']) for k in ('F1','AP')} for policy in ('visible_sparse','idbr_semantic','idbr_semantic_capped','qidbr','qidbr_balanced')},
        interpretation='functional checks only' if args.smoke else 'development evidence; inspect individual datasets and costs')
    write(output/'results.json',results)
    print('[done]',output,flush=True)


if __name__=='__main__':
    main()
