"""Paired fixed/adaptive fusion experiment with one protocol across datasets.

Uses the existing dataset-independent attribute/structure pseudo-pair teacher
(legacy sampler in train_joint_relations), not dataset-specific PathSim cutoffs.
Each dataset is separately pretrained once; both arms reuse exactly that source.
"""
import argparse
import json
import subprocess
import sys
from datetime import datetime
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
DATASETS=('ACM','DBLP','IMDB')
CONDITIONS=('clean','random-mixed','degree-mixed','metapath-dice')


def read(path):return json.loads(path.read_text(encoding='utf-8'))


def write(path,value):
    path.write_text(json.dumps(value,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')


def execute(arguments,log):
    command=[sys.executable,*arguments]
    print('[command]',subprocess.list2cmdline(command),flush=True)
    output=None
    with log.open('w',encoding='utf-8') as stream:
        process=subprocess.Popen(command,cwd=ROOT,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,
                                 text=True,encoding='utf-8',errors='replace')
        try:
            for line in process.stdout:
                stream.write(line);stream.flush();print(line,end='',flush=True)
                if line.startswith('[done] '):output=Path(line.strip()[7:])
            code=process.wait()
        except BaseException:
            process.terminate();process.wait();raise
    if code or output is None:raise RuntimeError('Stage failed; inspect '+str(log))
    if not output.is_dir():raise RuntimeError('Missing output '+str(output))
    return output


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--datasets',nargs='+',choices=DATASETS,default=list(DATASETS))
    p.add_argument('--conditions',nargs='+',choices=CONDITIONS,default=['random-mixed'],
                   help='default: random-mixed (both edge deletion and insertion); specify other conditions for broader evaluation')
    p.add_argument('--seed',type=int,choices=[0,1,2],default=0)
    p.add_argument('--pretrain-steps',type=int,default=200)
    p.add_argument('--steps',type=int,default=200)
    p.add_argument('--device',choices=['cpu','cuda'],default='cuda')
    p.add_argument('--smoke',action='store_true')
    args=p.parse_args()
    if min(args.steps,args.pretrain_steps)<1:p.error('Steps must be positive')
    if len(set(args.datasets))!=len(args.datasets) or len(set(args.conditions))!=len(args.conditions):
        p.error('Duplicate datasets/conditions')
    out=ROOT/'runs'/('general_dual_view_'+datetime.now().strftime('%Y%m%d_%H%M%S_%f'));out.mkdir()
    write(out/'plan.json',dict(arguments=vars(args),
        protocol='paired fixed/adaptive fusion; legacy edge heads; shared attribute/structure pseudo teacher; equal initialization',
        selection='validation pseudo rank only; no evaluation-based selection or dataset-specific overrides',
        smoke_effective_steps=dict(pretrain=1,dual=2) if args.smoke else None))
    results={}
    for dataset in args.datasets:
        sources={}
        for condition in args.conditions:
            command=['scripts/train_joint_relations.py','--dataset',dataset,'--attack',condition,
                '--mode','equal','--sampler','legacy','--seed',str(args.seed),'--device',args.device,
                '--epochs',str(1 if args.smoke else args.pretrain_steps)]
            if args.smoke:command+=['--train-queries','4','--validation-queries','2','--max-queries','2']
            source=execute(command,out/(dataset+'_'+condition+'_pretrain.log'))
            sources[condition]=dict(source=str(source/condition),variant='equal',targets='targets.json')
        mapping=out/(dataset+'_sources.json');write(mapping,sources)
        arms={}
        for fusion in ('fixed','adaptive'):
            records={}
            for condition in args.conditions:
                command=['scripts/train_learned_dual_view.py','--dataset',dataset,'--source-map',str(mapping),
                    '--attack',condition,'--seed',str(args.seed),'--device',args.device,'--edge-head','legacy',
                    '--fusion',fusion,'--steps',str(2 if args.smoke else args.steps)]
                if args.smoke:command+=['--smoke']
                run=execute(command,out/(dataset+'_'+condition+'_'+fusion+'.log'))
                aggregate=read(run/'aggregate.json')
                if not aggregate['complete']:raise RuntimeError('Incomplete arm')
                records[condition]=dict(run=str(run),metrics=aggregate['conditions'][condition])
            arms[fusion]=records
        deltas={}
        for condition in args.conditions:
            fixed=Path(arms['fixed'][condition]['run'])/condition
            adaptive=Path(arms['adaptive'][condition]['run'])/condition
            a,b=read(fixed/'manifest.json'),read(adaptive/'manifest.json')
            for key in ('backbone_sha256','static_sha256','targets_sha256','proposal_sha256',
                        'train_queries','validation_queries','eval_queries','architecture','provenance'):
                if a[key]!=b[key]:raise RuntimeError('Unpaired '+key)
            deltas[condition]={k:arms['adaptive'][condition]['metrics'][k]-arms['fixed'][condition]['metrics'][k]
                               for k in ('F1','AP')}
        results[dataset]=dict(arms=arms,delta=
            {k:sum(v[k] for v in deltas.values())/len(deltas) for k in ('F1','AP')},condition_deltas=deltas)
        write(out/'results.json',dict(complete=False,smoke=args.smoke,datasets=results))
    global_delta={k:sum(r['delta'][k] for r in results.values())/len(results) for k in ('F1','AP')}
    write(out/'results.json',dict(complete=True,smoke=args.smoke,datasets=results,
        all_datasets=set(args.datasets)==set(DATASETS),all_conditions=set(args.conditions)==set(CONDITIONS),
        macro_delta=global_delta,interpretation='functional checks only' if args.smoke else 'development evaluation; inspect per-dataset deltas'))
    print('[done]',out,flush=True)


if __name__=='__main__':main()
