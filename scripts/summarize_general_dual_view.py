"""Inspect a completed paired run without training or checkpoint selection."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
import torch


def read(path):return json.loads(path.read_text(encoding='utf-8'))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    args=p.parse_args();results=read(args.run/'results.json')
    if not results['complete']:raise ValueError('Incomplete paired run')
    report={'source':str(args.run),'smoke':results['smoke'],'records':[],
            'macro_delta':results['macro_delta'],'scope':'saved artifacts; no retraining or causal attribution'}
    for dataset,data in results['datasets'].items():
        for condition,fixed in data['arms']['fixed'].items():
            adaptive=data['arms']['adaptive'][condition]
            folder=Path(adaptive['run'])/condition
            checkpoint=folder/'best.pt';done=read(folder/'complete.json')
            if hashlib.sha256(checkpoint.read_bytes()).hexdigest()!=done['best_sha256']:
                raise ValueError('Checksum mismatch')
            initial=torch.load(folder/'initial.pt',map_location='cpu')['state_dict']
            saved=torch.load(checkpoint,map_location='cpu')
            final=torch.load(folder/'final.pt',map_location='cpu')
            parameters={}
            for k,v in initial.items():
                if k.startswith('relation_fusion.'):
                    parameters[k]={'initial_norm':float(v.norm()),
                        'selected_delta_norm':float((saved['state_dict'][k]-v).norm()),
                        'final_delta_norm':float((final['state_dict'][k]-v).norm())}
            with np.load(folder/'scores.npz',allow_pickle=False) as cache:
                weights=cache['weights'];scores=cache['scores'];queries=cache['queries']
            with np.load(Path(fixed['run'])/condition/'scores.npz',allow_pickle=False) as cache:
                np.testing.assert_array_equal(queries,cache['queries'])
                score_mae=float(np.abs(scores-cache['scores']).mean())
            history=read(folder/'training.json');grad=np.array([r['fusion_gradient_after_clip']
                for r in history if 'fusion_gradient_after_clip' in r])
            if not len(grad):raise ValueError('Missing fusion gradient records')
            odd=[r for r in history if r.get('repair_from')=='adversarial']
            record=dict(dataset=dataset,condition=condition,
                baseline=fixed['metrics']['baseline'],
                fixed={k:fixed['metrics'][k] for k in ('F1','AP','selected_step')},
                adaptive={k:adaptive['metrics'][k] for k in ('F1','AP','selected_step')},
                delta=data['condition_deltas'][condition],weights=dict(mean=weights.mean(0).tolist(),
                    query_std=weights.std(0).tolist(),minimum=weights.min(0).tolist(),maximum=weights.max(0).tolist(),
                    max_absolute_uniform_departure=float(np.abs(weights-1/weights.shape[1]).max())),
                score_mae_vs_fixed=score_mae,
                fusion_gradient_after_clip=dict(minimum=float(grad.min()),median=float(np.median(grad)),
                    maximum=float(grad.max()),nonzero=int(np.count_nonzero(grad)),count=len(grad)),
                optimizer_groups=[dict(lr=g['lr'],parameter_tensors=len(g['params']))
                    for g in final['optimizers']['encoder']['param_groups']],
                odd_step_mean_hidden_coverage=np.mean([r['hidden_candidate_coverage'] for r in odd],0).tolist(),
                parameter_changes=parameters)
            report['records'].append(record)
            print(json.dumps({k:v for k,v in record.items() if k!='parameter_changes'},ensure_ascii=False))
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print('Output:',args.output)


if __name__=='__main__':main()
