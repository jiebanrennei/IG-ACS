"""Verify and aggregate all four DBLP conditions across three training seeds."""
import csv,json,statistics,hashlib
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
RUNS={
 0:['20261206_151556_369473'],
 1:['20261206_154746_471118','20261206_163953_335566','20261206_165603_616817'],
 2:['20261206_155914_155806','20261206_164910_303169','20261206_170204_225493']}
ATTACKS=['clean','random-mixed','degree-mixed','metapath-dice']
MODES=['equal','static','query']
def read(p):return json.loads(p.read_text(encoding='utf-8'))
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
    rows=[];seen=set();paired=[]
    for seed,runs in RUNS.items():
        for suffix in runs:
            run=ROOT/'runs'/('evidence_fusion_dblp_'+suffix)
            aggregate=read(run/'aggregate.json');plan=read(run/'plan.json')
            assert aggregate['complete'] and plan['arguments'].get('seed',0)==seed
            for attack in aggregate['conditions']:
                assert (seed,attack) not in seen;seen.add((seed,attack))
                manifest=read(run/attack/'manifest.json')
                source=Path(manifest['source_run'])
                assert digest(source/'intent/model.pt')==manifest['checkpoint_sha256']
                assert digest(source/'targets_intent.json')==manifest['target_sha256']
                per={}
                for mode in MODES:
                    folder=run/attack/mode;done=read(folder/'complete.json')
                    assert done['evaluated_queries']==150 and done['backbone_frozen'] and done['control_score_match']
                    if mode!='equal':assert done['strict_roundtrip']
                    summary=read(folder/'summary.json')
                    assert summary['queries']==manifest['eval_queries'] and len(set(summary['queries']))==150
                    for r in summary['results']:
                        rows.append(dict(seed=seed,attack=attack,mode=mode,w=r['w'],F1=r['F1'],AP=r['AP'],source=str(run)))
                    with (folder/'per_query.csv').open(encoding='utf-8-sig') as f:
                        per[mode]={int(r['query']):float(r['F1']) for r in csv.DictReader(f) if float(r['w'])==.3}
                    r=next(r for r in summary['results'] if r['w']==.3)
                    assert abs(statistics.mean(per[mode].values())-r['F1'])<1e-8
                    if mode=='equal':
                        old=read(source/'intent/summary.json')
                        for oldr,newr in zip(old['results'],summary['results']):
                            assert abs(oldr['F1']-newr['F1'])<1e-4 and abs(oldr['AP']-newr['AP'])<1e-4
                for control in ['equal','static']:
                    assert per[control].keys()==per['query'].keys()
                    diffs=[per['query'][q]-per[control][q] for q in per[control]]
                    paired.append(dict(seed=seed,attack=attack,control=control,mean=statistics.mean(diffs),
                        wins=sum(d>1e-9 for d in diffs),losses=sum(d< -1e-9 for d in diffs),ties=sum(abs(d)<=1e-9 for d in diffs)))
    assert seen=={(s,a) for s in RUNS for a in ATTACKS}
    summary=[]
    for attack in ATTACKS+['four_condition_mean']:
        for mode in MODES:
            record=dict(attack=attack,mode=mode)
            for metric in ['F1','AP']:
                values=[statistics.mean(r[metric] for r in rows if r['seed']==s and r['mode']==mode and r['w']==.3
                    and (attack=='four_condition_mean' or r['attack']==attack)) for s in RUNS]
                record[metric]=dict(mean=statistics.mean(values),sd=statistics.stdev(values),values=values)
            summary.append(record)
    output=ROOT/'records/evidence_fusion_four_conditions_three_seeds.json'
    output.write_text(json.dumps(dict(rows=rows,summary=summary,paired=paired,verified_groups=36),indent=2),encoding='utf-8')
    with output.with_suffix('.csv').open('w',encoding='utf-8-sig',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    for r in summary:
        print(r['attack'],r['mode'],' '.join('%s=%.4f +/- %.4f'%(k,r[k]['mean'],r[k]['sd']) for k in ['F1','AP']))
    print('Positive F1 deltas:',{c:sum(p['mean']>0 for p in paired if p['control']==c) for c in ['equal','static']})
    print(output)
if __name__=='__main__':main()
