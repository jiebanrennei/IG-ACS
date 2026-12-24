"""Summarize completed fusion trials without selecting models."""
import argparse,csv,json
from pathlib import Path
import numpy as np

def main():
    parser=argparse.ArgumentParser();parser.add_argument('run',type=Path);args=parser.parse_args()
    root=args.run;agg=json.loads((root/'aggregate.json').read_text())
    if not agg.get('complete'):raise ValueError('Experiment has not completed')
    lines=['# Frozen intent fusion results','','## Material Passport','',
           '- Source: '+str(root.resolve()),
           '- Completed execution; single seed and development queries; labels evaluation-only.',
           '- Primary: four-condition mean F1 at w=.3. AP secondary. No per-condition method picking.','',
           '| Condition | Equal F1 | Static F1 | Query F1 | Gain | Equal AP | Query AP |',
           '|---|---:|---:|---:|---:|---:|---:|']
    details={}
    for attack,variants in agg['conditions'].items():
        e,s,q=[variants[m] for m in ['equal','static','query']]
        lines.append('| %s | %.2f | %.2f | %.2f | %+.2f | %.2f | %.2f |'%
                     (attack,e['F1'],s['F1'],q['F1'],q['F1']-e['F1'],e['AP'],q['AP']))
        per={}
        for mode in variants:
            done=json.loads((root/attack/mode/'complete.json').read_text())
            assert done['backbone_frozen'] and done['control_score_match']
            with (root/attack/mode/'per_query.csv').open(encoding='utf-8-sig') as f:
                per[mode]={int(r['query']):float(r['F1']) for r in csv.DictReader(f) if float(r['w'])==.3}
        details[attack]={}
        for mode in ['equal','static']:
            assert per[mode].keys()==per['query'].keys()
            d=np.array([per['query'][q]-per[mode][q] for q in per[mode]])
            details[attack][mode]=dict(wins=int((d>1e-9).sum()),losses=int((d< -1e-9).sum()),
                ties=int((abs(d)<=1e-9).sum()),mean=float(d.mean()),median=float(np.median(d)))
    e,s,q=[agg['means'][m] for m in ['equal','static','query']]
    lines.append('| Mean | %.2f | %.2f | %.2f | %+.2f | %.2f | %.2f |'%
                 (e['F1'],s['F1'],q['F1'],q['F1']-e['F1'],e['AP'],q['AP']))
    lines.extend(['','## Paired changes and query weights',''])
    for attack,variants in agg['conditions'].items():
        q=variants['query']
        lines.extend(['- '+attack+': '+json.dumps(details[attack]),
            '  Mean weights: '+str(q['mean_weights'])+'; std: '+str(q['std_weights'])+
            '; selected update: '+str(q['selected_step'])])
    lines.extend(['','Descriptive paired changes, not independent multi-seed significance evidence.',
        'Frozen encoder only. Joint fine-tuning and other datasets have not been tested.'])
    (root/'report.md').write_text(chr(10).join(lines)+chr(10),encoding='utf-8')
    (root/'paired_changes.json').write_text(json.dumps(details,indent=2),encoding='utf-8')
    print(json.dumps(agg['means'],indent=2));print(root/'report.md')

if __name__=='__main__':main()
