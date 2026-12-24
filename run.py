"""Configuration-driven training and community search experiments."""
import argparse
from datetime import datetime
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
CONFIG = ROOT / 'configs/acm_boundary.json'
STAGES = ('train', 'retrieve', 'boundary')


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024*1024), b''):
            h.update(block)
    return h.hexdigest()


def flags(values, hyphen=False):
    result = []
    for key, value in values.items():
        flag = '--' + (key.replace('_', '-') if hyphen else key)
        if value is True:
            result.append(flag)
        elif value is not False and value is not None:
            result.extend([flag, str(value)])
    return result


def commands(config, folder):
    train = dict(config['train'])
    train.update(model_name=folder.name, ckpt_path=str(folder/'model.pt'))
    common = [sys.executable, '-u']
    if config.get('train_only'):
        return {'train': common + ['train_ig.py'] + flags(train)}
    return {
        'train': common + ['train_ig.py'] + flags(train),
        'retrieve': common + ['records/run_candidate_retrieval.py',
            '--checkpoint', str(folder/'model.pt'), '--queries', train['query_file'],
            '--device', train['device'], '--output', str(folder/'retrieval')]
            + flags(config['retrieval'], hyphen=True),
        'boundary': common + ['records/run_boundary_repair.py',
            '--source', str(folder/'retrieval'), '--device', train['device'],
            '--output', str(folder/'boundary')] + flags(config['boundary'], hyphen=True)}


def artifact(folder, stage):
    return folder / {'train':'model.pt', 'retrieve':'retrieval/summary.json',
                     'boundary':'boundary/summary.json'}[stage]


def save_state(folder, state):
    temp = folder/'state.tmp'
    temp.write_text(json.dumps(state, indent=2, ensure_ascii=False)+'\n', encoding='utf-8')
    os.replace(str(temp), str(folder/'state.json'))


def verify_completed(folder, stage, record):
    for name, expected in record['files'].items():
        path = folder / name
        if not path.is_file() or digest(path) != expected:
            raise ValueError('Completed stage artifact changed or missing: '+str(path))


def stage_files(folder, stage):
    if stage == 'train':
        return [folder/'model.pt']
    directory = folder / ('retrieval' if stage == 'retrieve' else 'boundary')
    return sorted(p for p in directory.iterdir() if p.is_file())


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['all', *STAGES, 'test', 'show'])
    parser.add_argument('--run', help='Run ID printed by a previous command; resumes completed stages')
    parser.add_argument('--data', choices=['legacy','mixed'], default=None, help='New runs: mixed selects raw multi-relation v2')
    parser.add_argument('--dataset', choices=['ACM','DBLP','IMDB'], default=None)
    parser.add_argument('--attack', choices=['clean','degree-mixed','metapath-dice'], default=None,
                        help='Use a generated raw_attacks_v3 variant with the same mixed baseline settings')
    parser.add_argument('--device', choices=['cuda','cpu','auto'])
    parser.add_argument('--seed', type=int, help='Training seed; new runs only')
    parser.add_argument('--dry-run', action='store_true', help='Print commands; do not create files or start training')
    args = parser.parse_args(argv)
    if args.action == 'test':
        return subprocess.call([sys.executable, '-m', 'unittest', 'discover', '-s', 'tests',
                                '-t', '.', '-v'], cwd=str(ROOT))
    config = json.loads(CONFIG.read_text(encoding='utf-8'))
    config_path = CONFIG
    if args.data == 'mixed':
        dataset = args.dataset or 'ACM'
        config_path = CONFIG.parent/(dataset.lower()+'_raw_mixed.json')
        config = json.loads(config_path.read_text(encoding='utf-8'))
    elif args.dataset is not None:
        parser.error('--dataset requires --data mixed for new runs')
    if args.attack:
        if args.data != 'mixed':
            parser.error('--attack requires --data mixed')
        config['train']['perturbed_data']='./data/raw_attacks_v3/'+args.attack+'/'+config['train']['dataset']+'/seed_42'
        config['attack']=args.attack
    if args.action == 'show':
        print(json.dumps(config, indent=2, ensure_ascii=False))
        return 0
    if args.action in ('retrieve','boundary') and not args.run:
        parser.error('Specify --run ID from the training run; use all for a new pipeline.')
    if args.run and not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_-]{0,100}', args.run):
        parser.error('Run ID must contain only letters, digits, underscores or hyphens.')
    prefix = config['train']['dataset'].lower()+('_'+config.get('attack','rawmix')+'_' if config.get('train_only') else '_')
    run_id = args.run or prefix+datetime.now().strftime('%Y%m%d_%H%M%S_%f')
    folder = ROOT/'runs'/run_id
    state_path = folder/'state.json'
    if state_path.is_file():
        state = json.loads(state_path.read_text(encoding='utf-8'))
        if args.seed is not None or args.device is not None or args.data is not None or args.dataset is not None or args.attack is not None:
            parser.error('Existing runs retain their saved seed/device; start a new run to change them.')
        config = state['config']
    else:
        if folder.exists():
            raise ValueError('Run folder exists without a state file: '+str(folder))
        if args.device:
            config['train']['device'] = args.device
        if args.seed is not None:
            config['train']['seed'] = args.seed
        state = dict(config=config, stages={}, config_sha256=digest(config_path))
    if config.get('train_only') and args.action != 'train':
        parser.error('Raw mixed profiles support train (including search evaluation); legacy retrieval/boundary stages are not enabled.')
    cmds = commands(config, folder)
    selected = STAGES if args.action == 'all' else (args.action,)
    print('[run] '+run_id, flush=True)
    if args.dry_run:
        for stage in selected:
            print('['+stage+'] '+subprocess.list2cmdline(cmds[stage]))
        return 0
    if config.get('train_only'):
        source = ROOT/config['train']['perturbed_data']
        manifest_path = source/'perturbation_manifest.json'
        manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
        if manifest.get('schema') not in ('raw-relations-mixed-v2','raw-relations-strategies-v3') or not manifest.get('validated'):
            raise ValueError('Expected validated raw multi-relation v2 data')
        if manifest.get('strategy','random-mixed') != config.get('attack','random-mixed'):
            raise ValueError('Attack profile does not match data manifest')
        if manifest.get('dataset') != config['train']['dataset']:
            raise ValueError('Dataset profile does not match data manifest')
        for name, expected in manifest['output_sha256'].items():
            if digest(source/name) != expected:
                raise ValueError('Dataset artifact changed: '+name)
        manifest_hash = digest(manifest_path)
        if state.get('data_manifest_sha256', manifest_hash) != manifest_hash:
            raise ValueError('Dataset manifest changed since this run')
        state['data_manifest_sha256'] = manifest_hash
        import numpy as np
        query_path = ROOT/config['train']['query_file']
        queries = np.loadtxt(str(query_path), dtype=np.int64, ndmin=1)
        labels = np.load(str(source/'labels.npy'), allow_pickle=False)
        if (queries.ndim != 1 or len(queries) != int(config['train']['cs_num_queries'])
                or len(np.unique(queries)) != len(queries)
                or np.any(queries < 0) or np.any(queries >= len(labels))):
            raise ValueError('Expected fixed, unique, in-range query IDs: '+str(query_path))
        if np.any(labels[queries] < 0):
            raise ValueError('Queries contain unlabelled nodes')
        query_hash = digest(query_path)
        if state.get('query_sha256', query_hash) != query_hash:
            raise ValueError('Fixed queries changed since this run')
        state['query_sha256'] = query_hash
    if not state_path.exists():
        if args.action != 'train' and args.action != 'all':
            raise ValueError('Unknown run. Train first or use all.')
        folder.mkdir(parents=True, exist_ok=False)
        save_state(folder, state)
    for stage in selected:
        previous = STAGES[:STAGES.index(stage)]
        for dependency in previous:
            if state['stages'].get(dependency,{}).get('status') != 'complete':
                raise ValueError('Run '+dependency+' first for this run ID.')
            verify_completed(folder, dependency, state['stages'][dependency])
        record = state['stages'].get(stage,{})
        if record.get('status') == 'complete':
            verify_completed(folder, stage, record)
            print('['+stage+'] already complete; kept existing results.', flush=True)
            continue
        target = artifact(folder, stage) if stage == 'train' else artifact(folder,stage).parent
        if target.exists():
            raise ValueError('Incomplete stage output already exists: '+str(target)+
                             '. Preserved for inspection; use a new run ID.')
        state['stages'][stage] = dict(status='running', command=cmds[stage])
        save_state(folder, state)
        print('['+stage+'] starting', flush=True)
        code = subprocess.call(cmds[stage], cwd=str(ROOT))
        if code:
            state['stages'][stage].update(status='failed', exit_code=code)
            save_state(folder, state)
            return code
        if not artifact(folder,stage).is_file():
            raise RuntimeError('Stage returned without expected output: '+str(artifact(folder,stage)))
        if stage != 'train':
            report=json.loads(artifact(folder,stage).read_text(encoding='utf-8'))
            if stage == 'retrieve' and report.get('status') != 'complete':
                raise RuntimeError('Retrieval quality gate did not pass; see stage summary.')
            if stage == 'boundary' and not report.get('baseline_all_predictions_match'):
                raise RuntimeError('Boundary baseline verification did not pass.')
        state['stages'][stage].update(status='complete', files={
            p.relative_to(folder).as_posix():digest(p) for p in stage_files(folder,stage)})
        save_state(folder, state)
    print('[done] '+str(folder), flush=True)
    return 0


if __name__ == '__main__':
    try:
        raise SystemExit(main())
    except (ValueError, RuntimeError, FileNotFoundError) as exc:
        raise SystemExit(str(exc))
