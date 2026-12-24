"""Reproducibility metadata only; does not supply training targets."""
import hashlib
import json
import platform
from pathlib import Path
import torch


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024*1024), b''):
            digest.update(block)
    return digest.hexdigest()


def save_manifest(output, config, checkpoint, generator, relations):
    root = Path(__file__).resolve().parent
    files = [root / name for name in ('train_ig.py', 'ig_model.py', 'hii_gnn.py',
        'multi_relation_fusion.py', 'edge_importance.py', 'minmax_roles.py',
        'eval.py', 'utils.py', 'intent_prototypes.py', 'intent_experiment.py',
        'evaluation_runtime.py', 'intent_geometry.py', 'query_attribute_ranking.py',
        'idbr_distribution.py', 'deterministic_graph.py', 'intent_semantic_aggregation.py',
        'idbr_semantic_loss.py', 'tests/test_idbr_semantic_loss.py')]
    source = config.get('perturbed_data')
    if source:
        # Hash data for identity only; no feature/label/deletion values enter
        # the intent module through this recorder.
        files += sorted(p for p in Path(source).iterdir() if p.is_file()
                        and p.suffix in ('.npz', '.npy', '.json'))
    files.append(Path(config['query_file']))
    payload = dict(config=config, checkpoint=str(Path(checkpoint).resolve()),
                   python=platform.python_version(), torch=torch.__version__,
                   cuda=torch.version.cuda, relations=list(relations),
                   intent_parameters=sum(p.numel() for p in generator.parameters()) if generator else 0,
                   files={str(p.resolve()):sha256(p) for p in files},
                   evaluation_protocol='Transductive development queries; no generalization claim')
    if config.get('eval_only') or config.get('resume'):
        payload['loaded_checkpoint_sha256'] = sha256(checkpoint) if Path(checkpoint).is_file() else None
    with open(output, 'x', encoding='utf-8') as stream:
        json.dump(payload, stream, ensure_ascii=False, indent=2)
    print('[intent-manifest]', output, flush=True)
