"""Shared frozen baseline runtime. Preserve training preprocessing and edge order."""
import json
import os
from pathlib import Path

os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
import scipy.sparse as sp
import torch
from torch import nn
from torch_geometric.utils import to_undirected
from deterministic_graph import enable_deterministic_graph
from edge_importance import SuspiciousNodeIdentifier
from ig_model import IntentContrastiveModel
from intent_prototypes import build_query_intent
from ranking_feedback import load_file
from multi_relation_fusion import MultiRelationEncoder
from utils import _binarize_symmetric, _sparse_to_edge_index, _sparsify_topk
from shared.raw_baseline_protocol import SPECS

ROOT = Path(__file__).resolve().parent


def path(value):
    value = Path(value)
    return value if value.is_absolute() else ROOT / value


def load_frozen(checkpoint, device):
    ck = load_file(checkpoint)
    c = ck['config']
    if c.get('dataset') not in SPECS:
        raise ValueError('Unsupported frozen dataset: '+str(c.get('dataset')))
    feature_name, relation_names = SPECS[c['dataset']]
    required = dict(activation='prelu', relation_fusion='icra',
                    encoder='hii', intent_source='dynamic', meta_path='all',
                    intent_variant='mlp', intent_training='legacy', no_intent_loss=True)
    for key, expected in required.items():
        if c.get(key) != expected:
            raise ValueError('Expected E control config %s=%r' % (key, expected))
    for key in ('evidence_feedback', 'rank_adapter', 'idbr_fusion', 'idbr_semantic_loss',
                'search_refine', 'search_prototype', 'use_actor_critic'):
        if c.get(key, False):
            raise ValueError('Unsupported active checkpoint extension: '+key)
    if c.get('semantic_mode', 'off') != 'off' and c.get('semantic_strength', .1) != 0:
        raise ValueError('Use zero-strength E control, not S0/S1/S2')
    if c.get('intent_rerank_alpha', 0) != 0:
        raise ValueError('Intent reranking is not supported by this E diagnostic')
    root = path(c['perturbed_data'])
    x = torch.from_numpy(sp.load_npz(root/feature_name).toarray()).float()
    x = (x/x.sum(1, keepdim=True).clamp_min(1)).to(device)
    edges, union = [], None
    for name in relation_names:
        raw = sp.load_npz(root/(name+'.npz'))
        k = c.get('sparsify_topk')
        a = (_sparsify_topk(raw, k) if k is not None and raw.nnz/raw.shape[0] > k
             else _binarize_symmetric(raw))
        union = a if union is None else union.maximum(a)
        ei = to_undirected(_sparse_to_edge_index(a))
        up = ei[:, ei[0] < ei[1]]
        edges.append(torch.cat([up, up.flip(0)], 1).to(device))
    ei = to_undirected(_sparse_to_edge_index(_binarize_symmetric(union)))
    up = ei[:, ei[0] < ei[1]]
    merged = torch.cat([up, up.flip(0)], 1).to(device)
    weights = [torch.ones(e.size(1), device=device) for e in edges]
    generator = build_query_intent(x.size(1), c['intent_dim']).to(device).eval()
    encoder = MultiRelationEncoder(x.size(1), c['num_hidden'], nn.PReLU(), c['intent_dim'], len(relation_names),
        num_layers=c['num_layers'], heads=c['hii_heads'], icra_heads=c['icra_heads'],
        icra_dim=c['icra_dim']).to(device)
    model = IntentContrastiveModel(encoder, c['num_hidden'], c['num_proj_hidden'],
                                  c['intent_dim']).to(device).eval()
    identifier = SuspiciousNodeIdentifier(c['num_hidden'], c['intent_dim'],
        top_k=c['top_k_suspicious'], degree_mode=c.get('importance_degree_mode', 'legacy')).to(device).eval()
    if c.get('deterministic_graph', False):
        enable_deterministic_graph(encoder, identifier)
    model.load_state_dict(ck['contrastive_model'], strict=True)
    generator.load_state_dict(ck['intent_generator'], strict=True)
    identifier.load_state_dict(ck['suspicious_identifier'], strict=True)
    for module in (model, generator, identifier):
        module.requires_grad_(False)
    return c, root, x, edges, weights, merged, generator, model, identifier


def configure_runtime(seed, threads=4):
    torch.set_num_threads(threads)
    torch.manual_seed(seed)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False


def write_json(filename, value):
    Path(filename).write_text(json.dumps(value, indent=2, allow_nan=False), encoding='utf-8')


def observed_relations(root):
    """Full binary PAP/PSP without self loops, distinct from encoder Top-k edges."""
    matrices = []
    for name in ('pap', 'psp'):
        matrix = _binarize_symmetric(sp.load_npz(Path(root) / (name + '.npz'))).tocsr()
        matrix.setdiag(0)
        matrix.eliminate_zeros()
        matrix.sort_indices()
        matrices.append(matrix)
    return matrices


def validate_baseline_config(config, *, boundary=False):
    """Reject options unsupported by the frozen baseline replay."""
    required = dict(cs_full_graph=True, greedy_max_size=0, greedy_adaptive_cap_alpha=0.,
        greedy_init_seed_size=1, frontier_batch_size=1, greedy_connectivity_boost=0.,
        greedy_high_order_beta=0., greedy_comm_cohesion_beta=0., greedy_comm_direct_beta=0.,
        greedy_boundary_gamma=0., greedy_anomaly_alpha=0., greedy_recall_expand_size=0,
        acs_seed_topk=0, consistent_pruning=False, eval_perturb_mode='none')
    if boundary:
        required.update(greedy_patience=0, greedy_min_gain_tol=0., greedy_size_penalty=0.,
                        greedy_select_mode='first_drop', no_suspicious_boost=False)
    for key, expected in required.items():
        if config.get(key, expected) != expected:
            raise ValueError('Unsupported baseline setting: ' + key)
