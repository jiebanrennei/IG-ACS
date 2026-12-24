"""Shared raw-data validation and logging for baseline adapters."""
import hashlib
import json
from pathlib import Path
import numpy as np
import scipy.sparse as sp
import torch
ROOT = Path(__file__).resolve().parents[1]

SPECS={'ACM':('p_feat.npz',('pap','psp')),
       'DBLP':('a_feat.npz',('apa','apcpa','aptpa')),
       'IMDB':('m_feat.npz',('mam','mdm'))}
ATTACKS=('clean','random-mixed','degree-mixed','metapath-dice')

def digest(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda:stream.read(1024*1024),b''):h.update(block)
    return h.hexdigest()

def load_inputs(dataset,attack):
    source=(ROOT/'data/raw_mixed_v2'/dataset/'seed_42' if attack=='random-mixed' else
            ROOT/'data/raw_attacks_v3'/attack/dataset/'seed_42')
    manifest_path=source/'perturbation_manifest.json'
    manifest=json.loads(manifest_path.read_text(encoding='utf-8'))
    if (manifest.get('schema') not in ('raw-relations-mixed-v2','raw-relations-strategies-v3')
            or not manifest.get('validated') or manifest.get('dataset')!=dataset
            or manifest.get('strategy','random-mixed')!=attack or manifest.get('seed')!=42):
        raise ValueError('Dataset manifest mismatch: '+str(source))
    for name,expected in manifest['output_sha256'].items():
        if digest(source/name)!=expected:raise ValueError('Changed data: '+str(source/name))
    feature,paths=SPECS[dataset]
    labels=np.load(source/'labels.npy',allow_pickle=False)
    x=torch.from_numpy(sp.load_npz(source/feature).toarray()).float()
    # Exactly the feature preprocessing in train_ig.py's directory loader.
    x=x/x.sum(1,keepdim=True).clamp(min=1.)
    adj=sp.csr_matrix((len(labels),len(labels)),dtype=np.float32)
    for path in paths:adj=adj.maximum(sp.load_npz(source/(path+'.npz'))>0)
    adj=adj.maximum(adj.T).astype(np.float32);adj.setdiag(0);adj.eliminate_zeros()
    if (adj!=sp.load_npz(source/'meta_adj.npz')).nnz:raise ValueError('Metapath union mismatch')
    query_path=ROOT/'configs/queries'/(dataset.lower()+'_150_seed0.query')
    queries=np.loadtxt(query_path,dtype=np.int64,ndmin=1)
    if (len(queries)!=150 or len(set(queries.tolist()))!=150 or min(queries)<0
            or max(queries)>=len(labels) or np.any(labels<0)
            or x.shape[0]!=len(labels) or not torch.isfinite(x).all()):
        raise ValueError('Invalid features, labels or fixed queries')
    provenance=dict(source=str(source),dataset_manifest_sha256=digest(manifest_path),
                    query_file=str(query_path),query_sha256=digest(query_path),
                    nodes=len(labels),undirected_edges=adj.nnz//2,feature_dim=x.shape[1])
    return adj,x,labels,queries,source,provenance

class Tee:
    def __init__(self,*streams):self.streams=streams
    def write(self,text):
        for stream in self.streams:stream.write(text);stream.flush()
    def flush(self):
        for stream in self.streams:stream.flush()

