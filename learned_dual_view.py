"""Learned adversarial deletion and cooperative reconstruction, two views only.

Graph inputs contain observed structure only. Hidden synthetic edges are passed
exclusively to the auxiliary target function, never the reconstruction head.
"""
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from joint_relation_training import ranking_loss, branch_regularizer
from recovery_candidates import VisibleCandidateCache
from adversarial_constraints import constrained_deletion_weights, cross_relation_audit
from idbr_reconstruction import IDBRReconstructionCache,QIDBRContextCache,qidbr_candidates,idbr_semantic_candidates,_digest
from query_prototype_distribution import (QueryPrototypeDistribution,observed_neighborhoods,
    multi_positive_match_loss)


def pair_codes(edges, n):
    a = edges.detach().cpu().numpy()
    return np.unique(np.minimum(a[0],a[1]).astype(np.int64)*n+np.maximum(a[0],a[1]))


def edges_from_codes(codes, n, device):
    c = np.asarray(codes, dtype=np.int64)
    return torch.from_numpy(np.stack([c//n,c % n])).long().to(device)


def attribute_proposals(x, k=5):
    """Fixed, graph-independent pool; hidden-edge targets never force inclusion."""
    a = F.normalize(x.detach().cpu(),dim=-1).numpy(); n=len(a)
    if not 1 <= k < n: raise ValueError('Invalid proposal size')
    pairs=[]
    for start in range(0,n,128):
        similarities=a[start:start+128]@a.T
        for j,row in enumerate(similarities):
            q=start+j; row[q]=-np.inf
            ids=np.lexsort((np.arange(n),-row))[:k]
            pairs.extend((min(q,int(v))*n+max(q,int(v))) for v in ids)
    return np.unique(np.asarray(pairs,dtype=np.int64))


def reconstruction_candidates(proposals, visible_full):
    return np.setdiff1d(proposals,visible_full,assume_unique=True)


def degree_from_codes(codes,n,device):
    codes=np.asarray(codes,dtype=np.int64)
    return torch.from_numpy(np.bincount(np.concatenate([codes//n,codes % n]),minlength=n)).float().to(device)


class QueryEdgeHead(nn.Module):
    """Symmetric endpoint features, query conditioning, visible degree only."""
    def __init__(self,features,relations,hidden=16):
        super().__init__()
        self.project=nn.Linear(features,hidden,bias=False)
        self.relation=nn.Embedding(relations,hidden)
        self.mlp=nn.Sequential(nn.Linear(4*hidden+2,32),nn.Tanh(),nn.Linear(32,1))

    def forward(self,x,q,upper,degree,r):
        if upper.shape[1]==0: return x.new_empty(0)
        h=torch.tanh(self.project(x)); u,v=upper
        query=h[q].expand(len(u),-1)
        relation=self.relation.weight[r].expand(len(u),-1)
        d=torch.log1p(degree); d=d/d.max().clamp_min(1)
        features=torch.cat([(h[u]-h[v]).abs(),h[u]*h[v],query,relation,
                            torch.minimum(d[u],d[v])[:,None],torch.maximum(d[u],d[v])[:,None]],-1)
        return self.mlp(features).squeeze(-1)


class InteractionEdgeHead(nn.Module):
    """Explicit symmetric query-endpoint matching; no dataset/path rules.

    Normalize attributes before projection to avoid dependence on feature row
    mass/dimension. Constant-query is an edge-head-only ablation; the backbone
    remains query conditioned. Both variants have identical parameter shapes.
    """
    def __init__(self,features,relations,hidden=16,constant_query=False):
        super().__init__()
        self.constant_query=constant_query
        self.project=nn.Linear(features,hidden,bias=False)
        self.relation=nn.Embedding(relations,hidden)
        self.query_token=nn.Parameter(torch.randn(hidden)*.02)
        self.mlp=nn.Sequential(nn.Linear(6*hidden+5,32),nn.Tanh(),nn.Linear(32,1))

    def forward(self,x,q,upper,degree,r):
        if upper.shape[1]==0:return x.new_empty(0)
        h=F.normalize(self.project(F.normalize(x,dim=-1)),dim=-1)
        u,v=upper
        query=F.normalize(self.query_token if self.constant_query else h[q]+self.query_token,dim=0)
        hu,hv=h[u],h[v]
        match_u=(hu*query).sum(-1);match_v=(hv*query).sum(-1)
        d=torch.log1p(degree);d=d/d.max().clamp_min(1)
        f=torch.cat([(hu-hv).abs(),hu*hv,query.expand(len(u),-1),
            (hu+hv)*query,(hu-hv).abs()*query,self.relation.weight[r].expand(len(u),-1),
            torch.minimum(match_u,match_v)[:,None],torch.maximum(match_u,match_v)[:,None],
            (hu*hv).sum(-1,keepdim=True),torch.minimum(d[u],d[v])[:,None],
            torch.maximum(d[u],d[v])[:,None]],-1)
        return self.mlp(f).squeeze(-1)


class DirectionalAdversarialHead(nn.Module):
    """EDA-GCL-inspired directed edge vulnerability for one query view.

    Scores u->v and v->u with a shared MLP. Their probability disagreement
    gives symmetric edge vulnerability; unlike EDA-GCL, only a fixed-budget
    set of undirected edges is removed and no paired adversarial graph is made.
    """
    def __init__(self,features,relations,hidden=16):
        super().__init__()
        self.project=nn.Linear(features,hidden,bias=False)
        self.query=nn.Linear(features,hidden,bias=False)
        self.relation=nn.Embedding(relations,hidden)
        self.scorer=nn.Sequential(nn.Linear(4*hidden+2,32),nn.Tanh(),nn.Linear(32,1))

    def directional_logits(self,x,q,upper,degree,r):
        if upper.shape[1]==0:return x.new_empty(0),x.new_empty(0)
        h=torch.tanh(self.project(x));qv=torch.tanh(self.query(x[q]))
        u,v=upper;d=torch.log1p(degree);d=d/d.max().clamp_min(1)
        rel=self.relation.weight[r].expand(len(u),-1)
        def score(src,dst):
            f=torch.cat([h[src],h[dst],qv.expand(len(src),-1),rel,
                         d[src,None],d[dst,None]],-1)
            return self.scorer(f).squeeze(-1)
        return score(u,v),score(v,u)

    def forward(self,x,q,upper,degree,r):
        forward,reverse=self.directional_logits(x,q,upper,degree,r)
        return torch.sigmoid(forward)-torch.sigmoid(reverse)


def deletion_weights(logits,fraction):
    """Exact top-k forward deletion; sigmoid straight-through backward."""
    if not 0<fraction<1: raise ValueError('Invalid deletion fraction')
    count=min(len(logits),max(1,int(len(logits)*fraction))) if len(logits) else 0
    # CPU stable ties and CPU scatter keep CUDA deterministic backward supported.
    order=np.argsort(-logits.detach().cpu().numpy(),kind='stable')[:count]
    hard=torch.zeros_like(logits); hard[torch.as_tensor(order,device=logits.device)]=1
    soft=logits.sigmoid(); removed=hard+soft-soft.detach()
    return 1-removed,order


def addition_weights(logits,budget):
    if budget<0: raise ValueError('Invalid addition budget')
    probabilities=logits.sigmoid()
    return probabilities*torch.clamp(probabilities.new_tensor(float(budget))/probabilities.sum().clamp_min(1e-8),max=1.)


def recovery_auxiliary(logits,candidate_codes,hidden_codes):
    """Observed masked edges are weak positives, other nonedges weak negatives."""
    positive=np.isin(candidate_codes,hidden_codes); count=int(positive.sum())
    if not count or count==len(positive): return logits.sum()*0.,count
    mask=torch.as_tensor(positive,device=logits.device)
    # Balanced means: no subsampling, no additional RNG across controls.
    return .5*(F.softplus(-logits[mask]).mean()+F.softplus(logits[~mask]).mean()),count


def multi_positive_contrast(za,zr,q,target,temperature=.2):
    losses=[]
    for source,dest in [(za,zr),(zr,za)]:
        a=F.normalize(source,dim=-1); b=F.normalize(dest,dim=-1)
        pos=b[target['positive']]@a[q]/temperature
        neg=b[target['negative']]@a[q]/temperature
        weights=pos.new_tensor(target.get('positive_weights',[1.]*len(pos)))
        weights=weights/weights.sum()
        # Aggregate positives, none of them appear in the negative set.
        positive=torch.logsumexp(pos+weights.clamp_min(1e-12).log(),0)
        negative=torch.logsumexp(neg,0)-np.log(len(neg))
        losses.append(F.softplus(negative-positive))
    return torch.stack(losses).mean()


class SharedQueryFusion(nn.Module):
    """Shared relation scorer, independent of relation names/count/order.

    Zero output initialization preserves the fixed prior. Bounded logit
    corrections limit initial-prior departure, not a performance guarantee.
    Inputs describe the current view and query; no labels or edit metadata.
    """
    def __init__(self, channels, intent_dim, hidden=16):
        super().__init__()
        self.query = nn.Linear(intent_dim, hidden, bias=False)
        self.branch = nn.Linear(channels, hidden, bias=False)
        self.scorer = nn.Sequential(nn.Linear(3*hidden+2, hidden), nn.Tanh(),
                                    nn.Linear(hidden, 1, bias=False))
        nn.init.zeros_(self.scorer[-1].weight)

    def forward(self, intent, query_nodes, background, prior):
        q = F.normalize(self.query(intent), dim=-1)
        z = F.normalize(self.branch(F.normalize(query_nodes, dim=-1)), dim=-1)
        stats = torch.stack([background.mean(1), background.std(1, unbiased=False)], -1)
        features = torch.cat([z, z*q, (z-q).abs(), stats], -1)
        correction = self.scorer(features).squeeze(-1).tanh()
        return (prior.clamp_min(1e-12).log()+correction).softmax(0)


class LearnedDualView(nn.Module):
    def __init__(self,backbone,static_logits,floor=.2,delete_fraction=.05,add_fraction=.05,
                 edge_head='legacy',attack_policy='learned',repair_policy='learned',policy_seed=0,
                 fusion='fixed',candidate_policy='legacy',candidate_topk=5,
                 node_delete_fraction=None,observed_rank_weight=0.,candidate_rank='ordinal',
                 search_mode='embedding',prototype_anchor_weight=.1,
                 prototype_consistency_weight=.1,query_prior_weight=.01):
        super().__init__()
        self.backbone=backbone
        if node_delete_fraction is not None and not 0 < node_delete_fraction < 1:
            raise ValueError('Invalid node deletion fraction')
        if not np.isfinite(observed_rank_weight) or observed_rank_weight < 0:
            raise ValueError('Invalid observed rank weight')
        self.node_delete_fraction=node_delete_fraction
        self.observed_rank_weight=float(observed_rank_weight)
        features=backbone.intent.mlp[0].in_features
        relations=len(backbone.encoders)
        if candidate_policy not in ('legacy','visible_sparse','idbr_semantic','idbr_semantic_capped','qidbr','qidbr_balanced') or candidate_topk < 1:
            raise ValueError('Invalid candidate policy')
        self.candidate_policy,self.candidate_topk=candidate_policy,int(candidate_topk)
        self.candidate_cache=VisibleCandidateCache(capacity=2*relations)
        self.idbr_candidate_cache=IDBRReconstructionCache(capacity=2*relations)
        self.idbr_assignments=None
        self.idbr_metadata=None
        self.qidbr_semantic_pools=None
        self.qidbr_pool_cache={}
        if candidate_rank not in ('ordinal','average'):raise ValueError('Invalid candidate rank')
        self.candidate_rank=candidate_rank
        self.qidbr_context_cache=QIDBRContextCache(capacity=2*relations)
        if edge_head not in ('legacy','interaction','constant','directional') or attack_policy not in ('learned','random') or repair_policy not in ('learned','uniform'):
            raise ValueError('Invalid dual-view variant')
        self.edge_head,self.attack_policy,self.repair_policy=edge_head,attack_policy,repair_policy
        self.policy_seed=int(policy_seed);self.attack_round=0
        if edge_head=='legacy':
            self.adversary=QueryEdgeHead(features,relations)
            self.reconstructor=QueryEdgeHead(features,relations)
        elif edge_head=='directional':
            self.adversary=DirectionalAdversarialHead(features,relations)
            self.reconstructor=QueryEdgeHead(features,relations)
        else:
            self.adversary=InteractionEdgeHead(features,relations,constant_query=edge_head=='constant')
            self.reconstructor=InteractionEdgeHead(features,relations,constant_query=edge_head=='constant')
        self.register_buffer('fusion_weights',(1-floor)*static_logits.softmax(0)+floor/relations)
        if fusion not in ('fixed','adaptive'):raise ValueError('Invalid fusion mode')
        self.fusion_mode=fusion
        # Preserve edge-head initialization and RNG schedule in paired controls.
        with torch.random.fork_rng(devices=[]):
            self.relation_fusion=(SharedQueryFusion(backbone.encoders[0].local.out_channels,
                backbone.intent.mlp[-1].out_features) if fusion=='adaptive' else None)
        self.delete_fraction,self.add_fraction=delete_fraction,add_fraction
        self.mode='learned_dual_view'
        if search_mode not in ('embedding','prototype'):raise ValueError('Invalid search mode')
        if search_mode=='prototype' and fusion!='fixed':
            raise ValueError('Prototype v1 uses fixed relation fusion')
        for value in (prototype_anchor_weight,prototype_consistency_weight,query_prior_weight):
            if not np.isfinite(value) or value<0:raise ValueError('Invalid prototype loss weight')
        self.search_mode=search_mode;self.intent_search=None
        self.prototype_anchor_weight=float(prototype_anchor_weight)
        self.prototype_consistency_weight=float(prototype_consistency_weight)
        self.query_prior_weight=float(query_prior_weight)
        self.evaluation_tag='learned_dual_view' if search_mode=='embedding' else 'intent_prototype_search'

    def initialize_intent_search(self,reference_embeddings,assignments,full_codes):
        if self.search_mode!='prototype':raise ValueError('Prototype search is disabled')
        d=np.asarray(assignments,dtype=np.float32)
        z=np.asarray(reference_embeddings,dtype=np.float32)
        centers=(d.T@z)/np.maximum(d.sum(0)[:,None],1e-8)
        with torch.random.fork_rng(devices=[]):
            self.intent_search=QueryPrototypeDistribution(self.backbone.intent.mlp[0].in_features,
                centers,d,observed_neighborhoods(d,full_codes)).to(self.fusion_weights.device)

    def prepare_intent_search_checkpoint(self,state):
        """Create the head before strict loading; all reference buffers are checkpointed."""
        if self.search_mode!='prototype':return
        with torch.random.fork_rng(devices=[]):
            self.intent_search=QueryPrototypeDistribution(self.backbone.intent.mlp[0].in_features,
                state['intent_search.centers'].cpu(),state['intent_search.assignments'].cpu(),
                state['intent_search.neighborhoods'].cpu()).to(self.fusion_weights.device)

    def phase_modules(self):
        return {'attack':[self.adversary], 'repair':[self.reconstructor],
                'encoder':[self.backbone]+([self.relation_fusion] if self.relation_fusion is not None else [])
                    +([self.intent_search] if self.intent_search is not None else [])}

    def export_reconstruction_state(self):
        if self.candidate_policy not in ('idbr_semantic','idbr_semantic_capped','qidbr','qidbr_balanced'):return None
        if self.idbr_assignments is None:raise RuntimeError('Missing IDBR prototype state')
        pools=self.qidbr_semantic_pools
        saved_pools=(None if pools is None else [dict(visible_codes=torch.from_numpy(p['visible_codes'].copy()),
            budget=int(p['budget'])) for p in pools])
        return dict(version=1,assignments=torch.from_numpy(self.idbr_assignments.copy()),
                    metadata=self.idbr_metadata,
                    qidbr_semantic_pools=saved_pools)

    def restore_reconstruction_state(self,state):
        if self.candidate_policy not in ('idbr_semantic','idbr_semantic_capped','qidbr','qidbr_balanced'):
            if state is not None:raise ValueError('Unexpected IDBR state for another candidate policy')
            return
        from idbr_reconstruction import _digest
        if state is None or state.get('version')!=1:raise ValueError('Missing/invalid IDBR checkpoint state')
        d=state['assignments'].detach().cpu().numpy().astype(np.float32,copy=True)
        meta=state['metadata']
        if (d.ndim!=2 or d.shape[1]<2 or not np.isfinite(d).all() or (d<0).any()
            or not np.allclose(d.sum(1),1,atol=1e-5)
            or meta['assignments_sha256']!=_digest(d).hex()):
            raise ValueError('Invalid IDBR memberships/checksum')
        self.idbr_assignments=d;self.idbr_metadata=meta
        pools=state.get('qidbr_semantic_pools')
        self.qidbr_semantic_pools=(None if pools is None else [dict(
            visible_codes=p['visible_codes'].detach().cpu().numpy().astype(np.int64,copy=True),
            budget=int(p['budget'])) for p in pools])
        self.idbr_candidate_cache.entries.clear()
        self.qidbr_pool_cache.clear()
        self.qidbr_context_cache.clear()

    def phase_parameters(self):
        return {name:[p for module in modules for p in module.parameters()]
                for name,modules in self.phase_modules().items()}

    def activate(self,phase):
        if phase not in ('attack','repair','encoder'): raise ValueError(phase)
        for name,modules in self.phase_modules().items():
            for module in modules:
                module.train(name==phase)
                for parameter in module.parameters():
                    parameter.grad=None; parameter.requires_grad_(name==phase)

    def restore(self):
        for p in self.parameters(): p.requires_grad_(True)

    def encode(self,x,upper,weights,q,return_weights=False,return_distribution=False,apply_search=True):
        intent=self.backbone.intent(x[q]); zs=[]
        for encoder,edge,weight in zip(self.backbone.encoders,upper,weights):
            zs.append(encoder(x,torch.cat([edge,edge.flip(0)],1),torch.cat([weight,weight]),intent))
        raw=torch.stack([F.normalize(z,dim=-1)@F.normalize(z,dim=-1)[q] for z in zs])
        bg=torch.cat([raw[:,:q],raw[:,q+1:]],1)
        scores=(raw-bg.mean(1,keepdim=True))/bg.std(1,unbiased=False,keepdim=True).clamp_min(self.backbone.score_floor)
        alpha=(self.fusion_weights if self.relation_fusion is None else
               self.relation_fusion(intent,torch.stack([z[q] for z in zs]),bg,self.fusion_weights))
        fused=(scores*alpha[:,None]).sum(0)
        distribution=None
        if self.search_mode=='prototype' and apply_search:
            if self.intent_search is None:raise RuntimeError('Missing prototype search state')
            distribution=self.intent_search(x,zs,q)
            if not self.training:
                self.last_query_distribution=distribution['query'].detach().cpu().tolist()
            match=distribution['match'];background=torch.cat([match[:q],match[q+1:]])
            fused=(match-background.mean())/background.std(unbiased=False).clamp_min(self.backbone.score_floor)
        if return_distribution:return fused,zs,distribution
        return (fused,zs,alpha) if return_weights else (fused,zs)

    def attack_graph(self,x,upper,full_codes,q):
        weights,hidden,diagnostics=[],[],[]
        for r,edge in enumerate(upper):
            degree=degree_from_codes(full_codes[r],len(x),x.device)
            if self.edge_head=='directional':
                forward,reverse=self.adversary.directional_logits(x,q,edge,degree,r)
                logits=torch.sigmoid(forward)-torch.sigmoid(reverse)
                selection=logits.abs()
                diagnostics.append(dict(
                    mean_abs_disagreement=float(selection.detach().mean()) if len(selection) else 0.,
                    selected_mean_abs_disagreement=0.,directional=True))
            else:
                logits=self.adversary(x,q,edge,degree,r)
                selection=logits
                diagnostics.append(dict(mean_abs_disagreement=None,selected_mean_abs_disagreement=None,directional=False))
            disagreement=selection if self.edge_head=='directional' else None
            if self.attack_policy=='random':
                rng=np.random.default_rng(np.random.SeedSequence([self.policy_seed,self.attack_round,int(q),r]))
                selection=logits.new_tensor(rng.random(len(logits)))
            if self.node_delete_fraction is None:
                w,indices=deletion_weights(selection,self.delete_fraction)
            else:
                w,indices,audit=constrained_deletion_weights(selection,edge,len(x),
                    self.delete_fraction,self.node_delete_fraction)
                diagnostics[-1].update(audit)
            weights.append(w)
            if self.edge_head=='directional':
                value=disagreement[torch.as_tensor(indices,device=selection.device)]
                diagnostics[-1]['selected_mean_abs_disagreement']=float(value.mean()) if len(value) else 0.
            a=edge.detach().cpu().numpy()
            hidden.append(np.sort(np.minimum(a[0,indices],a[1,indices]).astype(np.int64)*len(x)
                                  +np.maximum(a[0,indices],a[1,indices])))
        self.last_attack_diagnostics=diagnostics
        self.last_cross_relation_audit=cross_relation_audit(upper,hidden,len(x))
        return weights,hidden

    def repair_inputs(self,x,upper,full_codes,proposals,hidden,q=None):
        """Build visible structure first. Head never receives hidden codes."""
        result=[]
        features=x.detach().cpu().numpy() if self.candidate_policy!='legacy' else None
        for r,(edge,full,removed) in enumerate(zip(upper,full_codes,hidden)):
            visible=np.setdiff1d(full,removed,assume_unique=True)
            base=np.setdiff1d(pair_codes(edge,len(x)),removed,assume_unique=True)
            candidates=reconstruction_candidates(proposals,visible)
            audit=dict(policy=self.candidate_policy,matched_budget=len(candidates))
            if self.candidate_policy=='visible_sparse':
                candidates,diagnostics=self.candidate_cache.get(features,visible,base,len(candidates),self.candidate_topk)
                audit.update(diagnostics)
            elif self.candidate_policy in ('idbr_semantic','idbr_semantic_capped','qidbr','qidbr_balanced'):
                if self.idbr_assignments is None:
                    raise RuntimeError('IDBR semantic candidates require frozen shared prototypes')
                if len(self.idbr_assignments)!=len(x):raise ValueError('IDBR node count mismatch')
                if self.candidate_policy in ('qidbr','qidbr_balanced'):
                    if q is None:raise ValueError('Q-IDBR candidate generation requires a query node')
                    if self.qidbr_semantic_pools is None:
                        raise RuntimeError('Missing Q-IDBR relation context')
                    pool_state=self.qidbr_semantic_pools[r]
                    pool_budget=max(pool_state['budget'],len(candidates)) if np.array_equal(pool_state['visible_codes'],full) else len(candidates)
                    pool_key=(_digest(self.idbr_assignments),_digest(visible),pool_budget,self.candidate_topk)
                    semantic_pool=self.qidbr_pool_cache.get(pool_key)
                    if semantic_pool is None:
                        semantic_pool=idbr_semantic_candidates(self.idbr_assignments,visible,
                            pool_budget,topk=self.candidate_topk,return_pool=True)[0]
                        semantic_pool.setflags(write=False)
                        if len(self.qidbr_pool_cache)>=16:self.qidbr_pool_cache.pop(next(iter(self.qidbr_pool_cache)))
                        self.qidbr_pool_cache[pool_key]=semantic_pool
                    candidates,diagnostics=qidbr_candidates(self.idbr_assignments,visible,proposals,
                        features,q,len(candidates),topk=self.candidate_topk,
                        semantic_codes=semantic_pool,source_balance=self.candidate_policy=='qidbr_balanced',
                        rank_mode=self.candidate_rank,context_cache=self.qidbr_context_cache)
                    audit.update(diagnostics,prototype_metadata=self.idbr_metadata)
                else:
                    candidates,diagnostics=self.idbr_candidate_cache.get(
                        self.idbr_assignments,visible,len(candidates),self.candidate_topk,
                        endpoint_cap=self.candidate_policy=='idbr_semantic_capped')
                    audit.update(diagnostics,prototype_metadata=self.idbr_metadata)
            result.append(dict(base=edges_from_codes(base,len(x),x.device),
                candidates=edges_from_codes(candidates,len(x),x.device),codes=candidates,
                degree=degree_from_codes(visible,len(x),x.device),candidate_audit=audit))
        return result

    def repair_graph(self,x,q,inputs):
        upper,weights,logits=[],[],[]
        for r,item in enumerate(inputs):
            score=self.reconstructor(x,q,item['candidates'],item['degree'],r)
            # Budget relative to visible encoder edge count, not all dense paths.
            added=addition_weights(score,self.add_fraction*item['base'].shape[1])
            if self.repair_policy=='uniform' and len(added):
                # Same learned total mass, remove candidate-specific allocation.
                added=added.mean().expand_as(added)
            upper.append(torch.cat([item['base'],item['candidates']],1))
            weights.append(torch.cat([x.new_ones(item['base'].shape[1]),added]))
            logits.append(score)
        return upper,weights,logits

    def forward(self,x,graph,q):
        upper,full_codes,proposals=graph
        hidden=[np.empty(0,dtype=np.int64) for _ in upper]
        inputs=self.repair_inputs(x,upper,full_codes,proposals,hidden,q=q)
        repaired,weights,_=self.repair_graph(x,q,inputs)
        scores,zs,alpha=self.encode(x,repaired,weights,q,return_weights=True)
        return scores,alpha,zs


def make_dual_optimizers(model,encoder_lr=1e-5,generator_lr=1e-3,fusion_lr=None):
    """Keep pretrained backbone and new fusion head in distinct LR groups.

    None preserves the historical shared learning rate and optimizer grouping.
    Fusion remains in the encoder phase, with no fourth optimization step.
    """
    rates=[encoder_lr,generator_lr]+([] if fusion_lr is None else [fusion_lr])
    if not all(np.isfinite(rate) and rate>0 for rate in rates):raise ValueError('Invalid learning rate')
    groups=model.phase_parameters()
    opts={k:torch.optim.Adam(groups[k],lr=generator_lr,weight_decay=1e-4) for k in ('attack','repair')}
    encoder_groups=groups['encoder']
    if model.relation_fusion is not None and fusion_lr is not None:
        encoder_groups=[{'params':list(model.backbone.parameters()),'lr':encoder_lr},
                        {'params':list(model.relation_fusion.parameters()),'lr':fusion_lr}]
    if model.intent_search is not None:
        encoder_groups=[{'params':list(model.backbone.parameters()),'lr':encoder_lr},
                        {'params':list(model.intent_search.parameters()),'lr':generator_lr}]
    opts['encoder']=torch.optim.Adam(encoder_groups,lr=encoder_lr,weight_decay=1e-4)
    return opts


def training_step(model,optimizers,x,graph,q,target,step,node_sample,
                  recovery_weight=.1,contrast_weight=.1,branch_weight=.01):
    upper,full_codes,proposals=graph
    log={}
    model.attack_round=int(step)
    def update(phase,loss):
        if not torch.isfinite(loss): raise RuntimeError('Nonfinite '+phase+' loss')
        loss.backward()
        active=[p for group in optimizers[phase].param_groups for p in group['params']]
        if any(p.grad is not None and not torch.isfinite(p.grad).all() for p in active):
            raise RuntimeError('Nonfinite '+phase+' gradient')
        norm=torch.nn.utils.clip_grad_norm_(active,5.)
        log[phase+'_gradient']=float(norm); log[phase+'_loss']=float(loss.detach())
        if phase=='encoder' and model.relation_fusion is not None:
            log['fusion_gradient_after_clip']=sum(float(p.grad.detach().square().sum())
                for p in model.relation_fusion.parameters() if p.grad is not None)**.5
        optimizers[phase].step()

    model.activate('attack')
    weights,hidden=model.attack_graph(x,upper,full_codes,q)
    first_attack_diagnostics=model.last_attack_diagnostics
    attack_score,_=model.encode(x,upper,weights,q)
    attack_rank=ranking_loss(attack_score,target)
    if model.attack_policy=='learned' and any(len(v) for v in hidden):
        update('attack',-attack_rank)
    else:
        log.update(attack_gradient=0.,attack_loss=-float(attack_rank.detach()))
    log['attack_rank']=float(attack_rank.detach())
    log['attack_update_skipped']=model.attack_policy=='learned' and not any(len(v) for v in hidden)
    del attack_score,attack_rank,weights

    # Recompute the current attack after its update. Reconstruction never sees
    # removed edge scores/IDs; only the graph builder and target builder do.
    with torch.no_grad():
        weights,hidden=model.attack_graph(x,upper,full_codes,q)
    log['attack_view']=[dict(before_generator_update=a,after_generator_update=b)
        for a,b in zip(first_attack_diagnostics,model.last_attack_diagnostics)]
    log['deleted_edges']=[len(v) for v in hidden]
    log['cross_relation_attack']=model.last_cross_relation_audit
    repair_hidden=hidden if step%2 else [np.empty(0,dtype=np.int64) for _ in upper]
    inputs=model.repair_inputs(x,upper,full_codes,proposals,repair_hidden,q=q)
    model.activate('repair')
    repaired,rweights,rlogits=model.repair_graph(x,q,inputs)
    repair_score,_=model.encode(x,repaired,rweights,q)
    rank=ranking_loss(repair_score,target)
    auxiliary=[]; covered=[]
    for logits,item,removed in zip(rlogits,inputs,repair_hidden):
        loss,count=recovery_auxiliary(logits,item['codes'],removed)
        auxiliary.append(loss); covered.append(count)
    aux=torch.stack(auxiliary).mean()
    log.update(repair_from='adversarial' if step%2 else 'observed',
               repair_rank=float(rank.detach()),recovery_aux=float(aux.detach()),
               hidden_candidate_coverage=covered,candidate_count=[len(i['codes']) for i in inputs],
               added_mass=[float(w[i['base'].shape[1]:].detach().sum()) for w,i in zip(rweights,inputs)])
    log['candidate_audit']=[i['candidate_audit'] for i in inputs]
    log['hidden_candidate_coverage_ratio']=[c/len(h) if len(h) else None for c,h in zip(covered,repair_hidden)]
    update('repair',rank+recovery_weight*aux)
    del repaired,rweights,rlogits,repair_score,rank,aux,auxiliary

    model.activate('encoder')
    with torch.no_grad():
        repaired,rweights,_=model.repair_graph(x,q,inputs)
    # Generator outputs are detached in the representation stage. Intent learns
    # through encoders, not through a frozen edge selection policy.
    sa,za,da=model.encode(x,upper,[w.detach() for w in weights],q,return_distribution=True)
    sr,zr,dr=model.encode(x,repaired,[w.detach() for w in rweights],q,return_distribution=True)
    rank=.5*(ranking_loss(sa,target)+ranking_loss(sr,target))
    observed_rank=rank.new_zeros(())
    if model.observed_rank_weight:
        so,_=model.encode(x,upper,[x.new_ones(e.shape[1]) for e in upper],q)
        observed_rank=ranking_loss(so,target)
    extra=rank.new_zeros(())
    if model.search_mode=='prototype':
        contrast=.5*(multi_positive_match_loss(da['match'],target)+multi_positive_match_loss(dr['match'],target))
        anchor,consistency,query_prior=model.intent_search.regularizers(da,dr,node_sample)
        extra=model.prototype_anchor_weight*anchor+model.prototype_consistency_weight*consistency+model.query_prior_weight*query_prior
        entropy=lambda p:-(p*p.clamp_min(1e-8).log()).sum(-1)
        log.update(prototype_anchor=float(anchor.detach()),prototype_consistency=float(consistency.detach()),
            query_prior_loss=float(query_prior.detach()),query_entropy=float(entropy(da['query']).detach()),
            prototype_node_entropy=float(entropy(dr['nodes'][node_sample]).mean().detach()),
            prototype_usage=dr['nodes'][node_sample].mean(0).detach().cpu().tolist(),
            prototype_match_std=float(dr['match'].detach().std(unbiased=False)))
    else:
        contrast=torch.stack([multi_positive_contrast(a,b,q,target) for a,b in zip(za,zr)]).mean()
    branch=torch.stack([branch_regularizer(a[node_sample],b[node_sample]) for a,b in zip(za,zr)]).mean()
    update('encoder',rank+model.observed_rank_weight*observed_rank+contrast_weight*contrast+branch_weight*branch+extra)
    log.update(encoder_rank=float(rank.detach()),observed_rank=float(observed_rank.detach()),
               observed_rank_weight=model.observed_rank_weight,
               contrast=float(contrast.detach()),branch=float(branch.detach()))
    model.restore()
    return log
