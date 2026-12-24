"""Frozen-encoder fusion trained on community pseudo ranking, never identity CE."""
import torch
from torch import nn
from torch.nn import functional as F


class EvidenceFusion(nn.Module):
    def __init__(self, relations, features, hidden, intent_dim, mode='query', floor=.2):
        super().__init__()
        if mode not in ('static','query') or not 0<=floor<1:
            raise ValueError('Invalid fusion settings')
        self.mode,self.floor=mode,floor
        self.logits=nn.Parameter(torch.zeros(relations))
        if mode=='query':
            self.attribute=nn.Linear(features,32,bias=False)
            self.intent=nn.Linear(intent_dim,32,bias=False)
            self.key=nn.Sequential(nn.LayerNorm(hidden),nn.Linear(hidden,32))
            self.evidence=nn.Linear(6,32,bias=False)
            self.relation=nn.Parameter(torch.zeros(relations,32))
            self.readout=nn.Linear(32,1,bias=False)
            nn.init.zeros_(self.readout.weight)

    def forward(self,attributes,queries,intents,evidence):
        logits=self.logits.expand(len(attributes),-1)
        if self.mode=='query':
            context=self.attribute(F.normalize(attributes,dim=-1))+self.intent(F.normalize(intents,dim=-1))
            key=self.key(queries)+self.evidence(evidence)+self.relation
            logits=logits+self.readout(torch.tanh(key+context[:,None])).squeeze(-1)
        weights=torch.softmax(logits,dim=-1)
        return (1-self.floor)*weights+self.floor/weights.shape[-1]


@torch.no_grad()
def extract_evidence(model,x,edges,q):
    """Read only current observed features/graph. Exclude q from score statistics."""
    model.eval()
    equal,_,zs=model(x,edges,q)
    norm=[F.normalize(z,dim=-1) for z in zs]
    raw=torch.stack([z@z[q] for z in norm])
    bg=torch.cat([raw[:,:q],raw[:,q+1:]],dim=1)
    std=bg.std(1,unbiased=False,keepdim=True)
    scores=(raw-bg.mean(1,keepdim=True))/std.clamp_min(model.score_floor)
    torch.testing.assert_close(scores.mean(0),equal,atol=2e-6,rtol=2e-6)
    calibrated=torch.cat([scores[:,:q],scores[:,q+1:]],dim=1)
    top=calibrated.topk(min(32,calibrated.shape[1]),dim=1).values
    quant=torch.quantile(calibrated,calibrated.new_tensor([.1,.5,.9]),dim=1).T
    evidence=torch.cat([std,quant,top.mean(1,keepdim=True),top[:,:1]-top[:,-1:]],dim=1)
    return dict(scores=scores.cpu(),queries=torch.stack([z[q] for z in zs]).cpu(),
                intents=model.intent(x[q]).cpu(),evidence=evidence.cpu(),attributes=x[q].cpu())


class CachedFusion(nn.Module):
    """Same evaluation interface as JointRelationModel; no repeated encoder calls."""
    def __init__(self,cache,head,mode,device):
        super().__init__()
        self.cache,self.head,self.mode,self.device=cache,head,mode,device
    def forward(self,x,edges,q):
        item=self.cache[int(q)];scores=item['scores'].to(self.device)
        if self.head is None: weights=scores.new_full((len(scores),),1/len(scores))
        else:
            weights=self.head(*[item[k].to(self.device).unsqueeze(0)
                               for k in ('attributes','queries','intents','evidence')])[0]
        return (scores*weights[:,None]).sum(0),weights,[]


class JointEvidenceFusion(nn.Module):
    """Live, differentiable counterpart of CachedFusion for joint fine-tuning.

    Score statistics exclude the query. Evidence gradients are retained; no
    frozen cache enters training. The backbone must use equal fusion internally.
    """
    def __init__(self,backbone,head):
        super().__init__()
        if backbone.mode!='equal' or head.mode!='query':
            raise ValueError('Expected equal backbone and query evidence head')
        self.backbone,self.head=backbone,head
        self.mode='joint_query'

    def forward(self,x,edges,q):
        _,_,zs=self.backbone(x,edges,q)
        norm=[F.normalize(z,dim=-1) for z in zs]
        raw=torch.stack([z@z[q] for z in norm])
        bg=torch.cat([raw[:,:q],raw[:,q+1:]],dim=1)
        std=bg.std(1,unbiased=False,keepdim=True)
        scores=(raw-bg.mean(1,keepdim=True))/std.clamp_min(self.backbone.score_floor)
        # Older PyTorch CUDA quantile/top-k backward uses nondeterministic
        # scatter-add. CPU statistics keep autograd connected and deterministic;
        # only this small R x N score tensor moves, never the encoder activations.
        calibrated=torch.cat([scores[:,:q],scores[:,q+1:]],dim=1).cpu()
        top=calibrated.topk(min(32,calibrated.shape[1]),dim=1).values
        quant=torch.quantile(calibrated,calibrated.new_tensor([.1,.5,.9]),dim=1).T
        evidence=torch.cat([std.cpu(),quant,top.mean(1,keepdim=True),top[:,:1]-top[:,-1:]],dim=1).to(x.device)
        weights=self.head(x[q:q+1],torch.stack([z[q] for z in zs])[None],
                          self.backbone.intent(x[q])[None],evidence[None])[0]
        return (scores*weights[:,None]).sum(0),weights,zs
