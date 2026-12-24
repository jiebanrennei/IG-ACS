"""
多关系图编码 + 意图条件化关系注意力融合 (ICRA)

每条 meta-path (关系) 用一个独立的 HII-GNN 编码, 再用 ICRA 把 R 个关系视图
融合成单一节点表示。

ICRA: 关系权重 = softmax_r( q·(W_k·z_r + rel_emb_r) / √d ), 其中 q = W_q·intent。
权重是 (意图, 节点) 的函数。CLUHCS论文的语义权重也可随节点变化，
不能从其打分参数固定推断所有节点权重相同；是否显式依赖外部搜索查询应另行比较。
本模块用于MultiRelationEncoder；当前LearnedDualView入口未调用本模块。
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from hii_gnn import HierarchicalIntentInjectedGNN


class IntentConditionedRelationAttention(nn.Module):
    """意图条件化关系注意力 (ICRA)。

    forward(zs, intent) -> (fused[N,H], alpha[R,N,heads])
      zs: 长度 R 的列表, 每个 [N, num_hidden]
      intent: [intent_dim]
    """

    def __init__(self, num_hidden, intent_dim, num_relations, heads=4,
                 attn_dim=128):
        super().__init__()
        assert attn_dim % heads == 0, "attn_dim 必须能整除 heads"
        assert num_hidden % heads == 0, "num_hidden 必须能整除 heads"
        self.num_hidden = num_hidden
        self.num_relations = num_relations
        self.heads = heads
        self.attn_dim = attn_dim
        self.d_h = attn_dim // heads          # 每头打分维度
        self.v_h = num_hidden // heads        # 每头取值维度

        self.W_q = nn.Linear(intent_dim, attn_dim)
        self.W_k = nn.Linear(num_hidden, attn_dim)
        self.rel_emb = nn.Parameter(torch.empty(num_relations, attn_dim))
        self._reset()

    def _reset(self):
        nn.init.xavier_uniform_(self.W_q.weight)
        nn.init.zeros_(self.W_q.bias)
        nn.init.xavier_uniform_(self.W_k.weight)
        nn.init.zeros_(self.W_k.bias)
        nn.init.normal_(self.rel_emb, std=0.02)

    def forward(self, zs, intent, relation_bias=None):
        R = self.num_relations
        Z = torch.stack(zs, dim=0)                      # [R, N, H]
        N = Z.size(1)

        # query: 意图 -> [heads, d_h]
        q = self.W_q(intent).view(self.heads, self.d_h)

        # key: 节点表示 + 关系嵌入 -> [R, N, heads, d_h]
        K = self.W_k(Z) + self.rel_emb.unsqueeze(1)     # [R, N, attn_dim]
        K = K.view(R, N, self.heads, self.d_h)

        # 打分 + 对关系维 softmax
        scores = torch.einsum('hd,rnhd->rnh', q, K)     # [R, N, heads]
        scores = scores / (self.d_h ** 0.5)
        if relation_bias is not None:
            scores = scores + relation_bias.unsqueeze(-1)
        alpha = F.softmax(scores, dim=0)                # [R, N, heads]

        # 加权融合: 每头在 num_hidden/heads 分块上独立选关系组合
        Z_h = Z.view(R, N, self.heads, self.v_h)        # [R, N, heads, v_h]
        fused = (alpha.unsqueeze(-1) * Z_h).sum(dim=0)  # [N, heads, v_h]
        fused = fused.reshape(N, self.num_hidden)       # [N, H]
        return fused, alpha


class _RelationTransformerBlock(nn.Module):
    def __init__(self, num_hidden, heads=4, drop_p=0.0):
        super().__init__()
        self.attn = nn.MultiheadAttention(
            embed_dim=num_hidden, num_heads=heads, dropout=drop_p,
            batch_first=True)
        self.norm1 = nn.LayerNorm(num_hidden)
        self.norm2 = nn.LayerNorm(num_hidden)
        self.ffn = nn.Sequential(
            nn.Linear(num_hidden, num_hidden * 4),
            nn.GELU(),
            nn.Dropout(drop_p),
            nn.Linear(num_hidden * 4, num_hidden),
            nn.Dropout(drop_p),
        )

    def forward(self, tokens):
        attn_out, _ = self.attn(tokens, tokens, tokens, need_weights=False)
        tokens = self.norm1(tokens + attn_out)
        tokens = self.norm2(tokens + self.ffn(tokens))
        return tokens


class IntentConditionedRelationTransformer(nn.Module):
    def __init__(self, num_hidden, intent_dim, num_relations, heads=4,
                 num_layers=1, drop_p=0.0):
        super().__init__()
        assert num_hidden % heads == 0, "num_hidden 必须能整除 heads"
        self.num_hidden = num_hidden
        self.num_relations = num_relations
        self.heads = heads
        self.d_h = num_hidden // heads

        self.intent_proj = nn.Linear(intent_dim, num_hidden)
        self.rel_emb = nn.Parameter(torch.empty(num_relations, num_hidden))
        self.blocks = nn.ModuleList([
            _RelationTransformerBlock(num_hidden, heads=heads, drop_p=drop_p)
            for _ in range(num_layers)
        ])
        self.W_q = nn.Linear(num_hidden, num_hidden)
        self.W_k = nn.Linear(num_hidden, num_hidden)
        self._reset()

    def _reset(self):
        nn.init.xavier_uniform_(self.intent_proj.weight)
        nn.init.zeros_(self.intent_proj.bias)
        nn.init.normal_(self.rel_emb, std=0.02)
        nn.init.xavier_uniform_(self.W_q.weight)
        nn.init.zeros_(self.W_q.bias)
        nn.init.xavier_uniform_(self.W_k.weight)
        nn.init.zeros_(self.W_k.bias)

    def forward(self, zs, intent):
        R = self.num_relations
        Z = torch.stack(zs, dim=0)
        N = Z.size(1)
        rel_tokens = Z.permute(1, 0, 2) + self.rel_emb.unsqueeze(0)
        intent_token = self.intent_proj(intent).view(1, 1, self.num_hidden).expand(N, 1, -1)
        tokens = torch.cat([intent_token, rel_tokens], dim=1)
        for block in self.blocks:
            tokens = block(tokens)

        intent_out = tokens[:, 0]
        rel_out = tokens[:, 1:]
        q = self.W_q(intent_out).view(N, self.heads, self.d_h)
        k = self.W_k(rel_out).view(N, R, self.heads, self.d_h)
        scores = torch.einsum('nhd,nrhd->rnh', q, k) / (self.d_h ** 0.5)
        alpha = F.softmax(scores, dim=0)
        v = rel_out.reshape(N, R, self.heads, self.d_h).permute(1, 0, 2, 3)
        fused = (alpha.unsqueeze(-1) * v).sum(dim=0).reshape(N, self.num_hidden)
        return fused, alpha


class MultiRelationEncoder(nn.Module):
    """R 个独立 HII-GNN 编码器 + ICRA 融合。

    forward(x, edge_index_list, edge_weight_list, intent) -> [N, num_hidden]
    与 Encoder / HII-GNN 的 4 参签名对齐, 但第 2/3 参为 list。
    """

    def __init__(self, in_channels, num_hidden, activation, intent_dim,
                 num_relations, num_layers=2, heads=4, icra_heads=4,
                 icra_dim=128, drop_p=0.0, relation_fusion='icra',
                 evidence_feedback=False, feedback_fraction=0.2, feedback_strength=0.2, path_provider=None,
                 feedback_policy='legacy', feedback_min_support=.6, feedback_margin=.1):
        super().__init__()
        self.num_relations = num_relations
        self.feedback_query = None
        self.feedback_scale = 1.0
        self.feedback = None
        self.rank_adapter = None
        self.intent_distribution = None
        self.semantic_aggregation = None
        self.semantic_scale = 0.0
        self.idbr_semantic_targets = None
        self.idbr_semantic_loss_scale = 0.0
        self.distribution_query = None
        self.distribution_scale = 0.0
        self.distribution_support = 5.0
        self.distribution_stats = {}
        if evidence_feedback:
            from evidence_feedback import QueryEvidenceFeedback
            # Optional CPU-initialized module must not shift the backbone or
            # downstream heads' RNG stream in same-seed ablations.
            with torch.random.fork_rng(devices=[]):
                self.feedback = QueryEvidenceFeedback(
                    in_channels, num_hidden, intent_dim, feedback_fraction, feedback_strength, path_provider,
                    policy=feedback_policy, min_support=feedback_min_support, margin=feedback_margin)
        self.encoders = nn.ModuleList([
            HierarchicalIntentInjectedGNN(
                in_channels, num_hidden, activation, intent_dim,
                num_layers=num_layers, heads=heads, drop_p=drop_p)
            for _ in range(num_relations)
        ])
        self.relation_fusion = relation_fusion
        if relation_fusion == 'icra':
            self.fusion = IntentConditionedRelationAttention(
                num_hidden, intent_dim, num_relations,
                heads=icra_heads, attn_dim=icra_dim)
        elif relation_fusion == 'transformer':
            self.fusion = IntentConditionedRelationTransformer(
                num_hidden, intent_dim, num_relations,
                heads=icra_heads, num_layers=1, drop_p=drop_p)
        else:
            raise ValueError(f"Unknown relation_fusion: {relation_fusion}")

    def set_feedback_query(self, query):
        self.feedback_query = query

    def set_distribution_query(self, query):
        self.distribution_query = None if query is None else int(query)

    def encode_raw_relations(self, x, edge_index_list, edge_weight_list, intent):
        """Raw HII embeddings for edge heads/candidate refresh; no semantic mixing."""
        zs = []
        for r in range(self.num_relations):
            ew = edge_weight_list[r] if edge_weight_list is not None else None
            zs.append(self.encoders[r](x, edge_index_list[r], ew, intent))
        return zs

    def encode_per_relation(self, x, edge_index_list, edge_weight_list, intent):
        """Return raw zs for compatibility, plus fusion of enhanced relations."""
        raw_zs = self.encode_raw_relations(x, edge_index_list, edge_weight_list, intent)
        zs = (self.semantic_aggregation.apply(raw_zs, self.semantic_scale)
              if self.semantic_aggregation is not None else raw_zs)
        if (self.intent_distribution is not None and self.distribution_query is not None
                and self.distribution_scale != 0):
            if self.relation_fusion != 'icra':
                raise ValueError('IDBR relation bias requires ICRA')
            bias = self.intent_distribution.query_bias(self.distribution_query,
                zs[0].device, zs[0].dtype, self.distribution_support) * self.distribution_scale
            fused, alpha = self.fusion(zs, intent, relation_bias=bias)
            with torch.no_grad():
                # Undo bias in probability space; no second encoder/fusion pass.
                old_alpha = F.softmax(alpha.clamp_min(1e-30).log() - bias.unsqueeze(-1), dim=0)
                self.distribution_stats = dict(query=self.distribution_query,
                    scale=float(self.distribution_scale), bias_abs=float(bias.abs().mean()),
                    bias_relation_spread=float((bias.max(0).values-bias.min(0).values).mean()),
                    alpha_change=float((alpha-old_alpha).abs().mean()))
        else:
            fused, alpha = self.fusion(zs, intent)
        if self.rank_adapter is not None and self.feedback_query is not None:
            from ranking_feedback import observed_features
            features = observed_features(x, zs, alpha, edge_index_list, self.feedback_query)
            fused, alpha = self.rank_adapter(zs, alpha, features, self.feedback_query)
        if self.feedback is not None:
            fused = self.feedback(x, zs, fused, intent, self.feedback_query, self.feedback_scale)
        return raw_zs, fused, alpha

    def forward(self, x, edge_index_list, edge_weight_list, intent):
        _, fused, _ = self.encode_per_relation(
            x, edge_index_list, edge_weight_list, intent)
        return fused
