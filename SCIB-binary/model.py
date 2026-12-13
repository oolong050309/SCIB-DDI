"""Binary SCIB with Motif-FGW alignment and two-sided conditional compression."""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import MessagePassing, Set2Set
from torch_geometric.utils import to_dense_batch

from features import ATOM_FEAT_DIM, BOND_FEAT_DIM

LOGVAR_MIN, LOGVAR_MAX = -10.0, 10.0


# ─────────────────────── GINEConv 消息传递层 ───────────────────────


class GINEConv(MessagePassing):
    """边特征感知的 GIN 卷积：消息 = ReLU(x_j + edge_embedding)。"""

    def __init__(self, emb_dim, edge_dim):
        super().__init__(aggr="add")
        self.mlp = nn.Sequential(
            nn.Linear(emb_dim, 2 * emb_dim),
            nn.ReLU(),
            nn.Linear(2 * emb_dim, emb_dim),
        )
        self.eps = nn.Parameter(torch.zeros(1))
        self.edge_encoder = nn.Linear(edge_dim, emb_dim)

    def forward(self, x, edge_index, edge_attr):
        edge_emb = self.edge_encoder(edge_attr)
        out = self.mlp(
            (1 + self.eps) * x
            + self.propagate(edge_index, x=x, edge_attr=edge_emb)
        )
        return out

    def message(self, x_j, edge_attr):
        return F.relu(x_j + edge_attr)


# ─────────────────────── 持久虚拟节点辅助函数 ───────────────────────


def _add_virtual_nodes_batched(x, edge_index, edge_attr, batch, edge_dim):
    """
    每个图追加 1 个虚拟节点，与图中所有真实节点双向全连接。
    VN 节点特征、新增边特征均为 0。

    Returns:
        x_aug, edge_index_aug, edge_attr_aug, num_real_nodes
    """
    num_nodes = x.size(0)
    if num_nodes == 0:
        return x, edge_index, edge_attr, 0
    device = x.device
    num_graphs = int(batch.max().item()) + 1

    vn_x = x.new_zeros(num_graphs, x.size(1))
    x_aug = torch.cat([x, vn_x], dim=0)

    vn_global = torch.arange(num_graphs, device=device, dtype=torch.long) + num_nodes
    idx = torch.arange(num_nodes, device=device, dtype=torch.long)
    vn_for_node = vn_global[batch.long()]

    ei_add1 = torch.stack([idx, vn_for_node], dim=0)
    ei_add2 = torch.stack([vn_for_node, idx], dim=0)
    edge_index_aug = torch.cat([edge_index, ei_add1, ei_add2], dim=1)

    ea_add = x.new_zeros(2 * num_nodes, edge_dim)
    edge_attr_aug = torch.cat([edge_attr, ea_add], dim=0)

    return x_aug, edge_index_aug, edge_attr_aug, num_nodes


# ─────────────────────── GINE 编码器 ───────────────────────


class GINEEncoder(nn.Module):
    """GINE with a persistent virtual node and attention across layers."""

    def __init__(self, in_dim, edge_dim, hidden_dim, num_layers=5, dropout=0.1):
        super().__init__()
        self.input_proj = nn.Linear(in_dim, hidden_dim)
        self.num_layers = num_layers
        self.convs = nn.ModuleList()
        self.bns = nn.ModuleList()
        for _ in range(num_layers):
            self.convs.append(GINEConv(hidden_dim, edge_dim))
            self.bns.append(nn.BatchNorm1d(hidden_dim))
        self.dropout = dropout
        self.edge_dim = edge_dim
        self.out_lin = nn.Linear(hidden_dim, hidden_dim)
        self.layer_attn = nn.Parameter(torch.zeros(num_layers + 1))

    def forward(self, x, edge_index, edge_attr, batch):
        if edge_attr is None:
            edge_attr = x.new_zeros(edge_index.size(1), self.edge_dim)

        num_strip = None
        if batch is not None and x.size(0) > 0:
            x, edge_index, edge_attr, num_strip = _add_virtual_nodes_batched(
                x, edge_index, edge_attr, batch, self.edge_dim
            )

        h = self.input_proj(x)
        h_list = [h]

        for conv, bn in zip(self.convs, self.bns):
            h_prev = h_list[-1]
            h = conv(h_prev, edge_index, edge_attr)
            h = bn(h)
            h = F.relu(h)
            h = F.dropout(h, p=self.dropout, training=self.training)
            h = h + h_prev

            h_list.append(h)

        h_stack = torch.stack(h_list, dim=0)
        w = F.softmax(self.layer_attn, dim=0).view(-1, 1, 1)
        h_mix = (h_stack * w).sum(0)
        h_out = self.out_lin(h_mix)

        if num_strip is not None:
            h_out = h_out[:num_strip]

        return h_out


# ─────────────────── 跨药交互（Transformer-style Cross-Attention）───────────────────


class CrossDrugBlock(nn.Module):
    """Pre-LN → Multi-Head Cross-Attention → Residual → Pre-LN → FFN → Residual"""

    def __init__(self, hidden_dim, num_heads=4, ffn_ratio=4, dropout=0.1):
        super().__init__()
        assert hidden_dim % num_heads == 0
        self.num_heads = num_heads
        self.d_k = hidden_dim // num_heads
        self.scale = self.d_k ** 0.5

        self.ln_attn = nn.LayerNorm(hidden_dim)
        self.W_Q = nn.Linear(hidden_dim, hidden_dim)
        self.W_K = nn.Linear(hidden_dim, hidden_dim)
        self.W_V = nn.Linear(hidden_dim, hidden_dim)
        self.W_O = nn.Linear(hidden_dim, hidden_dim)
        self.attn_drop = nn.Dropout(dropout)
        self.resid_drop1 = nn.Dropout(dropout)

        self.ln_ffn = nn.LayerNorm(hidden_dim)
        self.ffn = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim * ffn_ratio),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim * ffn_ratio, hidden_dim),
            nn.Dropout(dropout),
        )

    def _cross_attend(self, h_src, h_tgt, mask_tgt):
        B, N_s, D = h_src.shape
        _, N_t, _ = h_tgt.shape
        H = self.num_heads
        d_k = self.d_k

        Q = self.W_Q(h_src).view(B, N_s, H, d_k).transpose(1, 2)
        K = self.W_K(h_tgt).view(B, N_t, H, d_k).transpose(1, 2)
        V = self.W_V(h_tgt).view(B, N_t, H, d_k).transpose(1, 2)

        attn = torch.matmul(Q, K.transpose(-2, -1)) / self.scale
        attn = attn.masked_fill(~mask_tgt[:, None, None, :], float('-inf'))
        attn = F.softmax(attn, dim=-1)
        attn = attn.masked_fill(attn.isnan(), 0.0)
        attn = self.attn_drop(attn)

        out = torch.matmul(attn, V)
        out = out.transpose(1, 2).contiguous().view(B, N_s, D)
        return self.W_O(out)

    def forward(self, h_src, h_tgt, mask_tgt):
        h_norm = self.ln_attn(h_src)
        h_src = h_src + self.resid_drop1(self._cross_attend(h_norm, h_tgt, mask_tgt))
        h_src = h_src + self.ffn(self.ln_ffn(h_src))
        return h_src


class CrossDrugAttention(nn.Module):
    """
    堆叠 num_layers 个 CrossDrugBlock，双向交叉；输出 [orig∥updated] 投影到 2d。
    """

    def __init__(self, hidden_dim, num_heads=4, num_layers=2,
                 ffn_ratio=4, attn_dropout=0.1):
        super().__init__()
        self.blocks = nn.ModuleList([
            CrossDrugBlock(hidden_dim, num_heads, ffn_ratio, attn_dropout)
            for _ in range(num_layers)
        ])
        self.final_ln = nn.LayerNorm(hidden_dim)
        self.proj = nn.Linear(hidden_dim * 2, hidden_dim * 2)

    def forward(self, h1_dense, mask1, h2_dense, mask2):
        h1_orig, h2_orig = h1_dense, h2_dense
        for block in self.blocks:
            h1_new = block(h1_dense, h2_dense, mask2)
            h2_new = block(h2_dense, h1_dense, mask1)
            h1_dense, h2_dense = h1_new, h2_new
        h1_dense = self.final_ln(h1_dense)
        h2_dense = self.final_ln(h2_dense)
        h1_cat = self.proj(torch.cat([h1_orig, h1_dense], dim=-1))
        h2_cat = self.proj(torch.cat([h2_orig, h2_dense], dim=-1))
        return h1_cat, h2_cat


class MotifGWAlignment(nn.Module):

    def __init__(self, hidden_dim, num_motifs=6, sinkhorn_iters=2,
                 epsilon=0.2, alpha=0.7, cost_mode='fgw'):
        super().__init__()
        if cost_mode not in ('fgw', 'feature_only', 'structure_only'):
            raise ValueError(f'Unsupported motif transport cost mode: {cost_mode!r}')
        if cost_mode == 'feature_only' and not 0.0 < alpha <= 1.0:
            raise ValueError('feature_only requires 0 < alpha <= 1')
        if cost_mode == 'structure_only' and not 0.0 <= alpha < 1.0:
            raise ValueError('structure_only requires 0 <= alpha < 1')
        self.cost_mode = cost_mode
        self.num_motifs = int(num_motifs)
        self.sinkhorn_iters = int(sinkhorn_iters)
        self.epsilon = max(epsilon, 0.05)  # 确保 epsilon 不太小
        self.alpha = float(alpha)
        # Retain checkpoint keys and initialization order. SMARTS defines every assignment.
        self.register_buffer('motif_slots', torch.randn(num_motifs, hidden_dim) * 0.02)
        self.slot_proj = nn.Linear(hidden_dim, hidden_dim)
        self.final_ln = nn.LayerNorm(hidden_dim)
        self.proj = nn.Linear(hidden_dim * 2, hidden_dim * 2)
        self.register_buffer('temp', torch.tensor(1.0))

    @staticmethod
    def _resize_motif_mask(motif_mask, num_motifs):
        """把缓存里的 motif 槽位数对齐到当前模型配置。"""
        K_in = motif_mask.size(-1)
        if K_in == num_motifs:
            return motif_mask
        if K_in > num_motifs:
            return motif_mask[..., :num_motifs]
        pad = motif_mask.new_zeros(*motif_mask.shape[:-1], num_motifs - K_in)
        return torch.cat([motif_mask, pad], dim=-1)

    def _extract_motifs(self, h_dense, valid_mask, motif_mask):
        h_dense = torch.nan_to_num(h_dense, nan=0.0, posinf=10.0, neginf=-10.0)
        K = self.num_motifs
        device = h_dense.device
        valid = valid_mask.to(device=device, dtype=torch.bool)

        motif_mask = self._resize_motif_mask(
            motif_mask.to(device=device, dtype=h_dense.dtype), K,
        )
        motif_mask = motif_mask * valid.unsqueeze(-1).to(h_dense.dtype)
        motif_valid = motif_mask.sum(dim=1) > 0

        no_motif = ~motif_valid.any(dim=1)
        if no_motif.any():
            fallback = torch.zeros_like(motif_mask)
            fallback[:, :, 0] = valid.to(h_dense.dtype)
            motif_mask = torch.where(no_motif.view(-1, 1, 1), fallback, motif_mask)
            motif_valid = motif_mask.sum(dim=1) > 0

        weight_sum = motif_mask.sum(dim=1).clamp(min=1e-6)  # (B, K)
        m = torch.einsum('bnk,bnd->bkd', motif_mask, h_dense) / weight_sum.unsqueeze(-1)
        m = self.slot_proj(m)
        p = weight_sum * motif_valid.to(h_dense.dtype)
        p = p / p.sum(dim=1, keepdim=True).clamp(min=1e-6)

        a = motif_mask / motif_mask.sum(dim=-1, keepdim=True).clamp(min=1e-6)
        a = a * valid.unsqueeze(-1).to(h_dense.dtype)

        m = torch.nan_to_num(m, nan=0.0, posinf=10.0, neginf=-10.0)
        a = torch.nan_to_num(a, nan=0.0, posinf=0.0, neginf=0.0)
        p = torch.nan_to_num(p, nan=0.0, posinf=0.0, neginf=0.0)
        p = p / p.sum(dim=1, keepdim=True).clamp(min=1e-6)
        return m, a, p, motif_valid

    @staticmethod
    def _normalize_pairwise(C):
        C = torch.nan_to_num(C, nan=0.0, posinf=1e4, neginf=0.0).clamp(min=0.0)
        scale = C.detach().mean(dim=(1, 2), keepdim=True).clamp(min=1e-6)
        return (C / scale).clamp(min=0.0, max=50.0)

    def _sinkhorn(self, cost, p, q):
        eps = max(self.epsilon, 0.05)
        cost = torch.nan_to_num(cost, nan=1e4, posinf=1e4, neginf=0.0)
        cost = cost.clamp(min=0.0, max=1e4)

        p = torch.nan_to_num(p, nan=0.0, posinf=0.0, neginf=0.0).clamp(min=0.0)
        q = torch.nan_to_num(q, nan=0.0, posinf=0.0, neginf=0.0).clamp(min=0.0)
        p = p / p.sum(dim=1, keepdim=True).clamp(min=1e-6)
        q = q / q.sum(dim=1, keepdim=True).clamp(min=1e-6)

        log_p = torch.log(p.clamp(min=1e-8))
        log_q = torch.log(q.clamp(min=1e-8))
        log_T = -cost / eps
        log_T = log_T.masked_fill(p.unsqueeze(2) <= 0, -1e4)
        log_T = log_T.masked_fill(q.unsqueeze(1) <= 0, -1e4)

        for _ in range(max(self.sinkhorn_iters, 1)):
            log_T = log_T + (log_p - torch.logsumexp(log_T, dim=2)).unsqueeze(2)
            log_T = log_T + (log_q - torch.logsumexp(log_T, dim=1)).unsqueeze(1)

        T = torch.exp(log_T)
        T = T * (p.unsqueeze(2) > 0).to(T.dtype) * (q.unsqueeze(1) > 0).to(T.dtype)
        T = torch.nan_to_num(T, nan=0.0, posinf=0.0, neginf=0.0)
        total = T.sum(dim=(1, 2), keepdim=True).clamp(min=1e-6)
        target_total = (p.sum(dim=1, keepdim=True) * q.sum(dim=1, keepdim=True)).unsqueeze(-1)
        return T / total * target_total

    def _transport_plan(self, m1, m2, p1, p2):
        if self.cost_mode != 'feature_only':
            C1 = self._normalize_pairwise(torch.cdist(m1, m1, p=2).pow(2))
            C2 = self._normalize_pairwise(torch.cdist(m2, m2, p=2).pow(2))
        if self.cost_mode != 'structure_only':
            feat_cost = torch.cdist(
                F.normalize(m1, dim=-1),
                F.normalize(m2, dim=-1),
                p=2,
            ).pow(2)
            feat_cost = torch.nan_to_num(feat_cost, nan=1e4, posinf=1e4, neginf=0.0)
            feat_cost = feat_cost.clamp(min=0.0, max=50.0)

        T = p1.unsqueeze(2) * p2.unsqueeze(1)
        alpha = min(max(self.alpha, 0.0), 1.0)
        for _ in range(max(self.sinkhorn_iters, 1)):
            if self.cost_mode == 'feature_only':
                # Keep the feature coefficient and entropy temperature fixed.
                # Setting alpha=1 instead would also rescale the feature cost.
                cost = alpha * feat_cost
            else:
                c1_sq = C1.pow(2)
                c2_sq = C2.pow(2)
                const1 = torch.bmm(c1_sq, p1.unsqueeze(-1)).squeeze(-1).unsqueeze(2)
                const2 = torch.bmm(c2_sq, p2.unsqueeze(-1)).squeeze(-1).unsqueeze(1)
                gw_cost = const1 + const2 - 2.0 * torch.bmm(torch.bmm(C1, T), C2.transpose(1, 2))
                gw_cost = torch.nan_to_num(gw_cost, nan=1e4, posinf=1e4, neginf=0.0)
                gw_cost = gw_cost.clamp(min=0.0, max=1e4)
                if self.cost_mode == 'structure_only':
                    cost = (1.0 - alpha) * gw_cost
                else:
                    cost = alpha * feat_cost + (1.0 - alpha) * gw_cost
            T = self._sinkhorn(cost, p1, p2)
        return T

    def forward(self, h1_dense, mask1, h2_dense, mask2, motif_mask1, motif_mask2):
        h1_dense = torch.nan_to_num(h1_dense, nan=0.0, posinf=10.0, neginf=-10.0)
        h2_dense = torch.nan_to_num(h2_dense, nan=0.0, posinf=10.0, neginf=-10.0)
        h1_orig, h2_orig = h1_dense, h2_dense
        m1, a1, p1, _ = self._extract_motifs(h1_dense, mask1, motif_mask1)
        m2, a2, p2, _ = self._extract_motifs(h2_dense, mask2, motif_mask2)
        T = self._transport_plan(m1, m2, p1, p2)
        c1 = torch.matmul(T, m2) / T.sum(dim=2, keepdim=True).clamp(min=1e-6)
        c2 = torch.matmul(T.transpose(1, 2), m1) / T.sum(dim=1).unsqueeze(-1).clamp(min=1e-6)
        c1 = torch.nan_to_num(c1, nan=0.0, posinf=10.0, neginf=-10.0)
        c2 = torch.nan_to_num(c2, nan=0.0, posinf=10.0, neginf=-10.0)
        h1_new = h1_dense + torch.matmul(a1, c1)  # (B, N, D)
        h2_new = h2_dense + torch.matmul(a2, c2)  # (B, N, D)
        h1_new = torch.nan_to_num(h1_new, nan=0.0, posinf=10.0, neginf=-10.0)
        h2_new = torch.nan_to_num(h2_new, nan=0.0, posinf=10.0, neginf=-10.0)
        h1_new = self.final_ln(h1_new)
        h2_new = self.final_ln(h2_new)
        h1_out = self.proj(torch.cat([h1_orig, h1_new], dim=-1))
        h2_out = self.proj(torch.cat([h2_orig, h2_new], dim=-1))
        h1_out = torch.nan_to_num(h1_out, nan=0.0, posinf=10.0, neginf=-10.0)
        h2_out = torch.nan_to_num(h2_out, nan=0.0, posinf=10.0, neginf=-10.0)
        return h1_out, h2_out


# ─────────────────────── 单路径掩码生成器（无类型条件） ───────────────────────


class MaskGenerator(nn.Module):
    """
    节点嵌入 → MLP → Gumbel 软掩码。
    与多分类版本的 TypeConditionedMaskGenerator 不同：无类型嵌入输入，
    仅根据跨药交互后的节点表征决定哪些原子对二分类预测重要。
    """

    def __init__(self, node_dim, mask_mode: str = 'gumbel'):
        super().__init__()
        assert mask_mode in ('gumbel', 'all'), f"mask_mode 不支持: {mask_mode!r}"
        self.mask_mode = mask_mode
        self.mlp = nn.Sequential(
            nn.Linear(node_dim, node_dim // 2),
            nn.ReLU(),
            nn.Linear(node_dim // 2, 1),
        )

    def forward(self, h, mask, temperature=1.0):
        """
        Args:
            h:    (B, N_max, node_dim) 跨药交互后的节点嵌入
            mask: (B, N_max)           有效节点掩码
        Returns:
            p:     (B, N_max) 掩码概率
            m_hat: (B, N_max) Gumbel 软掩码 (λ)
        """
        if self.mask_mode == 'all':
            # Remove atom selection only: valid atoms=1, padded atoms=0.
            # Keep the module/initialization and all downstream readout/flow paths.
            weights = mask.to(dtype=h.dtype)
            return weights, weights
        logits = self.mlp(h).squeeze(-1)
        p = torch.sigmoid(logits) * mask.float()

        if self.training:
            u = torch.rand_like(logits).clamp(1e-6, 1 - 1e-6)
            gumbel_noise = torch.log(u) - torch.log(1 - u)
            m_hat = torch.sigmoid((logits + gumbel_noise) / temperature)
        else:
            m_hat = (p > 0.5).float()

        m_hat = m_hat * mask.float()
        return p, m_hat


# ─────────────────────── 高斯读出 (VAE 风格) ───────────────────────


class GaussianReadout(nn.Module):
    """
    掩码加权池化 → MLP → μ, log σ² → 重参数化采样。
    """

    def __init__(self, in_dim, out_dim):
        super().__init__()
        self.fc = nn.Linear(in_dim, out_dim)
        self.mu_head = nn.Linear(out_dim, out_dim)
        self.logvar_head = nn.Linear(out_dim, out_dim)

    def forward(self, h, m_hat, mask):
        weights = (m_hat * mask.float()).unsqueeze(-1)
        w_sum = weights.sum(dim=1).clamp(min=1e-6)
        h_pool = (h * weights).sum(dim=1) / w_sum

        h_pool = F.relu(self.fc(h_pool))
        mu = self.mu_head(h_pool)
        logvar = self.logvar_head(h_pool).clamp(LOGVAR_MIN, LOGVAR_MAX)

        if self.training:
            std = (logvar * 0.5).exp()
            z = mu + std * torch.randn_like(mu)
        else:
            z = mu

        return z, mu, logvar


# ─────────────── Affine Coupling Flow ───────────────


class AffineCouplingLayer(nn.Module):
    """RealNVP 仿射耦合层，正反向解析可逆。"""

    def __init__(self, dim):
        super().__init__()
        self.d_a = dim // 2
        self.d_b = dim - self.d_a
        self.net = nn.Sequential(
            nn.Linear(self.d_a, dim),
            nn.ReLU(),
            nn.Linear(dim, self.d_b * 2),
        )
        self.net[-1].weight.data.zero_()
        self.net[-1].bias.data.zero_()

    def _st(self, z_a):
        st = self.net(z_a)
        s, t = st[..., :self.d_b], st[..., self.d_b:]
        s = torch.tanh(s) * 2.0
        return s, t

    def forward(self, z):
        z_a, z_b = z[..., :self.d_a], z[..., self.d_a:]
        s, t = self._st(z_a)
        z_b_out = z_b * s.exp() + t
        log_det = s.sum(dim=-1)
        return torch.cat([z_a, z_b_out], dim=-1), log_det

    def inverse(self, z):
        z_a, z_b = z[..., :self.d_a], z[..., self.d_a:]
        s, t = self._st(z_a)
        z_b_out = (z_b - t) * (-s).exp()
        log_det = -s.sum(dim=-1)
        return torch.cat([z_a, z_b_out], dim=-1), log_det


class CouplingFlow(nn.Module):
    """K 层 Affine Coupling + 层间维度翻转，支持正向/反向。"""

    def __init__(self, dim, num_flows=4):
        super().__init__()
        self.layers = nn.ModuleList(
            [AffineCouplingLayer(dim) for _ in range(num_flows)]
        )

    def forward(self, z_0):
        z = z_0
        sum_log_det = torch.zeros(z.size(0), device=z.device)
        for i, layer in enumerate(self.layers):
            z, ld = layer(z)
            sum_log_det = sum_log_det + ld
            if i < len(self.layers) - 1:
                z = z.flip(-1)
        return z, sum_log_det

    def inverse(self, z_K):
        z = z_K
        sum_log_det = torch.zeros(z.size(0), device=z.device)
        for i in reversed(range(len(self.layers))):
            if i < len(self.layers) - 1:
                z = z.flip(-1)
            z, ld = self.layers[i].inverse(z)
            sum_log_det = sum_log_det + ld
        return z, sum_log_det


# ─────────────── Planar Flow（默认主方法，对照 RealNVP）───────────────


class PlanarLayer(nn.Module):
    """
    Rezende & Mohamed 2015 Planar Flow:
      f(z) = z + u·tanh(w·z + b)

    单层不可解析逆，需数值求解；`inverse` 用固定点迭代近似，
    供 prior_flow 路径计算 log r_K(z_K)。
    """

    def __init__(self, dim):
        super().__init__()
        self.w = nn.Parameter(torch.randn(dim) * 0.01)
        self.u = nn.Parameter(torch.randn(dim) * 0.01)
        self.b = nn.Parameter(torch.zeros(1))

    def _u_hat(self):
        wu = (self.w * self.u).sum()
        m = -1.0 + F.softplus(wu)
        w_norm_sq = (self.w * self.w).sum().clamp(min=1e-6)
        return self.u + (m - wu) * self.w / w_norm_sq

    def forward(self, z):
        u_hat = self._u_hat()
        wz_b = (z * self.w).sum(dim=-1, keepdim=True) + self.b
        h = torch.tanh(wz_b)
        z_out = z + u_hat * h
        psi = (1.0 - h * h) * self.w
        log_det = torch.log(
            torch.abs(1.0 + (psi * u_hat).sum(dim=-1)).clamp(min=1e-6)
        )
        return z_out, log_det

    def inverse(self, z, n_iter=20):
        """近似逆：z = z_out - u_hat * tanh(w·z_in + b)，固定点迭代。"""
        u_hat = self._u_hat()
        x = z
        for _ in range(n_iter):
            wx_b = (x * self.w).sum(dim=-1, keepdim=True) + self.b
            x = z - u_hat * torch.tanh(wx_b)
        wx_b = (x * self.w).sum(dim=-1, keepdim=True) + self.b
        h = torch.tanh(wx_b)
        psi = (1.0 - h * h) * self.w
        log_det = -torch.log(
            torch.abs(1.0 + (psi * u_hat).sum(dim=-1)).clamp(min=1e-6)
        )
        return x, log_det


class PlanarFlow(nn.Module):
    """K 层 Planar Flow，与 CouplingFlow 接口对齐。"""

    def __init__(self, dim, num_flows=4):
        super().__init__()
        self.layers = nn.ModuleList(
            [PlanarLayer(dim) for _ in range(num_flows)]
        )

    def forward(self, z_0):
        z = z_0
        sum_log_det = torch.zeros(z.size(0), device=z.device)
        for layer in self.layers:
            z, ld = layer(z)
            sum_log_det = sum_log_det + ld
        return z, sum_log_det

    def inverse(self, z_K):
        z = z_K
        sum_log_det = torch.zeros(z.size(0), device=z.device)
        for layer in reversed(self.layers):
            z, ld = layer.inverse(z)
            sum_log_det = sum_log_det + ld
        return z, sum_log_det


# ─────────────────────── 条件先验网络（无类型条件） ───────────────────────


class PriorNetwork(nn.Module):
    """
    先验 r(z | G_partner) = N(μ_r, σ²_r)。
    二分类版: 输入仅为对方药物全局向量（无类型嵌入）。

    The unconditional control uses a standard normal base distribution.
    """

    def __init__(self, in_dim, out_dim, dropout=0.1,
                 prior_mode: str = 'partner_cond'):
        super().__init__()
        assert prior_mode in ('partner_cond', 'standard_normal')
        self.prior_mode = prior_mode
        self.out_dim = out_dim
        self.fc1 = nn.Linear(in_dim, out_dim)
        self.ln1 = nn.LayerNorm(out_dim)
        self.fc2 = nn.Linear(out_dim, out_dim)
        self.ln2 = nn.LayerNorm(out_dim)
        self.drop = nn.Dropout(dropout)
        self.mu_head = nn.Linear(out_dim, out_dim)
        self.logvar_head = nn.Linear(out_dim, out_dim)

    def forward(self, h_partner_global):
        if self.prior_mode == 'standard_normal':
            B = h_partner_global.size(0)
            zeros = h_partner_global.new_zeros(B, self.out_dim)
            return zeros, zeros  # mu=0, logvar=0 → N(0, I)
        h = F.relu(self.ln1(self.fc1(h_partner_global)))
        h = self.drop(h)
        h = F.relu(self.ln2(self.fc2(h)))
        h = self.drop(h)
        mu_r = self.mu_head(h)
        logvar_r = self.logvar_head(h).clamp(LOGVAR_MIN, LOGVAR_MAX)
        return mu_r, logvar_r


# ─────────────────────── 二分类预测头 ───────────────────────


class BinaryPredictor(nn.Module):
    """(z1, z2) → 单标量 logit，使用对称交互特征保证 DDI(A,B)=DDI(B,A)。"""

    def __init__(self, hidden_dim, dropout=0.1):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(hidden_dim * 3, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Linear(hidden_dim // 2, 1),
        )

    def forward(self, z1, z2):
        z_pair = torch.cat([z1 + z2, z1 * z2, torch.abs(z1 - z2)], dim=-1)
        return self.mlp(z_pair).squeeze(-1)


# ─────────────────────── 完整模型 ───────────────────────


class SCIB(nn.Module):

    def __init__(self, hidden_dim=256, temperature=1.0,
                 cross_attn_num_heads=8, cross_attn_num_layers=3,
                 cross_attn_dropout=0.2, edge_dim=BOND_FEAT_DIM,
                 num_gin_layers=5, dropout=0.3,
                 set2set_steps=3, set2set_layers=1, num_flows=4,
                 cross_drug_mode='motif_gw', motif_gw_num_motifs=6,
                 motif_gw_sinkhorn_iters=2, motif_gw_epsilon=0.2,
                 motif_gw_alpha=0.7, prediction_mode='reverse_var',
                 mask_mode='gumbel',
                 flow_type='planar',
                 prior_mode='partner_cond',
                 motif_gw_cost_mode='fgw'):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.temperature = temperature
        self.cross_drug_mode = cross_drug_mode
        self.prediction_mode = prediction_mode

        self.encoder = GINEEncoder(
            ATOM_FEAT_DIM, edge_dim, hidden_dim,
            num_layers=num_gin_layers, dropout=dropout,
        )
        self.set2set = Set2Set(
            hidden_dim, set2set_steps, num_layers=set2set_layers,
        )
        if cross_drug_mode == 'motif_gw':
            self.cross_attn = MotifGWAlignment(
                hidden_dim,
                num_motifs=motif_gw_num_motifs,
                sinkhorn_iters=motif_gw_sinkhorn_iters,
                epsilon=motif_gw_epsilon,
                alpha=motif_gw_alpha,
                cost_mode=motif_gw_cost_mode,
            )
        elif cross_drug_mode == 'late_fusion':
            self.cross_attn = None
            self.identity_cross_proj = nn.Linear(hidden_dim, hidden_dim * 2)
        elif cross_drug_mode == 'transformer':
            self.cross_attn = CrossDrugAttention(
                hidden_dim,
                num_heads=cross_attn_num_heads,
                num_layers=cross_attn_num_layers,
                attn_dropout=cross_attn_dropout,
            )
        else:
            raise ValueError(f'Unknown alignment mode {cross_drug_mode}')

        self.mask_gen = MaskGenerator(hidden_dim * 2, mask_mode=mask_mode)
        self.readout = GaussianReadout(hidden_dim * 2, hidden_dim)
        if num_flows > 0:
            FlowCls = PlanarFlow if flow_type == 'planar' else CouplingFlow
            self.posterior_flow = FlowCls(hidden_dim, num_flows)
            self.prior_flow = FlowCls(hidden_dim, num_flows)
        else:
            self.posterior_flow = None
            self.prior_flow = None
        self.prior_net = PriorNetwork(
            hidden_dim * 2, hidden_dim, prior_mode=prior_mode,
        )
        self.predictor = BinaryPredictor(hidden_dim) if prediction_mode == 'bce' else None

    def _encode_base(self, g1_batch, g2_batch):
        """Pool each drug before aligning atoms for the posterior."""
        h1 = self.encoder(
            g1_batch.x, g1_batch.edge_index, g1_batch.edge_attr,
            g1_batch.batch,
        )
        h2 = self.encoder(
            g2_batch.x, g2_batch.edge_index, g2_batch.edge_attr,
            g2_batch.batch,
        )
        h1_global = self.set2set(h1, g1_batch.batch)
        h2_global = self.set2set(h2, g2_batch.batch)
        h1_dense, mask1 = to_dense_batch(h1, g1_batch.batch)
        h2_dense, mask2 = to_dense_batch(h2, g2_batch.batch)
        if self.cross_drug_mode == 'motif_gw':
            motif1, _ = to_dense_batch(g1_batch.motif_mask.float(), g1_batch.batch)
            motif2, _ = to_dense_batch(g2_batch.motif_mask.float(), g2_batch.batch)
            h1_cross, h2_cross = self.cross_attn(
                h1_dense, mask1, h2_dense, mask2, motif1, motif2,
            )
        elif self.cross_drug_mode == 'late_fusion':
            # Match the aligned feature width without exchanging partner information.
            h1_cross = self.identity_cross_proj(h1_dense)
            h2_cross = self.identity_cross_proj(h2_dense)
        else:
            h1_cross, h2_cross = self.cross_attn(
                h1_dense, mask1, h2_dense, mask2,
            )

        return h1_cross, h2_cross, mask1, mask2, h1_global, h2_global

    def _compress(self, h_cross, mask):
        p, m_hat = self.mask_gen(h_cross, mask, self.temperature)
        z_0, mu, logvar = self.readout(h_cross, m_hat, mask)
        if self.posterior_flow is not None:
            z_K, sum_log_det = self.posterior_flow(z_0)
        else:
            z_K = z_0
            sum_log_det = torch.zeros(z_0.size(0), device=z_0.device)

        return z_K, z_0, mu, logvar, sum_log_det, p, m_hat

    def forward(self, g1_batch, g2_batch):
        h1, h2, mask1, mask2, g1, g2 = self._encode_base(g1_batch, g2_batch)
        z1_K, z1_0, mu1, logvar1, log_det1, p1, m1 = self._compress(h1, mask1)
        z2_K, z2_0, mu2, logvar2, log_det2, p2, m2 = self._compress(h2, mask2)

        logit = self.predictor(z1_K, z2_K) if self.predictor is not None else None

        mu_r1, logvar_r1 = self.prior_net(g2)
        mu_r2, logvar_r2 = self.prior_net(g1)

        return {
            'logit': logit,
            'z1_0': z1_0, 'z2_0': z2_0,
            'z1_K': z1_K, 'z2_K': z2_K,
            'log_det1': log_det1, 'log_det2': log_det2,
            'mu1': mu1, 'logvar1': logvar1,
            'mu2': mu2, 'logvar2': logvar2,
            'mu_r1': mu_r1, 'logvar_r1': logvar_r1,
            'mu_r2': mu_r2, 'logvar_r2': logvar_r2,
            'p1': p1, 'p2': p2,
            'm1': m1, 'm2': m2,
            'mask1': mask1, 'mask2': mask2,
        }
