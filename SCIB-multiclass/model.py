"""SCIB for interaction typing with shared or candidate-specific masks."""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import MessagePassing, Set2Set
from torch_geometric.utils import to_dense_batch

from features import ATOM_FEAT_DIM, BOND_FEAT_DIM

# 高斯分支 log σ² 截断，避免 exp(logvar) 与 KL 中 var 比值数值爆炸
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


# ─────────────────────── GINE 编码器 ───────────────────────


def _add_virtual_nodes_batched(x, edge_index, edge_attr, batch, edge_dim):
    """
    每个图追加 1 个虚拟节点，与图中所有真实节点双向全连接（MPNN 全局汇点）。
    与 torch_geometric.transforms.VirtualNode 一致：VN 节点特征、新增边特征均为 0。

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
            h = h + h_prev                                              # 残差连接

            h_list.append(h)

        h_stack = torch.stack(h_list, dim=0)
        w = F.softmax(self.layer_attn, dim=0).view(-1, 1, 1)
        h_mix = (h_stack * w).sum(0)
        h_out = self.out_lin(h_mix)

        if num_strip is not None:
            h_out = h_out[:num_strip]

        return h_out


class MotifGWAlignment(nn.Module):

    def __init__(self, hidden_dim, num_motifs=6, sinkhorn_iters=4,
                 epsilon=0.2, alpha=0.5):
        super().__init__()
        self.num_motifs = int(num_motifs)
        self.sinkhorn_iters = int(sinkhorn_iters)
        self.epsilon = max(float(epsilon), 0.05)  # 避免过小导致 exp 不稳定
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
        C1 = self._normalize_pairwise(torch.cdist(m1, m1, p=2).pow(2))
        C2 = self._normalize_pairwise(torch.cdist(m2, m2, p=2).pow(2))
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
            c1_sq = C1.pow(2)
            c2_sq = C2.pow(2)
            const1 = torch.bmm(c1_sq, p1.unsqueeze(-1)).squeeze(-1).unsqueeze(2)
            const2 = torch.bmm(c2_sq, p2.unsqueeze(-1)).squeeze(-1).unsqueeze(1)
            gw_cost = const1 + const2 - 2.0 * torch.bmm(torch.bmm(C1, T), C2.transpose(1, 2))
            gw_cost = torch.nan_to_num(gw_cost, nan=1e4, posinf=1e4, neginf=0.0)
            gw_cost = gw_cost.clamp(min=0.0, max=1e4)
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


class TypeConditionedMaskGenerator(nn.Module):
    """Condition on a candidate embedding, or zero for shared masks."""

    def __init__(self, node_dim, type_embed_dim):
        super().__init__()
        in_dim = node_dim + type_embed_dim
        self.mlp = nn.Sequential(
            nn.Linear(in_dim, node_dim // 2),
            nn.ReLU(),
            nn.Linear(node_dim // 2, 1),
        )

    def forward(self, h, mask, type_embed, temperature=1.0):
        """
        Args:
            h: (B*C, N_max, node_dim)
            mask: (B*C, N_max)
            type_embed: (B*C, N_max, type_embed_dim)
        Returns:
            p: (B*C, N_max) 掩码概率
            m_hat: (B*C, N_max) Gumbel 软掩码 (λ)
        """
        h_cond = torch.cat([h, type_embed], dim=-1)
        logits = self.mlp(h_cond).squeeze(-1)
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
    μ 是确定性函数，提供干净的梯度通路。
    """

    def __init__(self, in_dim, out_dim):
        super().__init__()
        self.fc = nn.Linear(in_dim, out_dim)
        self.mu_head = nn.Linear(out_dim, out_dim)
        self.logvar_head = nn.Linear(out_dim, out_dim)

    def forward(self, h, m_hat, mask):
        """
        Args:
            h: (B, N, in_dim) 节点嵌入
            m_hat: (B, N) Gumbel 软掩码
            mask: (B, N) 有效节点掩码
        Returns:
            z: (B, out_dim) 采样表示 (训练时加噪声，测试时 = μ)
            mu: (B, out_dim) 均值
            logvar: (B, out_dim) 对数方差（已 clamp 到 [LOGVAR_MIN, LOGVAR_MAX]）
        """
        weights = (m_hat * mask.float()).unsqueeze(-1)               # (B, N, 1)
        w_sum = weights.sum(dim=1).clamp(min=1e-6)                   # (B, 1)
        h_pool = (h * weights).sum(dim=1) / w_sum                    # (B, D)

        h_pool = F.relu(self.fc(h_pool))
        mu = self.mu_head(h_pool)
        logvar = self.logvar_head(h_pool).clamp(LOGVAR_MIN, LOGVAR_MAX)

        if self.training:
            std = (logvar * 0.5).exp()
            z = mu + std * torch.randn_like(mu)
        else:
            z = mu

        return z, mu, logvar


# ─────────────── Planar Flow（默认主方法，固定点近似逆）───────────────


class PlanarLayer(nn.Module):
    """
    Rezende & Mohamed 2015 Planar Flow:
      f(z) = z + u_hat · tanh(w · z + b)

    前向 log-det 解析；单层逆无闭式，prior_flow.inverse 用固定点迭代近似。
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
        """近似逆：固定点迭代求 z_in，使 z = f(z_in)。"""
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


# ─────────────────────── 条件先验网络 ───────────────────────


class PriorNetwork(nn.Module):
    """Use the partner graph, plus a class embedding in the shared class-prior controls."""

    def __init__(self, in_dim, out_dim, dropout=0.1):
        super().__init__()
        self.fc1 = nn.Linear(in_dim, out_dim)
        self.ln1 = nn.LayerNorm(out_dim)
        self.fc2 = nn.Linear(out_dim, out_dim)
        self.ln2 = nn.LayerNorm(out_dim)
        self.drop = nn.Dropout(dropout)
        self.mu_head = nn.Linear(out_dim, out_dim)
        self.logvar_head = nn.Linear(out_dim, out_dim)

    def forward(self, h_cond):
        h = F.relu(self.ln1(self.fc1(h_cond)))
        h = self.drop(h)
        h = F.relu(self.ln2(self.fc2(h)))
        h = self.drop(h)
        mu_r = self.mu_head(h)
        logvar_r = self.logvar_head(h).clamp(LOGVAR_MIN, LOGVAR_MAX)
        return mu_r, logvar_r


class TypeScorer(nn.Module):
    """For candidate c, select the c-th row of the MLP output layer."""

    def __init__(self, hidden_dim, num_types, dropout=0.1):
        super().__init__()
        self.output_num_types = num_types
        self.mlp = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Linear(hidden_dim // 2, num_types),
        )

    def forward(self, z1, z2):
        z_pair = torch.cat([z1, z2], dim=-1)
        C = self.output_num_types
        if z_pair.size(0) % C:
            raise ValueError('Class-specific scoring requires all C candidates per pair')
        h = self.mlp[:-1](z_pair).reshape(-1, C, self.mlp[-1].in_features)
        output = self.mlp[-1]
        return ((h * output.weight.unsqueeze(0)).sum(-1) + output.bias).reshape(-1)


class SCIB(nn.Module):

    def __init__(self, num_types=86, hidden_dim=128, temperature=1.0,
                 type_embed_dim=32, edge_dim=BOND_FEAT_DIM, num_gin_layers=5,
                 dropout=0.1, set2set_steps=3, set2set_layers=1, num_flows=4,
                 motif_gw_num_motifs=6, motif_gw_sinkhorn_iters=4,
                 motif_gw_epsilon=0.2, motif_gw_alpha=0.5,
                 use_type_mask=True, prior_mode='partner_only',
                 prediction_mode='reverse_var', mlp_class_specific=False):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.temperature = temperature
        self.num_types = num_types
        self.use_type_mask = use_type_mask
        self.prediction_mode = prediction_mode
        if prior_mode not in ('type_cond', 'partner_only'):
            raise ValueError(f"prior_mode 应为 'type_cond' 或 'partner_only'，当前: {prior_mode!r}")
        self.prior_mode = prior_mode

        if mlp_class_specific != (use_type_mask and prediction_mode == 'focal'):
            raise ValueError('The per-type MLP must use a separate output for each candidate')
        self.encoder = GINEEncoder(
            ATOM_FEAT_DIM, edge_dim, hidden_dim, num_layers=num_gin_layers,
            dropout=dropout,
        )
        self.set2set = Set2Set(
            hidden_dim, set2set_steps, num_layers=set2set_layers,
        )
        self.cross_attn = MotifGWAlignment(
            hidden_dim,
            num_motifs=motif_gw_num_motifs,
            sinkhorn_iters=motif_gw_sinkhorn_iters,
            epsilon=motif_gw_epsilon,
            alpha=motif_gw_alpha,
        )

        self.type_embedding = nn.Embedding(num_types, type_embed_dim)
        self.mask_gen = TypeConditionedMaskGenerator(hidden_dim * 2, type_embed_dim)
        self.readout = GaussianReadout(hidden_dim * 2, hidden_dim)
        self.posterior_flow = PlanarFlow(hidden_dim, num_flows)
        self.prior_flow = PlanarFlow(hidden_dim, num_flows)
        prior_in_dim = hidden_dim * 2 + (type_embed_dim if prior_mode == 'type_cond' else 0)
        self.prior_net = PriorNetwork(prior_in_dim, hidden_dim)

        # Preserve the initialization order and checkpoint shapes across heads.
        # Gaussian logits are computed in SCIBLoss.
        if use_type_mask:
            self.scorer = TypeScorer(hidden_dim, num_types if mlp_class_specific else 1)
            self.cls_head = None
        else:
            self.scorer = None
            self.cls_head = nn.Sequential(
                nn.Linear(hidden_dim * 3, hidden_dim),
                nn.LayerNorm(hidden_dim),
                nn.ReLU(),
                nn.Dropout(0.2),
                nn.Linear(hidden_dim, num_types),
            )

    def _prior_for_all_types(self, partner):
        mu, logvar = self.prior_net(partner)
        return (mu.unsqueeze(1).expand(-1, self.num_types, -1),
                logvar.unsqueeze(1).expand(-1, self.num_types, -1))

    def _encode_base(self, g1_batch, g2_batch):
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
        motif1, _ = to_dense_batch(g1_batch.motif_mask.float(), g1_batch.batch)
        motif2, _ = to_dense_batch(g2_batch.motif_mask.float(), g2_batch.batch)
        h1_cross, h2_cross = self.cross_attn(
            h1_dense, mask1, h2_dense, mask2, motif1, motif2,
        )
        return h1_cross, h2_cross, mask1, mask2, h1_global, h2_global

    def _extract_for_types(self, h_cross, mask, type_ids):
        """Evaluate all candidates in a flattened batch of size B × K."""
        B, N, D = h_cross.shape
        K = type_ids.size(0)

        te = self.type_embedding(type_ids)                          # (K, te)

        h_exp = h_cross.unsqueeze(1).expand(-1, K, -1, -1)
        h_exp = h_exp.reshape(B * K, N, D)
        mask_exp = mask.unsqueeze(1).expand(-1, K, -1)
        mask_exp = mask_exp.reshape(B * K, N)

        te_exp = te.unsqueeze(0).expand(B, -1, -1)
        te_exp = te_exp.reshape(B * K, 1, -1).expand(-1, N, -1)

        p, m_hat = self.mask_gen(h_exp, mask_exp, te_exp, self.temperature)
        z_0, mu, logvar = self.readout(h_exp, m_hat, mask_exp)
        z_K, sum_log_det = self.posterior_flow(z_0)

        return (z_K.view(B, K, -1), z_0.view(B, K, -1),
                mu.view(B, K, -1), logvar.view(B, K, -1),
                sum_log_det.view(B, K),
                p.view(B, K, N), m_hat.view(B, K, N))

    def _forward_uncond_mask(self, h1_cross, h2_cross, mask1, mask2,
                             h1_global, h2_global,
                             labels=None):
        """A single mask and representation per drug across all candidate classes."""
        B, N1, D = h1_cross.shape
        _, N2, _ = h2_cross.shape
        device = h1_cross.device
        te_dim = self.type_embedding.embedding_dim

        te_zeros_1 = torch.zeros(B, N1, te_dim, device=device)
        te_zeros_2 = torch.zeros(B, N2, te_dim, device=device)

        _, m1 = self.mask_gen(h1_cross, mask1, te_zeros_1, self.temperature)
        _, m2 = self.mask_gen(h2_cross, mask2, te_zeros_2, self.temperature)

        z1_0, mu1, logvar1 = self.readout(h1_cross, m1, mask1)
        z2_0, mu2, logvar2 = self.readout(h2_cross, m2, mask2)

        z1_K, log_det1 = self.posterior_flow(z1_0)
        z2_K, log_det2 = self.posterior_flow(z2_0)

        sym_feat = torch.cat([z1_K + z2_K, z1_K * z2_K, (z1_K - z2_K).abs()], dim=-1)
        logits = self.cls_head(sym_feat)

        # The label is used only for the class-conditioned compression penalty.
        if labels is not None and self.prior_mode == 'type_cond':
            te_prior_flat = self.type_embedding(labels.to(device))
        else:
            te_prior_flat = torch.zeros(B, te_dim, device=device)
        if self.prior_mode == 'partner_only':
            prior_inp1 = h2_global
            prior_inp2 = h1_global
        else:
            prior_inp1 = torch.cat([h2_global, te_prior_flat], dim=-1)
            prior_inp2 = torch.cat([h1_global, te_prior_flat], dim=-1)
        mu_r1, logvar_r1 = self.prior_net(prior_inp1)
        mu_r2, logvar_r2 = self.prior_net(prior_inp2)

        return {
            'scores': logits,
            'uncond_mask': True,
            'z1_K': z1_K, 'z2_K': z2_K,
            'z1_0': z1_0, 'z2_0': z2_0,
            'log_det1': log_det1, 'log_det2': log_det2,
            'mu1': mu1, 'logvar1': logvar1,
            'mu2': mu2, 'logvar2': logvar2,
            'mu_r1': mu_r1, 'logvar_r1': logvar_r1,
            'mu_r2': mu_r2, 'logvar_r2': logvar_r2,
            'm1': m1, 'm2': m2,
            'mask1': mask1, 'mask2': mask2,
            'h1_cross': h1_cross, 'h2_cross': h2_cross,
        }

    def forward(self, g1_batch, g2_batch, labels=None):
        enc = self._encode_base(g1_batch, g2_batch)
        (h1_cross, h2_cross, mask1, mask2,
         h1_global, h2_global) = enc

        if not self.use_type_mask:
            return self._forward_uncond_mask(
                h1_cross, h2_cross, mask1, mask2, h1_global, h2_global,
                labels=labels,
            )

        all_types = torch.arange(self.num_types, device=h1_cross.device)

        z1_all, z1_0_all, mu1_all, logvar1_all, log_det1, p1_all, m1_all = \
            self._extract_for_types(h1_cross, mask1, all_types)
        z2_all, z2_0_all, mu2_all, logvar2_all, log_det2, p2_all, m2_all = \
            self._extract_for_types(h2_cross, mask2, all_types)

        B, C, d = z1_all.shape
        if self.prediction_mode == 'reverse_var':
            scores = torch.zeros(B, C, device=z1_all.device)
        else:
            scores = self.scorer(
                z1_all.reshape(B * C, d), z2_all.reshape(B * C, d)
            ).view(B, C)

        mu_r1_all, logvar_r1_all = self._prior_for_all_types(h2_global)
        mu_r2_all, logvar_r2_all = self._prior_for_all_types(h1_global)

        return {
            'scores': scores,
            'z1_all': z1_all, 'z2_all': z2_all,
            'z1_0_all': z1_0_all, 'z2_0_all': z2_0_all,
            'log_det1': log_det1, 'log_det2': log_det2,
            'mu1_all': mu1_all, 'logvar1_all': logvar1_all,
            'mu2_all': mu2_all, 'logvar2_all': logvar2_all,
            'mu_r1_all': mu_r1_all, 'logvar_r1_all': logvar_r1_all,
            'mu_r2_all': mu_r2_all, 'logvar_r2_all': logvar_r2_all,
            'p1_all': p1_all, 'p2_all': p2_all,
            'm1_all': m1_all, 'm2_all': m2_all,
            'mask1': mask1, 'mask2': mask2,
            'h1_cross': h1_cross, 'h2_cross': h2_cross,
        }
