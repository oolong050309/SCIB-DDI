"""DrugBank prediction losses and two-sided conditional compression."""

import torch
import torch.nn as nn
import torch.nn.functional as F


class GaussianTypeScorer(nn.Module):
    """Learn class-specific Gaussian parameters separately for each position."""

    _LV_MIN = -4
    _LV_MAX = 4

    def __init__(self, num_classes, latent_dim):
        super().__init__()
        self.mu1 = nn.Parameter(torch.randn(num_classes, latent_dim) * 0.02)
        self.logvar1 = nn.Parameter(torch.zeros(num_classes, latent_dim))
        self.mu2 = nn.Parameter(torch.randn(num_classes, latent_dim) * 0.02)
        self.logvar2 = nn.Parameter(torch.zeros(num_classes, latent_dim))

    def _get_gda_params(self):
        return (
            self.mu1,
            self.logvar1.clamp(self._LV_MIN, self._LV_MAX),
            self.mu2,
            self.logvar2.clamp(self._LV_MIN, self._LV_MAX),
        )

    def forward(self, z1_all, z2_all):
        """
        GDA 推理: 对每个类别 c 计算密度比 logit，drug1/drug2 独立参数。

        Args:
            z1_all: (B, C, d) 或共享掩码下的 (B, 1, d)
            z2_all: (B, C, d) 或共享掩码下的 (B, 1, d)
        Returns:
            (B, C) 密度比 logits
        """
        mu1, lv1, mu2, lv2 = self._get_gda_params()
        var1 = lv1.exp()
        var2 = lv2.exp()
        s1 = -0.5 * (
            lv1.unsqueeze(0)
            + (z1_all - mu1.unsqueeze(0)) ** 2 / var1.unsqueeze(0)
            - z1_all ** 2
        ).sum(dim=-1)
        s2 = -0.5 * (
            lv2.unsqueeze(0)
            + (z2_all - mu2.unsqueeze(0)) ** 2 / var2.unsqueeze(0)
            - z2_all ** 2
        ).sum(dim=-1)
        return s1 + s2


class SCIBLoss(nn.Module):
    """Cross-entropy on candidate logits plus the two conditional KL terms."""

    def __init__(self, beta=0.0001, kl_warmup_epochs=30, num_classes=86,
                 embed_dim=128, prediction_mode='reverse_var', class_priors=None,
                 longtail_pred='logit_adjust', logit_adjust_tau=1.0):
        super().__init__()
        self.beta = beta
        self.kl_warmup_epochs = kl_warmup_epochs
        if longtail_pred not in ('none', 'logit_adjust'):
            raise ValueError(f'Unknown logit adjustment: {longtail_pred}')
        self.logit_adjust_tau = float(logit_adjust_tau) if longtail_pred == 'logit_adjust' else 0.0

        if class_priors is None:
            priors = torch.ones(num_classes)
        else:
            priors = class_priors.detach().float().reshape(-1)
            if priors.numel() != num_classes:
                raise ValueError('Expected one training frequency per interaction type')
        priors = priors / priors.sum().clamp_min(1e-12)
        self.register_buffer('log_pi', priors.clamp_min(1e-8).log())

        if prediction_mode == 'reverse_var':
            self.pred_loss_fn = GaussianTypeScorer(num_classes, embed_dim)
        elif prediction_mode == 'mlp':
            self.pred_loss_fn = None
        else:
            raise ValueError(f'Unknown prediction head: {prediction_mode}')

    def load_state_dict(self, state_dict, strict=True, assign=False):
        # Earlier checkpoints saved the same training frequencies under head-specific keys.
        if '_log_pi_focal' in state_dict:
            state_dict = state_dict.copy()
            state_dict['log_pi'] = state_dict.pop('_log_pi_focal')
            state_dict.pop('pred_loss_fn.log_pi', None)
        return super().load_state_dict(state_dict, strict=strict, assign=assign)

    def predict_scores(self, output):
        """Apply the same adjustment during training and inference, without labels."""
        if self.pred_loss_fn is None:
            scores = output['scores']
        elif output.get('uncond_mask', False):
            # Broadcast one pair of codes over the class-specific Gaussian parameters.
            scores = self.pred_loss_fn(output['z1_K'][:, None, :], output['z2_K'][:, None, :])
        else:
            scores = self.pred_loss_fn(output['z1_all'], output['z2_all'])
        if self.logit_adjust_tau:
            scores = scores + self.logit_adjust_tau * self.log_pi
        return scores

    def kl_loss_flow(self, z_0, mu_q, logvar_q,
                     z_K, sum_log_det_q, mu_r, logvar_r,
                     prior_flow):
        """
        后验 + 先验均使用 normalizing flow 时的 KL 散度。
        PlanarFlow 的先验逆由固定点迭代近似。

        后验链: z_0 ~ q_0 = N(μ_q, σ²_q)  →  z_K = f(z_0)   [posterior_flow]
        先验链: z_r ~ r_0 = N(μ_r, σ²_r)  →  z_K = g(z_r)   [prior_flow]

        KL(q_K || r_K) = E_{z_0 ~ q_0}[log q_K(z_K) - log r_K(z_K)]

        其中:
          log q_K(z_K) = log q_0(z_0) - Σ log|det J^f|
          log r_K(z_K) = log r_0(g⁻¹(z_K)) + Σ log|det J^{g,inv}|

        Args:
            z_0:            (B, d) 后验基础高斯采样
            mu_q:           (B, d) 后验均值
            logvar_q:       (B, d) 后验对数方差
            z_K:            (B, d) 后验 flow 变换后的样本
            sum_log_det_q:  (B,)   后验 flow 正向 log|det Jacobian|
            mu_r:           (B, d) 先验基分布均值
            logvar_r:       (B, d) 先验基分布对数方差
        """
        var_q = logvar_q.exp().clamp(min=1e-6)

        # ── log q_K(z_K) = log q_0(z_0) - sum_log_det_q ──
        log_q0 = -0.5 * (logvar_q + (z_0 - mu_q) ** 2 / var_q).sum(dim=-1)
        log_qK = log_q0 - sum_log_det_q

        # ── log r_K(z_K) = log r_0(g⁻¹(z_K)) + sum_log_det_inv ──
        z_r, log_det_r_inv = prior_flow.inverse(z_K)
        var_r = logvar_r.exp().clamp(min=1e-6)
        log_r0 = -0.5 * (logvar_r + (z_r - mu_r) ** 2 / var_r).sum(dim=-1)
        log_rK = log_r0 + log_det_r_inv

        kl = log_qK - log_rK                                        # (B,)
        return kl.mean()

    # ──────────── 总损失 ────────────

    def _beta_schedule(self, current_epoch):
        if self.kl_warmup_epochs > 0 and current_epoch < self.kl_warmup_epochs:
            return self.beta * (current_epoch / self.kl_warmup_epochs)
        return self.beta

    def forward(self, pass_a_output, labels, current_epoch=0, prior_flow=None):
        """Score all candidates. Only the compression term selects the labeled codes."""
        scores = self.predict_scores(pass_a_output)
        l_ce = F.cross_entropy(scores, labels)
        if pass_a_output.get('uncond_mask', False):
            l_kl = (
                self.kl_loss_flow(
                    pass_a_output['z1_0'], pass_a_output['mu1'], pass_a_output['logvar1'],
                    pass_a_output['z1_K'], pass_a_output['log_det1'],
                    pass_a_output['mu_r1'], pass_a_output['logvar_r1'], prior_flow,
                )
                + self.kl_loss_flow(
                    pass_a_output['z2_0'], pass_a_output['mu2'], pass_a_output['logvar2'],
                    pass_a_output['z2_K'], pass_a_output['log_det2'],
                    pass_a_output['mu_r2'], pass_a_output['logvar_r2'], prior_flow,
                )
            )
        else:
            idx = torch.arange(labels.size(0), device=labels.device)
            l_kl = (
                self.kl_loss_flow(
                    pass_a_output['z1_0_all'][idx, labels],
                    pass_a_output['mu1_all'][idx, labels], pass_a_output['logvar1_all'][idx, labels],
                    pass_a_output['z1_all'][idx, labels], pass_a_output['log_det1'][idx, labels],
                    pass_a_output['mu_r1_all'][idx, labels], pass_a_output['logvar_r1_all'][idx, labels],
                    prior_flow,
                )
                + self.kl_loss_flow(
                    pass_a_output['z2_0_all'][idx, labels],
                    pass_a_output['mu2_all'][idx, labels], pass_a_output['logvar2_all'][idx, labels],
                    pass_a_output['z2_all'][idx, labels], pass_a_output['log_det2'][idx, labels],
                    pass_a_output['mu_r2_all'][idx, labels], pass_a_output['logvar_r2_all'][idx, labels],
                    prior_flow,
                )
            )
        total = l_ce + self._beta_schedule(current_epoch) * l_kl
        return total, {
            'total': total.item(),
            'ce': l_ce.item(),
            'kl': l_kl.item(),
            '_scores_override': scores.detach(),
        }
