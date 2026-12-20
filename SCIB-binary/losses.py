"""Binary Gaussian scoring, logit adjustment and conditional KL."""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


def _training_log_priors(n0, n1):
    """Add-one estimates from the training partition, in class order 0, 1."""
    counts = torch.tensor([n0 + 1, n1 + 1], dtype=torch.float32)
    return (counts / counts.sum()).clamp_min(1e-12).log()


class BinaryReverseVariationalPredLoss(nn.Module):
    """
    Barber & Agakov (2003) 反向变分界 — 二分类版。

    对 y ∈ {0,1}, 学习 q(z|y=c) = N(μ_c, diag(σ²_c)), r(z) = N(0,I)。
    logit = [log q(z₁|1)/r(z₁) + log q(z₂|1)/r(z₂)]
          - [log q(z₁|0)/r(z₁) + log q(z₂|0)/r(z₂)]
    等价于潜在空间 GDA 的 log-odds ratio, 与 BCE 管线无缝对接。

    Both drug positions share the same class parameters.

    logvar 钳位到 [-4, 4] 防止方差坍缩。
    """

    _LV_MIN = -4
    _LV_MAX = 4

    def __init__(
        self,
        latent_dim,
        logit_adjust_tau: float = 1.0,
    ):
        super().__init__()
        self.d = latent_dim
        self.logit_adjust_tau = float(logit_adjust_tau)
        self.register_buffer(
            'log_pi',
            torch.full((2,), math.log(0.5), dtype=torch.float32),
        )

        self.mu = nn.Parameter(torch.randn(2, latent_dim) * 0.02)
        self.logvar = nn.Parameter(torch.zeros(2, latent_dim))

    def _get_gda_params(self):
        """返回 (μ, logvar)，形状均为 (2, d)。"""
        return (
            self.mu,
            self.logvar.clamp(self._LV_MIN, self._LV_MAX),
        )

    def set_log_pi_from_counts(self, n0: int, n1: int) -> None:
        """用训练集类频估计 π，供 logit_adjust：log π 存于 buffer log_pi。"""
        self.log_pi.copy_(_training_log_priors(n0, n1))

    def _density_ratio_both(self, z):
        """
        对 c=0,1 同时计算 log q(z|c) - log r(z)。
        z: (B, d) → (B, 2)
        """
        mu, lv = self._get_gda_params()
        var = lv.exp()
        return -0.5 * (
            lv.unsqueeze(0)
            + (z.unsqueeze(1) - mu.unsqueeze(0)) ** 2 / var.unsqueeze(0)
            - z.unsqueeze(1) ** 2
        ).sum(dim=-1)

    def logits(self, z1, z2):
        """Binary log odds. The common reference cancels in the class difference."""
        s1 = self._density_ratio_both(z1)
        s2 = self._density_ratio_both(z2)
        scores = s1 + s2
        scores = scores + self.logit_adjust_tau * self.log_pi.view(1, -1)
        return scores[:, 1] - scores[:, 0]

    def forward(self, z1, z2, labels):
        logit = self.logits(z1, z2)
        loss = F.binary_cross_entropy_with_logits(logit, labels.float())
        return loss, logit


class SCIBLoss(nn.Module):

    def __init__(self, beta=0.0005, kl_warmup_epochs=30, prediction_mode='reverse_var',
                 latent_dim=256, longtail_pred='logit_adjust', logit_adjust_tau=1.0,
                 kl_mode='symmetric'):
        super().__init__()
        self.beta = beta
        self.kl_warmup_epochs = kl_warmup_epochs
        self.prediction_mode = prediction_mode
        self.kl_mode = kl_mode
        self.logit_adjust_tau = float(logit_adjust_tau)
        self.pred_loss_fn = None
        self.register_buffer('bce_log_pi', None)
        if prediction_mode == 'reverse_var' and longtail_pred == 'logit_adjust':
            if latent_dim is None:
                raise ValueError("reverse_var 模式需要 latent_dim")
            self.pred_loss_fn = BinaryReverseVariationalPredLoss(
                latent_dim,
                logit_adjust_tau=logit_adjust_tau,
            )
        elif prediction_mode == 'bce' and longtail_pred in ('logit_adjust', 'none'):
            # Keep older unadjusted MLP checkpoints loadable without a prior buffer.
            if longtail_pred == 'logit_adjust':
                self.bce_log_pi = torch.full((2,), math.log(0.5), dtype=torch.float32)
        else:
            raise ValueError(f'Unsupported binary head and adjustment: {prediction_mode}, {longtail_pred}')

    def set_log_pi_from_counts(self, n0, n1):
        if self.pred_loss_fn is not None:
            self.pred_loss_fn.set_log_pi_from_counts(n0, n1)
        elif self.bce_log_pi is not None:
            self.bce_log_pi.copy_(_training_log_priors(n0, n1))

    def predict_logits(self, output):
        """Score encoded pairs without labels, KL evaluation or prior inversion."""
        if self.pred_loss_fn is not None:
            return self.pred_loss_fn.logits(output['z1_K'], output['z2_K'])
        logit = output['logit']
        if self.bce_log_pi is not None:
            # A single logit is the difference of the two adjusted class scores.
            logit = logit + self.logit_adjust_tau * (self.bce_log_pi[1] - self.bce_log_pi[0])
        return logit

    # ──────────── 2. KL 散度 (变分压缩) ────────────

    def kl_loss(self, mu_q, logvar_q, mu_r, logvar_r):
        """解析高斯 KL（无 flow 时使用）。"""
        var_q = logvar_q.exp()
        var_r = logvar_r.exp().clamp(min=1e-6)

        kl = 0.5 * (
            var_q / var_r
            + (mu_r - mu_q) ** 2 / var_r
            - 1.0
            + logvar_r - logvar_q
        ).sum(dim=-1)

        return kl.mean()

    def kl_loss_flow(self, z_0, mu_q, logvar_q,
                     z_K, sum_log_det_q, mu_r, logvar_r,
                     prior_flow):
        """后验 + 先验均带 normalizing flow 时的 KL；Planar 逆为固定点近似，RealNVP 为解析逆。"""
        var_q = logvar_q.exp().clamp(min=1e-6)

        log_q0 = -0.5 * (logvar_q + (z_0 - mu_q) ** 2 / var_q).sum(dim=-1)
        log_qK = log_q0 - sum_log_det_q

        z_r, log_det_r_inv = prior_flow.inverse(z_K)
        var_r = logvar_r.exp().clamp(min=1e-6)
        log_r0 = -0.5 * (logvar_r + (z_r - mu_r) ** 2 / var_r).sum(dim=-1)
        log_rK = log_r0 + log_det_r_inv

        kl = log_qK - log_rK
        return kl.mean()

    # ──────────── 总损失 ────────────

    def forward(self, pass_a_output, labels,
                current_epoch=0, prior_flow=None):
        logit = self.predict_logits(pass_a_output)
        l_bce = F.binary_cross_entropy_with_logits(logit, labels.float())

        mu1 = pass_a_output['mu1']
        logvar1 = pass_a_output['logvar1']
        mu2 = pass_a_output['mu2']
        logvar2 = pass_a_output['logvar2']

        mu_r1 = pass_a_output['mu_r1']
        logvar_r1 = pass_a_output['logvar_r1']
        mu_r2 = pass_a_output['mu_r2']
        logvar_r2 = pass_a_output['logvar_r2']

        if prior_flow is not None:
            kl1 = self.kl_loss_flow(
                pass_a_output['z1_0'], mu1, logvar1,
                pass_a_output['z1_K'], pass_a_output['log_det1'],
                mu_r1, logvar_r1, prior_flow,
            )
            kl2 = self.kl_loss_flow(
                pass_a_output['z2_0'], mu2, logvar2,
                pass_a_output['z2_K'], pass_a_output['log_det2'],
                mu_r2, logvar_r2, prior_flow,
            )
        else:
            kl1 = self.kl_loss(mu1, logvar1, mu_r1, logvar_r1)
            kl2 = self.kl_loss(mu2, logvar2, mu_r2, logvar_r2)
        l_kl = kl1 if self.kl_mode == 'single_side' else kl1 + kl2

        if self.kl_warmup_epochs > 0 and current_epoch < self.kl_warmup_epochs:
            beta_t = self.beta * (current_epoch / self.kl_warmup_epochs)
        else:
            beta_t = self.beta

        total = l_bce + beta_t * l_kl

        loss_dict = {
            'total': total.item(),
            'bce': l_bce.item(),
            'kl': l_kl.item() if torch.is_tensor(l_kl) else float(l_kl),
            '_logit_override': logit.detach(),
        }
        return total, loss_dict
