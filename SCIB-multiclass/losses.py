"""DrugBank prediction losses and two-sided conditional compression."""

import torch
import torch.nn as nn
import torch.nn.functional as F


class ReverseVariationalPredLoss(nn.Module):
    """Learn class-specific Gaussian parameters separately for each position."""

    _LV_MIN = -4
    _LV_MAX = 4

    def __init__(
        self,
        num_classes,
        latent_dim,
        class_priors=None,
        longtail_pred: str = 'none',
        logit_adjust_tau: float = 1.0,
    ):
        super().__init__()
        self.C = num_classes
        self.d = latent_dim
        self.longtail_pred = longtail_pred
        self.logit_adjust_tau = float(logit_adjust_tau)

        if class_priors is not None:
            cp = class_priors.detach().float().view(-1)
            assert cp.numel() == num_classes, 'class_priors 长度须等于 num_classes'
            cp = cp / cp.sum().clamp(min=1e-12)
            self.register_buffer('log_pi', torch.log(cp.clamp(min=1e-8)))
        else:
            uni = torch.full((num_classes,), 1.0 / num_classes)
            self.register_buffer('log_pi', torch.log(uni))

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

    def compute_scores(self, z1_all, z2_all):
        """
        GDA 推理: 对每个类别 c 计算密度比 logit，drug1/drug2 独立参数。

        Args:
            z1_all: (B, C, d) 各类型假设下的 drug-1 latent
            z2_all: (B, C, d) 各类型假设下的 drug-2 latent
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

    def forward(self, z1_all, z2_all, labels):
        scores = self.compute_scores(z1_all, z2_all)
        if self.longtail_pred == 'logit_adjust':
            scores = scores + self.logit_adjust_tau * self.log_pi.view(1, -1)
        return F.cross_entropy(scores, labels), scores

    def forward_single(self, z1, z2, labels):
        # A shared mask supplies one code per position for every class.
        return self.forward(z1.unsqueeze(1), z2.unsqueeze(1), labels)


class FocalLoss(nn.Module):
    """
    Focal Loss: -α_t (1-p_t)^γ log(p_t)

    α: 每类权重张量 (C,)，用于补偿类别不平衡。None 表示所有类等权。
    γ: 标量聚焦参数。
    """

    def __init__(self, gamma=2.0, label_smoothing=0.0, alpha=None):
        super().__init__()
        self.gamma = gamma
        self.label_smoothing = label_smoothing
        if alpha is not None:
            self.register_buffer('alpha', alpha)
        else:
            self.alpha = None

    def forward(self, logits, targets):
        log_probs = F.log_softmax(logits, dim=-1)
        probs = log_probs.exp()

        if self.label_smoothing > 0:
            n_classes = logits.size(-1)
            smooth = self.label_smoothing / n_classes
            one_hot = torch.zeros_like(logits).scatter(
                1, targets.unsqueeze(1), 1.0
            )
            one_hot = one_hot * (1.0 - self.label_smoothing) + smooth
            ce = -(one_hot * log_probs).sum(dim=-1)
            p_t = (one_hot * probs).sum(dim=-1)
        else:
            ce = F.nll_loss(log_probs, targets, reduction='none')
            p_t = probs.gather(1, targets.unsqueeze(1)).squeeze(1)

        focal_weight = (1.0 - p_t) ** self.gamma

        if self.alpha is not None:
            alpha_t = self.alpha[targets]
            return (alpha_t * focal_weight * ce).mean()

        return (focal_weight * ce).mean()


class SCIBLoss(nn.Module):

    def __init__(self, beta=0.0001,
                 focal_gamma=2.0, label_smoothing=0.05,
                 kl_warmup_epochs=30, focal_alpha=None,
                 num_classes=None, embed_dim=None,
                 prediction_mode='focal', class_priors=None,
                 longtail_pred: str = 'none',
                 logit_adjust_tau: float = 1.0):
        super().__init__()
        self.beta = beta
        self.kl_warmup_epochs = kl_warmup_epochs
        self.prediction_mode = prediction_mode
        self.longtail_pred = longtail_pred
        self.logit_adjust_tau = float(logit_adjust_tau)

        if class_priors is not None:
            cp = class_priors.detach().float().view(-1)
            self.register_buffer('_log_pi_focal', torch.log(
                (cp / cp.sum().clamp(min=1e-12)).clamp(min=1e-8)
            ))
        else:
            self._log_pi_focal = None

        self.focal_loss = None
        self.pred_loss_fn = None
        if prediction_mode == 'reverse_var':
            if num_classes is None or embed_dim is None:
                raise ValueError(
                    "reverse_var 模式需要 num_classes 与 embed_dim"
                )
            self.pred_loss_fn = ReverseVariationalPredLoss(
                num_classes,
                embed_dim,
                class_priors=class_priors,
                longtail_pred=self.longtail_pred,
                logit_adjust_tau=self.logit_adjust_tau,
            )
        else:
            self.focal_loss = FocalLoss(gamma=focal_gamma,
                                        label_smoothing=label_smoothing,
                                        alpha=focal_alpha)


    def classification_loss(self, scores, labels):
        logits = scores
        if (
            self.prediction_mode == 'focal'
            and self.longtail_pred == 'logit_adjust'
            and self._log_pi_focal is not None
        ):
            logits = scores + self.logit_adjust_tau * self._log_pi_focal.view(1, -1)
        return self.focal_loss(logits, labels)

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
        """Score all candidates and apply conditional KL to the labeled type."""
        if pass_a_output.get('uncond_mask', False):
            scores = pass_a_output['scores']
            scores_override = None
            if self.prediction_mode == 'reverse_var':
                z1_K = pass_a_output['z1_K']
                z2_K = pass_a_output['z2_K']
                l_ce, scores_override = self.pred_loss_fn.forward_single(z1_K, z2_K, labels)
            else:
                l_ce = self.focal_loss(scores, labels)

            mu1 = pass_a_output['mu1']
            logvar1 = pass_a_output['logvar1']
            mu2 = pass_a_output['mu2']
            logvar2 = pass_a_output['logvar2']
            mu_r1 = pass_a_output['mu_r1']
            logvar_r1 = pass_a_output['logvar_r1']
            mu_r2 = pass_a_output['mu_r2']
            logvar_r2 = pass_a_output['logvar_r2']

            z1_0 = pass_a_output['z1_0']
            z1_K = pass_a_output['z1_K']
            log_det1 = pass_a_output['log_det1']
            z2_0 = pass_a_output['z2_0']
            z2_K = pass_a_output['z2_K']
            log_det2 = pass_a_output['log_det2']
            l_kl = (
                self.kl_loss_flow(z1_0, mu1, logvar1,
                                  z1_K, log_det1,
                                  mu_r1, logvar_r1, prior_flow)
                + self.kl_loss_flow(z2_0, mu2, logvar2,
                                    z2_K, log_det2,
                                    mu_r2, logvar_r2, prior_flow)
            )

            beta_t = self._beta_schedule(current_epoch)
            total = l_ce + beta_t * l_kl
            loss_dict = {
                'total': total.item(),
                'ce': l_ce.item(),
                'kl': l_kl.item(),
            }
            if scores_override is not None:
                loss_dict['_scores_override'] = scores_override.detach()
            return total, loss_dict

        scores = pass_a_output['scores']
        mu1_all = pass_a_output['mu1_all']
        mu2_all = pass_a_output['mu2_all']
        logvar1_all = pass_a_output['logvar1_all']
        logvar2_all = pass_a_output['logvar2_all']
        mu_r1_all = pass_a_output['mu_r1_all']
        logvar_r1_all = pass_a_output['logvar_r1_all']
        mu_r2_all = pass_a_output['mu_r2_all']
        logvar_r2_all = pass_a_output['logvar_r2_all']

        B = labels.size(0)
        idx = torch.arange(B, device=labels.device)

        # ① 分类 / 预测项
        scores_override = None
        if self.prediction_mode == 'reverse_var':
            z1_all = pass_a_output['z1_all']
            z2_all = pass_a_output['z2_all']
            l_ce, scores_override = self.pred_loss_fn(
                z1_all, z2_all, labels,
            )
        else:
            l_ce = self.classification_loss(scores, labels)
            if (self.prediction_mode == 'focal'
                    and self.longtail_pred == 'logit_adjust'
                    and self._log_pi_focal is not None):
                scores_override = scores + self.logit_adjust_tau * self._log_pi_focal.view(1, -1)

        # ② KL 压缩 (仅真实类型)
        mu1_true = mu1_all[idx, labels]
        logvar1_true = logvar1_all[idx, labels]
        mu2_true = mu2_all[idx, labels]
        logvar2_true = logvar2_all[idx, labels]

        mu_r1 = mu_r1_all[idx, labels]
        logvar_r1 = logvar_r1_all[idx, labels]
        mu_r2 = mu_r2_all[idx, labels]
        logvar_r2 = logvar_r2_all[idx, labels]

        z1_0_true = pass_a_output['z1_0_all'][idx, labels]
        z1_K_true = pass_a_output['z1_all'][idx, labels]
        log_det1_true = pass_a_output['log_det1'][idx, labels]

        z2_0_true = pass_a_output['z2_0_all'][idx, labels]
        z2_K_true = pass_a_output['z2_all'][idx, labels]
        log_det2_true = pass_a_output['log_det2'][idx, labels]

        l_kl = (
            self.kl_loss_flow(z1_0_true, mu1_true, logvar1_true,
                              z1_K_true, log_det1_true,
                              mu_r1, logvar_r1, prior_flow)
            + self.kl_loss_flow(z2_0_true, mu2_true, logvar2_true,
                                z2_K_true, log_det2_true,
                                mu_r2, logvar_r2, prior_flow)
        )

        beta_t = self._beta_schedule(current_epoch)
        total = l_ce + beta_t * l_kl

        loss_dict = {
            'total': total.item(),
            'ce': l_ce.item(),
            'kl': l_kl.item(),
        }
        if scores_override is not None:
            loss_dict['_scores_override'] = scores_override.detach()

        return total, loss_dict
