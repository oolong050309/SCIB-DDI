"""Construct identical SCIB encoders and scoring heads for training and evaluation."""
import numpy as np
import torch

try:
    from numpy._core.multiarray import scalar
except ImportError:  # NumPy 1.x
    from numpy.core.multiarray import scalar

from config import Config
from losses import SCIBLoss
from model import SCIB


def build_model(cfg):
    return SCIB(
        hidden_dim=cfg.hidden_dim,
        temperature=cfg.temperature,
        cross_attn_num_heads=cfg.cross_attn_num_heads,
        cross_attn_num_layers=cfg.cross_attn_num_layers,
        cross_attn_dropout=cfg.cross_attn_dropout,
        edge_dim=cfg.edge_dim,
        num_gin_layers=cfg.num_gin_layers,
        dropout=cfg.dropout,
        set2set_steps=cfg.set2set_steps,
        set2set_layers=cfg.set2set_layers,
        num_flows=cfg.num_flows,
        cross_drug_mode=cfg.cross_drug_mode,
        motif_gw_num_motifs=cfg.motif_gw_num_motifs,
        motif_gw_sinkhorn_iters=cfg.motif_gw_sinkhorn_iters,
        motif_gw_epsilon=cfg.motif_gw_epsilon,
        motif_gw_alpha=cfg.motif_gw_alpha,
        motif_gw_cost_mode=cfg.motif_gw_cost_mode,
        prediction_mode=cfg.prediction_mode,
        mask_mode=cfg.mask_mode,
        flow_type=cfg.flow_type,
        prior_mode=cfg.prior_mode,
    ).to(cfg.device)


def build_criterion(cfg):
    return SCIBLoss(
        beta=cfg.beta,
        kl_warmup_epochs=cfg.kl_warmup_epochs,
        prediction_mode=cfg.prediction_mode,
        latent_dim=cfg.hidden_dim,
        longtail_pred=cfg.longtail_pred,
        logit_adjust_tau=cfg.logit_adjust_tau,
        kl_mode=cfg.kl_mode,
    ).to(cfg.device)


def load_model_and_criterion(path, device):
    """Restore both trainable modules. The Gaussian head lives in the loss."""
    if not path.is_file():
        raise FileNotFoundError(f"Provide a trained SCIB checkpoint with --checkpoint: {path}")
    # Older runs stored NumPy validation scores alongside the tensor weights.
    numeric = [scalar, np.dtype, type(np.dtype(np.float64)), type(np.dtype(np.float32))]
    with torch.serialization.safe_globals([Config, *numeric]):
        state = torch.load(path, map_location='cpu', weights_only=True)
    cfg = state['config']
    cfg.device = device
    model = build_model(cfg)
    criterion = build_criterion(cfg)
    model.load_state_dict(state['model_state_dict'])
    criterion.load_state_dict(state['criterion_state_dict'])
    return model.eval(), criterion.eval(), cfg
