"""SCIB binary settings for the manuscript experiments."""
from dataclasses import dataclass


@dataclass
class Config:
    variant: str = 'scib'

    # Fixed partition and loader
    data_root: str = 'datasets/ChChMiner_transductive'
    batch_size: int = 256
    num_workers: int = 0

    # Graph encoder
    hidden_dim: int = 256
    edge_dim: int = 9
    num_gin_layers: int = 5
    dropout: float = 0.3
    temperature: float = 1.0

    # Motif-FGW and atom-level attention
    cross_drug_mode: str = 'motif_gw'
    cross_attn_num_heads: int = 8
    cross_attn_num_layers: int = 3
    cross_attn_dropout: float = 0.2
    motif_gw_num_motifs: int = 6
    motif_gw_sinkhorn_iters: int = 2  # Number of outer and inner solver iterations.
    motif_gw_epsilon: float = 0.2
    motif_gw_alpha: float = 0.7  # Feature weight. The relational term uses 1 - alpha.
    motif_gw_cost_mode: str = 'fgw'  # The single-cost controls keep the original coefficients.
    mask_mode: str = 'gumbel'  # The all-atoms control preserves padding masks.

    # Readout and flows
    set2set_steps: int = 3
    set2set_layers: int = 1
    num_flows: int = 4  # Zero uses diagonal Gaussians.
    flow_type: str = 'planar'

    # Loss and compression
    beta: float = 0.0005
    kl_warmup_epochs: int = 30
    prediction_mode: str = 'reverse_var'  # Gaussian density-ratio scoring with logit adjustment by default.
    longtail_pred: str = 'logit_adjust'
    logit_adjust_tau: float = 1.0
    kl_mode: str = 'symmetric'
    prior_mode: str = 'partner_cond'

    # Optimization
    epochs: int = 500
    lr: float = 0.0005
    weight_decay: float = 0.0
    lr_patience: int = 10
    min_lr: float = 1e-6
    grad_clip: float = 5.0
    es: int = 20  # Patience in validation rounds.
    eval_freq: int = 1

    # Mask temperature schedule
    temp_start: float = 1.0
    temp_end: float = 0.1
    temp_anneal_epochs: int = 100

    # Runtime
    seed: int = 42
    device: str = 'cuda'
    save_dir: str = 'checkpoints'
    log_interval: int = 50
