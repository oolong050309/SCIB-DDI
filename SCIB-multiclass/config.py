"""SCIB multiclass settings for the manuscript experiments."""
from dataclasses import dataclass


@dataclass
class Config:
    variant: str = 'scib'

    # Fixed partition and loader
    data_root: str = 'datasets/drugbank_cluster_S0'
    batch_size: int = 128
    num_workers: int = 0

    # Graph encoder
    hidden_dim: int = 128
    edge_dim: int = 9
    num_gin_layers: int = 5
    dropout: float = 0.1  # Effective GINE dropout in the training code.
    temperature: float = 1.0
    type_embed_dim: int = 32
    num_types: int = 86

    # Motif-FGW
    motif_gw_num_motifs: int = 6
    motif_gw_sinkhorn_iters: int = 4  # Number of outer and inner solver iterations.
    motif_gw_epsilon: float = 0.2
    motif_gw_alpha: float = 0.5  # Feature weight. The relational term uses 1 - alpha.

    # Readout and flows
    set2set_steps: int = 3
    set2set_layers: int = 1
    num_flows: int = 4

    # Candidate-specific scoring
    use_type_mask: bool = True  # False shares the atom mask across all candidate types.
    type_prior_mode: str = 'partner_only'  # type_cond also supplies the class embedding to the prior.
    prediction_mode: str = 'reverse_var'  # Gaussian density-ratio scoring with logit adjustment by default.
    mlp_class_specific: bool = False  # The matched MLP uses output c for candidate c.
    longtail_pred: str = 'logit_adjust'
    logit_adjust_tau: float = 1.0

    # Loss and compression
    beta: float = 1e-4
    focal_gamma: float = 2.0
    focal_alpha_mode: str = 'cb'
    cb_beta: float = 0.99
    label_smoothing: float = 0.05
    kl_warmup_epochs: int = 30

    # Optimization
    epochs: int = 200
    lr: float = 1e-4
    weight_decay: float = 5e-5
    lr_scheduler: str = 'cosine'
    lr_step_size: int = 50
    lr_gamma_decay: float = 0.5
    min_lr: float = 1e-6
    grad_clip: float = 5.0
    eval_every: int = 1
    early_stop_patience: int = 80
    early_stop_min_epoch: int = 50
    early_stop_min_delta: float = 1e-4

    # Mask temperature schedule
    temp_start: float = 1.0
    temp_end: float = 0.1
    temp_anneal_epochs: int = 100

    # Runtime
    seed: int = 42
    device: str = 'cuda'
    save_dir: str = 'checkpoints'
    log_interval: int = 50
