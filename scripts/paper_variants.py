"""Changes from the full SCIB settings in each panel of the ablation table."""

BINARY_CONTROLS = {
    'no_alignment': dict(cross_drug_mode='late_fusion'),
    'feature_ot': dict(motif_gw_cost_mode='feature_only'),
    'structure_gw': dict(motif_gw_cost_mode='structure_only'),
    'atom_attention': dict(cross_drug_mode='transformer'),
    'all_atoms': dict(mask_mode='all'),
    'single_kl': dict(kl_mode='single_side'),
    'unconditional': dict(prior_mode='standard_normal'),
    'zero_kl': dict(beta=0.0),
    'no_flow': dict(num_flows=0),
    'realnvp': dict(flow_type='realnvp', num_flows=4),
    'mlp_bce': dict(prediction_mode='bce', longtail_pred='none'),
}

SHARED = dict(use_type_mask=False, type_prior_mode='type_cond', longtail_pred='none')
SHARED_MLP = dict(**SHARED, prediction_mode='focal')
MULTICLASS_CONTROLS = {
    'shared_partner': dict(use_type_mask=False, type_prior_mode='partner_only'),
    'shared_class': SHARED,
    'shared_ce': dict(**SHARED_MLP, focal_gamma=0.0, focal_alpha_mode='none',
                      label_smoothing=0.05, motif_gw_epsilon=0.1),
    'shared_focal': dict(**SHARED_MLP, focal_gamma=2.0, focal_alpha_mode='none'),
    'shared_cb_focal': dict(**SHARED_MLP, focal_gamma=2.0, focal_alpha_mode='cb', cb_beta=0.99),
    'per_type_mlp': dict(use_type_mask=True, type_prior_mode='partner_only',
                         prediction_mode='focal', mlp_class_specific=True,
                         focal_gamma=0.0, focal_alpha_mode='none', label_smoothing=0.0,
                         longtail_pred='logit_adjust', logit_adjust_tau=1.0),
}

ABLATIONS = {
    'ChChMiner_inductive_s1': BINARY_CONTROLS,
    'ChChMiner_inductive_s2': BINARY_CONTROLS,
    'drugbank_cluster_S0': MULTICLASS_CONTROLS,
}


def scenarios(tag, variant):
    choices = ('scib', *ABLATIONS.get(tag, {}))
    if variant == 'all':
        return choices
    if variant not in choices:
        raise ValueError(f'{tag}: choose from {", ".join(choices)}')
    return (variant,)


def configure(config_class, controls, args, task_dir):
    """Apply one table row and check its split for runs on the bundled datasets."""
    if args.variant != 'scib' and args.variant not in controls:
        raise ValueError(f'Unknown variant {args.variant}')
    runtime = {k: v for k, v in vars(args).items() if k != 'metrics_json'}
    cfg = config_class(**runtime, **controls.get(args.variant, {}))
    root = (task_dir / cfg.data_root).resolve()
    if root.parent == (task_dir / 'datasets').resolve():
        scenarios(root.name, cfg.variant)
    return cfg
