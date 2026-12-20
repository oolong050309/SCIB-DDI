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
    # Only replace the head. Both heads inherit LA (tau=1) from Config.
    'mlp_bce': dict(prediction_mode='bce'),
}

# Table 6(b): all four rows use the partner-only prior and cross-entropy.
MULTICLASS_CONTROLS = {
    'shared_partner': dict(use_type_mask=False),
    'per_type_mlp': dict(prediction_mode='mlp', mlp_class_specific=True),
    'no_la': dict(longtail_pred='none', logit_adjust_tau=0.0),
}

ABLATIONS = {
    'ChChMiner_inductive_s1': BINARY_CONTROLS,
    'ChChMiner_inductive_s2': BINARY_CONTROLS,
    'drugbank_cluster_S0': MULTICLASS_CONTROLS,
}


def scenarios(tag, variant):
    choices = (*ABLATIONS.get(tag, {}), 'scib')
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
