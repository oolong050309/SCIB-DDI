"""Binary components, gradient flow and deterministic scoring on synthetic pairs."""
import math

import torch

from components import build_criterion, build_model
from config import Config
from dataset import collate_ddi
from features import smiles_to_graph
from model import MaskGenerator


def test_binary():
    torch.manual_seed(42)
    cfg = Config(device='cpu')
    model = build_model(cfg)
    criterion = build_criterion(cfg)
    criterion.set_log_pi_from_counts(2, 2)
    graphs = [smiles_to_graph(s, num_motifs=cfg.motif_gw_num_motifs)
              for s in ('CCO', 'CCC', 'CCC(=O)O', 'CCN')]
    g1, g2, y = collate_ddi([(graphs[i], graphs[(i + 1) % 4], i % 2, i, i + 1)
                             for i in range(4)])
    out = model(g1, g2)
    loss, parts = criterion(out, y, current_epoch=3, prior_flow=model.prior_flow)
    assert torch.isfinite(loss)
    torch.testing.assert_close(parts['_logit_override'], criterion.predict_logits(out))
    loss.backward()
    for module in (model, criterion):
        gradients = [p.grad for p in module.parameters() if p.grad is not None]
        assert gradients and all(torch.isfinite(g).all() for g in gradients)

    model.eval()
    criterion.eval()
    with torch.no_grad():
        first = criterion.predict_logits(model(g1, g2))
        second = criterion.predict_logits(model(g1, g2))
        torch.testing.assert_close(first, second, rtol=0, atol=0)
        # Deletion can remove the last SMARTS match. Use the surviving real atoms.
        valid = torch.tensor([[True, True, False]])
        k = cfg.motif_gw_num_motifs
        _, assignments, masses, _ = model.cross_attn._extract_motifs(
            torch.ones(1, 3, cfg.hidden_dim), valid, torch.zeros(1, 3, k),
        )
        torch.testing.assert_close(assignments[:, :, 0], valid.float())
        torch.testing.assert_close(masses[:, 0], torch.ones(1))
        assert not masses[:, 1:].any()
        all_atoms = MaskGenerator(4, mask_mode='all')
        for weights in all_atoms(torch.ones(1, 3, 4), valid):
            torch.testing.assert_close(weights, valid.float())


def test_mlp_logit_adjustment():
    cfg = Config(device='cpu', prediction_mode='bce', logit_adjust_tau=0.5)
    criterion = build_criterion(cfg)
    criterion.set_log_pi_from_counts(8, 2)
    raw = torch.tensor([-0.3, 0.7], requires_grad=True)
    labels = torch.tensor([0, 1])
    out = {k: torch.zeros(2, 1) for k in (
        'mu1', 'mu2', 'logvar1', 'logvar2', 'mu_r1', 'mu_r2', 'logvar_r1', 'logvar_r2')}
    out['logit'] = raw
    expected = raw.detach() + 0.5 * math.log(3 / 9)
    loss, parts = criterion(out, labels)
    torch.testing.assert_close(parts['_logit_override'], expected)
    torch.testing.assert_close(loss, torch.nn.functional.binary_cross_entropy_with_logits(
        expected, labels.float()))
    loss.backward()
    torch.testing.assert_close(raw.grad, (expected.sigmoid() - labels) / labels.numel())

    restored = build_criterion(cfg)
    restored.load_state_dict(criterion.state_dict())
    torch.testing.assert_close(restored.eval().predict_logits(out), expected)


if __name__ == '__main__':
    test_binary()
    test_mlp_logit_adjustment()
    print('Binary component checks passed.')
