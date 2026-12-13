"""Binary components, gradient flow and deterministic scoring on synthetic pairs."""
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
    criterion.pred_loss_fn.set_log_pi_from_counts(2, 2)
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


if __name__ == '__main__':
    test_binary()
    print('Binary component checks passed.')
