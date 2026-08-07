import math
import sys
import unittest
from pathlib import Path


try:
    import torch
except ImportError:
    torch = None


REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / 'map_nav_src'))


@unittest.skipIf(torch is None, 'PyTorch is not installed')
class SPMConditionalVAETest(unittest.TestCase):

    def _inputs(self):
        selected = torch.randn(2, 768)
        language = torch.randn(2, 4, 768)
        language_mask = torch.ones(2, 4, dtype=torch.bool)
        pre_action = torch.randn(2, 768)
        return selected, language, language_mask, pre_action

    def test_visual_and_room_targets_produce_expected_shape(self):
        from models.cvae import SPMConditionalVAE

        model = SPMConditionalVAE(
            view_feat_size=768,
            room_type_feat_size=2048,
            state_dim=768,
            semantic_dim=256,
            pred_horizon=3,
        )
        model.eval()
        inputs = self._inputs()
        with torch.no_grad():
            visual_out, visual_mu, visual_log_var = model(
                *inputs,
                target_visual_fts=torch.randn(2, 1, 768),
            )
            room_out, room_mu, room_log_var = model(
                *inputs,
                target_room_type_fts=torch.randn(2, 1, 2048),
            )

        for tensor in (
            visual_out, visual_mu, visual_log_var,
            room_out, room_mu, room_log_var,
        ):
            self.assertTrue(math.isfinite(tensor.float().mean().item()))
        self.assertEqual(tuple(visual_out.shape), (2, 3, 768))
        self.assertEqual(tuple(room_out.shape), (2, 3, 768))

    def test_visual_target_supports_backward(self):
        from models.cvae import SPMConditionalVAE

        model = SPMConditionalVAE(
            view_feat_size=768,
            room_type_feat_size=2048,
            state_dim=768,
            semantic_dim=256,
            pred_horizon=3,
        )
        model.train()
        output, mu, log_var = model(
            *self._inputs(),
            target_visual_fts=torch.randn(2, 1, 768),
        )
        loss = output.square().mean() + mu.square().mean() + \
            log_var.square().mean()
        loss.backward()
        self.assertTrue(any(
            parameter.grad is not None for parameter in model.parameters()
        ))
        decoder_grad = model.decoder[-1].weight.grad.reshape(3, 768, -1)
        for step in range(3):
            self.assertGreater(decoder_grad[step].abs().sum().item(), 0.0)


if __name__ == '__main__':
    unittest.main()
