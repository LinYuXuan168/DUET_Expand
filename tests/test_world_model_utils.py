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
class WorldModelUtilsTest(unittest.TestCase):

    def test_k1_is_detached_and_all_steps_receive_auxiliary_gradients(self):
        from models.world_model_utils import (
            first_prediction_for_decision,
            multistep_reconstruction_terms,
        )

        predictions = torch.randn(2, 3, 4, requires_grad=True)
        decision_state = first_prediction_for_decision(predictions)
        self.assertEqual(tuple(decision_state.shape), (2, 1, 4))
        self.assertFalse(decision_state.requires_grad)
        self.assertTrue(torch.equal(decision_state, predictions[:, :1]))

        numerator, denominator, _ = multistep_reconstruction_terms(
            predictions,
            torch.zeros_like(predictions),
            torch.ones(2, 3),
            gamma=0.8,
        )
        (numerator / denominator).backward()
        for step in range(3):
            self.assertGreater(
                predictions.grad[:, step].abs().sum().item(), 0.0
            )

    def test_multistep_weights_and_masks(self):
        from models.world_model_utils import multistep_reconstruction_terms

        predictions = torch.zeros(1, 3, 2)
        targets = torch.tensor([[[1.0, 1.0], [2.0, 2.0], [3.0, 3.0]]])
        numerator, denominator, step_mse = multistep_reconstruction_terms(
            predictions,
            targets,
            torch.ones(1, 3),
            gamma=0.8,
        )
        self.assertTrue(torch.equal(step_mse, torch.tensor([[1.0, 4.0, 9.0]])))
        self.assertTrue(math.isclose(numerator.item(), 9.96, rel_tol=1e-6))
        self.assertTrue(math.isclose(denominator.item(), 2.44, rel_tol=1e-6))

        masked_numerator, masked_denominator, _ = \
            multistep_reconstruction_terms(
                predictions,
                targets,
                torch.tensor([[1.0, 1.0, 0.0]]),
                gamma=0.8,
            )
        self.assertTrue(
            math.isclose(masked_numerator.item(), 4.2, rel_tol=1e-6)
        )
        self.assertTrue(
            math.isclose(masked_denominator.item(), 1.8, rel_tol=1e-6)
        )

    def test_future_targets_start_at_preselected_node_and_handle_short_paths(self):
        from models.world_model_utils import select_future_viewpoints

        paths = {
            'scan': {
                'selected': {
                    'goal': ['selected', 'next', 'goal'],
                    'near': ['selected', 'near'],
                },
            },
        }
        self.assertEqual(
            select_future_viewpoints(
                paths, 'scan', 'selected', 'goal', False, 3
            ),
            ['selected', 'next', 'goal'],
        )
        self.assertEqual(
            select_future_viewpoints(
                paths, 'scan', 'selected', 'near', False, 3
            ),
            ['selected', 'near'],
        )
        self.assertEqual(
            select_future_viewpoints(
                paths, 'scan', 'selected', 'goal', True, 3
            ),
            [],
        )
        self.assertEqual(
            select_future_viewpoints(
                paths, 'scan', None, 'goal', False, 3
            ),
            [],
        )
        with self.assertRaisesRegex(RuntimeError, 'No path'):
            select_future_viewpoints(
                paths, 'scan', 'selected', 'missing', False, 3
            )

    def test_single_step_spm_checkpoint_expands_to_three_steps(self):
        from models.world_model_utils import migrate_decoder_horizon

        weight = torch.arange(768 * 2, dtype=torch.float32).reshape(768, 2)
        bias = torch.arange(768, dtype=torch.float32)
        state_dict = {
            'decoder.6.weight': weight,
            'decoder.6.bias': bias,
        }
        migrated, changed = migrate_decoder_horizon(
            state_dict,
            {'pred_horizon': 1},
            set(state_dict),
            target_horizon=3,
            output_layer='decoder.6',
            model_name='spm_cvae',
        )
        self.assertTrue(changed)
        self.assertEqual(tuple(migrated['decoder.6.weight'].shape), (2304, 2))
        self.assertEqual(tuple(migrated['decoder.6.bias'].shape), (2304,))
        for step in range(3):
            self.assertTrue(torch.equal(
                migrated['decoder.6.weight'][step * 768:(step + 1) * 768],
                weight,
            ))
            self.assertTrue(torch.equal(
                migrated['decoder.6.bias'][step * 768:(step + 1) * 768],
                bias,
            ))

    def test_three_step_checkpoint_loads_unchanged_and_other_horizons_fail(self):
        from models.world_model_utils import migrate_decoder_horizon

        state_dict = {
            'decoder.6.weight': torch.zeros(2304, 2),
            'decoder.6.bias': torch.zeros(2304),
        }
        unchanged, changed = migrate_decoder_horizon(
            state_dict,
            {'pred_horizon': 3},
            set(state_dict),
            target_horizon=3,
            output_layer='decoder.6',
            model_name='spm_cvae',
        )
        self.assertIs(unchanged, state_dict)
        self.assertFalse(changed)

        two_step = {
            'decoder.6.weight': torch.zeros(1536, 2),
            'decoder.6.bias': torch.zeros(1536),
        }
        with self.assertRaisesRegex(RuntimeError, 'only single-step'):
            migrate_decoder_horizon(
                two_step,
                {'pred_horizon': 2},
                set(two_step),
                target_horizon=3,
                output_layer='decoder.6',
                model_name='spm_cvae',
            )


if __name__ == '__main__':
    unittest.main()
