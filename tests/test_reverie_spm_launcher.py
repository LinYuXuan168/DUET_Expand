import unittest
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]


class ReverieSPMLauncherTest(unittest.TestCase):

    def test_launcher_uses_three_step_discounted_zero_kl_configuration(self):
        launcher = (
            REPO_ROOT / 'map_nav_src' / 'scripts' /
            'run_reverie_spm_dest.sh'
        ).read_text()

        self.assertIn('pred_horizon=3', launcher)
        self.assertIn('multistep_loss_gamma=0.8', launcher)
        self.assertIn('world_model_beta=0.0', launcher)
        self.assertIn('--pred_horizon ${pred_horizon}', launcher)
        self.assertIn(
            '--multistep_loss_gamma ${multistep_loss_gamma}', launcher
        )
        self.assertIn('--world_model_beta ${world_model_beta}', launcher)
        self.assertIn(
            '-k${pred_horizon}-g${multistep_loss_gamma}'
            '-beta${world_model_beta}',
            launcher,
        )


if __name__ == '__main__':
    unittest.main()
