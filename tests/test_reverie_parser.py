import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock


REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / 'map_nav_src'))

from reverie.parser import parse_args  # noqa: E402


class ReverieParserTest(unittest.TestCase):

    def test_aux_world_models_enable_cross_pred_state(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            room_file = Path(tmpdir) / 'room.tsv'
            room_file.write_text('placeholder')

            cases = (
                ('plain', []),
                (
                    'legacy',
                    [
                        '--use_world_model',
                        '--vae_ckpt_file', str(Path(tmpdir) / 'vae.pth'),
                        '--image_feat_size', '768',
                        '--obj_feat_size', '768',
                    ],
                ),
                (
                    'spm',
                    [
                        '--use_spm_dest_room',
                        '--image_feat_size', '768',
                        '--room_type_feat_file', str(room_file),
                    ],
                ),
            )

            for name, model_args in cases:
                with self.subTest(name=name):
                    output_dir = Path(tmpdir) / name
                    with mock.patch.object(sys, 'argv', [
                        'main_nav_obj.py',
                        '--output_dir', str(output_dir),
                        *model_args,
                    ]):
                        args = parse_args()
                    self.assertEqual(
                        args.cvae_pre_ns,
                        name in ('legacy', 'spm'),
                    )

    def test_world_model_flags_are_mutually_exclusive(self):
        with mock.patch.object(sys, 'argv', [
            'main_nav_obj.py',
            '--use_world_model',
            '--use_spm_dest_room',
        ]):
            with self.assertRaises(SystemExit):
                parse_args()

    def test_spm_rejects_missing_room_feature_file(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            missing = Path(tmpdir) / 'missing.tsv'
            output_dir = Path(tmpdir) / 'output'
            with mock.patch.object(sys, 'argv', [
                'main_nav_obj.py',
                '--use_spm_dest_room',
                '--image_feat_size', '768',
                '--room_type_feat_file', str(missing),
                '--output_dir', str(output_dir),
            ]):
                with self.assertRaisesRegex(
                    FileNotFoundError, 'Room-type feature file'
                ):
                    parse_args()

    def test_spm_rejects_missing_mapping_file(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            room_file = Path(tmpdir) / 'room.tsv'
            room_file.write_text('placeholder')
            missing = Path(tmpdir) / 'missing.json'
            output_dir = Path(tmpdir) / 'output'
            with mock.patch.object(sys, 'argv', [
                'main_nav_obj.py',
                '--use_spm_dest_room',
                '--image_feat_size', '768',
                '--room_type_feat_file', str(room_file),
                '--dest_room_type_file', str(missing),
                '--output_dir', str(output_dir),
            ]):
                with self.assertRaisesRegex(
                    FileNotFoundError, 'Destination room-type mapping'
                ):
                    parse_args()

    def test_spm_defaults_to_three_step_horizon(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            room_file = Path(tmpdir) / 'room.tsv'
            room_file.write_text('placeholder')
            output_dir = Path(tmpdir) / 'output'
            with mock.patch.object(sys, 'argv', [
                'main_nav_obj.py',
                '--use_spm_dest_room',
                '--image_feat_size', '768',
                '--room_type_feat_file', str(room_file),
                '--output_dir', str(output_dir),
            ]):
                args = parse_args()
        self.assertEqual(args.pred_horizon, 3)
        self.assertEqual(args.multistep_loss_gamma, 0.8)


if __name__ == '__main__':
    unittest.main()
