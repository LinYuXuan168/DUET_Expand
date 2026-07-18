import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock


REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / 'map_nav_src'))

from reverie.parser import parse_args  # noqa: E402


class ReverieParserTest(unittest.TestCase):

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


if __name__ == '__main__':
    unittest.main()
