import json
import sys
import tempfile
import unittest
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / 'scripts'))

from build_reverie_dest_room_type_file import (  # noqa: E402
    build_mapping,
    make_instr_id,
)


class ReverieDestinationRoomMappingTest(unittest.TestCase):

    def test_instruction_ids_match_reverie_loader(self):
        self.assertEqual(
            make_instr_id({'path_id': 7, 'objId': 12}, 2),
            '7_12_2',
        )
        self.assertEqual(make_instr_id({'id': '2021'}, 1), '2021_1')

    def test_builds_mapping_without_modifying_annotations(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            annotation_dir = Path(tmpdir)
            train_path = annotation_dir / 'REVERIE_train_enc.json'
            test_path = annotation_dir / 'REVERIE_test_enc.json'
            train_data = [{
                'path_id': 7,
                'objId': 12,
                'instructions': ['Go into the kitchen and stop.'],
            }]
            test_data = [{
                'id': '2021',
                'instructions': ['Walk to the sculpture and wait.'],
            }]
            train_text = json.dumps(train_data)
            test_text = json.dumps(test_data)
            train_path.write_text(train_text)
            test_path.write_text(test_text)

            mapping, debug_rows, stats = build_mapping(
                annotation_dir, ('train', 'test')
            )

            self.assertEqual(mapping['7_12_0'], 'kitchen')
            self.assertEqual(mapping['2021_0'], '<UNK>')
            self.assertEqual(stats['mapping_keys'], 2)
            self.assertEqual(stats['unknown_records'], 1)
            self.assertEqual(len(debug_rows), 2)
            self.assertEqual(train_path.read_text(), train_text)
            self.assertEqual(test_path.read_text(), test_text)

    def test_rejects_conflicting_duplicate_ids(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            annotation_dir = Path(tmpdir)
            common = {'path_id': 7, 'objId': 12}
            (annotation_dir / 'REVERIE_train_enc.json').write_text(
                json.dumps([dict(
                    common,
                    instructions=['Go to the kitchen and stop.'],
                )])
            )
            (annotation_dir / 'REVERIE_val_seen_enc.json').write_text(
                json.dumps([dict(
                    common,
                    instructions=['Go to the bathroom and stop.'],
                )])
            )

            with self.assertRaisesRegex(ValueError, 'Conflicting room labels'):
                build_mapping(annotation_dir, ('train', 'val_seen'))


if __name__ == '__main__':
    unittest.main()
