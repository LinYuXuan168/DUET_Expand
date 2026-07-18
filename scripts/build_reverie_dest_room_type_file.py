#!/usr/bin/env python3
"""Build an instruction-id to destination-room mapping for REVERIE."""

import argparse
import json
from pathlib import Path

from add_dest_room_type_to_r2r import annotate_item


DEFAULT_SPLITS = (
    'train',
    'val_train_seen',
    'val_seen',
    'val_unseen',
    'test',
)


def make_instr_id(item, instruction_index):
    """Match the identifier convention in reverie.data_utils.construct_instrs."""
    if item.get('objId') is not None:
        if 'path_id' not in item:
            raise ValueError('REVERIE item with objId is missing path_id')
        return '%s_%s_%d' % (
            item['path_id'], item['objId'], instruction_index
        )
    if 'id' not in item:
        raise ValueError('REVERIE item without objId is missing id')
    return '%s_%d' % (item['id'], instruction_index)


def build_mapping(annotation_dir, splits=DEFAULT_SPLITS):
    annotation_dir = Path(annotation_dir)
    mapping = {}
    debug_rows = []
    record_count = 0
    unknown_count = 0

    for split in splits:
        input_path = annotation_dir / ('REVERIE_%s_enc.json' % split)
        if not input_path.is_file():
            raise FileNotFoundError(
                'REVERIE annotation does not exist: %s' % input_path
            )
        with input_path.open('r') as infile:
            data = json.load(infile)
        if not isinstance(data, list):
            raise ValueError('%s must contain a JSON list' % input_path)

        for item in data:
            annotated, details = annotate_item(item)
            room_type = annotated['dest_room_type']
            record_count += 1
            if room_type == '<UNK>':
                unknown_count += 1

            for index, _ in enumerate(item.get('instructions', [])):
                instr_id = make_instr_id(item, index)
                previous = mapping.get(instr_id)
                if previous is not None and previous != room_type:
                    raise ValueError(
                        'Conflicting room labels for %s: %s vs %s' % (
                            instr_id, previous, room_type
                        )
                    )
                mapping[instr_id] = room_type

            debug_rows.append({
                'split': split,
                'path_id': item.get('path_id'),
                'id': item.get('id'),
                'objId': item.get('objId'),
                'dest_room_type': room_type,
                'instructions': details,
            })

    stats = {
        'records': record_count,
        'known_records': record_count - unknown_count,
        'unknown_records': unknown_count,
        'mapping_keys': len(mapping),
    }
    return mapping, debug_rows, stats


def write_mapping(mapping, output_path):
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open('w') as outfile:
        json.dump(
            mapping,
            outfile,
            ensure_ascii=False,
            indent=2,
            sort_keys=True,
        )


def write_debug_rows(debug_rows, output_path):
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open('w') as outfile:
        for row in debug_rows:
            outfile.write(json.dumps(row, ensure_ascii=False) + '\n')


def default_annotation_dir():
    duet_root = Path(__file__).resolve().parents[1]
    return duet_root.parent / 'datasets' / 'REVERIE' / 'annotations'


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        '--annotation-dir',
        type=Path,
        default=default_annotation_dir(),
    )
    parser.add_argument('--splits', nargs='+', default=list(DEFAULT_SPLITS))
    parser.add_argument('--output', type=Path, default=None)
    parser.add_argument('--debug-jsonl', type=Path, default=None)
    args = parser.parse_args()

    output_path = args.output
    if output_path is None:
        output_path = args.annotation_dir / 'REVERIE_dest_room_type.json'

    mapping, debug_rows, stats = build_mapping(
        args.annotation_dir, args.splits
    )
    write_mapping(mapping, output_path)
    if args.debug_jsonl is not None:
        write_debug_rows(debug_rows, args.debug_jsonl)

    coverage = 100.0 * stats['known_records'] / max(stats['records'], 1)
    print('Wrote %d mappings to %s' % (stats['mapping_keys'], output_path))
    print(
        'Room labels: %d/%d known (%.2f%%), %d <UNK>' % (
            stats['known_records'], stats['records'], coverage,
            stats['unknown_records']
        )
    )


if __name__ == '__main__':
    main()
