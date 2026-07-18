#!/usr/bin/env python3
"""Expand path-level R2R destination-room labels to instr_id mappings."""

import argparse
import json


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        'json_files', nargs='+',
        help='one or more annotated inputs followed by the output JSON path'
    )
    args = parser.parse_args()
    if len(args.json_files) < 2:
        parser.error('provide at least one input JSON and one output JSON')
    input_files = args.json_files[:-1]
    output_json = args.json_files[-1]

    mapping = {}
    for input_json in input_files:
        with open(input_json, 'r') as infile:
            data = json.load(infile)
        for item in data:
            path_id = item['path_id']
            room_type = item.get('dest_room_type', '<UNK>')
            for index, _ in enumerate(item.get('instructions', [])):
                mapping['%s_%d' % (path_id, index)] = room_type

    with open(output_json, 'w') as outfile:
        json.dump(mapping, outfile, ensure_ascii=False, indent=2, sort_keys=True)


if __name__ == '__main__':
    main()
