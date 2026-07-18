#!/usr/bin/env python3
"""Add a path-level destination-room label to R2R annotations."""

import argparse
import json
import re
from collections import defaultdict


ROOM_PATTERNS = {
    'bathroom': [r'\bbath(?:room)?\b', r'\bshower room\b'],
    'toilet': [r'\btoilet\b', r'\brestroom\b'],
    'bedroom': [r'\bbed(?:room)?\b'],
    'closet': [r'\bcloset\b', r'\bwardrobe\b'],
    'diningroom': [r'\bdining(?: room| area)?\b'],
    'kitchen': [r'\bkitchen\b'],
    'livingroom': [r'\bliving(?: room| area)?\b'],
    'familyroom': [r'\bfamily room\b'],
    'lounge': [r'\blounge\b'],
    'office': [r'\boffice\b', r'\bstudy\b'],
    'library': [r'\blibrary\b'],
    'hallway': [r'\bhall(?:way)?\b', r'\bcorridor\b'],
    'stairs': [r'\bstair(?:s|case|way)?\b', r'\blanding\b'],
    'entryway': [r'\bentry(?:way)?\b', r'\bentrance\b', r'\bfoyer\b'],
    'garage': [r'\bgarage\b'],
    'laundryroom': [r'\blaundry(?: room)?\b'],
    'utilityroom': [r'\butility room\b', r'\bmudroom\b'],
    'porch': [r'\bporch\b'],
    'balcony': [r'\bbalcony\b'],
    'outdoor': [r'\boutside\b', r'\boutdoor(?:s)?\b', r'\byard\b', r'\bpatio\b'],
    'bar': [r'\bbar\b'],
    'rec': [r'\brec(?:reation)? room\b', r'\bgame room\b'],
    'workout': [r'\bworkout room\b', r'\bgym\b', r'\bfitness room\b'],
    'classroom': [r'\bclassroom\b'],
    'spa': [r'\bspa\b', r'\bsauna\b'],
    'tv': [r'\btv room\b', r'\btheater\b', r'\bmedia room\b'],
    '/otherroom': [r'\bother room\b'],
}

LEAVING_CONTEXT = re.compile(
    r'(?:\bexit\b|\bleave\b|\bout of\b|\bpast\b|\bthrough\b)\s+(?:the\s+)?$'
)
END_ACTION = re.compile(r'\b(?:stop|wait|stand|remain|finish|end)\b')


def normalize_instruction(text):
    return re.sub(r'\s+', ' ', text.lower().replace('/', ' / ')).strip()


def score_segment(segment, boost):
    scores = defaultdict(float)
    hits = defaultdict(list)
    segment_len = max(len(segment), 1)
    for room_type, patterns in ROOM_PATTERNS.items():
        for pattern in patterns:
            for match in re.finditer(pattern, segment):
                prefix = segment[max(0, match.start() - 24):match.start()]
                if LEAVING_CONTEXT.search(prefix):
                    continue
                recency = 1.0 + match.end() / segment_len
                score = boost * recency
                scores[room_type] += score
                hits[room_type].append(match.group(0))
    return scores, hits


def classify_instruction(instruction):
    text = normalize_instruction(instruction)
    sentences = [part.strip() for part in re.split(r'[.!?;]+', text) if part.strip()]
    segments = [(text, 1.0)]
    if sentences:
        segments.append((sentences[-1], 2.0))
    end_matches = list(END_ACTION.finditer(text))
    if end_matches:
        start = text.rfind(',', 0, end_matches[-1].start()) + 1
        segments.append((text[start:].strip(), 2.5))

    scores = defaultdict(float)
    hits = defaultdict(list)
    for segment, boost in segments:
        segment_scores, segment_hits = score_segment(segment, boost)
        for room_type, value in segment_scores.items():
            scores[room_type] += value
            hits[room_type].extend(segment_hits[room_type])

    if not scores:
        return '<UNK>', 0.0, {}, {}
    ranked = sorted(scores.items(), key=lambda item: (-item[1], item[0]))
    label, best_score = ranked[0]
    total_score = sum(scores.values())
    confidence = best_score / total_score if total_score else 0.0
    return label, confidence, dict(scores), dict(hits)


def annotate_item(item):
    votes = defaultdict(int)
    total_scores = defaultdict(float)
    details = []
    for index, instruction in enumerate(item.get('instructions', [])):
        label, confidence, scores, hits = classify_instruction(instruction)
        if label != '<UNK>':
            votes[label] += 1
            total_scores[label] += scores[label]
        details.append({
            'instruction_index': index,
            'label': label,
            'confidence': confidence,
            'scores': scores,
            'hits': hits,
        })

    if votes:
        label = sorted(
            votes,
            key=lambda room: (-votes[room], -total_scores[room], room),
        )[0]
    else:
        label = '<UNK>'
    annotated = dict(item)
    annotated['dest_room_type'] = label
    return annotated, details


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('input_json')
    parser.add_argument('output_json')
    parser.add_argument('--debug-jsonl', default=None)
    args = parser.parse_args()

    with open(args.input_json, 'r') as infile:
        data = json.load(infile)

    output = []
    debug_rows = []
    for item in data:
        annotated, details = annotate_item(item)
        output.append(annotated)
        debug_rows.append({
            'path_id': item.get('path_id'),
            'dest_room_type': annotated['dest_room_type'],
            'instructions': details,
        })

    with open(args.output_json, 'w') as outfile:
        json.dump(output, outfile, ensure_ascii=False, indent=2)
    if args.debug_jsonl:
        with open(args.debug_jsonl, 'w') as outfile:
            for row in debug_rows:
                outfile.write(json.dumps(row, ensure_ascii=False) + '\n')


if __name__ == '__main__':
    main()
