"""撮影単位ごとにCOCO注釈を分割し、同一画像の分割間混入を検査する。"""
import argparse
import csv
import hashlib
import json
import random
from pathlib import Path
from check_coco import validate


def split(data, groups, images, seed=21):
    filenames = {i['file_name'] for i in data['images']}
    if set(groups) != filenames or any(not g for g in groups.values()):
        raise ValueError('groups.csv must map every image exactly once to a nonempty group')
    group_names = sorted(set(groups.values()))
    if len(group_names) < 3:
        raise ValueError('at least 3 acquisition groups are needed')
    random.Random(seed).shuffle(group_names)
    n = len(group_names)
    nv = max(1, round(n * .15)); nt = max(1, round(n * .15))
    assignment = {g: ('val' if j < nv else 'test' if j < nv+nt else 'train')
                  for j, g in enumerate(group_names)}
    hashes = {}
    for name in sorted(filenames):
        digest = hashlib.sha256((images / name).read_bytes()).hexdigest()
        subset = assignment[groups[name]]
        if digest in hashes and hashes[digest][0] != subset:
            raise ValueError(f'identical image crosses splits: {name}, {hashes[digest][1]}')
        hashes[digest] = (subset, name)
    output = {}
    for subset in ('train', 'val', 'test'):
        selected = [i for i in data['images'] if assignment[groups[i['file_name']]] == subset]
        ids = {i['id'] for i in selected}
        output[subset] = {**data, 'images': selected,
                          'annotations': [a for a in data['annotations'] if a['image_id'] in ids]}
    return output, assignment


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('annotation', type=Path)
    p.add_argument('--images', type=Path, required=True)
    p.add_argument('--groups', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--seed', type=int, default=21)
    args = p.parse_args()
    try:
        if args.out.exists(): raise ValueError('output directory already exists')
        data = json.loads(args.annotation.read_text(encoding='utf-8'))
        errors, _ = validate(data, args.images, pose=False)
        if errors: raise ValueError('; '.join(errors[:5]))
        with args.groups.open(encoding='utf-8', newline='') as f:
            rows = list(csv.DictReader(f))
        groups = {r['file_name']: r['group'] for r in rows}
        if len(groups) != len(rows): raise ValueError('duplicate file_name in groups.csv')
        result, assignment = split(data, groups, args.images, args.seed)
        args.out.mkdir(parents=True)
        for subset, doc in result.items():
            (args.out / f'{subset}.json').write_text(json.dumps(doc, ensure_ascii=False, indent=2), encoding='utf-8')
            print(subset, len(doc['images']), 'images', len(doc['annotations']), 'annotations')
        (args.out / 'split-manifest.json').write_text(json.dumps(dict(seed=args.seed, groups=assignment), indent=2), encoding='utf-8')
    except (OSError, ValueError, KeyError, TypeError) as e:
        p.exit(2, f'ERROR {e}\n')


if __name__ == '__main__':
    main()
