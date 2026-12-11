"""CVATの出力を点名で並べ替え、本書のCOCO 17点の形式にそろえる。"""

import argparse
import json
from pathlib import Path

from check_coco import validate
from make_fixture import NAMES


def normalize(doc):
    categories = doc['categories']
    if len(categories) != 1 or categories[0]['name'] != 'person':
        raise ValueError('personクラス1個のCOCO Keypointsが必要です')
    category = categories[0]
    names = category['keypoints']
    if len(names) != len(NAMES) or set(names) != set(NAMES):
        raise ValueError('点名がCOCO 17点と一致しません。CVATのラベル設定を確認してください')

    old_to_new = {index + 1: NAMES.index(name) + 1 for index, name in enumerate(names)}
    order = [names.index(name) for name in NAMES]
    for annotation in doc['annotations']:
        points = annotation['keypoints']
        if len(points) != 3 * len(NAMES):
            raise ValueError(f'注釈{annotation["id"]}: 17組の座標と可視性が必要です')
        annotation['keypoints'] = [
            value for index in order for value in points[3 * index:3 * index + 3]
        ]
    category['keypoints'] = list(NAMES)
    if 'skeleton' in category:
        category['skeleton'] = [[old_to_new[a], old_to_new[b]] for a, b in category['skeleton']]
    return doc


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('annotation', type=Path)
    parser.add_argument('--images', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    try:
        doc = normalize(json.loads(args.annotation.read_text(encoding='utf-8')))
        errors, warnings = validate(doc, args.images, pose=True)
        if errors:
            raise ValueError('\n'.join(errors))
        for warning in warnings:
            print('WARN', warning)
        args.out.parent.mkdir(parents=True, exist_ok=True)
        with args.out.open('x', encoding='utf-8') as output:
            json.dump(doc, output, ensure_ascii=False, indent=2)
    except (KeyError, TypeError, ValueError, OSError) as exc:
        parser.exit(2, f'ERROR {exc}\n')
    print(args.out)


if __name__ == '__main__':
    main()
