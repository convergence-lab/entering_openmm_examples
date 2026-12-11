"""本書の人物用COCO注釈を検査する。COCO全タスクの汎用バリデータではない。"""
import argparse
import json
import math
from pathlib import Path, PurePosixPath


def validate(data, image_root, pose=False):
    from PIL import Image
    errors, warnings = [], []
    images, categories = {}, {}
    def number(v):
        return isinstance(v, (float, int)) and not isinstance(v, bool) and math.isfinite(v)
    def ident(v):
        return isinstance(v, int) and not isinstance(v, bool)
    for kind, target in [('images', images), ('categories', categories)]:
        records = data.get(kind)
        if not isinstance(records, list) or not records:
            errors.append(f'{kind}: nonempty list required'); continue
        for r in records:
            if not isinstance(r, dict) or not ident(r.get('id')):
                errors.append(f'{kind}: integer id required'); continue
            if r['id'] in target:
                errors.append(f'{kind}: duplicate id {r["id"]}')
            target[r['id']] = r
    for i, image in images.items():
        name = image.get('file_name')
        if not isinstance(name, str) or not name or '\\' in name or PurePosixPath(name).is_absolute() or '..' in PurePosixPath(name).parts:
            errors.append(f'image {i}: unsafe file_name'); continue
        path = (image_root / name).resolve()
        if not path.is_relative_to(image_root.resolve()):
            errors.append(f'image {i}: path outside image root'); continue
        if not all(ident(image.get(k)) and image[k] > 0 for k in ('width', 'height')):
            errors.append(f'image {i}: invalid dimensions'); continue
        try:
            with Image.open(path) as im:
                if im.size != (image['width'], image['height']):
                    errors.append(f'image {i}: actual size {im.size} differs')
        except (OSError, ValueError) as e:
            errors.append(f'image {i}: cannot read {path}: {e}')
    if pose:
        from make_fixture import NAMES
        for i, cat in categories.items():
            if cat.get('keypoints') != NAMES:
                errors.append(f'category {i}: COCO 17-keypoint order required by this book')
    ids, counts = set(), {}
    records = data.get('annotations')
    if not isinstance(records, list):
        errors.append('annotations: list required'); records = []
    for a in records:
        if not isinstance(a, dict):
            errors.append('annotation: object required'); continue
        aid, iid, cid = a.get('id'), a.get('image_id'), a.get('category_id')
        if not ident(aid):
            errors.append('annotation: integer id required'); continue
        if aid in ids:
            errors.append(f'annotation {aid}: duplicate id')
        ids.add(aid)
        if not ident(iid) or iid not in images or not ident(cid) or cid not in categories:
            errors.append(f'annotation {aid}: unknown image/category'); continue
        counts[iid] = counts.get(iid, 0) + 1
        b = a.get('bbox')
        if not isinstance(b, list) or len(b) != 4 or not all(number(v) for v in b):
            errors.append(f'annotation {aid}: bbox must be four finite numbers'); continue
        x, y, w, h = b
        image = images[iid]
        iw, ih = image.get('width'), image.get('height')
        if w <= 0 or h <= 0 or x < 0 or y < 0:
            errors.append(f'annotation {aid}: invalid bbox')
        if number(iw) and number(ih) and (x+w > iw+1e-5 or y+h > ih+1e-5):
            errors.append(f'annotation {aid}: bbox outside image')
        if not number(a.get('area')) or a['area'] <= 0:
            errors.append(f'annotation {aid}: positive area required')
        if a.get('iscrowd') not in (0, 1):
            errors.append(f'annotation {aid}: iscrowd must be 0 or 1')
        if pose:
            k = a.get('keypoints')
            if not isinstance(k, list) or len(k) != 51 or not all(number(v) for v in k):
                errors.append(f'annotation {aid}: 51 finite keypoint values required'); continue
            visible = 0
            for j in range(0, 51, 3):
                px, py, v = k[j:j+3]
                if v not in (0, 1, 2):
                    errors.append(f'annotation {aid}: invalid visibility at {j//3}')
                if v > 0:
                    visible += 1
                    if number(iw) and number(ih) and not (0 <= px < iw and 0 <= py < ih):
                        errors.append(f'annotation {aid}: labeled keypoint outside image at {j//3}')
                elif px != 0 or py != 0:
                    warnings.append(f'annotation {aid}: unlabeled coordinates are not zero at {j//3}')
            if a.get('num_keypoints') != visible:
                errors.append(f'annotation {aid}: num_keypoints mismatch')
            if visible == 0:
                warnings.append(f'annotation {aid}: no labeled keypoints; unsuitable for pose training')
    for i in images:
        if i not in counts:
            warnings.append(f'image {i}: no annotations (valid negative for detection)')
    return errors, warnings


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('annotation', type=Path)
    p.add_argument('--images', type=Path, required=True)
    p.add_argument('--pose', action='store_true')
    args = p.parse_args()
    try:
        data = json.loads(args.annotation.read_text(encoding='utf-8'))
        if not isinstance(data, dict): raise ValueError('COCO root must be an object')
        errors, warnings = validate(data, args.images, args.pose)
    except (OSError, ValueError) as e:
        p.exit(2, f'ERROR {e}\n')
    for w in warnings: print('WARN', w)
    for e in errors: print('ERROR', e)
    print(f'{len(errors)} errors / {len(warnings)} warnings')
    raise SystemExit(1 if errors else 0)


if __name__ == '__main__':
    main()
