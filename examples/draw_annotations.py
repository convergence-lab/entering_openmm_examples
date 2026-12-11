"""COCOの矩形とキーポイントを元画像に描く。"""
import argparse
import json
from pathlib import Path


def main():
    from PIL import Image, ImageDraw
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('annotation', type=Path)
    p.add_argument('--images', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    args = p.parse_args()
    if args.out.exists(): p.error('保存先は新しいフォルダにしてください')
    from check_coco import validate
    doc = json.loads(args.annotation.read_text(encoding='utf-8'))
    errors, _ = validate(doc, args.images)
    if errors: p.error('; '.join(errors[:5]))
    args.out.mkdir(parents=True)
    cats = {c['id']: c for c in doc['categories']}
    for image in doc['images']:
        with Image.open(args.images / image['file_name']) as source:
            im = source.convert('RGB')
        d = ImageDraw.Draw(im)
        for a in doc['annotations']:
            if a['image_id'] != image['id']: continue
            x, y, w, h = a['bbox']
            d.rectangle((x, y, x+w, y+h), outline='#bc4037', width=2)
            d.text((x, max(0, y-14)), str(a['id']), fill='#bc4037')
            k = a.get('keypoints', [])
            for left, right in cats[a['category_id']].get('skeleton', []):
                i, j = (left-1)*3, (right-1)*3
                if max(i,j)+2 < len(k) and k[i+2] > 0 and k[j+2] > 0:
                    d.line((k[i], k[i+1], k[j], k[j+1]), fill='#397c70', width=2)
            for j in range(0, len(k), 3):
                px, py, v = k[j:j+3]
                if v:
                    color = '#dd941d' if v == 1 else '#166db0'
                    d.ellipse((px-3, py-3, px+3, py+3), fill=color)
                    d.text((px+4, py), str(j//3), fill='#192c3b')
        dst = args.out / image['file_name']; dst.parent.mkdir(parents=True, exist_ok=True)
        im.save(dst)
    print(args.out)


if __name__ == '__main__': main()
