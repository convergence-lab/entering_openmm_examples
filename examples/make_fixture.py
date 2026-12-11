"""COCO形式の検査専用データを生成する。学習精度の評価には使わない。"""
import argparse
import csv
import json
from pathlib import Path

NAMES = ['nose', 'left_eye', 'right_eye', 'left_ear', 'right_ear',
         'left_shoulder', 'right_shoulder', 'left_elbow', 'right_elbow',
         'left_wrist', 'right_wrist', 'left_hip', 'right_hip',
         'left_knee', 'right_knee', 'left_ankle', 'right_ankle']
EDGES = [[1, 2], [1, 3], [2, 4], [3, 5], [6, 7], [6, 8], [8, 10],
         [7, 9], [9, 11], [6, 12], [7, 13], [12, 13], [12, 14],
         [14, 16], [13, 15], [15, 17]]


def main():
    from PIL import Image, ImageDraw
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out', type=Path, required=True)
    args = p.parse_args()
    if args.out.exists():
        p.error('保存先は新しいフォルダにしてください')
    (args.out / 'images').mkdir(parents=True)
    images, anns, groups = [], [], []
    base = [(0, -76), (-6, -81), (6, -81), (-13, -76), (13, -76),
            (-24, -45), (24, -45), (-36, -10), (36, -10),
            (-43, 22), (43, 22), (-18, 20), (18, 20),
            (-22, 63), (22, 63), (-25, 102), (25, 102)]
    for i in range(12):
        cx, cy = 155 + i * 2, 114
        points = [(cx + x, cy + y) for x, y in base]
        im = Image.new('RGB', (360, 260), (234 + i, 240, 244))
        d = ImageDraw.Draw(im)
        for a, b in EDGES:
            d.line([points[a - 1], points[b - 1]], fill=(40, 80, 120), width=5)
        for x, y in points:
            d.ellipse((x-4, y-4, x+4, y+4), fill=(190, 70, 50))
        name = f'sample-{i:02d}.png'
        im.save(args.out / 'images' / name)
        images.append(dict(id=i + 1, file_name=name, width=360, height=260))
        anns.append(dict(id=i + 1, image_id=i + 1, category_id=1,
                         bbox=[cx - 50, 25, 100, 200], area=20000,
                         iscrowd=0, num_keypoints=17,
                         keypoints=[v for xy in points for v in (*xy, 2)]))
        groups.append(dict(file_name=name, group=f'session-{i // 2:02d}'))
    data = dict(info=dict(description='Synthetic format fixture; not a real-person benchmark'),
                licenses=[], images=images, annotations=anns,
                categories=[dict(id=1, name='person', supercategory='person',
                                 keypoints=NAMES, skeleton=EDGES)])
    (args.out / 'annotations.json').write_text(json.dumps(data, indent=2), encoding='utf-8')
    with (args.out / 'groups.csv').open('w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, ['file_name', 'group']); w.writeheader(); w.writerows(groups)
    print(f'{args.out}: 12 images / 12 annotations (synthetic)')


if __name__ == '__main__':
    main()
