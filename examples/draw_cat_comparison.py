"""同じネコの写真にCVATの正解と推論結果を描いて、一枚の比較図にする。"""
import argparse
import json
from math import dist, isfinite
from pathlib import Path
from xml.etree import ElementTree

from PIL import Image, ImageDraw

from cat12_metainfo import dataset_info
from draw_cvat_cat import LANDMARKS, read_box, read_landmarks

DARK = '#152336'
CVAT = '#52eec5'
OCCLUDED = '#ffc253'
PREDICTION = '#93dcff'
LABEL_RADIUS = 34
MAX_PANEL_WIDTH = 1800


def read_prediction(path, filename):
    document = json.loads(path.read_text(encoding='utf-8'))
    if Path(document['image']).name != filename:
        raise ValueError('推論結果と写真のファイル名が一致しません')
    instance, = document['instances']
    x1, y1, x2, y2 = instance['bbox_xyxy']
    box = (x1, y1, x2, y2)
    if not all(map(isfinite, box)) or x1 >= x2 or y1 >= y2:
        raise ValueError('推論結果の矩形の座標が不正です')
    coordinates = instance['keypoints']
    if len(coordinates) != len(LANDMARKS):
        raise ValueError(f'推論結果の点数を第4章の{len(LANDMARKS)}点と照合してください')
    points = {}
    for name, (x, y) in zip(LANDMARKS, coordinates):
        if not (isfinite(x) and isfinite(y)):
            raise ValueError(f'推論結果に数値でない座標があります: {name}')
        points[name] = (x, y, False)
    return box, points


def label_position(point, size, locations, labels):
    x, y = point
    margin = LABEL_RADIUS + 4
    directions = ((1, -1), (-1, -1), (1, 1), (-1, 1), (0, -1), (0, 1), (1, 0), (-1, 0))
    for step in (58, 92, 130, 180, 240):
        for dx, dy in directions:
            candidate = (x + dx * step, y + dy * step)
            a, b = candidate
            if not (margin <= a <= size[0] - margin and margin <= b <= size[1] - margin):
                continue
            if (all(dist(candidate, p) > margin + 11 for p in locations) and
                    all(dist(candidate, label) > 2 * margin for label in labels)):
                return candidate
    return (min(max(x, margin), size[0] - margin), min(max(y, margin), size[1] - margin))


def draw_panel(photo, source_size, box, points, accent):
    image = photo.copy()
    draw = ImageDraw.Draw(image)
    source_width, source_height = source_size
    scale_x = image.width / source_width
    scale_y = image.height / source_height
    visible = {name: (x * scale_x, y * scale_y, hidden)
               for name, (x, y, hidden) in points.items()
               if 0 <= x < source_width and 0 <= y < source_height}
    x1, y1, x2, y2 = box
    display_box = (x1 * scale_x, y1 * scale_y, x2 * scale_x, y2 * scale_y)
    draw.rectangle(display_box, outline=DARK, width=12)
    draw.rectangle(display_box, outline=accent, width=7)

    for edge in dataset_info['skeleton_info'].values():
        start, end = edge['link']
        if start in visible and end in visible:
            line = (visible[start][:2], visible[end][:2])
            color = OCCLUDED if visible[start][2] or visible[end][2] else accent
            draw.line(line, fill=DARK, width=10)
            draw.line(line, fill=color, width=5)

    locations = [point[:2] for point in visible.values()]
    labels = []
    for number, name in enumerate(LANDMARKS, 1):
        if name not in visible:
            continue
        x, y, hidden = visible[name]
        color = OCCLUDED if hidden else accent
        a, b = label_position((x, y), image.size, locations, labels)
        labels.append((a, b))
        draw.line(((x, y), (a, b)), fill=DARK, width=9)
        draw.line(((x, y), (a, b)), fill=color, width=4)
        draw.ellipse((x - 11, y - 11, x + 11, y + 11), fill=color, outline=DARK, width=4)
        r = LABEL_RADIUS
        draw.ellipse((a - r, b - r, a + r, b + r), fill=DARK, outline=color, width=4)
        draw.text((a, b), str(number), fill='white', anchor='mm', font_size=43)
    omitted = [str(i) for i, name in enumerate(LANDMARKS, 1) if name not in visible]
    return image, omitted


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ('image', 'boxes', 'skeleton', 'prediction', 'out'):
        parser.add_argument(f'--{flag}', type=Path, required=True)
    args = parser.parse_args()

    try:
        with Image.open(args.image) as source:
            photo = source.convert('RGB')
        box = read_box(args.boxes, args.image.name, photo.size)
        points = read_landmarks(args.skeleton, args.image.name, photo.size)
        prediction_box, prediction_points = read_prediction(args.prediction, args.image.name)
    except (OSError, KeyError, TypeError, ValueError, ElementTree.ParseError) as error:
        parser.error(f'写真・注釈・推論結果の照合に失敗しました: {error}')

    header = 98
    gap = 24
    source_size = photo.size
    photo.thumbnail((MAX_PANEL_WIDTH, photo.height), Image.Resampling.LANCZOS)
    width, height = photo.size
    comparison = Image.new('RGB', (width, 2 * (height + header) + gap), 'white')
    draw = ImageDraw.Draw(comparison)
    for index, (title, bounds, landmarks, accent) in enumerate((
        ('A   CVAT', box, points, CVAT),
        ('B   MMDetection + MMPose', prediction_box, prediction_points, PREDICTION),
    )):
        offset = index * (height + header + gap)
        panel, omitted = draw_panel(photo, source_size, bounds, landmarks, accent)
        draw.rectangle((0, offset, width, offset + header), fill=DARK)
        draw.rectangle((27, offset + 27, 38, offset + 71), fill=accent)
        draw.text((57, offset + 49), title, fill='white', anchor='lm', font_size=51)
        if omitted:
            label = 'Unlabeled' if index == 0 else 'Outside'
            draw.text((width - 28, offset + 49), f'{label}: {", ".join(omitted)}',
                      fill=accent, anchor='rm', font_size=40)
        comparison.paste(panel, (0, offset + header))

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open('xb') as output:
        comparison.save(output, format='JPEG', quality=90, subsampling=0, optimize=True)
    print(args.out)


if __name__ == '__main__':
    main()
