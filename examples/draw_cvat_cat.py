"""CVATから書き出したネコ一匹分の矩形、点、骨格の線を描き戻す。"""
import argparse
import json
import math
from pathlib import Path
from xml.etree import ElementTree

from PIL import Image, ImageDraw

from cat12_metainfo import dataset_info

LANDMARKS = tuple(point['name'] for point in dataset_info['keypoint_info'].values())


def read_box(path, filename, size):
    document = json.loads(path.read_text(encoding='utf-8'))
    image, = [item for item in document['images'] if Path(item['file_name']).name == filename]
    category, = [item for item in document['categories'] if item['name'] == 'cat']
    annotation, = [
        item for item in document['annotations']
        if item['image_id'] == image['id'] and item['category_id'] == category['id']
    ]
    if (image['width'], image['height']) != size:
        raise ValueError('COCO JSONに記録された画像サイズが一致しません')
    x, y, w, h = annotation['bbox']
    if not all(math.isfinite(v) for v in (x, y, w, h)):
        raise ValueError('矩形の座標は有限の数値が必要です')
    if not (0 <= x < x + w <= size[0] and 0 <= y < y + h <= size[1]):
        raise ValueError('矩形の幅・高さと画像内の位置を確認してください')
    return x, y, x + w, y + h


def read_landmarks(path, filename, size):
    root = ElementTree.parse(path).getroot()
    image, = [item for item in root.findall('image') if Path(item.attrib['name']).name == filename]
    skeleton, = image.findall("skeleton[@label='cat']")
    if (int(image.attrib['width']), int(image.attrib['height'])) != size:
        raise ValueError('CVAT XMLに記録された画像サイズが一致しません')
    points = skeleton.findall('points')
    if sorted(p.attrib['label'] for p in points) != sorted(LANDMARKS):
        raise ValueError(f'骨格の点名を第4章の{len(LANDMARKS)}点と照合してください')

    coordinates = {}
    for point in points:
        if point.get('outside') == '1':
            continue
        x, y = map(float, point.attrib['points'].split(','))
        if not (0 <= x < size[0] and 0 <= y < size[1]):
            raise ValueError(f'画像の外に点があります: {point.attrib["label"]}')
        coordinates[point.attrib['label']] = (x, y, point.get('occluded') == '1')
    return coordinates


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--image', type=Path, required=True)
    parser.add_argument('--boxes', type=Path, required=True)
    parser.add_argument('--skeleton', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()

    try:
        with Image.open(args.image) as source:
            image = source.convert('RGB')
        box = read_box(args.boxes, args.image.name, image.size)
        points = read_landmarks(args.skeleton, args.image.name, image.size)
    except (OSError, KeyError, TypeError, ValueError, ElementTree.ParseError) as exc:
        parser.error(f'写真・注釈の照合に失敗しました: {exc}')

    draw = ImageDraw.Draw(image)
    draw.rectangle(box, outline='#08352c', width=8)
    draw.rectangle(box, outline='#41e6c0', width=4)
    for edge in dataset_info['skeleton_info'].values():
        start, end = edge['link']
        if start in points and end in points:
            endpoints = (points[start][:2], points[end][:2])
            occluded = points[start][2] or points[end][2]
            draw.line(endpoints, fill='#08352c', width=6)
            draw.line(endpoints, fill='#ffbd39' if occluded else '#41e6c0', width=3)
    for index, name in enumerate(LANDMARKS, 1):
        if name not in points:
            continue
        x, y, occluded = points[name]
        color = '#ffbd39' if occluded else '#41e6c0'
        draw.ellipse((x - 11, y - 11, x + 11, y + 11),
                     fill=color, outline='#08352c', width=3)
        draw.text((x + 15, y - 17), str(index), fill='white',
                  stroke_width=3, stroke_fill='#08352c', font_size=28)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open('xb') as output:
        image.save(output, format='PNG')
    print(args.out)


if __name__ == '__main__':
    main()
