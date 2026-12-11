"""一枚にネコ一匹のCVAT書き出しをCOCO Keypoints形式へまとめる。"""
import argparse
import json
from pathlib import Path
from xml.etree import ElementTree

from cat12_metainfo import dataset_info
from check_coco import validate


def read_points(image, names, width, height):
    skeleton, = image.findall("skeleton[@label='cat']")
    points = skeleton.findall('points')
    by_name = {point.attrib['label']: point for point in points}
    if len(points) != len(names) or by_name.keys() != set(names):
        raise ValueError(f'骨格に本書の{len(names)}点が一つずつ必要です')

    keypoints = []
    for name in names:
        point = by_name[name]
        if point.get('outside') == '1':
            keypoints.extend((0, 0, 0))
            continue
        x, y = map(float, point.attrib['points'].split(','))
        if not (0 <= x < width and 0 <= y < height):
            raise ValueError(f'{name} の座標が画像の範囲外です')
        visibility = 1 if point.get('occluded') == '1' else 2
        keypoints.extend((x, y, visibility))
    return keypoints


def convert(box_data, skeleton_root, images_root):
    errors, _ = validate(box_data, images_root)
    if errors:
        raise ValueError('\n'.join(errors))

    category, = [item for item in box_data['categories'] if item['name'] == 'cat']
    names = [item['name'] for item in dataset_info['keypoint_info'].values()]
    indices = {name: index for index, name in enumerate(names, 1)}
    edges = [
        [indices[a], indices[b]] for a, b in
        (item['link'] for item in dataset_info['skeleton_info'].values())
    ]

    xml_images = skeleton_root.findall('image')
    xml_by_name = {item.attrib['name']: item for item in xml_images}
    coco_names = {item['file_name'] for item in box_data['images']}
    if (len(xml_images) != len(xml_by_name) or len(coco_names) != len(box_data['images'])
            or set(xml_by_name) != coco_names):
        raise ValueError('COCO JSONとCVAT XMLには同じ画像名が一度ずつ必要です')

    boxes_by_image = {}
    for box in box_data['annotations']:
        if box['category_id'] == category['id']:
            boxes_by_image.setdefault(box['image_id'], []).append(box)

    annotations = []
    for image in box_data['images']:
        filename = image['file_name']
        try:
            box, = boxes_by_image.get(image['id'], [])
            xml_image = xml_by_name[filename]
            width, height = image['width'], image['height']
            if (int(xml_image.attrib['width']), int(xml_image.attrib['height'])) != (width, height):
                raise ValueError('JSONとXMLで画像サイズが一致しません')
            keypoints = read_points(xml_image, names, width, height)
            labeled = sum(v > 0 for v in keypoints[2::3])
            if not labeled:
                raise ValueError('学習に使える座標が1点以上必要です')
        except (KeyError, ValueError) as exc:
            raise ValueError(f'{filename}: {exc}') from exc
        annotations.append(dict(box, keypoints=keypoints, num_keypoints=labeled))

    return {
        **box_data,
        'categories': [dict(category, keypoints=names, skeleton=edges)],
        'annotations': annotations,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--boxes', type=Path, required=True)
    parser.add_argument('--skeleton', type=Path, required=True)
    parser.add_argument('--images', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    try:
        boxes = json.loads(args.boxes.read_text(encoding='utf-8'))
        skeletons = ElementTree.parse(args.skeleton).getroot()
        data = convert(boxes, skeletons, args.images)
        args.out.parent.mkdir(parents=True, exist_ok=True)
        with args.out.open('x', encoding='utf-8') as output:
            json.dump(data, output, ensure_ascii=False, indent=2)
    except (OSError, KeyError, TypeError, ValueError, ElementTree.ParseError) as exc:
        parser.error(str(exc))
    print(f"{len(data['images'])} images, {len(data['annotations'])} cats -> {args.out}")


if __name__ == '__main__':
    main()
