"""テスト写真に、正解と同じ検出枠から求めた二つの予測を並べる。"""
import argparse
import json
from pathlib import Path

from PIL import Image, ImageDraw

from draw_cat_comparison import CVAT, DARK, PREDICTION


def draw_comparison(photo, sample):
    predictions = sample['matched_box_results']
    if predictions is None:
        raise ValueError('this photo has no matching detection')
    source = photo.size
    photo.thumbnail((700, 600), Image.Resampling.LANCZOS)
    sx, sy = photo.width / source[0], photo.height / source[1]
    header, gap = 45, 10
    width, height = photo.size
    result = Image.new('RGB', (3 * width + 2 * gap, header + height), 'white')

    truth = [point[:2] if point[2] else None for point in sample['truth_keypoints']]
    panels = (('Ground truth', sample['truth_box'], truth, CVAT),
              ('6 training photos', sample['detected_box'], predictions['before']['keypoints'], PREDICTION),
              ('56 training photos', sample['detected_box'], predictions['after']['keypoints'], PREDICTION))
    for index, (title, box, points, color) in enumerate(panels):
        panel = Image.new('RGB', (width, header + height), DARK)
        panel.paste(photo, (0, header))
        draw = ImageDraw.Draw(panel)
        draw.text((13, header // 2), title, fill='white', anchor='lm', font_size=22)
        x1, y1, x2, y2 = box
        rect = (x1 * sx, header + y1 * sy, x2 * sx, header + y2 * sy)
        draw.rectangle(rect, outline=DARK, width=5)
        draw.rectangle(rect, outline=color, width=2)
        for number, point in enumerate(points, 1):
            if point is None:
                continue
            x, y = point
            if not (0 <= x < source[0] and 0 <= y < source[1]):
                continue
            x, y = x * sx, header + y * sy
            ear = number in (2, 3)
            radius = 5 if ear else 3
            draw.ellipse((x - radius, y - radius, x + radius, y + radius), fill=color, outline=DARK)
            if ear:
                tx = min(max(x + (-15 if number == 3 else 15), 12), width - 12)
                ty = min(max(y - 19, header + 12), header + height - 12)
                draw.line((x, y, tx, ty), fill=color, width=2)
                draw.ellipse((tx - 10, ty - 10, tx + 10, ty + 10), fill=DARK, outline=color, width=2)
                draw.text((tx, ty), str(number), anchor='mm', fill='white', font_size=14)
        result.paste(panel, (index * (width + gap), 0))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ('image', 'report', 'out'):
        parser.add_argument(f'--{flag}', type=Path, required=True)
    args = parser.parse_args()
    report = json.loads(args.report.read_text(encoding='utf-8'))
    sample, = (row for row in report['test_photos'] if Path(row['image']).name == args.image.name)
    with Image.open(args.image) as image:
        comparison = draw_comparison(image.convert('RGB'), sample)
    with args.out.open('xb') as output:
        comparison.save(output, format='JPEG', quality=92, optimize=True, subsampling=0)


if __name__ == '__main__':
    main()
