"""CVATの正解と耳先の予測を同じ縮尺で並べる。"""
import argparse
from math import ceil, floor
from pathlib import Path

from PIL import Image, ImageDraw

from draw_cat_comparison import CVAT, DARK, PREDICTION, read_prediction
from draw_cvat_cat import LANDMARKS, read_landmarks


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ('image', 'skeleton', 'before', 'after', 'out'):
        parser.add_argument(f'--{flag}', type=Path, required=True)
    args = parser.parse_args()
    with Image.open(args.image) as source:
        photo = source.convert('RGB')
    filename = args.image.name
    truth = read_landmarks(args.skeleton, filename, photo.size)
    before_box, before = read_prediction(args.before, filename)
    after_box, after = read_prediction(args.after, filename)
    ears = LANDMARKS[1:3]
    if before_box != after_box or any(name not in truth for name in ears):
        parser.error('compare the same detection box with both ear tips annotated')
    panels = [('CVAT', truth, CVAT), ('Baseline', before, PREDICTION),
              ('Retrained', after, PREDICTION)]

    x, y = zip(*(points[name][:2] for _, points, _ in panels for name in ears))
    margin = 0.16 * max(max(x) - min(x), max(y) - min(y))
    left, top = max(0, floor(min(x) - margin)), max(0, floor(min(y) - margin))
    right = min(photo.width, ceil(max(x) + margin))
    bottom = min(photo.height, ceil(max(y) + margin))
    pane = photo.crop((left, top, right, bottom))
    pane.thumbnail((500, 565), Image.Resampling.LANCZOS)
    width, height = pane.size
    header, gap = 58, 14
    comparison = Image.new('RGB', (len(panels) * (width + gap) - gap, header + height), 'white')
    for index, (title, points, color) in enumerate(panels):
        panel = Image.new('RGB', (width, header + height), DARK)
        panel.paste(pane, (0, header))
        draw = ImageDraw.Draw(panel)
        draw.text((20, header / 2), title, anchor='lm', fill='white', font_size=40)
        for number, name in enumerate(ears, 2):
            original_x, original_y, _ = points[name]
            px = (original_x - left) * width / (right - left)
            py = header + (original_y - top) * height / (bottom - top)
            tx = px if 34 <= px <= width - 34 else width / 2
            ty = py + 37 if py + 60 < header + height else py - 37
            draw.line((px, py, tx, ty), fill=DARK, width=7)
            draw.line((px, py, tx, ty), fill=color, width=3)
            draw.ellipse((px - 8, py - 8, px + 8, py + 8), fill=color, outline=DARK, width=3)
            draw.ellipse((tx - 18, ty - 18, tx + 18, ty + 18), fill=DARK, outline=color, width=3)
            draw.text((tx, ty), str(number), anchor='mm', fill='white', font_size=26)
        comparison.paste(panel, (index * (width + gap), 0))

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open('xb') as output:
        comparison.save(output, format='JPEG', quality=90, subsampling=0, optimize=True)
    print(args.out)


if __name__ == '__main__':
    main()
