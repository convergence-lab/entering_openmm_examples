"""第8章の注釈が参照するCOCO 2017の写真を取得する。"""
import argparse
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
from pathlib import Path, PurePosixPath
from urllib.request import urlopen


def fetch(image, destination):
    name = PurePosixPath(image['file_name'])
    split = image['coco_split']
    if split not in ('train2017', 'val2017') or len(name.parts) != 3 or name.parts[:2] != ('coco-ears', split):
        raise ValueError(f'invalid COCO image path: {name}')
    if name.name != f'{image["id"]:012d}.jpg':
        raise ValueError(f'COCO image ID and file name differ: {name}')
    target = destination / name
    expected = image['sha256']
    if target.exists():
        if sha256(target.read_bytes()).hexdigest() != expected:
            raise ValueError(f'existing photo has an unexpected SHA-256: {target}')
        return
    url = f'https://s3.amazonaws.com/images.cocodataset.org/{split}/{name.name}'
    with urlopen(url, timeout=30) as response:
        photo = response.read()
    if sha256(photo).hexdigest() != expected:
        raise ValueError(f'downloaded photo has an unexpected SHA-256: {url}')
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(photo)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('annotations', type=Path)
    parser.add_argument('--images', type=Path, required=True)
    args = parser.parse_args()
    images = json.loads(args.annotations.read_text(encoding='utf-8'))['images']
    with ThreadPoolExecutor(max_workers=6) as pool:
        for _ in pool.map(lambda image: fetch(image, args.images), images):
            pass
    print(f'{len(images)} photos available under {args.images / "coco-ears"}')


if __name__ == '__main__':
    main()
