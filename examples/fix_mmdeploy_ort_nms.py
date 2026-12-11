"""Keep NMS class labels as int64 when exporting with MMDeploy 1.3.1."""

from importlib.metadata import version
from pathlib import Path

import mmdeploy


def main():
    if version('mmdeploy') != '1.3.1':
        raise SystemExit('This example applies to MMDeploy 1.3.1 only.')

    nms_path = Path(mmdeploy.__file__).parent / 'mmcv' / 'ops' / 'nms.py'
    original = nms_path.read_text(encoding='utf-8')
    replacements = {
        'batched_labels.new_ones(1) * -1': (
            'torch.full((1,), -1, dtype=torch.int64, device=batched_labels.device)'
        ),
        'batched_labels.new_zeros(\n        (N, 1))': (
            'batched_labels.new_zeros(\n        (N, 1), dtype=torch.int64)'
        ),
    }
    if all(new in original for new in replacements.values()):
        print(f'Already updated: {nms_path}')
        return
    if any(original.count(old) != 1 for old in replacements):
        raise SystemExit(f'Unexpected MMDeploy NMS source: {nms_path}')

    updated = original
    for old, new in replacements.items():
        updated = updated.replace(old, new)
    nms_path.write_text(updated, encoding='utf-8')
    print(f'Updated: {nms_path}')


if __name__ == '__main__':
    main()
