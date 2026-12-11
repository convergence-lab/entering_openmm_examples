"""追加したネコ写真でMMPoseのRTMCCHeadを再学習する。"""
import argparse
import json
from copy import deepcopy
from hashlib import sha256
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from cat12_metainfo import dataset_info
from check_coco import validate

NAMES = [point['name'] for point in dataset_info['keypoint_info'].values()]
EARS = slice(1, 3)


def read_coco(path, images):
    document = json.loads(path.read_text(encoding='utf-8'))
    errors, _ = validate(document, images)
    if errors:
        raise ValueError('\n'.join(errors))
    category, = document['categories']
    if category['name'] != 'cat' or category['keypoints'] != NAMES:
        raise ValueError('all annotations must have the same order of 12 cat landmarks')
    return document


def load_splits(splits, extra_path, images):
    train, val, test = (read_coco(splits / f'{key}.json', images) for key in ('train', 'val', 'test'))
    extras = tuple(read_coco(path, images) for path in extra_path)
    allowed = {'train', 'val', 'test'}
    if any(image.get('split') not in allowed for extra in extras for image in extra['images']):
        raise ValueError('extra images must specify train, val, or test')
    # 別名の同一写真も検査する。テスト写真は学習・検証に渡さない。
    seen = {}
    for document in (train, val, test, *extras):
        for image in document['images']:
            name = image['file_name']
            digest = sha256((images / name).read_bytes()).digest()
            for key in (name, digest):
                if key in seen:
                    raise ValueError(f'duplicate photo: {name} and {seen[key]}')
                seen[key] = name
    return train, val, extras


def training_records(document, images, split=None):
    index = {image['id']: image for image in document['images']}
    for annotation in document['annotations']:
        image = index[annotation['image_id']]
        if split is not None and image['split'] != split:
            continue
        x, y, width, height = annotation['bbox']
        points = np.asarray(annotation['keypoints'], dtype=np.float32).reshape(1, len(NAMES), 3)
        yield dict(img_path=str(images / image['file_name']),
                   bbox=np.array([[x, y, x + width, y + height]], dtype=np.float32),
                   bbox_score=np.ones(1, dtype=np.float32), keypoints=points[:, :, :2],
                   keypoints_visible=np.minimum(points[:, :, 2], 1))


@torch.no_grad()
def training_batches(model, records, feature_batch_size=8):
    from mmengine.dataset import Compose, pseudo_collate

    pipeline = list(model.cfg.train_dataloader.dataset.pipeline)
    affine = next(i for i, step in enumerate(pipeline) if step['type'] == 'TopdownAffine')
    pipeline.insert(affine, dict(type='RandomBBoxTransform', shift_factor=0.14,
                                 shift_prob=0.85, scale_factor=(0.75, 1.25),
                                 rotate_factor=22, rotate_prob=0.8))
    transform = Compose(pipeline)
    batches = []
    # バックボーンを固定し、変換した画像の特徴を使い回す。
    for _ in range(12):
        feature_chunks, labels = [], []
        for start in range(0, len(records), feature_batch_size):
            chunk = records[start:start + feature_batch_size]
            data = [transform(dict(model.dataset_meta, **deepcopy(record))) for record in chunk]
            batch = model.data_preprocessor(pseudo_collate(data), training=False)
            feature_chunks.append(model.extract_feat(batch['inputs']))
            labels.extend(sample.gt_instance_labels for sample in batch['data_samples'])
        features = tuple(torch.cat(chunks) for chunks in zip(*feature_chunks))
        targets = tuple(torch.cat([getattr(label, axis) for label in labels])[:, EARS]
                        for axis in ('keypoint_x_labels', 'keypoint_y_labels'))
        visible = torch.cat([label.keypoint_weights for label in labels])[:, EARS]
        batches.append((features, targets, visible))
    return batches


def ear_loss(logits, target, visible):
    # SimCCの正解分布に、耳先2点の出力を近づける。
    target = target / target.sum(dim=-1, keepdim=True).clamp_min(1e-6)
    error = -(target * F.log_softmax(logits[:, EARS], dim=-1)).sum(dim=-1)
    return (error * visible).sum() / visible.sum().clamp_min(1)


def validation_error(model, validation, extras, images):
    from mmpose.apis import inference_topdown

    errors = []
    for document, split in [(validation, None), *((extra, 'val') for extra in extras)]:
        index = {image['id']: image for image in document['images']}
        for annotation in document['annotations']:
            image = index[annotation['image_id']]
            if split is not None and image['split'] != split:
                continue
            name = image['file_name']
            x, y, width, height = annotation['bbox']
            truth = np.asarray(annotation['keypoints'], dtype=float).reshape(len(NAMES), 3)[EARS]
            visible = truth[:, 2] > 0
            coords = truth[visible, :2]
            if (not np.isfinite(truth).all() or not np.isin(truth[:, 2], [0, 1, 2]).all()
                    or (coords < 0).any() or (coords >= [image['width'], image['height']]).any()):
                raise ValueError(f'invalid ear annotation: {name}')
            result, = inference_topdown(model, str(images / name), [[x, y, x + width, y + height]])
            predicted = np.asarray(result.pred_instances.keypoints[0, EARS], dtype=float)
            if not np.isfinite(predicted).all():
                raise ValueError(f'nonfinite ear prediction: {name}')
            errors.extend(np.linalg.norm(predicted[visible] - coords, axis=1) / max(width, height))
    if not errors:
        raise ValueError('no annotated ear tips in validation')
    return float(np.mean(errors))


def main():
    from mmpose.apis import init_model

    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ('pose-config', 'checkpoint', 'splits', 'images', 'out'):
        parser.add_argument(f'--{flag}', type=Path, required=True)
    parser.add_argument('--extra', type=Path, action='append', required=True)
    parser.add_argument('--device', default='cpu')
    parser.add_argument('--epochs', type=int, default=45)
    parser.add_argument('--lr', type=float, default=0.00015)
    args = parser.parse_args()
    if args.out.exists() or args.epochs < 1 or not 0 < args.lr < 1:
        parser.error('use a new output directory and valid training settings')

    np.random.seed(21)
    torch.manual_seed(21)
    train, validation, extras = load_splits(args.splits, args.extra, args.images)
    model = init_model(args.pose_config, str(args.checkpoint), device=args.device)
    if [model.dataset_meta['keypoint_id2name'].get(i) for i in range(len(NAMES))] != NAMES:
        parser.error('use the RTMPose checkpoint for the book’s 12 cat landmarks')
    records = list(training_records(train, args.images))
    records.extend(record for extra in extras for record in training_records(extra, args.images, 'train'))
    baseline_error = validation_error(model, validation, extras, args.images)
    batches = training_batches(model, records)

    model.requires_grad_(False)
    model.head.requires_grad_(True)
    params = list(model.head.parameters())
    original = [param.detach().clone() for param in params]
    for param in model.head.final_layer.parameters():
        mask = torch.zeros_like(param)
        mask[EARS] = 1
        param.register_hook(lambda gradient, rows=mask: gradient * rows)
    optimizer = torch.optim.AdamW(params, lr=args.lr, weight_decay=0)

    history = []
    best = float('inf')
    print(f'baseline validation ear error: {baseline_error:.6f}', flush=True)
    for epoch in range(1, args.epochs + 1):
        for index in np.random.permutation(len(batches)):
            features, targets, visible = batches[index]
            outputs = model.head(features)
            loss = sum(ear_loss(out, target, visible) for out, target in zip(outputs, targets))
            loss += 10 * sum((param - initial).square().mean() for param, initial in zip(params, original))
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        if epoch % 5 == 0 or epoch == args.epochs:
            error = validation_error(model, validation, extras, args.images)
            history.append(dict(epoch=epoch, mean_ear_error=error))
            print(f'epoch {epoch}: validation ear error {error:.6f}', flush=True)
            if error < best:
                best = error
                best_epoch = epoch
                best_head = {key: tensor.clone() for key, tensor in model.head.state_dict().items()}

    model.head.load_state_dict(best_head)
    report = dict(train_photos=[str(Path(row['img_path']).relative_to(args.images)) for row in records],
                  validation_photos=[image['file_name'] for image in validation['images']]
                  + [image['file_name'] for extra in extras for image in extra['images']
                     if image['split'] == 'val'],
                  lr=args.lr, baseline_mean_ear_error=baseline_error,
                  selected_epoch=best_epoch, selected_mean_ear_error=best, history=history)
    args.out.mkdir(parents=True)
    torch.save(dict(state_dict=model.state_dict(), meta=dict(dataset_meta=model.dataset_meta,
                                                           ear_training=report)), args.out / 'selected.pth')
    (args.out / 'validation.json').write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n',
                                              encoding='utf-8')
    print(f'epoch {best_epoch} -> {args.out / "selected.pth"}')


if __name__ == '__main__':
    main()
