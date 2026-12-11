"""固定したテスト写真で、二つのMMPoseの重みを同じ枠で評価する。"""
import argparse
import json
from pathlib import Path

import numpy as np

from retrain_cat_ears import EARS, NAMES, read_coco


def test_records(test, extra, images):
    for path, split in ((test, None), (extra, 'test')):
        data = read_coco(path, images)
        index = {image['id']: image for image in data['images']}
        for ann in data['annotations']:
            image = index[ann['image_id']]
            if split is None or image['split'] == split:
                yield image['file_name'], ann


def overlap(boxes, truth):
    area = np.prod(boxes[:, 2:] - boxes[:, :2], axis=1)
    intersection = np.maximum(np.minimum(boxes[:, 2:], truth[2:])
                              - np.maximum(boxes[:, :2], truth[:2]), 0).prod(axis=1)
    return intersection / (area + np.prod(truth[2:] - truth[:2]) - intersection)


def predict(models, image, box, truth, scale):
    from mmpose.apis import inference_topdown

    output = {}
    for label, model in models.items():
        pose, = inference_topdown(model, str(image), np.array([box], dtype=np.float32))
        points = np.asarray(pose.pred_instances.keypoints[0])
        scores = np.asarray(pose.pred_instances.keypoint_scores[0])
        ew = np.linalg.norm(points[EARS] - truth[EARS, :2], axis=1)
        error = [float(e / scale) if v else None for e, v in zip(ew, truth[EARS, 2])]
        output[label] = dict(keypoints=points.tolist(), keypoint_scores=scores.tolist(),
                             normalized_ear_errors=error)
    return output


def summarize(rows, field):
    summary = {}
    models = ('before', 'after')
    for name in models:
        points = [row[field][name]['normalized_ear_errors'] for row in rows if row[field] is not None]
        errors = [value for pair in points for value in pair if value is not None]
        sides = [[pair[index] for pair in points if pair[index] is not None] for index in range(2)]
        summary[name] = dict(photos=len(points), ear_tips=len(errors),
                             hits_at_0_2=sum(value < .2 for value in errors),
                             mean=float(np.mean(errors)) if errors else None,
                             mean_by_ear=[float(np.mean(values)) if values else None for values in sides])
    return summary


def main():
    from mmdet.apis import init_detector, inference_detector
    from mmdet.utils import register_all_modules as register_det
    from mmengine.registry import init_default_scope
    from mmpose.apis import init_model
    from mmpose.utils import register_all_modules as register_pose

    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('test', 'extra', 'images', 'det-config', 'det-checkpoint', 'pose-config',
                 'before', 'after', 'out'):
        parser.add_argument(f'--{name}', type=Path, required=True)
    parser.add_argument('--device', default='cpu')
    args = parser.parse_args()
    if args.out.exists():
        parser.error('use a new output path')

    register_det(init_default_scope=False)
    register_pose(init_default_scope=False)
    init_default_scope('mmdet')
    detector = init_detector(args.det_config, str(args.det_checkpoint), device=args.device)
    cat = detector.dataset_meta['classes'].index('cat')
    models = {name: init_model(args.pose_config, str(getattr(args, name)), device=args.device)
              for name in ('before', 'after')}
    for model in models.values():
        if [model.dataset_meta['keypoint_id2name'].get(i) for i in range(len(NAMES))] != NAMES:
            parser.error('use checkpoints for the book’s 12 cat landmarks')

    rows = []
    for name, ann in test_records(args.test, args.extra, args.images):
        image = args.images / name
        x, y, width, height = ann['bbox']
        box = np.array([x, y, x + width, y + height], dtype=np.float32)
        truth = np.array(ann['keypoints'], dtype=float).reshape(len(NAMES), 3)
        init_default_scope('mmdet')
        det = inference_detector(detector, str(image)).pred_instances.cpu().numpy()
        keep = (det.labels == cat) & (det.scores >= .5)
        detected, scores = det.bboxes[keep], det.scores[keep]
        iou = overlap(detected, box)
        best = int(iou.argmax()) if len(iou) else None
        init_default_scope('mmpose')
        row = dict(image=name, truth_box=box.tolist(), truth_keypoints=truth.tolist(),
                   detected_box=None, detected_iou=None, detection_score=None,
                   annotated_box_results=predict(models, image, box, truth, max(width, height)),
                   matched_box_results=None)
        if best is not None:
            row.update(detected_box=detected[best].tolist(), detected_iou=float(iou[best]),
                       detection_score=float(scores[best]))
            if iou[best] >= .5:
                row['matched_box_results'] = predict(models, image, detected[best], truth, max(width, height))
        rows.append(row)

    report = dict(detection_score_threshold=.5, matching_iou_threshold=.5,
                  summary={field: summarize(rows, field)
                           for field in ('annotated_box_results', 'matched_box_results')},
                  test_photos=rows)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open('x', encoding='utf-8') as output:
        json.dump(report, output, ensure_ascii=False, allow_nan=False, indent=2)
        output.write('\n')
    print(json.dumps(report['summary'], indent=2))


if __name__ == '__main__':
    main()
