"""MMDetectionの検出結果をMMPoseのトップダウン推定へ渡す。"""
import argparse
import json
from pathlib import Path


def main():
    import numpy as np
    from mmdet.apis import init_detector, inference_detector
    from mmdet.utils import register_all_modules as register_det
    from mmpose.apis import init_model, inference_topdown
    from mmpose.utils import register_all_modules as register_pose
    from mmengine.registry import init_default_scope
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('image', type=Path)
    for key in ['det-config','det-checkpoint','pose-config','pose-checkpoint']:
        p.add_argument('--'+key, required=True)
    p.add_argument('--device', default='cuda:0')
    label = p.add_mutually_exclusive_group()
    label.add_argument('--person-label', type=int, default=0)
    label.add_argument('--class-name', help='検出モデルのクラス名で絞り込む')
    p.add_argument('--threshold', type=float, default=.5)
    p.add_argument('--out', type=Path, required=True)
    args = p.parse_args()
    if args.out.exists(): p.error('output already exists')
    register_det(init_default_scope=False); register_pose(init_default_scope=False)
    init_default_scope('mmdet')
    det = init_detector(args.det_config, args.det_checkpoint, device=args.device)
    class_id = args.person_label
    entries_key = 'people'
    if args.class_name:
        classes = det.dataset_meta.get('classes', ())
        if args.class_name not in classes:
            p.error(f'class not found in detection model: {args.class_name}')
        class_id = classes.index(args.class_name)
        entries_key = 'instances'
    pose = init_model(args.pose_config, args.pose_checkpoint, device=args.device)
    init_default_scope('mmdet')
    pred = inference_detector(det, str(args.image)).pred_instances.cpu().numpy()
    keep = (pred.labels == class_id) & (pred.scores >= args.threshold)
    boxes, scores = pred.bboxes[keep], pred.scores[keep]
    # inference_topdownに空配列を渡すと全画像を扱う実装があるため、ここで止める。
    init_default_scope('mmpose')
    poses = inference_topdown(pose, str(args.image), boxes, bbox_format='xyxy') if len(boxes) else []
    instances = []
    for b, s, result in zip(boxes, scores, poses):
        inst = result.pred_instances
        instances.append(dict(bbox_xyxy=b.tolist(), detection_score=float(s),
                              keypoints=np.asarray(inst.keypoints[0]).tolist(),
                              keypoint_scores=np.asarray(inst.keypoint_scores[0]).tolist()))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    result = {'image': str(args.image), entries_key: instances}
    args.out.write_text(json.dumps(result, indent=2), encoding='utf-8')
    print(f'{len(instances)} {args.class_name or "people"} -> {args.out}')


if __name__ == '__main__': main()
