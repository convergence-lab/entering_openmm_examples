"""MMDeploy SDKで画像や動画を処理し、フレームごとのJSONLを保存する。"""
import argparse
import json
import time
from pathlib import Path


def main():
    import cv2
    import numpy as np
    from mmdeploy_runtime import Detector, PoseDetector

    parser = argparse.ArgumentParser(description=__doc__)
    inputs = parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument('--source', help='動画ファイル、またはcamera:0')
    inputs.add_argument('--image', type=Path, help='静止画1枚')
    parser.add_argument('--preview', type=Path, help='静止画に矩形と点を描いて保存')
    parser.add_argument('--det-model', required=True)
    parser.add_argument('--pose-model', required=True)
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--class-id', '--person-label', type=int, default=0)
    parser.add_argument('--class-name', default='person')
    parser.add_argument('--threshold', type=float, default=0.5)
    parser.add_argument('--pose-batch', type=int, default=1)
    parser.add_argument('--max-frames', type=int, default=300)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        parser.error('output already exists')
    if args.preview and (not args.image or args.preview.exists() or
                         args.preview.resolve() == args.out.resolve()):
        parser.error('--preview requires --image and a new path distinct from --out')
    if args.max_frames < 1 or args.pose_batch < 1:
        parser.error('max-frames and pose-batch must be positive')
    is_camera = args.source is not None and args.source.startswith('camera:')
    if args.image and not args.image.is_file():
        parser.error('image not found')
    if args.source and not is_camera and not Path(args.source).is_file():
        parser.error('video not found')

    det = Detector(model_path=args.det_model, device_name=args.device, device_id=0)
    pose = PoseDetector(model_path=args.pose_model, device_name=args.device, device_id=0)
    cap = None
    if args.source:
        source = int(args.source.split(':', 1)[1]) if is_camera else args.source
        cap = cv2.VideoCapture(source)
        if not cap.isOpened():
            cap.release()
            parser.exit(2, 'video/camera could not be opened\n')

    args.out.parent.mkdir(parents=True, exist_ok=True)
    entries_key = 'people' if args.class_name == 'person' else 'instances'
    processed = 0
    try:
        with args.out.open('x', encoding='utf-8') as output:
            for frame_index in range(1 if args.image else args.max_frames):
                start = time.perf_counter()
                if args.image:
                    frame = cv2.imread(str(args.image))
                    ok = frame is not None
                else:
                    ok, frame = cap.read()
                if not ok:
                    if is_camera or frame_index == 0:
                        raise RuntimeError('input could not be read')
                    break
                received_unix_ns = time.time_ns()
                read_end = time.perf_counter()
                boxes, labels, _ = det(frame)
                keep = (labels == args.class_id) & (boxes[:, 4] >= args.threshold)
                selected = boxes[keep]
                results = []
                for offset in range(0, len(selected), args.pose_batch):
                    chunk = np.ascontiguousarray(selected[offset:offset + args.pose_batch, :4])
                    results.extend(pose(frame, chunk))
                if len(results) != len(selected):
                    raise RuntimeError('pose result count differs from selected detection count')
                end = time.perf_counter()
                instances = [
                    dict(bbox_xyxy=box[:4].tolist(), detection_score=float(box[4]),
                         keypoints=np.asarray(points).tolist())
                    for box, points in zip(selected, results)
                ]
                record = dict(
                    frame=frame_index, received_unix_ns=received_unix_ns,
                    read_ms=(read_end - start) * 1000,
                    inference_ms=(end - read_end) * 1000,
                    processing_ms=(end - start) * 1000,
                )
                record[entries_key] = instances
                output.write(json.dumps(record, ensure_ascii=False) + '\n')
                output.flush()
                processed += 1

                if args.preview:
                    for instance in instances:
                        x1, y1, x2, y2 = map(round, instance['bbox_xyxy'])
                        cv2.rectangle(frame, (x1, y1), (x2, y2), (64, 230, 192), 3)
                        for x, y, _ in instance['keypoints']:
                            cv2.circle(frame, (round(x), round(y)), 4, (64, 230, 192), -1)
                    args.preview.parent.mkdir(parents=True, exist_ok=True)
                    if not cv2.imwrite(str(args.preview), frame):
                        raise RuntimeError('preview could not be written')
    finally:
        if cap is not None:
            cap.release()
    print(f'{processed} frames -> {args.out}')


if __name__ == '__main__':
    main()
