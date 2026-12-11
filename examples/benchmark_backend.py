"""MMDeployバックエンドを前処理込みで同期計測する。"""
import argparse
import csv
import json
import math
import statistics
import time
from pathlib import Path


def main():
    import torch
    from mmdeploy.apis.utils import build_task_processor
    from mmdeploy.utils import load_config, get_input_shape
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--deploy-config', required=True)
    p.add_argument('--model-config', required=True)
    p.add_argument('--backend-model', nargs='+', required=True)
    p.add_argument('--image', required=True)
    p.add_argument('--device', default='cpu')
    p.add_argument('--compare-pose-checkpoint', help='同じ画像でPyTorchとの姿勢座標の差も出す')
    p.add_argument('--warmup', type=int, default=10)
    p.add_argument('--repeat', type=int, default=100)
    p.add_argument('--out', type=Path, required=True)
    args = p.parse_args()
    if args.repeat < 2 or args.warmup < 0: p.error('repeat>=2, warmup>=0 required')
    if args.out.exists(): p.error('output directory already exists')
    deploy_cfg, model_cfg = load_config(args.deploy_config, args.model_config)
    processor = build_task_processor(model_cfg, deploy_cfg, args.device)
    model = processor.build_backend_model(args.backend_model)
    shape = get_input_shape(deploy_cfg)
    def sync():
        if args.device.startswith('cuda'): torch.cuda.synchronize(args.device)
    def once():
        inputs, _ = processor.create_input(args.image, shape)
        return model.test_step(inputs)
    times = []
    with torch.no_grad():
        for _ in range(args.warmup): once()
        sync()
        for _ in range(args.repeat):
            sync(); start = time.perf_counter()
            result = once()
            sync(); times.append((time.perf_counter()-start)*1000)
    args.out.mkdir(parents=True)
    with (args.out/'latency.csv').open('w',newline='') as f:
        w=csv.writer(f);w.writerow(['iteration','milliseconds']);w.writerows(enumerate(times))
    ordered=sorted(times)
    summary=dict(median_ms=statistics.median(times), p95_ms=ordered[math.ceil(.95*len(times))-1],
                 sequential_items_per_s=1000/statistics.mean(times),
                 measurement='file read + preprocessing + backend + postprocessing; excludes initialization',
                 arguments={k:str(v) if isinstance(v,Path) else v for k,v in vars(args).items()})
    (args.out/'summary.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
    processor.visualize(image=args.image,model=model,result=result[0],window_name='result',output_file=str(args.out/'prediction.png'))
    if args.compare_pose_checkpoint:
        import numpy as np

        baseline = processor.build_pytorch_model(args.compare_pose_checkpoint)
        with torch.no_grad():
            inputs, _ = processor.create_input(args.image, shape)
            prediction = baseline.test_step(inputs)[0].pred_instances.cpu().numpy()
        deployed = result[0].pred_instances.cpu().numpy()
        count = model_cfg.model.head.out_channels
        expected_shape = (1, count, 2)
        if prediction.keypoints.shape != expected_shape or deployed.keypoints.shape != expected_shape:
            raise ValueError(f'pose comparison requires one crop with {count} predicted keypoints')
        error = np.linalg.norm(prediction.keypoints[0] - deployed.keypoints[0], axis=-1)
        scores = np.abs(prediction.keypoint_scores[0] - deployed.keypoint_scores[0])
        if not np.isfinite(error).all() or not np.isfinite(scores).all():
            raise ValueError('nonfinite prediction')
        report = dict(per_keypoint_px=error.tolist(), max_px=float(error.max()),
                      mean_px=float(error.mean()), per_keypoint_score_difference=scores.tolist())
        (args.out/'pose-comparison.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    print(json.dumps(summary,indent=2))


if __name__ == '__main__': main()
