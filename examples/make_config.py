"""公式configを読み、本書の追加学習用configを生成する。"""
import argparse
import json
from pathlib import Path


AP10K_POINTS = {
    'nose': 'Nose',
    'left_ear_tip': 'L_Eye',
    'right_ear_tip': 'R_Eye',
    'left_front_paw': 'L_F_Paw',
    'right_front_paw': 'R_F_Paw',
    'left_hind_paw': 'L_B_Paw',
    'right_hind_paw': 'R_B_Paw',
    'tail_tip': 'Root of tail',
    'left_shoulder': 'L_Shoulder',
    'right_shoulder': 'R_Shoulder',
    'left_hip': 'L_Hip',
    'right_hip': 'R_Hip',
}


def rtmdet_class_weights(checkpoint, class_name, head_type):
    import torch

    if head_type not in ('RTMDetHead', 'RTMDetSepBNHead'):
        raise ValueError('--reuse-classifier requires an RTMDet head')
    source = torch.load(checkpoint, map_location='cpu')
    dataset_meta = source.get('meta', {}).get('dataset_meta', {})
    classes = dataset_meta.get('classes', dataset_meta.get('CLASSES', ()))
    if class_name not in classes:
        raise ValueError(f'checkpoint has no class named {class_name}')

    state = source['state_dict']
    classifier = [key for key in state if key.startswith('bbox_head.rtm_cls.')]
    if not classifier or any(state[key].shape[0] != len(classes) for key in classifier):
        raise ValueError('checkpoint classifier does not match its class metadata')
    index = classes.index(class_name)
    for key in classifier:
        state[key] = state[key][index:index + 1].clone()
    return dict(state_dict=state, meta=dict(dataset_meta=dict(classes=(class_name,))))


def rtmpose_ap10k_weights(checkpoint, points):
    import torch

    source = torch.load(checkpoint, map_location='cpu')
    metadata = source.get('meta', {}).get('dataset_meta', {})
    if metadata.get('dataset_name') != 'ap10k' or set(points) != set(AP10K_POINTS):
        raise ValueError('--reuse-ap10k-keypoints requires AP-10K weights and the cat12 metainfo')
    point_ids = metadata['keypoint_name2id']
    indices = [point_ids[AP10K_POINTS[point]] for point in points]
    state = source['state_dict']
    for key in ('head.final_layer.weight', 'head.final_layer.bias'):
        state[key] = state[key][indices].clone()
    return dict(state_dict=state)


def main():
    from mmengine.config import Config

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('task', choices=['det', 'pose'])
    parser.add_argument('--base', type=Path, required=True)
    parser.add_argument('--data', type=Path, help='images/とsplits/を含むルート')
    parser.add_argument('--images', type=Path, help='画像フォルダ。省略時は --data/images')
    parser.add_argument('--splits', type=Path, help='分割JSONのフォルダ。省略時は --data/splits')
    parser.add_argument('--class-name', default='person', help='学習する検出クラス名')
    parser.add_argument('--reuse-classifier', action='store_true',
                        help='RTMDetの重みから指定したクラスの分類出力を引き継ぐ')
    parser.add_argument('--metainfo', type=Path, help='姿勢の点名・左右反転の定義を含む設定')
    parser.add_argument('--reuse-ap10k-keypoints', action='store_true',
                        help='RTMPoseのAP-10K重みをネコの12点に合わせて引き継ぐ')
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--epochs', type=int, default=20)
    args = parser.parse_args()
    if args.epochs < 1:
        parser.error('epochs must be positive')
    if args.data is None and (args.images is None or args.splits is None):
        parser.error('provide --data or both --images and --splits')
    if args.metainfo and args.task != 'pose':
        parser.error('--metainfo is for pose')
    if args.reuse_classifier and args.task != 'det':
        parser.error('--reuse-classifier is for det')
    if args.reuse_ap10k_keypoints and (args.task != 'pose' or not args.metainfo):
        parser.error('--reuse-ap10k-keypoints requires pose and --metainfo')
    if args.out.exists():
        parser.error('output already exists')

    sections = ('train', 'val', 'test')
    images = (args.images if args.images else args.data / 'images').resolve()
    splits = (args.splits if args.splits else args.data / 'splits').resolve()
    annotations = {section: splits / f'{section}.json' for section in sections}
    for path in [args.base, args.checkpoint, *annotations.values()]:
        if not path.is_file():
            parser.error(f'file not found: {path}')

    metainfo = None
    if args.metainfo:
        metainfo = Config.fromfile(str(args.metainfo.resolve())).dataset_info
        points = [item['name'] for item in metainfo['keypoint_info'].values()]
    if args.metainfo or args.class_name != 'person':
        for annotation in annotations.values():
            categories = json.loads(annotation.read_text(encoding='utf-8'))['categories']
            if args.task == 'det' and args.class_name not in [c['name'] for c in categories]:
                parser.error(f'{annotation}: missing class {args.class_name}')
            if metainfo and (len(categories) != 1 or categories[0].get('keypoints') != points):
                parser.error(f'{annotation}: point names or order do not match --metainfo')

    cfg = Config.fromfile(str(args.base.resolve()))
    cfg.load_from = str(args.checkpoint.resolve())
    initial_weights = None
    if args.reuse_classifier or args.reuse_ap10k_keypoints:
        initial_path = args.out.with_suffix('.init.pth').resolve()
        if initial_path.exists():
            parser.error(f'output already exists: {initial_path}')
        try:
            if args.reuse_classifier:
                initial_weights = rtmdet_class_weights(
                    args.checkpoint, args.class_name, cfg.model.bbox_head.type)
            elif cfg.model.head.type == 'RTMCCHead' and cfg.get('dataset_type') == 'AP10KDataset':
                initial_weights = rtmpose_ap10k_weights(args.checkpoint, points)
            else:
                raise ValueError('--reuse-ap10k-keypoints requires an AP-10K RTMPose base config')
        except ValueError as error:
            parser.error(str(error))
        cfg.load_from = str(initial_path)
    cfg.resume = False
    cfg.randomness = dict(seed=21)
    cfg.train_cfg = dict(type='EpochBasedTrainLoop', max_epochs=args.epochs, val_interval=1)
    cfg.optim_wrapper.optimizer.lr = 0.0001
    cfg.param_scheduler = []
    cfg.auto_scale_lr = dict(enable=False)
    cfg.custom_hooks = []
    cfg.model.backbone.init_cfg = None
    if args.reuse_ap10k_keypoints:
        cfg.model.backbone.frozen_stages = 4
        cfg.optim_wrapper.optimizer.lr = 0.00005
        cfg.train_cfg.val_interval = min(5, args.epochs)

    if args.task == 'det':
        cfg.model.bbox_head.num_classes = 1
        train_pipeline = [
            dict(type='LoadImageFromFile'),
            dict(type='LoadAnnotations', with_bbox=True),
            dict(type='Resize', scale=(640, 640), keep_ratio=True),
            dict(type='RandomFlip', prob=0.5),
            dict(type='Pad', size=(640, 640), pad_val=dict(img=(114, 114, 114))),
            dict(type='PackDetInputs'),
        ]
        eval_pipeline = cfg.test_pipeline
        best_metric = 'coco/bbox_mAP'
    else:
        cfg.model.backbone.norm_cfg = dict(type='BN')
        cfg.model.test_cfg.flip_test = False
        if metainfo:
            cfg.model.head.out_channels = len(points)
        train_pipeline = [
            dict(type='LoadImage'),
            dict(type='GetBBoxCenterScale'),
            dict(type='RandomFlip', direction='horizontal'),
            dict(type='TopdownAffine', input_size=cfg.codec.input_size),
            dict(type='GenerateTarget', encoder=cfg.codec),
            dict(type='PackPoseInputs'),
        ]
        eval_pipeline = cfg.val_pipeline
        best_metric = 'PCK' if metainfo else 'coco/AP'

    cfg.default_hooks.checkpoint = dict(
        type='CheckpointHook', interval=cfg.train_cfg.val_interval, max_keep_ckpts=2,
        save_best=best_metric, rule='greater')

    for section, annotation in annotations.items():
        training = section == 'train'
        dataset = dict(
            type='CocoDataset',
            ann_file=str(annotation),
            data_prefix=dict(img=str(images)),
            test_mode=not training,
            pipeline=train_pipeline if training else eval_pipeline,
        )
        if args.task == 'det':
            dataset['metainfo'] = dict(classes=(args.class_name,))
            if training:
                dataset['filter_cfg'] = dict(filter_empty_gt=False, min_size=1)
        else:
            dataset.update(data_mode='topdown', bbox_file=None)
            if metainfo:
                dataset['metainfo'] = metainfo
        cfg[f'{section}_dataloader'] = dict(
            batch_size=4 if training else 1,
            num_workers=0,
            persistent_workers=False,
            sampler=dict(type='DefaultSampler', shuffle=training),
            dataset=dataset,
        )
        if not training:
            if args.task == 'det':
                evaluator = dict(type='CocoMetric', ann_file=str(annotation), metric='bbox')
            elif metainfo:
                evaluator = dict(type='PCKAccuracy', thr=0.2, norm_item='bbox')
            else:
                evaluator = dict(type='CocoMetric', ann_file=str(annotation))
            cfg[f'{section}_evaluator'] = evaluator

    args.out.parent.mkdir(parents=True, exist_ok=True)
    if initial_weights is not None:
        import torch

        with initial_path.open('xb') as file:
            try:
                torch.save(initial_weights, file)
                cfg.dump(str(args.out))
            except Exception:
                initial_path.unlink()
                raise
        print(initial_path)
    else:
        cfg.dump(str(args.out))
    print(args.out)


if __name__ == '__main__':
    main()
