"""ネコのRTMPoseをTensorRT向けに変換する設定。"""

_base_ = ['../third_party/mmdeploy/configs/mmpose/pose-detection_simcc_tensorrt_dynamic-256x192.py']

onnx_config = dict(input_shape=[256, 256])
backend_config = dict(
    model_inputs=[
        dict(input_shapes=dict(
            input=dict(
                min_shape=[1, 3, 256, 256],
                opt_shape=[2, 3, 256, 256],
                max_shape=[4, 3, 256, 256],
            ),
        )),
    ],
)
