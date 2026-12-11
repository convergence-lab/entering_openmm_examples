"""ネコのRTMPoseをONNX Runtime向けに変換する設定。"""

_base_ = ['../third_party/mmdeploy/configs/mmpose/pose-detection_simcc_onnxruntime_dynamic.py']

onnx_config = dict(input_shape=[256, 256])
