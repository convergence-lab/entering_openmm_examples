# OpenMMLab入門 付属サンプル

公式の人物モデルを動かしたあと、ネコを1クラスで検出し、12点の姿勢を学習します。学習したモデルをONNXへ変換し、Jetson OrinではTensorRTで静止画や動画を処理します。

## 入手と実行場所

```sh
git clone https://github.com/convergence-lab/entering_openmm_examples.git
cd entering_openmm_examples
```

ZIPで取得する場合は、リリースの `openmmlab-book-examples.zip` を展開します。以下のコマンドはすべて `examples/` が見えるフォルダから実行します。サンプルは既存の出力を上書きしないものがあるため、やり直すときは新しい保存先を指定してください。[リリース](https://github.com/convergence-lab/entering_openmm_examples/releases)

| 本文 | 実行する内容 | 主なファイル |
|---|---|---|
| [第1章](#ch01) | 枠と点の受け渡しを読む | [infer_pipeline.py](examples/infer_pipeline.py) |
| [第2章](#ch02) | PC環境を作り、バージョンを記録 | [record_environment.py](examples/record_environment.py) |
| [第3章](#ch03) | 公式の人物モデルで推論 | [infer_pipeline.py](examples/infer_pipeline.py) |
| [第4章](#ch04) | CVATで枠と12点を付ける | [ネコ写真とCVAT書き出し](examples/data/cvat-cat/) |
| [第5章](#ch05) | 注釈を変換し、撮影単位で分割 | [convert_cvat_cat.py](examples/convert_cvat_cat.py)、[split_coco.py](examples/split_coco.py) |
| [第6章](#ch06) | RTMDetをネコ1クラスに追加学習 | [make_config.py](examples/make_config.py) |
| [第7章](#ch07) | RTMPoseを12点に追加学習 | [cat12_metainfo.py](examples/cat12_metainfo.py)、[draw_cat_comparison.py](examples/draw_cat_comparison.py) |
| [第8章](#ch08) | COCO画像を足して耳先を再学習・評価 | [retrain_cat_ears.py](examples/retrain_cat_ears.py)、[evaluate_cat_ears.py](examples/evaluate_cat_ears.py) |
| [第9章](#ch09) | ONNXへ変換し、PyTorchと比較 | [fix_mmdeploy_ort_nms.py](examples/fix_mmdeploy_ort_nms.py)、[inspect_onnx.py](examples/inspect_onnx.py)、[benchmark_backend.py](examples/benchmark_backend.py) |
| [第10章](#ch10) | TensorRTエンジンとSDK用モデルを作成 | [build_trt.py](examples/build_trt.py)、[TensorRT変換設定](examples/pose_simcc_tensorrt_256x256.py) |
| [第11章](#ch11) | Jetsonで静止画・録画・カメラを処理 | [sdk_video.py](examples/sdk_video.py) |
| [第12章](#ch12) | 実習の出力を見比べる | [draw_cat_ear_test.py](examples/draw_cat_ear_test.py) |
| [付録](#appendix) | GPUなしで注釈を生成・検査・描画 | [make_fixture.py](examples/make_fixture.py)、[check_coco.py](examples/check_coco.py) |

<a name="ch01"></a>

## 第1章　RTMDetからRTMPoseに枠を渡す

`infer_pipeline.py` はRTMDetで写真全体から枠とクラスを求め、選んだ枠ごとにRTMPoseで点を推定します。MMPoseを入れる前でも、同梱の出力からネコの枠と12点を確認できます。

```sh
python3 - <<'PY'
import json
from pathlib import Path

prediction = json.loads(Path("examples/data/cvat-cat/cat-stone-wall-prediction.json").read_text())
cat = prediction["instances"][0]
print("枠の左上と右下:", cat["bbox_xyxy"])
print("点の数:", len(cat["keypoints"]))
print("右肩:", cat["keypoints"][9], "スコア:", cat["keypoint_scores"][9])
PY
```

<a name="ch02"></a>

## 第2章　PCの環境を作る

| 実習 | 環境 |
|---|---|
| 注釈の検査・描画・分割、第4〜5章の同梱データ、比較図の再描画 | Python 3.10、Pillow。まず [GPUなしの実習](#appendix)を実行できます |
| 第3・6〜8章の推論と学習 | Linux x86_64、Python 3.10、CUDA 11.8対応のNVIDIA GPUとドライバ |
| 第9章の変換・比較 | 同じPCにMMDeploy 1.3.1、ONNX 1.15.0、ONNX Runtime 1.17.3を追加 |
| 第10〜11章の構築・推論 | Jetson Orin、JetPack、対応するTensorRTとMMDeploy SDK。[Jetsonの環境](#jetson-setup) |

PCでGit、curl、Python 3.10とvenvを用意します。仮想環境にPyTorch 2.1.0、torchvision 0.16.0、MMCV 2.1.0、MMEngine 0.10.7を入れます。MMDetection 3.3.0とMMPose 1.3.2は、学習スクリプトと設定も使うため公式タグから取得します。

```sh
python3.10 -m venv .venv
. .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install 'setuptools<82' wheel
python -m pip install torch==2.1.0 torchvision==0.16.0 \
  --index-url https://download.pytorch.org/whl/cu118
python -m pip install numpy==1.26.4 opencv-python==4.9.0.80 Pillow==10.4.0 mmengine==0.10.7
python -m pip install --only-binary=mmcv mmcv==2.1.0 \
  -f https://download.openmmlab.com/mmcv/dist/cu118/torch2.1/index.html
python -m pip install --no-build-isolation chumpy==0.70

mkdir -p third_party work_dirs
git clone --branch v3.3.0 --depth 1 https://github.com/open-mmlab/mmdetection.git third_party/mmdetection
git clone --branch v1.3.2 --depth 1 https://github.com/open-mmlab/mmpose.git third_party/mmpose
python -m pip install --no-build-isolation -e third_party/mmdetection -e third_party/mmpose

python -m pip check
python -c 'import torch; assert torch.cuda.is_available(); print(torch.__version__, torch.version.cuda)'
python -c 'import torch; from mmcv.ops import nms; b=torch.tensor([[0., 0., 8., 8.]], device="cuda"); print(nms(b, b.new_tensor([0.9]), 0.5)[1].tolist())'
python -c 'import mmdet,mmpose; print(mmdet.__version__,mmpose.__version__)'
python examples/record_environment.py --out work_dirs/pc-environment.json
```

`nms` の出力が `[0]` ならCUDA上で演算できています。MMCVのwheelが見つからない場合はPython・PyTorch・CUDAの組み合わせを確認し、対応するwheelを選ぶか演算子付きMMCVをソースからビルドします。別の端末を開いたときは `. .venv/bin/activate` を実行します。[PyTorchの旧版インストール](https://pytorch.org/get-started/previous-versions/) · [MMCVの導入手順](https://mmcv.readthedocs.io/en/v2.1.0/get_started/installation.html) · [パッケージ一覧](examples/environment-candidate.txt)

<a name="ch03"></a>

## 第3章　公式の人物モデルを動かす

MMPoseのテスト画像を使います。手元の人物写真で試す場合は、推論コマンドの画像パスを差し替えてください。RTMDet-tinyの重みは第6章でも使います。

```sh
mkdir -p checkpoints data/people/images
cp third_party/mmpose/tests/data/coco/000000000785.jpg data/people/images/first.jpg
curl -fL --retry 2 https://download.openmmlab.com/mmdetection/v3.0/rtmdet/rtmdet_tiny_8xb32-300e_coco/rtmdet_tiny_8xb32-300e_coco_20220902_112414-78e30dcc.pth \
  -o checkpoints/rtmdet-tiny.pth
curl -fL --retry 2 https://download.openmmlab.com/mmpose/v1/projects/rtmposev1/rtmpose-tiny_simcc-coco_pt-aic-coco_420e-256x192-e613ba3f_20230127.pth \
  -o checkpoints/rtmpose-tiny.pth
sha256sum checkpoints/rtmdet-tiny.pth checkpoints/rtmpose-tiny.pth

python examples/infer_pipeline.py data/people/images/first.jpg \
  --det-config third_party/mmdetection/configs/rtmdet/rtmdet_tiny_8xb32-300e_coco.py \
  --det-checkpoint checkpoints/rtmdet-tiny.pth \
  --pose-config third_party/mmpose/configs/body_2d_keypoint/rtmpose/coco/rtmpose-t_8xb256-420e_coco-256x192.py \
  --pose-checkpoint checkpoints/rtmpose-tiny.pth \
  --device cuda:0 --out work_dirs/first-pose.json
python - <<'PY'
import json
from pathlib import Path

for person in json.loads(Path("work_dirs/first-pose.json").read_text())["people"]:
    print(person["bbox_xyxy"], person["keypoints"][9], person["keypoint_scores"][9])
PY
```

`first-pose.json` の `people` に人物ごとの枠、検出スコア、17点の座標が入ります。9番は本人の左手首です。[RTMDetの重み](https://github.com/open-mmlab/mmdetection/blob/v3.3.0/configs/rtmdet/metafile.yml) · [RTMPoseの重み](https://github.com/open-mmlab/mmpose/blob/v1.3.2/configs/body_2d_keypoint/rtmpose/coco/rtmpose_coco.yml)

<a name="ch04"></a>

## 第4章　CVATでネコに枠と12点を付ける

付属データを使うだけなら次の再描画に進めます。自分で注釈する場合は、Docker EngineとDocker Compose v2を用意します。次は本書と同じCVAT Community 2.84.0の起動例です。管理者アカウントを作成し、ブラウザーで `http://localhost:8080` を開きます。[CVATのインストール手順](https://docs.cvat.ai/docs/administration/community/basics/installation/) · [CVAT 2.84.0](https://github.com/cvat-ai/cvat/releases/tag/v2.84.0)

```sh
git clone --branch v2.84.0 --depth 1 https://github.com/cvat-ai/cvat.git third_party/cvat
(cd third_party/cvat && CVAT_VERSION=v2.84.0 CVAT_HOST=localhost docker compose up -d)
docker exec -it cvat_server bash -ic 'python3 ~/manage.py createsuperuser'
```

1. 矩形用のプロジェクトでラベルを `cat` にし、[ネコ写真](examples/data/cvat-cat/)を登録します。「Draw new rectangle」で見えている輪郭を一匹ずつ囲みます。
2. 骨格用の別プロジェクトに同じ写真を登録します。「Setup skeleton」で `cat` と[メタ情報にある12個の点名](examples/cat12_metainfo.py)を設定し、「Draw new skeleton」で写真上に置きます。左右はネコ自身から見た向きです。
3. 「Export task dataset」で矩形を「COCO 1.0」、骨格を「CVAT for images 1.1」で書き出します。付属例ではそれぞれ `instances_default.json` と `annotations.xml` が対応します。

同梱の書き出しを写真に描き戻す例です。`work_dirs/cat-review.png` に枠と番号が出ます。Pillowの導入だけで試せます。

```sh
python -m pip install -r examples/requirements-data.txt
python examples/draw_cvat_cat.py \
  --image examples/data/cvat-cat/cat-stone-wall.jpg \
  --boxes examples/data/cvat-cat/instances_default.json \
  --skeleton examples/data/cvat-cat/annotations.xml \
  --out work_dirs/cat-review.png
```

<a name="ch05"></a>

## 第5章　COCO形式に変換して撮影単位で分ける

`convert_cvat_cat.py` は枠と骨格を画像名で結び、`cat12_metainfo.py` の順で12点を格納します。分割のグループは `examples/data/cvat-cat/groups.csv` にあります。

```sh
python examples/convert_cvat_cat.py \
  --images examples/data/cvat-cat \
  --boxes examples/data/cvat-cat/instances_default.json \
  --skeleton examples/data/cvat-cat/annotations.xml \
  --out work_dirs/cat-keypoints.json
python examples/split_coco.py work_dirs/cat-keypoints.json \
  --images examples/data/cvat-cat \
  --groups examples/data/cvat-cat/groups.csv \
  --out work_dirs/cat-splits --seed 5
```

学習は `cat-stone-wall.jpg`、検証は `cat-orange-pavement.jpg`、テストは `cat-park.jpg` の各1枚です。第6〜8章のコマンドは `work_dirs/cat-splits/` の三つのJSONを読みます。

<a name="ch06"></a>

## 第6章　RTMDetでネコを検出する

第2章の環境、第3章の `checkpoints/rtmdet-tiny.pth`、第5章の `work_dirs/cat-splits/` が必要です。まず1エポックで読み込みと検証を確かめ、別フォルダで20エポック学習します。

```sh
python examples/make_config.py det \
  --base third_party/mmdetection/configs/rtmdet/rtmdet_tiny_8xb32-300e_coco.py \
  --images examples/data/cvat-cat --splits work_dirs/cat-splits \
  --class-name cat --checkpoint checkpoints/rtmdet-tiny.pth --reuse-classifier \
  --epochs 20 --out work_dirs/configs/cat-det.py
python third_party/mmdetection/tools/train.py work_dirs/configs/cat-det.py \
  --work-dir work_dirs/cat-det-smoke --cfg-options train_cfg.max_epochs=1
python third_party/mmdetection/tools/train.py work_dirs/configs/cat-det.py \
  --work-dir work_dirs/cat-det-run1
cp work_dirs/cat-det-run1/best_coco_bbox_mAP_epoch_*.pth work_dirs/cat-det-run1/SELECTED.pth
python third_party/mmdetection/tools/test.py \
  work_dirs/configs/cat-det.py work_dirs/cat-det-run1/SELECTED.pth \
  --work-dir work_dirs/cat-det-test --show-dir preview
```

`SELECTED.pth` は検証で選んだ検出の重みです。第7〜8章ではこの重みでネコの枠を求めます。

<a name="ch07"></a>

## 第7章　RTMPoseでネコの12点を学習する

動物AP-10KのRTMPose-mから始めます。第5章で分けた写真と `cat12_metainfo.py` の点順を使います。[MMPoseのAP-10Kの重み](https://github.com/open-mmlab/mmpose/blob/v1.3.2/configs/animal_2d_keypoint/rtmpose/ap10k/rtmpose_ap10k.yml)

```sh
curl -fL --retry 2 https://download.openmmlab.com/mmpose/v1/projects/rtmposev1/rtmpose-m_simcc-ap10k_pt-aic-coco_210e-256x256-7a041aa1_20230206.pth \
  -o checkpoints/rtmpose-ap10k.pth
python examples/make_config.py pose \
  --base third_party/mmpose/configs/animal_2d_keypoint/rtmpose/ap10k/rtmpose-m_8xb64-210e_ap10k-256x256.py \
  --images examples/data/cvat-cat --splits work_dirs/cat-splits \
  --metainfo examples/cat12_metainfo.py --checkpoint checkpoints/rtmpose-ap10k.pth \
  --reuse-ap10k-keypoints --epochs 20 --out work_dirs/configs/cat-pose.py
python third_party/mmpose/tools/train.py work_dirs/configs/cat-pose.py \
  --work-dir work_dirs/cat-pose-smoke \
  --cfg-options train_cfg.max_epochs=1 train_cfg.val_interval=1 default_hooks.checkpoint.interval=1
python third_party/mmpose/tools/train.py work_dirs/configs/cat-pose.py \
  --work-dir work_dirs/cat-pose-run1
cp work_dirs/cat-pose-run1/best_PCK_epoch_*.pth work_dirs/cat-pose-run1/SELECTED.pth
python third_party/mmpose/tools/test.py \
  work_dirs/configs/cat-pose.py work_dirs/cat-pose-run1/SELECTED.pth \
  --work-dir work_dirs/cat-pose-test
python examples/infer_pipeline.py examples/data/cvat-cat/cat-stone-wall.jpg \
  --det-config work_dirs/configs/cat-det.py \
  --det-checkpoint work_dirs/cat-det-run1/SELECTED.pth \
  --pose-config work_dirs/configs/cat-pose.py \
  --pose-checkpoint work_dirs/cat-pose-run1/SELECTED.pth \
  --class-name cat --device cuda:0 --out work_dirs/cat-prediction.json
```

本書の比較図を描く場合は同梱の予測JSONを使います。自分の推論結果を描く場合は `--prediction` を `work_dirs/cat-prediction.json` に替えます。

```sh
python examples/draw_cat_comparison.py \
  --image examples/data/cvat-cat/cat-stone-wall.jpg \
  --boxes examples/data/cvat-cat/instances_default.json \
  --skeleton examples/data/cvat-cat/annotations.xml \
  --prediction examples/data/cvat-cat/cat-stone-wall-prediction.json \
  --out work_dirs/cat-comparison.jpg
```

<a name="ch08"></a>

## 第8章　COCO画像を追加して耳先を再学習する

第5章の分割、第6章の検出器、第7章の姿勢モデルが必要です。比較する二つのモデルは同じ第7章の重みから開始します。`fetch_coco_cat_ears.py` は追加の66枚を取得し、画像ごとのハッシュを照合します。[COCO画像の出典と注釈](examples/data/cvat-cat/coco-ears/README.md)

```sh
mkdir -p work_dirs/cat-ear-images
cp -R examples/data/cvat-cat/. work_dirs/cat-ear-images/
python examples/fetch_coco_cat_ears.py \
  examples/data/cvat-cat/coco-ears/annotations.json --images work_dirs/cat-ear-images

python examples/retrain_cat_ears.py \
  --pose-config work_dirs/configs/cat-pose.py --checkpoint work_dirs/cat-pose-run1/SELECTED.pth \
  --splits work_dirs/cat-splits --images work_dirs/cat-ear-images \
  --extra examples/data/cvat-cat/ear-training/annotations.json \
  --device cpu --out work_dirs/cat-ear-6
python examples/retrain_cat_ears.py \
  --pose-config work_dirs/configs/cat-pose.py --checkpoint work_dirs/cat-pose-run1/SELECTED.pth \
  --splits work_dirs/cat-splits --images work_dirs/cat-ear-images \
  --extra examples/data/cvat-cat/ear-training/annotations.json \
  --extra examples/data/cvat-cat/coco-ears/annotations.json \
  --device cpu --out work_dirs/cat-ear-56
python examples/evaluate_cat_ears.py \
  --test work_dirs/cat-splits/test.json \
  --extra examples/data/cvat-cat/coco-ears/annotations.json --images work_dirs/cat-ear-images \
  --det-config work_dirs/configs/cat-det.py \
  --det-checkpoint work_dirs/cat-det-run1/SELECTED.pth \
  --pose-config work_dirs/configs/cat-pose.py \
  --before work_dirs/cat-ear-6/selected.pth --after work_dirs/cat-ear-56/selected.pth \
  --device cpu --out work_dirs/cat-ear-test.json
```

第5章で分けた公園の写真とCOCOの9枚をテストに使います。`cat-ear-test.json` には正解枠と検出枠それぞれでの耳先誤差、および写真ごとの12点が入ります。結果を見るだけなら、[同梱のテスト結果](examples/data/cvat-cat/coco-ears/test-results.json)を使って [第12章の比較図](#ch12)を描けます。

<a name="ch09"></a>

## 第9章　ONNXへ変換しPyTorchと比べる

第2章のPC環境を有効にし、第6・7章の `cat-det.py`・`cat-pose.py` と二つの `SELECTED.pth` を使います。MMDeployのLinux向け公開wheelにはONNX Runtime用のカスタム演算子が入っています。ソースは同じ版の変換ツールと設定を使うために取得します。

```sh
git clone --branch v1.3.1 --depth 1 --recursive \
  https://github.com/open-mmlab/mmdeploy.git third_party/mmdeploy
python -m pip install --only-binary=mmdeploy mmdeploy==1.3.1 onnx==1.15.0 onnxruntime==1.17.3
python -m pip check
python -c 'from pathlib import Path; import mmdeploy; print(*Path(mmdeploy.__file__).parent.rglob("libmmdeploy_onnxruntime_ops.so"), sep="\n")'
```

共有ライブラリのパスが表示されることを確認します。対応するwheelを使えない環境では、導入済みのONNX Runtimeに対応する演算子をビルドします。[MMDeployのLinux向けビルド手順](https://mmdeploy.readthedocs.io/en/v1.3.1/01-how-to-build/linux-x86_64.html)

PyTorch 2.1とMMDeploy 1.3.1の組み合わせでは、RTMDetの変換時にNMSが整数のクラスIDと浮動小数点数のパディング値を混ぜ、ONNX Runtimeがモデルを開けない場合があります。`fix_mmdeploy_ort_nms.py` を実習用の `.venv` で実行すると、MMDeployのNMSがクラスIDのパディング値を `int64` で出力するようになります。[MMDeployでの報告](https://github.com/open-mmlab/mmdeploy/issues/2774)

```sh
python examples/fix_mmdeploy_ort_nms.py
python third_party/mmdeploy/tools/deploy.py \
  third_party/mmdeploy/configs/mmdet/detection/detection_onnxruntime_dynamic.py \
  work_dirs/configs/cat-det.py work_dirs/cat-det-run1/SELECTED.pth \
  examples/data/cvat-cat/cat-stone-wall.jpg \
  --work-dir work_dirs/cat-onnx-det --device cpu --dump-info
python third_party/mmdeploy/tools/deploy.py \
  examples/pose_simcc_onnx_256x256.py work_dirs/configs/cat-pose.py \
  work_dirs/cat-pose-run1/SELECTED.pth examples/data/cvat-cat/cat-stone-wall.jpg \
  --work-dir work_dirs/cat-onnx-pose --device cpu --dump-info
python examples/inspect_onnx.py work_dirs/cat-onnx-pose/end2end.onnx
python examples/benchmark_backend.py \
  --deploy-config examples/pose_simcc_onnx_256x256.py \
  --model-config work_dirs/configs/cat-pose.py \
  --backend-model work_dirs/cat-onnx-pose/end2end.onnx \
  --image examples/data/cvat-cat/cat-stone-wall.jpg --device cpu \
  --compare-pose-checkpoint work_dirs/cat-pose-run1/SELECTED.pth \
  --out work_dirs/cat-onnx-pose-check
```

`cat-onnx-pose-check/pose-comparison.json` の `per_keypoint_px[9]` が、PyTorchとONNX Runtimeの右肩の座標差です。

<a name="jetson-setup"></a>

### Jetsonの環境

第10〜11章はJetson Orinの `aarch64` 環境で実行します。以下はJetPack 5.1.2（TensorRT 8.5.2、Python 3.8）とMMDeploy 1.3.1で組む手順です。JetPack 6系のTensorRT 10を使う場合は、その版に対応する変換器、プラグイン、SDKをそろえます。PCのx86_64版PyTorchとエンジンは、Jetson用とは別に用意します。[JetPack 5.1.2の構成](https://docs.nvidia.com/jetson/jetpack/5.1.2/release-notes/index.html) · [Jetson版PyTorch](https://docs.nvidia.com/deeplearning/frameworks/install-pytorch-jetson-platform/index.html)

JetPackのCUDA ToolkitとTensorRTの開発用パッケージを入れたJetsonで、サンプルを取得します。TensorRTとOpenCVのシステム版Pythonモジュールが使えるよう、`--system-site-packages` を付けます。

```sh
git clone https://github.com/convergence-lab/entering_openmm_examples.git
cd entering_openmm_examples
sudo apt-get update
sudo apt-get install build-essential cmake git curl python3-venv python3-dev \
  python3-opencv libopencv-dev libspdlog-dev libopenblas-dev libopenmpi-dev libssl-dev
python3 -m venv --system-site-packages .venv-jetson
. .venv-jetson/bin/activate
python -m pip install --upgrade pip
python -m pip install 'setuptools<82' wheel numpy==1.24.4
python -c 'import cv2,tensorrt; print(cv2.__version__,tensorrt.__version__)'
mkdir -p third_party work_dirs
```

JetsonでPyTorchから変換する場合は、NVIDIA配布のJetPack 5.1.2向けwheelを入れます。MMCVはCUDA演算子付きでソースからビルドします。MMDetectionとMMPoseもPCと同じタグを使います。[NVIDIAのJetPack 5.1.2向けwheel](https://developer.download.nvidia.com/compute/redist/jp/v512/pytorch/) · [MMDeploy 1.3.1のJetsonビルド手順](https://github.com/open-mmlab/mmdeploy/blob/v1.3.1/docs/en/01-how-to-build/jetsons.md)

```sh
python -m pip install 'https://developer.download.nvidia.com/compute/redist/jp/v512/pytorch/torch-2.1.0a0+41361538.nv23.06-cp38-cp38-linux_aarch64.whl'
python -m pip install mmengine==0.10.7 onnx==1.15.0
python -m pip install --no-build-isolation chumpy==0.70
export PATH="/usr/local/cuda/bin:$PATH"
git clone --branch v2.1.0 --depth 1 https://github.com/open-mmlab/mmcv.git third_party/mmcv
MMCV_WITH_OPS=1 FORCE_CUDA=1 TORCH_CUDA_ARCH_LIST=8.7 \
  python -m pip install --no-build-isolation -e third_party/mmcv
git clone --branch v3.3.0 --depth 1 https://github.com/open-mmlab/mmdetection.git third_party/mmdetection
git clone --branch v1.3.2 --depth 1 https://github.com/open-mmlab/mmpose.git third_party/mmpose
python -m pip install --no-build-isolation -e third_party/mmdetection -e third_party/mmpose
python -c 'import torch; from mmcv.ops import nms; assert torch.cuda.is_available(); print(torch.__version__)'
```

MMDeployのTensorRT用プラグインと、Pythonから使うSDKを同じ環境でビルドします。`ppl.cv` のビルド先やTensorRTのヘッダーの場所が異なる場合は、CMakeの引数を実機に合わせます。構築後はSDKのバインディングと共有ライブラリのディレクトリを同じ端末で参照できるようにします。[SDKとPythonバインディングのビルド手順](https://github.com/open-mmlab/mmdeploy/blob/v1.3.1/docs/en/01-how-to-build/jetsons.md#install-cc-inference-sdk)

```sh
git clone --recursive https://github.com/openppl-public/ppl.cv.git third_party/ppl.cv
(cd third_party/ppl.cv && ./build.sh cuda)
git clone --branch v1.3.1 --depth 1 --recursive \
  https://github.com/open-mmlab/mmdeploy.git third_party/mmdeploy
cmake -S third_party/mmdeploy -B third_party/mmdeploy/build \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_INSTALL_PREFIX="$PWD/third_party/mmdeploy/build/install" \
  -DMMDEPLOY_BUILD_SDK=ON -DMMDEPLOY_BUILD_SDK_PYTHON_API=ON \
  -DMMDEPLOY_TARGET_DEVICES="cuda;cpu" -DMMDEPLOY_TARGET_BACKENDS=trt \
  -DMMDEPLOY_CODEBASES="mmdet;mmpose" \
  -DTENSORRT_DIR=/usr/include/aarch64-linux-gnu \
  -Dpplcv_DIR="$PWD/third_party/ppl.cv/cuda-build/install/lib/cmake/ppl"
cmake --build third_party/mmdeploy/build --parallel 2
cmake --install third_party/mmdeploy/build
python -m pip install -e third_party/mmdeploy

sdk_module=$(find third_party/mmdeploy/build -name 'mmdeploy_runtime*.so' -print -quit)
test -n "$sdk_module"
export PYTHONPATH="$(dirname "$sdk_module")${PYTHONPATH:+:$PYTHONPATH}"
export LD_LIBRARY_PATH="$PWD/third_party/mmdeploy/build/install/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
python -c 'import tensorrt; from mmdeploy_runtime import Detector, PoseDetector; print(tensorrt.__version__)'
```

<a name="ch10"></a>

## 第10章　TensorRTエンジンとSDK用のモデル一式を作る

PCでTensorRT向けのONNXを書き出します。[第9章](#ch09)で入れた変換ツールと、第7章で選んだ重みを使います。

```sh
python third_party/mmdeploy/tools/torch2onnx.py \
  examples/pose_simcc_tensorrt_256x256.py work_dirs/configs/cat-pose.py \
  work_dirs/cat-pose-run1/SELECTED.pth examples/data/cvat-cat/cat-stone-wall.jpg \
  --device cuda:0 --work-dir work_dirs/cat-trt-pose-onnx
python examples/inspect_onnx.py work_dirs/cat-trt-pose-onnx/end2end.onnx
```

このONNXをJetson上の同じ相対パスへコピーします。Jetsonで入力名が `input` の場合は、次のコマンドで一匹分（`1,3,256,256`）のエンジンを構築できます。

```sh
python examples/build_trt.py work_dirs/cat-trt-pose-onnx/end2end.onnx \
  --input-name input --min-shape 1,3,256,256 \
  --opt-shape 1,3,256,256 --max-shape 1,3,256,256 \
  --out-prefix work_dirs/cat-trt-pose-fp32/end2end
```

第11章のSDKには、モデルごとにエンジンと前処理・後処理のJSONが必要です。PCの `work_dirs/configs/cat-det.py` と `cat-pose.py`、`cat-det-run1/SELECTED.pth` と `cat-pose-run1/SELECTED.pth` を、Jetson側の `work_dirs/` 以下に同じ相対パスで置きます。Jetsonで次を実行し、二つのSDKモデルを作ります。

```sh
python third_party/mmdeploy/tools/deploy.py \
  third_party/mmdeploy/configs/mmdet/detection/detection_tensorrt_dynamic-320x320-1344x1344.py \
  work_dirs/configs/cat-det.py work_dirs/cat-det-run1/SELECTED.pth \
  examples/data/cvat-cat/cat-stone-wall.jpg \
  --device cuda:0 --work-dir work_dirs/cat-sdk-det --dump-info
python third_party/mmdeploy/tools/deploy.py \
  examples/pose_simcc_tensorrt_256x256.py work_dirs/configs/cat-pose.py \
  work_dirs/cat-pose-run1/SELECTED.pth examples/data/cvat-cat/cat-stone-wall.jpg \
  --device cuda:0 --work-dir work_dirs/cat-sdk-pose --dump-info
```

`cat-sdk-det` と `cat-sdk-pose` のそれぞれに `deploy.json`、`pipeline.json` と、JSONが参照する `.engine` がそろいます。

<a name="ch11"></a>

## 第11章　Jetsonで静止画・録画・カメラを処理する

第10章で対象のJetson上に作った二つのSDKモデルを使います。`--class-id 0` は第6章のネコ1クラス用設定に対応します。

```sh
python examples/record_environment.py --out work_dirs/orin-env.json
python examples/sdk_video.py --image examples/data/cvat-cat/cat-stone-wall.jpg \
  --det-model work_dirs/cat-sdk-det --pose-model work_dirs/cat-sdk-pose \
  --class-name cat --class-id 0 --device cuda \
  --out work_dirs/orin-cat-image.jsonl --preview work_dirs/orin-cat-image.jpg
```

画像で枠と点が重なることを確かめたら、手元のネコの録画を `data/cats/video.mp4` に置きます。`--source camera:0` に替えると接続済みカメラを使えます。出力先は実行ごとに分けます。

```sh
python examples/sdk_video.py --source data/cats/video.mp4 \
  --det-model work_dirs/cat-sdk-det --pose-model work_dirs/cat-sdk-pose \
  --class-name cat --class-id 0 --device cuda --max-frames 300 \
  --out work_dirs/orin-cat-video.jsonl
head -n 1 work_dirs/orin-cat-video.jsonl
```

各行の `instances` に枠と12点、`read_ms` と `inference_ms` に読み込みと推論の時間が入ります。

<a name="ch12"></a>

## 第12章　評価結果を見比べる

同梱のテスト結果から正解と二つの予測を再描画します。第8章を実行済みなら `--report` を自分の `work_dirs/cat-ear-test.json` に替えられます。

```sh
python examples/draw_cat_ear_test.py \
  --image examples/data/cvat-cat/cat-park.jpg \
  --report examples/data/cvat-cat/coco-ears/test-results.json \
  --out work_dirs/cat-park-ear-test.jpg
```

<a name="appendix"></a>

## 付録　GPUなしで注釈を検査・描画・分割する

この実習はPython 3.10の仮想環境とPillowで動きます。第2章の環境を使う場合は仮想環境の作成を省略できます。

```sh
python3.10 -m venv .venv-data
. .venv-data/bin/activate
python -m pip install -r examples/requirements-data.txt
python examples/check_coco.py examples/data/fixture/annotations.json \
  --images examples/data/fixture/images --pose
python examples/draw_annotations.py examples/data/fixture/annotations.json \
  --images examples/data/fixture/images --out work_dirs/fixture-preview
python examples/split_coco.py examples/data/fixture/annotations.json \
  --images examples/data/fixture/images --groups examples/data/fixture/groups.csv \
  --out work_dirs/fixture-splits
```

検査は `0 errors / 0 warnings`、分割は学習8枚・検証2枚・テスト2枚です。`work_dirs/fixture-preview/sample-00.png` で図形に重ねた枠と点を見られます。図形データを新しく作るには `python examples/make_fixture.py --out work_dirs/new-fixture` を実行します。手元の人物用COCO 17点の順序を整える場合は `python examples/normalize_keypoints.py --help` で入力と出力を確認できます。[同梱データの出典](examples/data/README.md)
