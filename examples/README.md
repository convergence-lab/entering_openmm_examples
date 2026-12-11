# OpenMMLab入門 付属サンプル

GitHubから取得したサンプルリポジトリ、またはZIPの展開先で、`examples/` が見える場所から実行する。PCで使うバージョンは本書の第2章、TensorRTとJetsonの構成は第10・11章を参照する。

## GPUなしで試す

```sh
python -m pip install -r examples/requirements-data.txt
python examples/check_coco.py examples/data/fixture/annotations.json \
  --images examples/data/fixture/images --pose
python examples/draw_annotations.py examples/data/fixture/annotations.json \
  --images examples/data/fixture/images --out work_dirs/fixture-preview
python examples/split_coco.py examples/data/fixture/annotations.json \
  --images examples/data/fixture/images \
  --groups examples/data/fixture/groups.csv --out work_dirs/fixture-splits
```

既定のシードでは学習8枚、検証2枚、テスト2枚になる。図形画像はデータ形式の確認用である。ネコの写真と12点を使う変換・分割は第5章、人物の追加学習に使う注釈付きデータの準備は付録を参照する。

| 本文 | ファイル | 用途 |
|---|---|---|
| 2・11章 | `record_environment.py` | パッケージ、GPU、Jetsonの情報を保存 |
| 3・7章 | `infer_pipeline.py` | 検出した矩形をMMPoseへ渡し、人物やネコの結果をJSONに保存 |
| 4・5章 | `draw_cvat_cat.py` | CVATのJSONとXMLから、ネコ一匹の枠と12点の骨格を写真に描き戻す |
| 5章 | `convert_cvat_cat.py`、`cat12_metainfo.py` | ネコの矩形と12点をCOCO JSONにまとめ、MMPoseに点名と左右の対応を渡す |
| 5章・付録 | `make_fixture.py`、`check_coco.py`、`draw_annotations.py` | 図形データの生成、注釈の検査と描画 |
| 5章・付録 | `split_coco.py`、`normalize_keypoints.py` | 撮影単位を保って分割し、付録の人物データでは必要に応じて点名順を変換 |
| 6・7章 | `make_config.py` | ネコ1クラスの検出と12点の姿勢推定の学習設定を生成 |
| 7・8章 | `draw_cat_comparison.py` | 学習用・テスト用の写真にCVATの正解と推論した枠・12点を重ね、比較図を保存 |
| 8章 | `fetch_coco_cat_ears.py`、`retrain_cat_ears.py` | COCO写真を取得し、学習用56枚でMMPoseの姿勢ヘッドを再学習 |
| 8章 | `evaluate_cat_ears.py`、`draw_cat_ear_test.py` | テスト10枚で耳先の誤差を測り、正解と二つの予測を写真に重ねる |
| 9章 | `inspect_onnx.py`、`benchmark_backend.py` | ONNXの構造と姿勢座標の差を確認し、時間を記録 |
| 9・10章 | `pose_simcc_onnx_256x256.py`、`pose_simcc_tensorrt_256x256.py` | ネコの姿勢モデルに合わせて変換時の入力を256×256画素にそろえる |
| 10章 | `build_trt.py` | TensorRT 8系でONNXからエンジンを構築 |
| 11章 | `sdk_video.py` | SDKで静止画・録画・カメラ映像を処理し、フレームごとのJSONLを保存 |

第6章の `--reuse-classifier` は、RTMDetの公式重みからネコの分類出力を取り出す。第7章の `--reuse-ap10k-keypoints` は、動物向けRTMPoseの出力をネコの12点に並べ直す。どちらも学習設定と同じ場所に初期重みを保存する。`infer_pipeline.py --class-name cat` は、学習した検出器で得たネコの枠から12点を求め、`instances` に保存する。

各コマンドの詳しい引数は本文または `--help` を参照する。保存先の衝突を避けるため、再実行するときは `--out` などの出力パスを変える。`environment-candidate.txt` は版の一覧である。MMCVとTensorRTには環境に合う導入手順が必要なので、この一覧ファイルをまとめてpipに渡す前に本文を確認する。
