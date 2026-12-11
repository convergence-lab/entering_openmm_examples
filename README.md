# OpenMMLab入門 付属サンプル

『OpenMMLab入門』の実習で使うPythonコード、サンプル画像、注釈、推論結果を収録しています。章ごとのファイル一覧と実行手順は[付属サンプルの案内](examples/README.md)にあります。

## 入手する

ブラウザーではリリースの `openmmlab-book-examples.zip` をダウンロードできます。[付属サンプルのリリース](https://github.com/convergence-lab/entering_openmm_examples/releases)

GitHub CLIでソースを取得する場合は、次を実行します。

```sh
gh repo clone convergence-lab/entering_openmm_examples
cd entering_openmm_examples
```

## GPUなしで試す

`examples/` が見えるフォルダで、同梱の図形画像と注釈を検査します。

```sh
python -m pip install -r examples/requirements-data.txt
python examples/check_coco.py examples/data/fixture/annotations.json \
  --images examples/data/fixture/images --pose
```

`0 errors / 0 warnings` と表示されれば、[描画と撮影単位の分割](examples/README.md#gpuなしで試す)へ進めます。ネコの写真の出典は[CVAT実習のデータ案内](examples/data/cvat-cat/README.md)、追加のCOCO画像の取得方法は[耳先の再学習用データ](examples/data/cvat-cat/coco-ears/README.md)にあります。
