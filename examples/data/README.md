# 同梱データ

`fixture/` は著者のコードが生成する図形画像とCOCO形式の注釈である。
人物写真ではなく、形式検査・描画・分割の動作確認に使う。
この画像で得た損失やAPを人物認識の性能として扱わない。

`python examples/make_fixture.py --out work_dirs/new-fixture` で別のフォルダに再生成できる。
`groups.csv` は同じ撮影単位を同じ分割にまとめるための例である。
人物の実写と注釈は、付録の手順に沿ってCOCO 2017などから用意する。
第4・5章のCVAT実習で使うネコ写真3枚、書き出し、撮影グループの一覧は [`cvat-cat/`](cvat-cat/README.md) に入っている。
