# 第4・5章のCVAT実習で使うネコの写真と注釈

3枚の写真を矩形用と骨格用のCVATタスクに登録した。矩形はCOCO 1.0、肩と腰を含む12点の骨格はCVAT for images 1.1で書き出した。展開した `instances_default.json` と `annotations.xml` を収録している。第4章の画面に写っているのは `cat-walk.jpg` だ。第5章ではこの1枚に枠と点を描き戻したあと、3枚分の注釈を変換し、`groups.csv` で撮影単位に分ける。

| ファイル | 撮影者と出典 | ライセンス |
|---|---|---|
| `cat-walk.jpg` | Bhaskaranaidu。[Cat walk.JPG](https://commons.wikimedia.org/wiki/File:Cat_walk.JPG) | [CC BY-SA 3.0](https://creativecommons.org/licenses/by-sa/3.0/) |
| `cat-snow.jpg` | Maurice Flesier。[A domestic cat is walking.jpg](https://commons.wikimedia.org/wiki/File:A_domestic_cat_is_walking.jpg) | [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/) |
| `cat-standing.jpg` | Zhmila。[Cat is standing.jpg](https://commons.wikimedia.org/wiki/File:Cat_is_standing.jpg) | [CC0 1.0](https://creativecommons.org/publicdomain/zero/1.0/) |

写真のファイル名はCVATに登録した名前にそろえた。第4・5章に載せた `cat-walk.jpg` の注釈付きの図は、写真と同じCC BY-SA 3.0の条件で再利用できる。

## 第7章の比較図に使った予測

`cat-walk-prediction.json` は、同じ写真に対する `infer_pipeline.py --class-name cat` の出力だ。検出は第6章の `cat-det-smoke` に保存した最良の重みを使った。姿勢推定では第7章どおりに、公式のAP-10Kの重みを12点に並べ直して追加学習した。20エポックの学習のうち、検証で最良の `PCK` を最初に記録した `best_PCK_epoch_5.pth` を推論に使った。

比較図は `draw_cat_comparison.py` で描いた。上段はCVATの書き出し、下段はこのJSONの座標を使う。写真に枠、点、番号を加えた比較図もCC BY-SA 3.0で配布する。

## 第8章のテスト用写真に対する予測

`cat-snow-prediction.json` は、第5章で `test.json` に分けた `cat-snow.jpg` に対して、第7章の比較図と同じ重み・検出しきい値0.5で推論した出力だ。学習済みの検出器の枠を姿勢モデルに渡した。写真下端の脚はつま先まで写っておらず、奥の足先やしっぽの先（4〜8番）も座標を確定できない。左右の腰（11・12番）は後ろ足の付け根が隠れている。上段ではこれらを `Unlabeled` と表示する。下段の `Outside` は、モデルが画像の外側に予測した4番を示す。比較図は元の写真と同じCC BY-SA 4.0で配布する。

`cat-snow-retrained-prediction.json` は、学習6枚でRTMPoseの姿勢ヘッドを更新し、検証3枚で選んだ30エポック目の重みを使った推論結果だ。入力写真と検出枠は第7章の重みを使った推論と共通だ。`ear-training/` に[追加写真と出典](ear-training/README.md)、注釈、検証誤差を収録した。下のコマンドで作る耳先の拡大図も元の写真と同じCC BY-SA 4.0で配布する。

第8章では、[COCOの66枚](coco-ears/README.md)を足した学習56枚の重みを使い、テスト10枚で学習6枚の場合と比較した。10枚分の正解、枠と12点の予測、耳先の誤差は `coco-ears/test-results.json` にある。

第7章の重みで作った雪の写真の上下比較は、付属の座標ファイルから描き直せる。

```sh
python examples/draw_cat_comparison.py \
  --image examples/data/cvat-cat/cat-snow.jpg \
  --boxes examples/data/cvat-cat/instances_default.json \
  --skeleton examples/data/cvat-cat/annotations.xml \
  --prediction examples/data/cvat-cat/cat-snow-prediction.json \
  --out work_dirs/cat-snow-comparison.jpg
```

第7章の重みと学習6枚の重みを耳先の拡大図で比べるには、次のコマンドを実行する。

```sh
python examples/draw_cat_ear_comparison.py \
  --image examples/data/cvat-cat/cat-snow.jpg \
  --skeleton examples/data/cvat-cat/annotations.xml \
  --before examples/data/cvat-cat/cat-snow-prediction.json \
  --after examples/data/cvat-cat/cat-snow-retrained-prediction.json \
  --out work_dirs/cat-snow-ear-comparison.jpg
```
