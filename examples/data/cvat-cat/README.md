# 第4〜8章のCVAT実習で使うネコの写真と注釈

別々に撮影された3枚を矩形用と骨格用のCVATタスクに登録した。矩形はCOCO 1.0で、12点の骨格はCVAT for images 1.1で書き出した。`instances_default.json` と `annotations.xml` には、各1匹ぶんの枠と12点の座標がある。見えている脚から付け根の位置を見積もった奥側の肩と腰は `occluded` で記録した。

| ファイル | 分割 | 撮影者と出典 | ライセンス |
|---|---|---|---|
| `cat-stone-wall.jpg` | 学習 | Jiří Bubeníček。[Feral cat in Jerusalem (2016-11).jpg](https://commons.wikimedia.org/wiki/File:Feral_cat_in_Jerusalem_(2016-11).jpg) | [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/) |
| `cat-orange-pavement.jpg` | 検証 | Arthur Kerensa。[Ginger cat in cornwall (2015; cropped 2025).jpg](https://commons.wikimedia.org/wiki/File:Ginger_cat_in_cornwall_(2015;_cropped_2025).jpg) | [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/) |
| `cat-park.jpg` | テスト | Hisashi撮影のE00_6210。[Dark mackerel tabby cat in a park-Hisashi-02A.jpg](https://commons.wikimedia.org/wiki/File:Dark_mackerel_tabby_cat_in_a_park-Hisashi-02A.jpg) | [CC BY-SA 2.0](https://creativecommons.org/licenses/by-sa/2.0/) |

公開元の画像を実習用のサイズで保存した。検証用の写真は上下の余白も詰めた。枠、点、番号を重ねた図とCVAT画面に含まれる写真部分は、上の写真と同じ条件で再利用できる。

## 第7章と第8章の比較図を描く

`cat-stone-wall-prediction.json` と `cat-park-prediction.json` は、どちらも同じ学習済みRTMDetとRTMPoseで推論した出力だ。検証で選んだ検出器の重み（1エポック目）と姿勢モデルの重み（5エポック目）を使った。

テスト写真の比較図を描く。第7章の学習用写真を描くときは、コマンド中の `cat-park` を `cat-stone-wall` に替える。

```sh
python examples/draw_cat_comparison.py \
  --image examples/data/cvat-cat/cat-park.jpg \
  --boxes examples/data/cvat-cat/instances_default.json \
  --skeleton examples/data/cvat-cat/annotations.xml \
  --prediction examples/data/cvat-cat/cat-park-prediction.json \
  --out work_dirs/cat-park-comparison.jpg
```

## 第8章の耳先の再学習

[追加写真7枚と注釈](ear-training/README.md)を使った学習6枚の結果と、[COCOの66枚](coco-ears/README.md)も使った学習56枚の結果を、同じテスト10枚で比べた。`coco-ears/test-results.json` には、10枚分の正解、枠と12点の予測、耳先の誤差が入っている。次のコマンドで、公園の写真に正解と二つの予測を描ける。

```sh
python examples/draw_cat_ear_test.py \
  --image examples/data/cvat-cat/cat-park.jpg \
  --report examples/data/cvat-cat/coco-ears/test-results.json \
  --out work_dirs/cat-park-ear-test.jpg
```
