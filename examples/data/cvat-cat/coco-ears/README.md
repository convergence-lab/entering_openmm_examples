# 第8章のCOCO追加写真と耳先の注釈

| COCO 2017での分割 | 本書での用途 | 追加枚数 |
|---|---|---:|
| `train2017` | 学習 | 50 |
| `val2017` | 検証 | 7 |
| `val2017` | テスト | 9 |

`annotations.json` の `images` に写真のID、用途、COCO側の分割、元のFlickr画像、画像のライセンス、SHA-256を記録した。写真は付属のZIPに収録せず、第8章のコマンドで取得する。COCOの元の注釈では `categories` から `cat` のIDを調べ、`annotations` の `category_id` で枠を選び、`image_id` で `images` の写真に対応させた。枠の座標と面積はCOCO 2017のインスタンス注釈を使用した。[COCO 2017の配布ページ](https://cocodataset.org/#download) · [COCOの利用条件](https://cocodataset.org/dataset/termsofuse.htm) · [枠の注釈のライセンス CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)

写真ごとに、正解枠のネコを見て左右の耳先を付け、元の画像の座標に換算した。左右はネコ自身から見た向きで、正面から撮った場合、画面の右がネコの左耳になる。第4章と同じ12点順で、左右の耳先は `v=2`、残りの10点は `[0, 0, 0]` とした。

写真ごとの原典は `https://www.flickr.com/photo.gne?id=` に `flickr_id` を続けて参照できる。画像のライセンスはCOCO 2017のメタデータに記載された [CC BY 2.0](https://creativecommons.org/licenses/by/2.0/) と [CC BY-SA 2.0](https://creativecommons.org/licenses/by-sa/2.0/) を記録した。

`validation.json` は学習56枚・検証10枚で重みを選んだ記録、`test-results.json` は学習6枚と56枚の重みをテスト10枚で比べた記録だ。本文の比較図「Sink Cat」は、枠と点を重ねたものをCC BY 2.0で配布する。元写真の撮影者はJason Rojas。[元写真](https://www.flickr.com/photos/nothingbeatsaduck/2412271569/) · [CC BY 2.0](https://creativecommons.org/licenses/by/2.0/)
