# 第8章で耳先の再学習に使う追加写真

写真は長辺480画素に縮小した。各写真でネコの見えている範囲を枠で囲み、鼻と左右の耳先の3点を手で付けた。`annotations.json` は第5章と同じ12点順のCOCO形式だ。座標を付けていない部位は `[0, 0, 0]` としている。`split` で学習用5枚、検証用2枚を指定した。7枚はすべて別の撮影に由来する。

| ファイル | 用途・向き | 撮影者と元写真 | ライセンス |
|---|---|---|---|
| `front-grass.jpg` | 学習・正面 | Anish Anilkumar。[Domestic Cat Black Sitting.jpg](https://commons.wikimedia.org/wiki/File:Domestic_Cat_Black_Sitting.jpg) | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) |
| `front-orange.jpg` | 学習・正面 | Brian Adler。[Orange Tabby Full Body.JPG](https://commons.wikimedia.org/wiki/File:Orange_Tabby_Full_Body.JPG) | [パブリックドメイン](https://commons.wikimedia.org/wiki/File:Orange_Tabby_Full_Body.JPG#Licensing) |
| `front-silver.jpg` | 学習・正面 | The Roving Rokibul。[Domestic cat portrait.jpg](https://commons.wikimedia.org/wiki/File:Domestic_cat_portrait.jpg) | [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/) |
| `oblique-garden.jpg` | 学習・斜め | Ondřej Geršl。[Cat sitting at garden.jpg](https://commons.wikimedia.org/wiki/File:Cat_sitting_at_garden.jpg) | [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/) |
| `oblique-table.jpg` | 学習・斜め | Tanvir Rahat。[The tabby cat posing on the table, looking directly at the camera.jpg](https://commons.wikimedia.org/wiki/File:The_tabby_cat_posing_on_the_table,_looking_directly_at_the_camera.jpg) | [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/) |
| `front-indoors.jpg` | 検証・正面 | Tom Harpel。[Cat face portrait resting.jpg](https://commons.wikimedia.org/wiki/File:Cat_face_portrait_resting.jpg) | [CC BY 2.0](https://creativecommons.org/licenses/by/2.0/) |
| `oblique-stone.jpg` | 検証・斜め | Rbrajesh。[Cat sitting.jpg](https://commons.wikimedia.org/wiki/File:Cat_sitting.jpg) | [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/) |
