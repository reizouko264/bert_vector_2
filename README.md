# BERT ベクトル観察室

英語の単語や文を BERT-tiny で 128 次元のベクトルに変換し、16×8 の画像とコサイン類似度で比べる Web ページです。計算はすべてブラウザの中で行います。サーバーも外部ライブラリも使いません。

| タブ | できること |
|---|---|
| 比べる | 2 つの単語や文を画像で並べ、類似度と、次元ごとの寄与や差を見る |
| 似た単語を探す | 入力した単語に近い単語を、約 2 万 2 千語の中から順位で見る |
| 文脈で変わる | 単語そのもののベクトルが、Transformer の各層でどう変わり、どの単語に近づくかを見る |
| 足し引きする | `king - man + woman` のような計算をして、*queen* との類似度や近い単語を見る |
| まとめて見る | 最大 12 個の単語や文を、類似度の一覧と 2 次元の地図で見る |

BERT の考え方は「BERT のしくみ」(`bert.html`)で図を使って説明しています。

## 手元で動かす

```
python -m http.server
```

ブラウザで http://localhost:8000 を開きます。`index.html` を直接開いても動きません。

## GitHub Pages で公開する

1. このフォルダの中身を GitHub のリポジトリに push します。
2. リポジトリの Settings → Pages で、Source を「Deploy from a branch」、ブランチを `main`、フォルダを `/ (root)` にします。

ビルドは不要です。

## 構成

- `js/tokenizer.js`: WordPiece トークナイザー
- `js/bert.js`: BERT の推論とベクトル演算
- `js/words.js`: 近い単語の検索
- `js/viz.js`: 画像、棒グラフ、散布図
- `js/app.js`: 画面の動き
- `model/`: 重み(float16、約 9 MB)、語彙、近い単語を探すためのベクトル(約 6 MB、「文脈で変わる」を開いたときに読み込み)
- `tools/convert_model.py`: 配布元の重みを `model/` の形式に変換するスクリプト(通常は使いません)
- `tools/build_word_vectors.py`: 近い単語を探すためのベクトルを作るスクリプト(通常は使いません)

## ライセンス

`model/` を除くコードと文書は MIT License です(全文は [LICENSE](LICENSE))。`model/` のファイルには、次に示すとおり Apache License 2.0 が適用されます。

### モデルのライセンス

`model/` のファイルは、Google が公開している [google/bert_uncased_L-2_H-128_A-2](https://huggingface.co/google/bert_uncased_L-2_H-128_A-2) をもとにしています。ライセンスは Apache License 2.0 です(全文は [model/LICENSE](model/LICENSE))。

元のファイルからの変更点:

- `weights.bin`、`weights.json`: 重みを float16 に変換し、独自の形式で保存。事前学習用の出力層と pooler は削除
- `words-layer1.bin`、`words-layer2.bin`: 各単語を 1 語だけでモデルに通したときの、各層のベクトル(int8)。新しく計算したもの
- `vocab.txt`: 変更なし
