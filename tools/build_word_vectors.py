"""各単語を 1 語だけで BERT-tiny に通したベクトルを、層ごとに int8 で保存する。

文脈を通ったベクトルに近い単語を探すとき、同じ層のベクトル同士で比べるために使う。

必要: pip install numpy torch transformers
使い方: python tools/build_word_vectors.py <配布元のモデル一式のあるフォルダ>
"""
import re
import sys
from pathlib import Path

import numpy as np
import torch
from transformers import BertModel

src = Path(sys.argv[1])
out = Path(__file__).resolve().parent.parent / "model"
vocab = (src / "vocab.txt").read_text(encoding="utf-8").rstrip("\n").split("\n")

# 対象の単語と順番は js/words.js の isWord と同じにする
words = [i for i, t in enumerate(vocab) if re.fullmatch(r"[a-z]{2,}|a|i", t)]
cls, sep = vocab.index("[CLS]"), vocab.index("[SEP]")

model = BertModel.from_pretrained(src).eval()
with torch.no_grad():
    hidden = model(
        input_ids=torch.tensor([[cls, w, sep] for w in words]), output_hidden_states=True
    ).hidden_states

for layer in (1, 2):
    v = hidden[layer][:, 1].numpy()
    # 使うのは向きだけなので、単語ごとに最大値が 127 になるようにそろえる
    q = np.round(v / np.abs(v).max(axis=1, keepdims=True) * 127).astype(np.int8)
    (out / f"words-layer{layer}.bin").write_bytes(q.tobytes())
    unit = lambda x: x / np.linalg.norm(x, axis=1, keepdims=True)
    print(f"layer {layer}: {q.shape}, 元との類似度の最小値 {(unit(v) * unit(q.astype(np.float32))).sum(1).min():.5f}")
