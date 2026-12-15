"""BERT-tiny の重みをブラウザ用の float16 バイナリに変換する。

必要: pip install numpy safetensors
使い方: python tools/convert_model.py <model.safetensors と vocab.txt のあるフォルダ>
入手元: https://huggingface.co/google/bert_uncased_L-2_H-128_A-2
"""
import json
import shutil
import sys
from pathlib import Path

import numpy as np
from safetensors.numpy import load_file

src = Path(sys.argv[1])
out = Path(__file__).resolve().parent.parent / "model"
out.mkdir(exist_ok=True)

manifest, chunks, offset = {}, [], 0
for name, tensor in sorted(load_file(src / "model.safetensors").items()):
    name = name.removeprefix("bert.").replace("gamma", "weight").replace("beta", "bias")
    if not name.startswith(("embeddings.", "encoder.")) or name.endswith("position_ids"):
        continue  # 事前学習用の出力層と pooler は使わない
    manifest[name] = {"shape": list(tensor.shape), "offset": offset}
    chunks.append(tensor.astype("<f2").tobytes())
    offset += tensor.size  # 要素数単位

(out / "weights.bin").write_bytes(b"".join(chunks))
(out / "weights.json").write_text(json.dumps(manifest, indent=1), encoding="utf-8")
shutil.copy(src / "vocab.txt", out / "vocab.txt")
print(f"{len(manifest)} tensors, {offset * 2 / 1e6:.1f} MB")
