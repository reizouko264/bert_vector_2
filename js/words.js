// 語彙の中から、あるベクトルに近い単語を探す
import { DIM, norm } from './bert.js';

// 記号・単語の断片・特殊トークンを除く。tools/build_word_vectors.py と同じ条件にすること。
const isWord = (t) => /^([a-z]{2,}|a|i)$/.test(t);

/** 各行の長さを 1 にそろえる */
function unitRows(rows) {
  const out = new Float32Array(rows.length);
  for (let o = 0; o < rows.length; o += DIM) {
    let s = 0;
    for (let d = 0; d < DIM; d++) s += rows[o + d] ** 2;
    s = Math.sqrt(s) || 1;
    for (let d = 0; d < DIM; d++) out[o + d] = rows[o + d] / s;
  }
  return out;
}

export class WordIndex {
  constructor(tokenizer, bert) {
    this.tokens = tokenizer.tokens;
    this.ids = [];
    this.tokens.forEach((t, i) => { if (isWord(t)) this.ids.push(i); });
    // 段階ごとの比較相手: [単語そのもの, 入力, 1層後, 2層後]
    // 「入力」以降は、その単語だけを BERT に通したときのベクトル
    this.tables = [unitRows(bert.staticRows(this.ids)), unitRows(bert.inputRows(this.ids, 1))];
  }

  get ready() { return this.tables.length === 4; }

  /** 1 層後と 2 層後の比較相手を読み込む。失敗したら、次に呼んだときにやり直す。 */
  load() {
    this.loading ??= Promise.all([1, 2].map(async (layer) => {
      const url = `model/words-layer${layer}.bin`, res = await fetch(url);
      if (!res.ok) throw new Error(`${url}: HTTP ${res.status}`);
      const rows = new Int8Array(await res.arrayBuffer());
      if (rows.length !== this.ids.length * DIM) throw new Error(`${url}: サイズが一致しません`);
      return unitRows(rows);
    })).then((tables) => { this.tables.push(...tables); }).catch((e) => { this.loading = null; throw e; });
    return this.loading;
  }

  /**
   * 近い単語を上から count 個返す。
   * @param also 圏外でも順位を調べて last に入れる単語の ID
   */
  nearest(vec, stage, count, { exclude, also } = {}) {
    const table = this.tables[stage], length = norm(vec) || 1, top = [];
    const sims = new Float32Array(this.ids.length);
    for (let i = 0; i < sims.length; i++) {
      let s = 0;
      for (let d = 0, o = i * DIM; d < DIM; d++) s += vec[d] * table[o + d];
      sims[i] = s / length;
      if ((top.length === count && sims[i] <= top[count - 1].sim) || exclude?.has(this.ids[i])) continue;
      let at = top.length;
      while (at > 0 && top[at - 1].sim < sims[i]) at--;
      top.splice(at, 0, { id: this.ids[i], word: this.tokens[this.ids[i]], sim: sims[i] });
      if (top.length > count) top.pop();
    }
    top.forEach((t, i) => { t.rank = i + 1; });
    const k = this.ids.indexOf(also);
    if (k >= 0 && !exclude?.has(also) && !top.some((t) => t.id === also)) {
      let rank = 1;
      sims.forEach((s, i) => { if (s > sims[k] && !exclude?.has(this.ids[i])) rank++; });
      top.push({ id: also, word: this.tokens[also], sim: sims[k], rank });
    }
    return top;
  }
}
