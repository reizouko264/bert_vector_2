// BERT-tiny (2 層・128 次元・2 ヘッド) の推論。外部ライブラリは使わない。

export const DIM = 128;
const HEADS = 2, HEAD_DIM = DIM / HEADS, FF = 512, LAYERS = 2, EPS = 1e-12;

/** float16 → float32 */
function decodeF16(buffer) {
  const src = new Uint16Array(buffer), out = new Float32Array(src.length);
  for (let i = 0; i < src.length; i++) {
    const h = src[i], sign = h & 0x8000 ? -1 : 1, exp = (h >> 10) & 31, frac = h & 1023;
    out[i] = sign * (exp ? 2 ** (exp - 15) * (1 + frac / 1024) : 2 ** -14 * (frac / 1024));
  }
  return out;
}

function gelu(x) {
  // Abramowitz & Stegun 7.1.26 による erf の近似 (誤差 1.5e-7 以下)
  const z = Math.abs(x) / Math.SQRT2, t = 1 / (1 + 0.3275911 * z);
  const erf = 1 - ((((1.061405429 * t - 1.453152027) * t + 1.421413741) * t - 0.284496736) * t
    + 0.254829592) * t * Math.exp(-z * z);
  return 0.5 * x * (1 + (x < 0 ? -erf : erf));
}

function linear(x, n, inDim, outDim, w, b) {
  const y = new Float32Array(n * outDim);
  for (let r = 0; r < n; r++) {
    for (let o = 0; o < outDim; o++) {
      let s = b[o];
      for (let i = 0, wi = o * inDim, xi = r * inDim; i < inDim; i++) s += w[wi++] * x[xi++];
      y[r * outDim + o] = s;
    }
  }
  return y;
}

function addNorm(x, residual, n, w, b) {
  const y = new Float32Array(n * DIM);
  for (let r = 0; r < n; r++) {
    const o = r * DIM;
    let mean = 0, variance = 0;
    for (let i = 0; i < DIM; i++) { y[o + i] = x[o + i] + (residual ? residual[o + i] : 0); mean += y[o + i]; }
    mean /= DIM;
    for (let i = 0; i < DIM; i++) variance += (y[o + i] - mean) ** 2;
    const sd = Math.sqrt(variance / DIM + EPS);
    for (let i = 0; i < DIM; i++) y[o + i] = ((y[o + i] - mean) / sd) * w[i] + b[i];
  }
  return y;
}

export class Bert {
  constructor(manifest, buffer) {
    const all = decodeF16(buffer);
    this.w = {};
    for (const [name, { shape, offset }] of Object.entries(manifest)) {
      this.w[name] = all.subarray(offset, offset + shape.reduce((a, b) => a * b, 1));
    }
    this.table = this.w['embeddings.word_embeddings.weight'];
  }

  /**
   * layers: [単語埋め込み, 入力, 1層後, 2層後]。それぞれ トークン数 × 128
   * attention: [層][ヘッド]。それぞれ トークン数 × トークン数 で、a 行 b 列は a が b に注目した割合
   * @returns {{ layers: Float32Array[], attention: Float32Array[][] }}
   */
  forward(ids) {
    const n = ids.length, W = this.w;
    const pos = W['embeddings.position_embeddings.weight'], type = W['embeddings.token_type_embeddings.weight'];
    const raw = new Float32Array(n * DIM), sum = new Float32Array(n * DIM);
    for (let r = 0; r < n; r++) {
      for (let i = 0; i < DIM; i++) {
        const k = r * DIM + i;
        raw[k] = this.table[ids[r] * DIM + i];
        sum[k] = raw[k] + pos[k] + type[i];
      }
    }
    let x = addNorm(sum, null, n, W['embeddings.LayerNorm.weight'], W['embeddings.LayerNorm.bias']);
    const layers = [raw, x], attention = [];
    for (let l = 0; l < LAYERS; l++) {
      const heads = Array.from({ length: HEADS }, () => new Float32Array(n * n));
      layers.push(x = this.layer(x, n, `encoder.layer.${l}.`, heads));
      attention.push(heads);
    }
    return { layers, attention };
  }

  /** heads には、注目した割合を書き込む */
  layer(x, n, p, heads) {
    const W = this.w;
    const dense = (v, name, i, o) => linear(v, n, i, o, W[`${p + name}.weight`], W[`${p + name}.bias`]);
    const norm = (v, res, name) => addNorm(v, res, n, W[`${p + name}.weight`], W[`${p + name}.bias`]);
    const q = dense(x, 'attention.self.query', DIM, DIM);
    const k = dense(x, 'attention.self.key', DIM, DIM);
    const v = dense(x, 'attention.self.value', DIM, DIM);
    const ctx = new Float32Array(n * DIM), score = new Float64Array(n);
    for (let h = 0; h < HEADS; h++) {
      const ho = h * HEAD_DIM;
      for (let a = 0; a < n; a++) {
        let max = -Infinity, total = 0;
        for (let b = 0; b < n; b++) {
          let s = 0;
          for (let i = 0; i < HEAD_DIM; i++) s += q[a * DIM + ho + i] * k[b * DIM + ho + i];
          score[b] = s / Math.sqrt(HEAD_DIM);
          if (score[b] > max) max = score[b];
        }
        for (let b = 0; b < n; b++) total += score[b] = Math.exp(score[b] - max);
        for (let b = 0; b < n; b++) {
          const s = heads[h][a * n + b] = score[b] / total;
          for (let i = 0; i < HEAD_DIM; i++) ctx[a * DIM + ho + i] += s * v[b * DIM + ho + i];
        }
      }
    }
    const att = norm(dense(ctx, 'attention.output.dense', DIM, DIM), x, 'attention.output.LayerNorm');
    const ff = dense(att, 'intermediate.dense', DIM, FF).map(gelu);
    return norm(dense(ff, 'output.dense', FF, DIM), att, 'output.LayerNorm');
  }

  /** 各単語の、単語そのもののベクトル */
  staticRows(ids) {
    const out = new Float32Array(ids.length * DIM);
    ids.forEach((id, r) => out.set(this.table.subarray(id * DIM, (id + 1) * DIM), r * DIM));
    return out;
  }

  /** 各単語が文の position 番目にあるときの、入力の段階のベクトル */
  inputRows(ids, position) {
    const W = this.w, x = this.staticRows(ids);
    const pos = W['embeddings.position_embeddings.weight'], type = W['embeddings.token_type_embeddings.weight'];
    for (let k = 0; k < x.length; k++) x[k] += pos[position * DIM + (k % DIM)] + type[k % DIM];
    return addNorm(x, null, ids.length, W['embeddings.LayerNorm.weight'], W['embeddings.LayerNorm.bias']);
  }
}

// ---- ベクトル演算 ----
export function dot(a, b) { let s = 0; for (let i = 0; i < a.length; i++) s += a[i] * b[i]; return s; }
export const norm = (a) => Math.sqrt(dot(a, a));
export const unit = (a) => { const n = norm(a) || 1; return a.map((x) => x / n); };
export const cosine = (a, b) => dot(a, b) / (norm(a) * norm(b) || 1);

/** matrix の start 行から end 行 (含まない) までの平均 */
export function meanRows(matrix, start, end) {
  const out = new Float32Array(DIM);
  for (let r = start; r < end; r++) for (let i = 0; i < DIM; i++) out[i] += matrix[r * DIM + i] / (end - start);
  return out;
}

/** 主成分分析で 2 次元にする。点の数が少ないので、グラム行列をヤコビ法で対角化する。 */
export function pca2(vectors) {
  const n = vectors.length, mean = new Float64Array(DIM);
  for (const v of vectors) for (let i = 0; i < DIM; i++) mean[i] += v[i] / n;
  const X = vectors.map((v) => Float64Array.from(v, (x, i) => x - mean[i]));
  const A = X.map((a) => X.map((b) => dot(a, b)));
  const V = X.map((_, i) => X.map((_, j) => +(i === j)));
  for (let sweep = 0; sweep < 60; sweep++) {
    let off = 0;
    for (let p = 0; p < n; p++) for (let q = p + 1; q < n; q++) {
      off += A[p][q] ** 2;
      if (Math.abs(A[p][q]) < 1e-14) continue;
      const th = (A[q][q] - A[p][p]) / (2 * A[p][q]);
      const t = (th < 0 ? -1 : 1) / (Math.abs(th) + Math.sqrt(th * th + 1));
      const c = 1 / Math.sqrt(t * t + 1), s = t * c;
      for (let k = 0; k < n; k++) { const a = A[k][p], b = A[k][q]; A[k][p] = c * a - s * b; A[k][q] = s * a + c * b; }
      for (let k = 0; k < n; k++) { const a = A[p][k], b = A[q][k]; A[p][k] = c * a - s * b; A[q][k] = s * a + c * b; }
      for (let k = 0; k < n; k++) { const a = V[k][p], b = V[k][q]; V[k][p] = c * a - s * b; V[k][q] = s * a + c * b; }
    }
    if (off < 1e-18) break;
  }
  const eig = A.map((r, i) => Math.max(0, r[i]));
  const order = eig.map((_, i) => i).sort((a, b) => eig[b] - eig[a]);
  const total = eig.reduce((a, b) => a + b, 0) || 1;
  const at = (i, k) => (order[k] === undefined ? 0 : V[i][order[k]] * Math.sqrt(eig[order[k]]));
  return { points: X.map((_, i) => [at(i, 0), at(i, 1)]), explained: [0, 1].map((k) => (eig[order[k]] || 0) / total) };
}
