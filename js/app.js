import { Tokenizer } from './tokenizer.js';
import { Bert, DIM, cosine, dot, meanRows, norm, pca2, unit } from './bert.js';
import { WordIndex } from './words.js';
import {
  CONTRIB_LIMIT, HoverGroup, bars, emptyPrint, fingerprint, fmt, h, hideTip, onThemeChange, scaled, scatter, sequential, showTip, signed,
} from './viz.js';

const $ = (id) => document.getElementById(id);
const STAGES = ['単語そのもの', '入力', '1 層後', '2 層後'];
const statuses = [...document.querySelectorAll('.status')];
let tokenizer, bert, words;

// ---- モデル ----
async function fetchOk(url) {
  const res = await fetch(url);
  if (!res.ok) throw new Error(`${url}: HTTP ${res.status}`);
  return res;
}

async function fetchBytes(url, onProgress) {
  const reader = (await fetchOk(url)).body.getReader(), chunks = [];
  let size = 0;
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    chunks.push(value);
    onProgress(size += value.length);
  }
  return new Blob(chunks).arrayBuffer();
}

async function load() {
  const manifest = await (await fetchOk('model/weights.json')).json();
  const total = 2 * Object.values(manifest).reduce((s, t) => s + t.shape.reduce((a, b) => a * b, 1), 0);
  const progress = statuses.map((el) => {
    const bar = h('progress', { max: total, value: 0, 'aria-label': '読み込みの進み具合' });
    el.replaceChildren(`モデルを読み込んでいます(約 ${Math.round(total / 1e6)} MB)`, bar);
    return bar;
  });
  const [vocab, weights] = await Promise.all([
    fetchOk('model/vocab.txt').then((r) => r.text()),
    fetchBytes('model/weights.bin', (n) => { for (const bar of progress) bar.value = n; }),
  ]);
  if (weights.byteLength !== total) throw new Error('モデルのファイルサイズが一致しません');
  tokenizer = new Tokenizer(vocab);
  bert = new Bert(manifest, weights);
  words = new WordIndex(tokenizer, bert);
}

const cache = new Map();
/** 文をトークンに分け、4 段階のベクトルを求める。空なら null */
function analyze(text) {
  const key = text.trim();
  if (!key) return null;
  if (!cache.has(key)) {
    if (cache.size > 100) cache.clear();
    const enc = tokenizer.encode(key);
    cache.set(key, enc.words.length ? { text: key, ...enc, ...bert.forward(enc.ids) } : null);
  }
  return cache.get(key);
}
/** [CLS] と [SEP] を除く全トークンの平均 */
const pooled = (r, stage) => meanRows(r.layers[stage], 1, r.ids.length - 1);
const wordVec = (r, word, stage) => meanRows(r.layers[stage], word.start, word.end);

function warnings(r) {
  const out = [];
  if (r?.ids.includes(tokenizer.UNK)) out.push(h('div', { class: 'warn' }, 'モデルが知らない文字は [UNK] として扱います。英語で入力してください。'));
  if (r?.truncated) out.push(h('div', { class: 'warn' }, '長いため、先頭から 126 トークンまでを使っています。'));
  return out;
}
const showTokens = (el, r) => el.replaceChildren(
  ...(r ? r.ids.slice(1, -1).map((id) => h('span', { class: 'token' }, tokenizer.tokens[id])) : []), ...warnings(r));

// ---- 共通部品 ----
function segmented(fieldset, name, options, value, onChange) {
  const outputs = options.map(() => h('b'));
  fieldset.append(h('div', { class: 'seg' }, options.map(([v, label], i) => h('label', {},
    h('input', { type: 'radio', name, value: v, checked: v === value, onchange: () => onChange(v) }), label, outputs[i]))));
  return outputs;
}
const figure = (caption, print) => h('figure', {}, h('figcaption', { class: 'num', title: caption }, caption), print);
const op = (s) => h('div', { class: 'op' }, s);
const score = (value, text) => h('div', { class: 'score' }, h('span', { class: 'big' }, value), h('span', {}, text));
const note = (text) => h('p', { class: 'note' }, text);

/** 近い単語の順位表。mark は { 単語の ID: [行の種類, 説明] } */
const rankTable = (list, mark = {}, { onPick, group } = {}) => h('table', { class: 'rank' }, h('tbody', {}, list.map(({ id, word, sim, rank }) => {
  const [kind, text] = mark[id] ?? ['', ''], v = group && bert.staticRows([id]);
  return h('tr', { class: kind },
    h('td', { class: 'num' }, rank),
    group && h('td', {}, fingerprint({ shown: scaled(v), read: v, label: word, group, inTip: false })),
    h('th', { scope: 'row', class: 'num' }, onPick ? h('button', { type: 'button', class: 'link', onclick: () => onPick(word) }, word) : word),
    h('td', { class: 'num' }, fmt(sim)), h('td', { class: 'bar' }, h('i', { style: `width:${Math.max(0, sim) * 100}%` })),
    h('td', {}, text));
})));

// ---- 比べる ----
const cmp = { stage: 0, mode: 'contrib' };
let cmpScores;
function renderCompare() {
  const a = analyze($('cmp-a').value), b = analyze($('cmp-b').value);
  showTokens($('cmp-a-tokens'), a);
  showTokens($('cmp-b-tokens'), b);
  const both = a && b;
  cmpScores.forEach((el, s) => { el.textContent = both ? fmt(cosine(pooled(a, s), pooled(b, s)), 2) : '–'; });
  $('cmp-detail').hidden = !both;
  if (!both) {
    $('cmp-out').replaceChildren(note('A と B の両方に英語を入力すると、結果が出ます。'));
    return;
  }
  const va = pooled(a, cmp.stage), vb = pooled(b, cmp.stage), sa = scaled(va), sb = scaled(vb);
  const ua = unit(va), ub = unit(vb), contrib = ua.map((x, i) => x * ub[i]), diff = sa.map((x, i) => x - sb[i]);
  const group = new HoverGroup(), isContrib = cmp.mode === 'contrib';
  const right = isContrib
    ? fingerprint({ shown: contrib, limit: CONTRIB_LIMIT, label: '寄与', digits: 4, group, alt: '次元ごとの寄与' })
    : fingerprint({ shown: diff, label: '差(長さをそろえた値)', digits: 2, group, alt: '次元ごとの差' });
  $('cmp-out').replaceChildren(
    h('div', { class: 'equation three' },
      figure(a.text, fingerprint({ shown: sa, read: va, label: a.text, group })), op(isContrib ? '×' : '−'),
      figure(b.text, fingerprint({ shown: sb, read: vb, label: b.text, group })), op('='),
      figure(isContrib ? '類似度への寄与' : '差', right)),
    score(fmt(cosine(va, vb)), 'コサイン類似度'),
    note(isContrib
      ? '右の画像は、長さを 1 にそろえた A と B を次元ごとに掛けたものです。128 マスを全部足すと、コサイン類似度になります。赤は似せる方向、青は離す方向に働いた次元です。'
      : '右の画像は、長さをそろえた A から B を引いたものです。灰色に近い次元ほど値が似ています。'));
  const rows = Array.from(va, (x, i) => h('tr', {}, [i + 1, signed(x, 4), signed(vb[i], 4), signed(contrib[i], 4)].map((t) => h('td', {}, t))));
  $('cmp-detail').lastElementChild.replaceChildren(
    note('棒グラフは長さをそろえた値、表の A と B は元の値です。'),
    h('div', { class: 'num' }, 'A'), bars(sa, group), h('div', { class: 'num' }, 'B'), bars(sb, group),
    h('div', { class: 'scroll values', tabindex: 0, role: 'region', 'aria-label': '128 次元の数値' }, h('table', {},
      h('thead', {}, h('tr', {}, ['次元', 'A', 'B', '寄与'].map((t) => h('th', { scope: 'col' }, t)))), h('tbody', {}, rows))));
}

// ---- 似た単語を探す ----
function renderSearch() {
  const r = analyze($('sea-text').value);
  showTokens($('sea-tokens'), r);
  if (!r) { $('sea-out').replaceChildren(note('英語の単語を入力すると、結果が出ます。')); return; }
  const v = pooled(r, 0), group = new HoverGroup(), used = new Set(r.ids.slice(1, -1));
  const list = words.nearest(v, 0, 20, { exclude: used });
  const query = figure(r.text, fingerprint({ shown: scaled(v), read: v, label: r.text, group }));
  const onPick = (word) => { $('sea-text').value = word; renderSearch(); $('sea-text').focus(); };
  $('sea-out').replaceChildren(h('div', { class: 'search-result' },
    h('div', {}, query, note('文脈の影響を受けていない「単語そのもののベクトル」で比べています。意味が似た語だけでなく、反対語や、同じ場面で使われる語も上位に来ます。')),
    h('div', {}, h('h3', {}, `${r.text} に近い単語`), rankTable(list, {}, { onPick, group }))));
}

// ---- 文脈で変わる ----
let wordsError = '';
/** 「文脈で変わる」が近づいたときに、順位を出すためのデータを読み込む */
async function loadContextWords() {
  try { await words.load(); } catch (e) { console.error(e); wordsError = '近い単語のデータを読み込めませんでした。ページを再読み込みしてください。'; }
  renderContext();
}
function miniRank(v, stage, selfIds) {
  if (!words.ready && stage > 1) return h('p', { class: 'note mini-wait' }, wordsError || '近い単語を読み込んでいます…');
  return h('ol', { class: 'mini' }, words.nearest(v, stage, 8, { exclude: selfIds })
    .map(({ word, sim }) => h('li', {}, h('span', {}, word), h('b', {}, fmt(sim, 2)))));
}

const ctx = { a: { text: '', index: -1 }, b: { text: '', index: -1 } };
/** 調べる単語を決める。入力が変わっても、なるべく同じ単語を選び続ける。 */
function pick(side, r, fallback) {
  if (!r) return null;
  const s = ctx[side], find = (t) => r.words.findIndex((w) => w.text === t);
  let i = r.words[s.index]?.text === s.text ? s.index : find(s.text);
  if (i < 0 && fallback) i = find(fallback);
  if (i < 0) i = r.words.reduce((best, w, j) => (w.text.length > r.words[best].text.length ? j : best), 0);
  return r.words[i];
}
function wordButtons(side, r, chosen) {
  const box = $(`ctx-${side}-tokens`);
  box.replaceChildren(...(r ? r.words.map((w, i) => h('button', {
    type: 'button', class: 'token', 'aria-pressed': String(w === chosen),
    onclick: () => {
      ctx[side] = { text: w.text, index: i };
      renderContext();
      box.children[i].focus();
    },
  }, w.text)) : []), ...warnings(r));
}
/** 単語 w が、文の中のどの単語にどれだけ注目したかの表 */
function attentionTable(r, w, name) {
  const n = r.ids.length;
  const cols = [{ text: '[CLS]', start: 0, end: 1, mark: true }, ...r.words, { text: '[SEP]', start: n - 1, end: n, mark: true }];
  const kind = (c) => (c === w ? 'self' : c.mark ? 'mark' : '');
  // 複数のトークンに分かれる単語は、注目する側を平均し、される側を合計する
  const share = (att, c) => {
    let s = 0;
    for (let a = w.start; a < w.end; a++) for (let b = c.start; b < c.end; b++) s += att[a * n + b];
    return s / (w.end - w.start);
  };
  return h('div', { class: 'scroll', tabindex: 0, role: 'region', 'aria-label': `${name} の ${w.text} が注目した割合` }, h('table', { class: 'matrix attention' },
    h('thead', {}, h('tr', {}, h('td'), cols.map((c) => h('th', { scope: 'col', class: kind(c) }, c.text)))),
    h('tbody', {}, r.attention.flatMap((heads, l) => heads.map((att, k) => h('tr', {},
      h('th', { scope: 'row' }, `${l + 1} 層目・${k + 1} 組目`),
      cols.map((c) => {
        const p = share(att, c), { bg, ink } = sequential(p * 1.5); // 小さい割合の差も見えるように、少し濃くする
        return h('td', { class: kind(c), style: c.mark ? '' : `background:${bg};color:${ink}` }, `${Math.round(p * 100)}%`);
      })))))));
}
function renderContext() {
  const ra = analyze($('ctx-a').value), rb = analyze($('ctx-b').value);
  const wa = pick('a', ra), wb = pick('b', rb, wa?.text);
  wordButtons('a', ra, wa);
  wordButtons('b', rb, wb);
  if (!ra && !rb) {
    $('ctx-out').replaceChildren(note('英語の文を入力すると、結果が出ます。'));
    return;
  }
  const grid = h('div', { class: 'stages' }, STAGES.map((s) => h('div', { class: 'head' }, s)));
  const groups = STAGES.map(() => new HoverGroup());
  for (const [r, w, name] of [[ra, wa, '文 1'], [rb, wb, '文 2']]) {
    if (!r) continue;
    const base = wordVec(r, w, 0), selfIds = new Set(r.ids.slice(w.start, w.end));
    grid.append(h('div', { class: 'row-title' }, `${name} の `, h('b', { class: 'num' }, w.text)));
    STAGES.forEach((stage, s) => {
      const v = wordVec(r, w, s);
      grid.append(h('div', {}, h('div', { class: 'sub stage-name' }, stage),
        fingerprint({ shown: scaled(v), read: v, label: `${name} の ${w.text}`, group: groups[s], alt: `${name} の ${w.text}、${stage}` }),
        h('div', { class: 'sub' }, s ? ['単語そのものとの類似度 ', h('b', {}, fmt(cosine(base, v), 2))] : 'ここが出発点'),
        h('div', { class: 'mini-title' }, '近い単語'), miniRank(v, s, selfIds)));
    });
  }
  if (ra && rb) {
    const label = wa.text === wb.text ? `2 つの ${wa.text} の類似度` : `${wa.text} と ${wb.text} の類似度`;
    grid.append(h('div', { class: 'row-title' }, label));
    STAGES.forEach((stage, s) => grid.append(h('div', { class: 'between' }, h('div', { class: 'sub stage-name' }, stage),
      h('b', {}, fmt(cosine(wordVec(ra, wa, s), wordVec(rb, wb, s)))))));
  }
  const foot = note('「入力」の段階では、まだ周りの単語を見ていません。同じ単語なら、ここで出る違いは文の中の位置によるものです。周りの単語が影響するのは 1 層後からです。');
  foot.style.marginTop = '20px';
  $('ctx-out').replaceChildren(grid, foot,
    note('「近い単語」は、各単語を 1 語だけで BERT に通し、同じ段階のベクトル同士で比べた順位です(単語そのものの段階は、元のベクトル同士)。調べている単語自身は除いています。'),
    h('h3', {}, 'どの単語に注目したか(Attention)'),
    note('調べている単語が、文の中のどの単語からどれだけ情報を集めたかの割合です。BERT-tiny が実際に計算した値で、各層に 2 組あります。'),
    ...[[ra, wa, '文 1'], [rb, wb, '文 2']].filter(([r]) => r).flatMap(([r, w, name]) => [
      h('div', { class: 'attention-title' }, `${name} の `, h('b', { class: 'num' }, w.text)), attentionTable(r, w, name)]),
    h('ul', { class: 'note attention-notes' },
      h('li', {}, '例の文では、1 層目の 1 組目は自分自身、2 組目は文全体、2 層目の 1 組目は前の単語、2 組目は後ろの単語に注目する傾向があります。'),
      h('li', {}, '[CLS] と [SEP] は、文の始まりと終わりに自動で付く記号です。ここに注目が集まることもよくあります。')));
}

// ---- 足し引きする ----
function parseExpr(text) {
  const terms = [];
  let sign = 1, pending = false;
  for (const raw of text.split(/([+\-−–＋－])/)) {
    const p = raw.trim();
    if (!p) continue;
    if (/^[+\-−–＋－]$/.test(p)) {
      if (pending) return { error: '演算子が続いています。' };
      sign = /[+＋]/.test(p) ? 1 : -1;
      pending = true;
    } else {
      const r = analyze(p);
      if (!r) return { error: `「${p}」を読み取れません。` };
      terms.push({ sign, r, vec: pooled(r, 0) });
      pending = false;
    }
  }
  if (pending) return { error: '式が途中で終わっています。' };
  if (!terms.length) return { error: '式を入力すると、結果が出ます。' };
  if (terms.length > 8) return { error: '式に使えるのは 8 項までです。' };
  return { terms };
}
let showUsed = true;
function renderArith() {
  const { terms, error } = parseExpr($('ari-expr').value), target = analyze($('ari-target').value);
  if (error) { $('ari-out').replaceChildren(note(error)); return; }
  const result = new Float32Array(DIM);
  for (const t of terms) for (let i = 0; i < DIM; i++) result[i] += t.sign * t.vec[i];
  if (norm(result) < 1e-6) { $('ari-out').replaceChildren(note('結果が 0 になったため、類似度を計算できません。')); return; }

  const group = new HoverGroup();
  // 記号と画像を組にして、途中で折り返しても離れないようにする
  const term = (sign, fig) => h('div', { class: 'term' }, sign && op(sign), fig);
  const left = h('div', { class: 'equation flow' }, terms.map((t, i) => term(
    t.sign < 0 ? '−' : i > 0 && '+',
    figure(t.r.text, fingerprint({ shown: scaled(t.vec), read: t.vec, label: t.r.text, group })))));
  const tv = target && pooled(target, 0);
  const right = h('div', { class: 'equation flow large' },
    term('=', figure('計算結果', fingerprint({ shown: scaled(result), read: result, label: '計算結果', group }))),
    term('≈', figure(target?.text ?? '比べる単語', target ? fingerprint({ shown: scaled(tv), read: tv, label: target.text, group }) : emptyPrint())));
  const out = [...terms.map((t) => t.r), target].flatMap(warnings).slice(0, 1);
  out.push(left, right);
  if (target) {
    const c = cosine(result, tv), first = terms.find((t) => t.sign > 0);
    out.push(score(fmt(c), `計算結果と ${target.text} のコサイン類似度`));
    if (first && terms.length > 1) {
      const before = cosine(first.vec, tv), d = c - before;
      out.push(h('p', {}, `計算する前の ${first.r.text} と ${target.text} は ${fmt(before)} です。計算によって ${fmt(Math.abs(d))} ${d >= 0 ? '上がりました' : '下がりました'}。`));
    }
  }

  const used = new Set(terms.flatMap((t) => t.r.ids.slice(1, -1)));
  const targetId = target?.ids.length === 3 ? target.ids[1] : -1;
  const mark = { [targetId]: ['target', '比べる単語'] };
  for (const id of used) mark[id] = ['used', '式の単語'];
  const list = words.nearest(result, 0, 10, { exclude: showUsed ? null : used, also: targetId });
  const toggle = h('input', {
    type: 'checkbox', id: 'ari-used', checked: showUsed,
    onchange: (e) => { showUsed = e.target.checked; renderArith(); $('ari-used').focus(); },
  });
  out.push(h('h3', {}, '計算結果に近い単語'),
    note('計算結果は元の単語の近くに残りやすいため、式に使った単語が上位に来ることがよくあります。'),
    h('label', { style: 'font-weight:400' }, toggle, ' 式に使った単語も表示する'),
    rankTable(list, mark));
  $('ari-out').replaceChildren(...out);
}

// ---- まとめて見る ----
const MAX_ITEMS = 12;
let mapStage = 0;
function renderMap() {
  const lines = $('map-text').value.split('\n').map((s) => s.trim()).filter(Boolean);
  const items = lines.slice(0, MAX_ITEMS).map(analyze).filter(Boolean);
  if (items.length < 2) { $('map-out').replaceChildren(note('2 行以上入力すると、結果が出ます。')); return; }
  const vecs = items.map((r) => pooled(r, mapStage)), units = vecs.map(unit), group = new HoverGroup();
  const body = items.map((r, i) => h('tr', {},
    h('td', { class: 'idx' }, i + 1),
    h('td', {}, fingerprint({ shown: scaled(vecs[i]), read: vecs[i], label: r.text, group })),
    h('th', { scope: 'row' }, h('div', { class: 'name', title: r.text }, r.text)),
    items.map((q, j) => {
      const c = dot(units[i], units[j]), { bg, ink } = sequential(c);
      return h('td', {
        style: `background:${bg};color:${ink}`,
        onpointermove: (e) => showTip(e, h('div', { class: 'tip-title' }, `${r.text} / ${q.text}`), h('div', {}, '類似度', h('b', {}, fmt(c)))),
        onpointerleave: hideTip,
      }, fmt(c, 2));
    })));
  const out = items.flatMap(warnings).slice(0, 1);
  if (lines.length > MAX_ITEMS) out.push(note(`${MAX_ITEMS} 行を超えた分は省いています。`));
  out.push(h('h3', {}, 'コサイン類似度の一覧'),
    note('青が鮮やかなほど似ています。列の番号は、行の番号と同じ単語または文を指します。'),
    h('div', { class: 'scroll', tabindex: 0, role: 'region', 'aria-label': 'コサイン類似度の一覧' }, h('table', { class: 'matrix' },
      h('thead', {}, h('tr', {}, h('td', { class: 'idx' }), h('td'), h('td'), items.map((_, i) => h('th', { scope: 'col' }, i + 1)))),
      h('tbody', {}, body))));
  if (items.length > 2) {
    const { root, kept } = scatter(pca2(units), items.map((r) => r.text));
    out.push(h('h3', {}, '2 次元の地図'),
      note(`主成分分析で 128 次元を 2 次元に縮めています。残っているのは元のばらつきの ${Math.round(kept * 100)}% なので、正確な近さは上の一覧で確かめてください。`), root);
  }
  $('map-out').replaceChildren(...out);
}

// ---- 入力例 ----
const EXAMPLES = {
  compare: { fields: ['cmp-a', 'cmp-b'], render: renderCompare, items: [
    ['king / queen', 'king', 'queen'],
    ['cat / economy', 'cat', 'economy'],
    ['似た意味の文', 'The cat is sleeping on the sofa.', 'A kitten is napping on the couch.'],
    ['違う話題の文', 'The cat is sleeping on the sofa.', 'The stock market fell sharply today.'],
  ] },
  search: { fields: ['sea-text'], render: renderSearch, items: [
    'beautiful', 'apple', 'doctor', 'tokyo', 'run', 'january',
  ].map((w) => [w, w]) },
  context: { fields: ['ctx-a', 'ctx-b'], render: renderContext, items: [
    ['apple(果物 / 会社)', 'I ate an apple and a banana.', 'The apple computer was released by the company.', 'apple'],
    ['bank(川岸 / 銀行)', 'He sat on the river bank and watched the water.', 'She deposited money in her bank account.', 'bank'],
    ['bat(コウモリ / バット)', 'A bat flew out of the dark cave.', 'He hit the ball with a baseball bat.', 'bat'],
    ['bank(単語だけ / 文の中)', 'bank', 'She deposited money in her bank account.', 'bank'],
  ] },
  arith: { fields: ['ari-expr', 'ari-target'], render: renderArith, items: [
    ['king − man + woman ≈ queen', 'king - man + woman', 'queen'],
    ['paris − france + japan ≈ tokyo', 'paris - france + japan', 'tokyo'],
    ['bigger − big + small ≈ smaller', 'bigger - big + small', 'smaller'],
    ['walking − walk + swim ≈ swimming', 'walking - walk + swim', 'swimming'],
  ] },
  map: { fields: ['map-text'], render: renderMap, items: [
    ['単語 10 個', 'king\nqueen\nman\nwoman\ncat\ndog\nparis\ntokyo\nlondon\napple'],
    ['文 6 個', 'The cat is sleeping on the sofa.\nA kitten is napping on the couch.\nThe stock market fell sharply today.\nShares dropped on Wall Street.\nI love eating pizza.\nPasta is my favorite food.'],
  ] },
};
function setupExamples() {
  for (const [name, ex] of Object.entries(EXAMPLES)) {
    let timer;
    const apply = ([, ...values]) => {
      clearTimeout(timer);
      ex.fields.forEach((f, i) => { $(f).value = values[i]; });
      if (name === 'context') ctx.a = ctx.b = { text: values[2], index: -1 };
      ex.render();
    };
    document.querySelector(`[data-for="${name}"]`).append(h('span', {}, '例'),
      ...ex.items.map((item) => h('button', { type: 'button', onclick: () => apply(item) }, item[0])));
    for (const f of ex.fields) $(f).addEventListener('input', () => { clearTimeout(timer); timer = setTimeout(ex.render, 120); });
    apply(ex.items[0]);
  }
}

// ---- 開始 ----
// 読み込み中に読者が動かしたら、読み込み後に位置を合わせ直さない
let moved = false;
for (const type of ['wheel', 'touchmove', 'keydown', 'pointerdown']) addEventListener(type, () => { moved = true; }, { passive: true });
addEventListener('hashchange', () => { moved = false; }); // 目次を押したときは合わせ直す
try {
  await load();
  const stages = STAGES.map((s, i) => [i, s]);
  cmpScores = segmented($('cmp-stage'), 'cmp-stage', stages, 0, (v) => { cmp.stage = v; renderCompare(); });
  segmented($('cmp-mode'), 'cmp-mode', [['contrib', '寄与'], ['diff', '差']], 'contrib', (v) => { cmp.mode = v; renderCompare(); });
  segmented($('map-stage'), 'map-stage', stages, 0, (v) => { mapStage = v; renderMap(); });
  setupExamples();
  onThemeChange(() => Object.values(EXAMPLES).forEach((ex) => ex.render()));
  for (const el of statuses) el.hidden = true;
  for (const el of document.querySelectorAll('.tool')) el.hidden = false;
  // #arith などを指定して開いたときは、表示が増えてずれた位置を戻す
  if (!moved && location.hash) $(location.hash.slice(1))?.scrollIntoView();
  new IntersectionObserver((entries, observer) => {
    if (!entries.some((e) => e.isIntersecting)) return;
    observer.disconnect();
    loadContextWords();
  }, { rootMargin: '800px' }).observe($('context'));
} catch (e) {
  console.error(e);
  for (const el of statuses) el.textContent = `読み込みに失敗しました。ページを再読み込みしてください。(${e.message})`;
}
