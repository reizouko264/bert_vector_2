import { DIM, norm } from './bert.js';

export const COLS = 16, ROWS = 8;
const RMS = Math.sqrt(DIM);
export const VALUE_LIMIT = 2.5;   // 長さをそろえた値の色の上限
export const CONTRIB_LIMIT = 0.04; // 寄与の色の上限

const dark = matchMedia('(prefers-color-scheme: dark)');
export const onThemeChange = (fn) => dark.addEventListener('change', fn);

/** 要素を作る。文字列は必ずテキストとして入る。 */
export function h(tag, props = {}, ...children) {
  const el = document.createElement(tag);
  for (const [k, v] of Object.entries(props)) {
    if (k.startsWith('on')) el.addEventListener(k.slice(2), v);
    else if (k === 'class') el.className = v;
    else if (k === 'style') el.style.cssText = v;
    else if (v !== false && v != null) el.setAttribute(k, v === true ? '' : v);
  }
  el.append(...children.flat().filter((c) => c != null && c !== false));
  return el;
}
export function svg(tag, attrs = {}, ...children) {
  const el = document.createElementNS('http://www.w3.org/2000/svg', tag);
  for (const [k, v] of Object.entries(attrs)) el.setAttribute(k, v);
  el.append(...children);
  return el;
}

const mix = (a, b, t) => a.map((x, i) => Math.round(x + (b[i] - x) * t));
/** t: -1〜1。負が青、0 が灰色、正が赤 */
export function diverging(t) {
  const mid = dark.matches ? [56, 56, 56] : [239, 239, 239];
  const pole = dark.matches
    ? (t < 0 ? [84, 160, 245] : [240, 96, 94])
    : (t < 0 ? [27, 100, 190] : [205, 45, 48]);
  return mix(mid, pole, Math.min(1, Math.abs(t)));
}
/** t: 0〜1 の類似度用の色と、その上に置く文字色 */
export function sequential(t) {
  const c = mix(dark.matches ? [25, 25, 25] : [255, 255, 255], [35, 112, 205], Math.max(0, Math.min(1, t)));
  const [r, g, b] = c.map((x) => { x /= 255; return x <= 0.04045 ? x / 12.92 : ((x + 0.055) / 1.055) ** 2.4; });
  return { bg: `rgb(${c})`, ink: 0.2126 * r + 0.7152 * g + 0.0722 * b > 0.18 ? '#191919' : '#ffffff' };
}

/** 長さをそろえる。値の平均的な大きさ (二乗平均平方根) が 1 になる。 */
export const scaled = (v) => { const n = norm(v) || 1; return Float32Array.from(v, (x) => (x / n) * RMS); };
export const signed = (x, digits = 3) => (x < 0 ? '−' : '+') + Math.abs(x).toFixed(digits);
export const fmt = (x, digits = 3) => {
  const s = Math.abs(x).toFixed(digits);
  return (x < 0 && Number(s) ? '−' : '') + s; // 「−0.00」を避ける
};

const tip = h('div', { class: 'tip', role: 'presentation', hidden: true });
document.body.append(tip);
export function showTip(e, ...content) {
  tip.replaceChildren(...content);
  tip.hidden = false;
  const r = tip.getBoundingClientRect();
  let x = e.clientX + 14, y = e.clientY + 16;
  if (x + r.width > innerWidth - 8) x = Math.max(8, e.clientX - r.width - 14);
  if (y + r.height > innerHeight - 8) y = e.clientY - r.height - 12;
  tip.style.left = `${x}px`;
  tip.style.top = `${y}px`;
}
export const hideTip = () => { tip.hidden = true; };

/** 同じ次元を連動して強調するためのグループ */
export class HoverGroup {
  constructor() { this.views = []; }
  add(view) { this.views.push(view); return view; }
  set(d, e, source) {
    for (const v of this.views) v.mark(d);
    if (d < 0) { hideTip(); return; }
    const rows = this.views.filter((v) => v.label && (v.inTip || v === source))
      .map((v) => h('div', {}, h('span', {}, v.label), h('b', {}, signed(v.read(d), v.digits ?? 3))));
    showTip(e, h('div', { class: 'tip-title' }, `次元 ${d + 1}`), ...rows);
  }
}

/**
 * 16×8 の画像。
 * @param shown 色にする値 / @param read ツールチップに出す元の値
 */
export function fingerprint({ shown, read = shown, limit = VALUE_LIMIT, label, digits, group, alt, inTip = true }) {
  const canvas = h('canvas', { width: COLS, height: ROWS, role: 'img', 'aria-label': alt ?? `${label} の 128 次元ベクトル` });
  const ctx = canvas.getContext('2d'), img = ctx.createImageData(COLS, ROWS);
  for (let i = 0; i < DIM; i++) img.data.set([...diverging(shown[i] / limit), 255], i * 4);
  ctx.putImageData(img, 0, 0);
  const marker = h('i', { class: 'marker', hidden: true });
  const el = h('div', { class: 'fp' }, canvas, marker);
  if (group) {
    const view = group.add({
      label, digits, inTip, read: (d) => read[d],
      mark(d) {
        marker.hidden = d < 0;
        marker.style.left = `${((d % COLS) / COLS) * 100}%`;
        marker.style.top = `${(Math.floor(d / COLS) / ROWS) * 100}%`;
      },
    });
    el.addEventListener('pointermove', (e) => {
      const r = canvas.getBoundingClientRect();
      const x = Math.floor(((e.clientX - r.left) / r.width) * COLS), y = Math.floor(((e.clientY - r.top) / r.height) * ROWS);
      group.set(x >= 0 && x < COLS && y >= 0 && y < ROWS ? y * COLS + x : -1, e, view);
    });
    el.addEventListener('pointerleave', () => group.set(-1));
  }
  return el;
}
export const emptyPrint = () => h('div', { class: 'fp empty' });

/** 128 本の棒グラフ */
export function bars(values, group) {
  const H = 60, lim = 4;
  const root = svg('svg', { viewBox: `0 0 ${DIM * 4} ${H}`, preserveAspectRatio: 'none', class: 'bars', 'aria-hidden': 'true' });
  const band = svg('rect', { y: 0, width: 4, height: H, class: 'band', visibility: 'hidden' });
  root.append(band);
  values.forEach((v, i) => {
    const len = (Math.min(Math.abs(v), lim) / lim) * (H / 2);
    root.append(svg('rect', { x: i * 4 + 0.5, width: 3, y: v > 0 ? H / 2 - len : H / 2, height: len, fill: `rgb(${diverging(Math.sign(v))})` }));
  });
  root.append(svg('line', { x1: 0, x2: DIM * 4, y1: H / 2, y2: H / 2, class: 'axis' }));
  group.add({ mark(d) { band.setAttribute('visibility', d < 0 ? 'hidden' : 'visible'); band.setAttribute('x', d * 4); } });
  root.addEventListener('pointermove', (e) => {
    const r = root.getBoundingClientRect();
    group.set(Math.max(0, Math.min(DIM - 1, Math.floor(((e.clientX - r.left) / r.width) * DIM))), e);
  });
  root.addEventListener('pointerleave', () => group.set(-1));
  return root;
}

/** 2 次元の散布図 */
export function scatter({ points, explained }, labels) {
  const W = innerWidth < 720 ? 350 : 560, H = 400, pad = 44; // 狭い画面でも文字が縮まない幅にする
  const xs = points.map((p) => p[0]), ys = points.map((p) => p[1]);
  const mid = (a) => (Math.min(...a) + Math.max(...a)) / 2, span = (a) => Math.max(...a) - Math.min(...a);
  const k = Math.min((W - pad * 3) / (span(xs) || 1e-6), (H - pad * 2) / (span(ys) || 1e-6), 1e4);
  const pos = points.map(([x, y]) => [W / 2 + (x - mid(xs)) * k, H / 2 - (y - mid(ys)) * k]);
  const root = svg('svg', { viewBox: `0 0 ${W} ${H}`, class: 'scatter', role: 'img', 'aria-label': '主成分分析による 2 次元の散布図' });
  root.append(svg('rect', { x: 0.5, y: 0.5, width: W - 1, height: H - 1, class: 'frame' }));
  const taken = pos.map(([x, y]) => [x - 6, y - 6, x + 6, y + 6]);
  pos.forEach(([x, y], i) => {
    const text = labels[i].length > 18 ? `${labels[i].slice(0, 17)}…` : labels[i];
    const w = [...text].length * 7.6, boxes = [
      ['start', x + 10, y + 5], ['end', x - 10, y + 5], ['middle', x, y - 11], ['middle', x, y + 21],
      ['start', x + 9, y - 9], ['start', x + 9, y + 18], ['end', x - 9, y - 9], ['end', x - 9, y + 18],
    ].map(([anchor, tx, ty]) => {
      const left = anchor === 'start' ? tx : anchor === 'end' ? tx - w : tx - w / 2;
      const box = [left, ty - 12, left + w, ty + 3];
      const hits = taken.filter((t, j) => j !== i && box[0] < t[2] && box[2] > t[0] && box[1] < t[3] && box[3] > t[1]).length;
      const out = box[0] < 4 || box[2] > W - 4 || box[1] < 4 || box[3] > H - 4;
      return { anchor, tx, ty, box, cost: hits + (out ? 10 : 0) };
    });
    const best = boxes.reduce((a, b) => (b.cost < a.cost ? b : a));
    taken.push(best.box);
    const dotEl = svg('circle', { cx: x, cy: y, r: 5, class: 'dot' });
    const hit = svg('circle', { cx: x, cy: y, r: 14, fill: 'transparent' });
    hit.addEventListener('pointermove', (e) => showTip(e, labels[i]));
    hit.addEventListener('pointerleave', hideTip);
    const t = svg('text', { x: best.tx, y: best.ty, 'text-anchor': best.anchor });
    t.textContent = text;
    root.append(dotEl, t, hit);
  });
  return { root, kept: explained[0] + explained[1] };
}
