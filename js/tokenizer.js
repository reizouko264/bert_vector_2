// BERT (uncased) の WordPiece トークナイザー

const isPunct = (c) => /[!-/:-@[-`{-~]|\p{P}/u.test(c);
const isCJK = (c) => /[㐀-䶿一-鿿豈-﫿\u{20000}-\u{2ceaf}\u{2f800}-\u{2fa1f}]/u.test(c);

export class Tokenizer {
  constructor(vocabText) {
    this.tokens = vocabText.replace(/\r/g, '').replace(/\n$/, '').split('\n');
    this.ids = new Map(this.tokens.map((t, i) => [t, i]));
    this.UNK = this.ids.get('[UNK]');
    this.CLS = this.ids.get('[CLS]');
    this.SEP = this.ids.get('[SEP]');
  }

  /** 空白・記号・漢字の境界で単語に分ける */
  split(text) {
    let s = '';
    for (const c of text.normalize('NFC')) {
      if (/\s/u.test(c)) s += ' ';
      else if (c === '�' || /\p{C}/u.test(c)) continue;
      else s += isCJK(c) ? ` ${c} ` : c;
    }
    s = s.toLowerCase().normalize('NFD').replace(/\p{Mn}/gu, '');
    const words = [];
    let word = '';
    const flush = () => { if (word) words.push(word); word = ''; };
    for (const c of s) {
      if (/\s/u.test(c)) flush();
      else if (isPunct(c)) { flush(); words.push(c); }
      else word += c;
    }
    flush();
    return words;
  }

  /** 1 単語を WordPiece の ID 列にする */
  pieces(word) {
    const chars = [...word];
    if (chars.length > 100) return [this.UNK];
    const out = [];
    for (let start = 0; start < chars.length;) {
      let end = chars.length, id;
      for (; end > start; end--) {
        id = this.ids.get((start ? '##' : '') + chars.slice(start, end).join(''));
        if (id !== undefined) break;
      }
      if (end === start) return [this.UNK];
      out.push(id);
      start = end;
    }
    return out;
  }

  /**
   * @returns {{ids:number[], words:{text:string,start:number,end:number}[], truncated:boolean}}
   * ids には [CLS] と [SEP] を含む。words の start/end は ids 上の位置。
   */
  encode(text, maxTokens = 128) {
    const ids = [this.CLS], words = [];
    let truncated = false;
    for (const w of this.split(text)) {
      const p = this.pieces(w);
      if (ids.length + p.length + 1 > maxTokens) { truncated = true; break; }
      words.push({ text: w, start: ids.length, end: ids.length + p.length });
      ids.push(...p);
    }
    ids.push(this.SEP);
    return { ids, words, truncated };
  }
}
