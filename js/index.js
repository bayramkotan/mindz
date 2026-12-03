// mindz for JavaScript: the same gradient-descent and BPE runs as the Python desktop app,
// recorded step by step. The data come from the same tiny random generator (mulberry32),
// so every number matches the Python package.
import { readFileSync } from "node:fs";
import { fileURLToPath } from "node:url";
import { dirname, join } from "node:path";

const here = dirname(fileURLToPath(import.meta.url));
const pkg = JSON.parse(readFileSync(join(here, "..", "package.json"), "utf8"));
export const version = pkg.version;

export const TOPICS = ["linreg", "kmeans", "mlp", "tokens", "attention", "sampling"];
export const PORTED = ["linreg", "tokens"];

// ------------------------------------------------------------------ random numbers
export class Rng {
  constructor(seed) {
    this.state = seed >>> 0;
  }
  nextU32() {
    this.state = (this.state + 0x6d2b79f5) >>> 0;
    let t = this.state;
    t = Math.imul(t ^ (t >>> 15), t | 1) >>> 0;
    t = (t ^ ((t + (Math.imul(t ^ (t >>> 7), t | 61) >>> 0)) >>> 0)) >>> 0;
    return (t ^ (t >>> 14)) >>> 0;
  }
  uniform(lo = 0, hi = 1) {
    return lo + (hi - lo) * (this.nextU32() / 4294967296.0);
  }
}

// ------------------------------------------------------------------ linear regression
export const TRUE_W = 0.8;
export const TRUE_B = 1.0;
export const START_W = -0.6;
export const START_B = 3.6;

export function linregData(seed = 3, noise = 0.8, n = 18) {
  const r = new Rng(seed);
  const pts = [];
  for (let i = 0; i < n; i++) {
    const x = r.uniform(-2.0, 4.0);
    const y = TRUE_W * x + TRUE_B + r.uniform(-noise, noise);
    pts.push([x, y]);
  }
  pts.sort((a, b) => a[0] - b[0] || a[1] - b[1]);
  return { x: pts.map((p) => p[0]), y: pts.map((p) => p[1]) };
}

export function gdStep(x, y, w, b, lr) {
  const n = x.length;
  let loss = 0, dw = 0, db = 0;
  for (let i = 0; i < n; i++) {
    const e = w * x[i] + b - y[i];
    loss += e * e;
    dw += e * x[i];
    db += e;
  }
  loss /= n;
  dw = (2 * dw) / n;
  db = (2 * db) / n;
  return { loss, dw, db, w: w - lr * dw, b: b - lr * db };
}

export function linreg({ lr = 0.08, steps = 40, noise = 0.8, seed = 3 } = {}) {
  const { x, y } = linregData(seed, noise);
  let w = START_W, b = START_B;
  const out = [];
  let diverged = false;
  for (let k = 1; k <= steps; k++) {
    const s = gdStep(x, y, w, b, lr);
    w = s.w;
    b = s.b;
    out.push({ k, loss: s.loss, dw: s.dw, db: s.db, w, b });
    if (!(Math.abs(w) < 1e3 && Math.abs(b) < 1e3 && Number.isFinite(s.loss) && s.loss < 1e6)) {
      diverged = true;
      break;
    }
  }
  return { x, y, steps: out, diverged };
}

// ------------------------------------------------------------------ BPE tokenizer
export const WORD_MARK = "▁";
export const DEFAULT_TEXT = {
  tr: "evler evlerde evde ev kitaplar kitaplarda kitap okullar okullarda okul",
  en: "low lower lowest new newer newest wide wider widest slow slower slowest",
};
const PUNCT = /[.,;:!?"'()[\]{}…“”‘’]/g;

export function lower(text, lang = "en") {
  if (lang === "tr") text = text.replaceAll("İ", "i").replaceAll("I", "ı");
  return text.toLowerCase().replaceAll("i̇", "i");
}

export function splitWords(text, lang = "en") {
  return lower(text, lang).replace(PUNCT, " ").split(/\s+/).filter(Boolean);
}

function pairCounts(split, order, count) {
  const out = new Map();
  for (const w of order) {
    const t = split.get(w);
    for (let i = 0; i + 1 < t.length; i++) {
      const key = t[i] + "\u0000" + t[i + 1];
      out.set(key, (out.get(key) || 0) + count.get(w));
    }
  }
  return [...out.entries()].map(([k, c]) => [k.split("\u0000"), c]);
}

export function bpe(text, merges = 10, lang = "en") {
  const words = splitWords(text, lang);
  const order = [];
  const count = new Map();
  for (const w of words) {
    if (!count.has(w)) {
      order.push(w);
      count.set(w, 0);
    }
    count.set(w, count.get(w) + 1);
  }
  const split = new Map(order.map((w) => [w, [WORD_MARK, ...Array.from(w)]]));
  const vocab = [];
  for (const w of order) for (const t of split.get(w)) if (!vocab.includes(t)) vocab.push(t);
  const history = [];
  for (let m = 0; m < merges; m++) {
    const pc = pairCounts(split, order, count);
    if (!pc.length) break;
    let [best, bc] = pc[0];
    for (const [pair, c] of pc) if (c > bc) [best, bc] = [pair, c];
    if (bc < 2) break;
    const neu = best[0] + best[1];
    for (const w of order) {
      const toks = split.get(w);
      const out = [];
      for (let i = 0; i < toks.length; ) {
        if (i + 1 < toks.length && toks[i] === best[0] && toks[i + 1] === best[1]) {
          out.push(neu);
          i += 2;
        } else {
          out.push(toks[i]);
          i += 1;
        }
      }
      split.set(w, out);
    }
    if (!vocab.includes(neu)) vocab.push(neu);
    history.push([best[0], best[1], bc]);
  }
  const ids = new Map(vocab.map((t, i) => [t, i]));
  const seq = words.flatMap((w) => split.get(w));
  return { words: order, merges: history, split: order.map((w) => split.get(w)), vocab, tokens: seq,
           ids: seq.map((t) => ids.get(t)) };
}
