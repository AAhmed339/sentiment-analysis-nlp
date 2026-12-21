// LSTM inference in plain JavaScript. Mirrors src/sentiment_nlp/text.py (tokenize)
// and export_web.numpy_trajectory (forward pass); tests/test_web_parity.py checks both.

export function tokenize(text) {
  return text
    .toLowerCase()
    .replace(/\u2019/g, "'")
    .replace(/n't\b/g, " not")
    .replace(/[^a-z0-9\s]/g, " ")
    .split(/\s+/)
    .filter(Boolean);
}

function decode(t) {
  const bin = typeof atob === "function" ? atob(t.data) : Buffer.from(t.data, "base64").toString("binary");
  const [rows, cols] = t.shape;
  const out = new Float32Array(rows * cols);
  for (let r = 0; r < rows; r++) {
    const s = t.scale[r];
    for (let c = 0; c < cols; c++) {
      const b = bin.charCodeAt(r * cols + c);
      out[r * cols + c] = (b > 127 ? b - 256 : b) * s;
    }
  }
  return { data: out, rows, cols };
}

const sigmoid = (x) => 1 / (1 + Math.exp(-x));

export class SentimentLSTM {
  constructor(payload) {
    this.maxLen = payload.max_len;
    this.H = payload.hidden_dim;
    this.vocab = new Map(payload.vocab.map((w, i) => [w, i]));
    this.metrics = payload.metrics || null;
    const w = payload.weights;
    this.emb = decode(w.embedding);
    this.wih = decode(w.w_ih);
    this.whh = decode(w.w_hh);
    this.bias = decode(w.bias).data;
    this.fcw = decode(w.fc_w);
    this.fcb = decode(w.fc_b).data;
  }

  // Returns one step per token: { token, known, p } where p = P(positive | tokens so far).
  analyse(text) {
    const tokens = tokenize(text).slice(0, this.maxLen);
    const H = this.H;
    const E = this.emb.cols;
    let h = new Float32Array(H);
    let c = new Float32Array(H);
    const g = new Float32Array(4 * H);
    const steps = [];
    for (const token of tokens) {
      const id = this.vocab.has(token) ? this.vocab.get(token) : 1;
      const xo = id * E;
      for (let r = 0; r < 4 * H; r++) {
        let s = this.bias[r];
        const ri = r * E;
        for (let k = 0; k < E; k++) s += this.wih.data[ri + k] * this.emb.data[xo + k];
        const rh = r * H;
        for (let k = 0; k < H; k++) s += this.whh.data[rh + k] * h[k];
        g[r] = s;
      }
      const nh = new Float32Array(H);
      for (let k = 0; k < H; k++) {
        const i = sigmoid(g[k]);
        const f = sigmoid(g[H + k]);
        const gg = Math.tanh(g[2 * H + k]);
        const o = sigmoid(g[3 * H + k]);
        c[k] = f * c[k] + i * gg;
        nh[k] = o * Math.tanh(c[k]);
      }
      h = nh;
      const logits = [0, 1].map((r) => {
        let s = this.fcb[r];
        for (let k = 0; k < H; k++) s += this.fcw.data[r * H + k] * h[k];
        return s;
      });
      const m = Math.max(...logits);
      const e = logits.map((v) => Math.exp(v - m));
      steps.push({ token, known: id !== 1, p: e[1] / (e[0] + e[1]) });
    }
    return steps;
  }
}
