// The Chess GPT forward pass in plain JavaScript. It mirrors the PyTorch model in the
// notebooks line for line: token + position embeddings, n_layer transformer blocks
// (pre-LayerNorm, causal multi-head self-attention, MLP), final LayerNorm, linear head.
// It runs both kinds of exported model:
//   v1 (Chess_GPT.ipynb)    : sees only the moves, ReLU
//   v2 (Chess_GPT_v2.ipynb) : is also given the board before every move, GELU
// No dependencies; works in the browser and in node.

// model.bin stores 16-bit floats; expand them to float32 once at load time
function halfToFloat32(u16) {
  const out = new Float32Array(u16.length);
  const pow = new Float64Array(32);
  for (let e = 0; e < 32; e++) pow[e] = Math.pow(2, e - 15);
  for (let i = 0; i < u16.length; i++) {
    const h = u16[i], sign = h & 0x8000 ? -1 : 1, e = (h >> 10) & 0x1f, f = h & 0x3ff;
    out[i] = e === 0 ? sign * f * 5.960464477539063e-8          // subnormal: f * 2^-24
           : e === 31 ? (f ? NaN : sign * Infinity)
           : sign * pow[e] * (1 + f / 1024);
  }
  return out;
}

export function buildModel(manifest, arrayBuffer) {
  const all = halfToFloat32(new Uint16Array(arrayBuffer));
  const w = {};
  for (const t of manifest.tensors) {
    const size = t.shape.reduce((a, b) => a * b, 1);
    w[t.name] = all.subarray(t.offset, t.offset + size);
  }
  const stoi = new Map(manifest.moves.map((mv, i) => [mv, i]));
  return { ...manifest.config, moves: manifest.moves, stoi, w,
           PAD: stoi.get('<pad>'), START: stoi.get('<s>'), UNK: stoi.get('<unk>') };
}

export async function loadModel(dir, onProgress = () => {}) {
  const manifest = await (await fetch(`${dir}/model.json`)).json();
  const res = await fetch(`${dir}/model.bin`);
  if (!res.ok) throw new Error(`could not load ${dir}/model.bin (${res.status})`);
  const total = Number(res.headers.get('Content-Length')) || 0;
  const reader = res.body.getReader();
  const chunks = [];
  let got = 0;
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    chunks.push(value); got += value.length;
    onProgress(total ? got / total : 0);
  }
  const bytes = new Uint8Array(got);
  let pos = 0;
  for (const c of chunks) { bytes.set(c, pos); pos += c.length; }
  return buildModel(manifest, bytes.buffer);
}

// y = x @ W.T + b      x: (T, nIn)  W: (nOut, nIn) as PyTorch stores it  ->  (T, nOut)
function linear(x, T, nIn, W, nOut, b) {
  const y = new Float32Array(T * nOut);
  for (let t = 0; t < T; t++) {
    const xo = t * nIn, yo = t * nOut;
    for (let o = 0; o < nOut; o++) {
      const wo = o * nIn;
      let s = b ? b[o] : 0;
      for (let i = 0; i < nIn; i++) s += x[xo + i] * W[wo + i];
      y[yo + o] = s;
    }
  }
  return y;
}

function layerNorm(x, T, C, gamma, beta) {
  const y = new Float32Array(T * C);
  for (let t = 0; t < T; t++) {
    const o = t * C;
    let mean = 0;
    for (let i = 0; i < C; i++) mean += x[o + i];
    mean /= C;
    let v = 0;
    for (let i = 0; i < C; i++) { const d = x[o + i] - mean; v += d * d; }
    const inv = 1 / Math.sqrt(v / C + 1e-5);
    for (let i = 0; i < C; i++) y[o + i] = (x[o + i] - mean) * inv * gamma[i] + beta[i];
  }
  return y;
}

// ids: token ids of the game so far, starting with <s>.  feats (v2 models only): the board
// before each of those tokens' next move, one array of n_feat numbers per token.
// Returns the logits (vocab_size) for the move that follows the last token.
export function nextLogits(model, ids, feats = null) {
  const { n_embd: C, n_head: H, n_layer: L, block_size, vocab_size: V, w } = model;
  ids = ids.slice(-block_size);
  const T = ids.length, hs = C / H, scale = 1 / Math.sqrt(hs);
  const gelu = model.activation === 'gelu_tanh';
  if (w.board_emb && (!feats || feats.length < T)) throw new Error('this model needs the board for every move');
  if (feats) feats = feats.slice(-T);

  let x = new Float32Array(T * C);
  for (let t = 0; t < T; t++)
    for (let i = 0; i < C; i++) x[t * C + i] = w.tok_emb[ids[t] * C + i] + w.pos_emb[t * C + i];
  if (w.board_emb) // v2: add one learned vector per (square, piece) pair, plus side to move and castling
    for (let t = 0; t < T; t++)
      for (let j = 0; j < model.n_feat; j++) {
        const row = (j * 16 + feats[t][j]) * C;
        for (let i = 0; i < C; i++) x[t * C + i] += w.board_emb[row + i];
      }

  const att = new Float32Array(T);
  for (let l = 0; l < L; l++) {
    const p = `b${l}.`;
    // x = x + sa(ln1(x))
    const h = layerNorm(x, T, C, w[p + 'ln1.w'], w[p + 'ln1.b']);
    const q = linear(h, T, C, w[p + 'query'], C), k = linear(h, T, C, w[p + 'key'], C), v = linear(h, T, C, w[p + 'value'], C);
    const cat = new Float32Array(T * C); // the heads' outputs, concatenated
    for (let hd = 0; hd < H; hd++) {
      const c0 = hd * hs;
      for (let t = 0; t < T; t++) {
        let max = -Infinity;
        for (let s = 0; s <= t; s++) { // causal: a move only looks at itself and earlier moves
          let dot = 0;
          for (let j = 0; j < hs; j++) dot += q[t * C + c0 + j] * k[s * C + c0 + j];
          att[s] = dot * scale;
          if (att[s] > max) max = att[s];
        }
        let sum = 0;
        for (let s = 0; s <= t; s++) { att[s] = Math.exp(att[s] - max); sum += att[s]; }
        for (let s = 0; s <= t; s++) {
          const a = att[s] / sum;
          for (let j = 0; j < hs; j++) cat[t * C + c0 + j] += a * v[s * C + c0 + j];
        }
      }
    }
    const sa = linear(cat, T, C, w[p + 'proj.w'], C, w[p + 'proj.b']);
    for (let i = 0; i < x.length; i++) x[i] += sa[i];
    // x = x + ffwd(ln2(x))
    const h2 = layerNorm(x, T, C, w[p + 'ln2.w'], w[p + 'ln2.b']);
    const mid = linear(h2, T, C, w[p + 'ff1.w'], 4 * C, w[p + 'ff1.b']);
    if (gelu) for (let i = 0; i < mid.length; i++) { const v = mid[i]; mid[i] = 0.5 * v * (1 + Math.tanh(0.7978845608028654 * (v + 0.044715 * v * v * v))); }
    else for (let i = 0; i < mid.length; i++) if (mid[i] < 0) mid[i] = 0; // ReLU
    const ff = linear(mid, T, 4 * C, w[p + 'ff2.w'], C, w[p + 'ff2.b']);
    for (let i = 0; i < x.length; i++) x[i] += ff[i];
  }
  const last = layerNorm(x.subarray((T - 1) * C, T * C), 1, C, w['ln_f.w'], w['ln_f.b']);
  return linear(last, 1, C, w['head.w'], V, w['head.b']);
}

// L2 norm of n numbers starting at offset o.
function vnorm(arr, o, n) { let s = 0; for (let i = 0; i < n; i++) { const v = arr[o + i]; s += v * v; } return Math.sqrt(s); }

// Instrumented forward pass for the "look inside" page. Same maths as nextLogits, but also returns,
// alongside the final logits:
//   attnLast  : per layer, the decision step's attention over every earlier token, averaged over heads
//   attnHeads : per layer, the same decision-step attention kept PER head (L × H × T) — the board
//               overlay uses the average; the architecture view shows the individual heads
//   lens      : the output head applied to the residual stream after each block (the "logit lens")
//   emb       : L2 norms of the three things summed into the decision token's input vector
//               (token identity, position, and — v2 only — the board), measuring their size
//   blocks    : per layer, at the decision position: ‖sa‖ and ‖ff‖ (how hard the attention and MLP
//               sub-blocks push the residual stream), ‖x‖ after the block, and the MLP's activity
//               (mlpActive = fraction of the 4·C hidden pre-activations above zero; mlpMag = mean |value|)
// Kept separate from nextLogits so the play page's hot path stays untouched; its final logits are
// identical to nextLogits (verified in node).
export function nextLogitsFull(model, ids, feats = null) {
  const { n_embd: C, n_head: H, n_layer: L, block_size, vocab_size: V, w } = model;
  ids = ids.slice(-block_size);
  const T = ids.length, hs = C / H, scale = 1 / Math.sqrt(hs), dT = T - 1;  // dT = decision position
  const gelu = model.activation === 'gelu_tanh';
  if (w.board_emb && (!feats || feats.length < T)) throw new Error('this model needs the board for every move');
  if (feats) feats = feats.slice(-T);

  let x = new Float32Array(T * C);
  for (let t = 0; t < T; t++)
    for (let i = 0; i < C; i++) x[t * C + i] = w.tok_emb[ids[t] * C + i] + w.pos_emb[t * C + i];
  if (w.board_emb)
    for (let t = 0; t < T; t++)
      for (let j = 0; j < model.n_feat; j++) {
        const row = (j * 16 + feats[t][j]) * C;
        for (let i = 0; i < C; i++) x[t * C + i] += w.board_emb[row + i];
      }

  // sizes of the three inputs summed into the decision token's vector (before any block)
  const emb = { tok: vnorm(w.tok_emb, ids[dT] * C, C), pos: vnorm(w.pos_emb, dT * C, C), board: 0 };
  if (w.board_emb) {
    const bv = new Float32Array(C);
    for (let j = 0; j < model.n_feat; j++) {
      const row = (j * 16 + feats[dT][j]) * C;
      for (let i = 0; i < C; i++) bv[i] += w.board_emb[row + i];
    }
    emb.board = vnorm(bv, 0, C);
  }

  const head = r => linear(layerNorm(r, 1, C, w['ln_f.w'], w['ln_f.b']), 1, C, w['head.w'], V, w['head.b']);
  const attnLast = [], attnHeads = [], lens = [], blocks = [];
  const att = new Float32Array(T);
  for (let l = 0; l < L; l++) {
    const p = `b${l}.`;
    const h = layerNorm(x, T, C, w[p + 'ln1.w'], w[p + 'ln1.b']);
    const q = linear(h, T, C, w[p + 'query'], C), k = linear(h, T, C, w[p + 'key'], C), v = linear(h, T, C, w[p + 'value'], C);
    const cat = new Float32Array(T * C);
    const lastAtt = new Float32Array(T);           // last query's attention, summed over heads then /H
    const heads = [];                              // per-head decision-step attention (each length T)
    for (let hd = 0; hd < H; hd++) {
      const c0 = hd * hs;
      const hrow = new Float32Array(T);
      for (let t = 0; t < T; t++) {
        let max = -Infinity;
        for (let s = 0; s <= t; s++) {
          let dot = 0;
          for (let j = 0; j < hs; j++) dot += q[t * C + c0 + j] * k[s * C + c0 + j];
          att[s] = dot * scale; if (att[s] > max) max = att[s];
        }
        let sum = 0;
        for (let s = 0; s <= t; s++) { att[s] = Math.exp(att[s] - max); sum += att[s]; }
        for (let s = 0; s <= t; s++) {
          const a = att[s] / sum;
          for (let j = 0; j < hs; j++) cat[t * C + c0 + j] += a * v[s * C + c0 + j];
          if (t === dT) { lastAtt[s] += a / H; hrow[s] = a; }
        }
      }
      heads.push(hrow);
    }
    attnLast.push(lastAtt); attnHeads.push(heads);
    const sa = linear(cat, T, C, w[p + 'proj.w'], C, w[p + 'proj.b']);
    const saNorm = vnorm(sa, dT * C, C);
    for (let i = 0; i < x.length; i++) x[i] += sa[i];
    const h2 = layerNorm(x, T, C, w[p + 'ln2.w'], w[p + 'ln2.b']);
    const mid = linear(h2, T, C, w[p + 'ff1.w'], 4 * C, w[p + 'ff1.b']);
    let active = 0; for (let i = 0; i < 4 * C; i++) if (mid[dT * 4 * C + i] > 0) active++;   // pre-activation sign
    if (gelu) for (let i = 0; i < mid.length; i++) { const u = mid[i]; mid[i] = 0.5 * u * (1 + Math.tanh(0.7978845608028654 * (u + 0.044715 * u * u * u))); }
    else for (let i = 0; i < mid.length; i++) if (mid[i] < 0) mid[i] = 0;
    let mag = 0; for (let i = 0; i < 4 * C; i++) mag += Math.abs(mid[dT * 4 * C + i]); mag /= 4 * C;
    const ff = linear(mid, T, 4 * C, w[p + 'ff2.w'], C, w[p + 'ff2.b']);
    const ffNorm = vnorm(ff, dT * C, C);
    for (let i = 0; i < x.length; i++) x[i] += ff[i];
    blocks.push({ saNorm, ffNorm, xNorm: vnorm(x, dT * C, C), mlpActive: active / (4 * C), mlpMag: mag });
    lens.push(head(x.subarray(dT * C, T * C)));   // logit lens: answer read off after this block
  }
  return { logits: head(x.subarray(dT * C, T * C)), attnLast, attnHeads, lens, emb, blocks, T };
}

// played: the SAN moves so far.  legal: the SAN moves that are legal now.
// feats: for a v2 model, the board at every position so far (see features.js).
// Returns [{ move, p }] sorted best first: the model's distribution over the legal moves.
export function rankMoves(model, played, legal, feats = null) {
  const ids = [model.START, ...played.map(mv => model.stoi.get(mv) ?? model.UNK)];
  const known = legal.filter(mv => model.stoi.has(mv));
  if (!known.length) return legal.map(move => ({ move, p: 1 / legal.length })); // nothing it has ever seen
  const logits = nextLogits(model, ids, feats);
  const max = Math.max(...known.map(mv => logits[model.stoi.get(mv)]));
  const ranked = known.map(move => ({ move, p: Math.exp(logits[model.stoi.get(move)] - max) }));
  const sum = ranked.reduce((a, r) => a + r.p, 0);
  for (const r of ranked) r.p /= sum;
  return ranked.sort((a, b) => b.p - a.p);
}

// temperature 0 = always the favourite move; higher = more variety (and more blunders)
export function pickMove(ranked, temperature = 0.5, rnd = Math.random) {
  if (temperature <= 0) return ranked[0].move;
  const wts = ranked.map(r => Math.pow(r.p, 1 / temperature));
  let x = rnd() * wts.reduce((a, b) => a + b, 0);
  for (let i = 0; i < ranked.length; i++) { x -= wts[i]; if (x <= 0) return ranked[i].move; }
  return ranked[ranked.length - 1].move;
}
