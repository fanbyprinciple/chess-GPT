// The board description a v2 model is given before every move. It must match board_features()
// in Chess_GPT_v2.ipynb exactly:
//   64 numbers: what stands on a1, b1, ... h8 (0 empty, 1-6 white PNBRQK, 7-12 black pnbrqk)
//   1 number  : whose move it is (0 white, 1 black)
//   1 number  : castling rights as 4 bits (white short, white long, black short, black long)
import { Chess } from './vendor/chess.js';

export const N_FEAT = 66;
const CODE = { p: 1, n: 2, b: 3, r: 4, q: 5, k: 6 };

export function boardFeatures(game) {
  const f = new Uint8Array(N_FEAT);
  for (const row of game.board())
    for (const p of row)
      if (p) f[p.square.charCodeAt(0) - 97 + 8 * (Number(p.square[1]) - 1)] = CODE[p.type] + (p.color === 'w' ? 0 : 6);
  f[64] = game.turn() === 'w' ? 0 : 1;
  const w = game.getCastlingRights('w'), b = game.getCastlingRights('b');
  f[65] = (w.k ? 1 : 0) | (w.q ? 2 : 0) | (b.k ? 4 : 0) | (b.q ? 8 : 0);
  return f;
}

// one entry per position of the game so far: before the first move, ..., the current one
export function gameFeatures(game) {
  const hist = game.history({ verbose: true });
  if (!hist.length) return [boardFeatures(game)];
  return [hist[0].before, ...hist.map(m => m.after)].map(fen => boardFeatures(new Chess(fen)));
}
