# What changed from the original notebook

The starting point was Karpathy's *Let's build GPT* notebook (38 cells, character-level GPT on
tiny Shakespeare). This lists every change, why it was made, and what was measured.

Cell numbers below are positions in the new notebook (45 cells).

## Summary

| Area | Before | After |
| --- | --- | --- |
| Dataset | `input.txt`, 1.1 MB of Shakespeare, fetched with `wget` | Lichess Elite Database monthly dumps, streamed out of the zip and filtered to `games.txt` |
| Token | one character (65 of them) | one chess move in SAN (`e4`, `Nxf7+`, `O-O`), plus `<pad>`, `<s>`, `<unk>` |
| Training sample | a random 32-character window of one long string | one whole game from its first move, padded |
| Model | 4 layers, 64 wide, 4 heads, 0.2 M parameters | 6 layers, 256 wide, 8 heads (architecture unchanged) |
| Training | 5,000 steps, no saving | 40,000 steps, checkpoint every 500 steps, resumes |
| Output | 2,000 characters of fake Shakespeare | `predict_next_move(...)`, `play()`, and an export for the web page |

## Cells that were added

- **Cell 0 (text).** Title and Colab instructions.
- **Cell 1, Google Drive.** Mounts Drive on Colab so checkpoints survive a recycled runtime. Off
  Colab it does nothing. `SAVE_TO_DRIVE = False` turns it off.
- **Cells 39-40, next move.** `replay()` plays the given moves on a `python-chess` board, which
  rejects impossible input with a message naming the bad move and normalises the spelling.
  `next_move_probs()` runs the model and keeps only the moves that are legal in that position.
  `predict_next_move()` prints the best move and the top candidates with probabilities. Input can
  be `"1. e4 e5 2. Nf3"`, `"e4 e5 Nf3"` or a list.
- **Cells 41-42, play.** `play(human='white', temperature=0.5)`: a text-board game loop against
  the model.
- **Cells 43-44, export.** Writes `model.json` (settings, vocabulary, tensor index) and
  `model.bin` (weights as 16-bit floats) for the web page, copies them to Drive, and offers them
  as downloads on Colab.

## Cells that were rewritten

- **Cell 2, the dataset** (was `wget` of Shakespeare). Downloads the months listed in `MONTHS`,
  reads each PGN straight out of the zip, and writes one game per line.
  - `TITLES` chooses the filter: `'all'` (every game: one player 2400+, the other 2200+),
    `'either'` (at least one grandmaster) or `'both'` (grandmaster against grandmaster). It reads
    the `WhiteTitle` / `BlackTitle` PGN headers.
  - Move text is cleaned with one regular expression that removes comments, variations, move
    numbers, annotation marks and the result.
  - Games from a custom position, variants, and games under 10 plies are dropped.
  - A month that is not published is skipped with a message instead of stopping the run.
  - If `games.txt` already exists it is reused.
- **Cells 3-8, inspecting and encoding.** The same steps as the original, on moves. The walkthrough
  part of the notebook uses the first 20,000 games only, to stay light; the finished model at the
  bottom uses everything. `encode` accepts a string or a list and maps unknown moves to `<unk>`;
  `decode` joins with spaces. Each game is prefixed with `<s>`.
- **Cells 14 and 17.** Generation starts from `<s>` instead of token 0 (which is now `<pad>`).
- **Cell 37 (text)** now describes the chess model.
- **Cell 38, the finished model.** Detailed next.

Cells 9-13, 15-16 and 18-36 (batching demo, bigram model, the attention maths) are untouched apart
from two comments. Their code runs unchanged on the chess data. Outputs that had been computed on
Shakespeare were cleared; the outputs of the data-independent attention cells were kept.

## Inside the finished model (cell 38)

1. **Two-pass streaming loader.** Pass one collects the vocabulary. Pass two encodes every game
   into one flat `int32` tensor with a list of game start offsets. Three months is about 75
   million moves: 300 MB this way, several gigabytes as Python lists of strings.
2. **Batches are whole games.** The original sampled a random window from one long stream. For
   chess that would start mid-game, and the model cannot know where the pieces are without the
   earlier moves. Each row is now one game from `<s>`, padded with `<pad>` to `block_size`. Games
   longer than `block_size` (about 5%) contribute a random window instead.
3. **Padding is not learned.** `cross_entropy(..., ignore_index=PAD)`.
4. **Train/validation split is by game**, shuffled, 95/5, so no game is in both.
5. **Accuracy is reported** next to the loss: how often the top prediction is the move that was
   actually played.
6. **Attention scaling fix.** The original scaled by `C**-0.5` where `C` was the embedding width;
   the correct factor (and what the lecture describes) is the head size. Now `k.shape[-1]**-0.5`.
7. **`device=idx.device`** for the position indices instead of a global.
8. **`generate()` never emits the special tokens.**
9. **The loop variable `iter` was renamed `step`.** It replaced Python's built-in `iter()` for
   every later cell, which broke unrelated code.
10. **Checkpointing.** Every `eval_interval` steps the model, optimizer and step number are saved
    (written to a temporary file, then renamed, so an interrupted save cannot corrupt the last
    good one). Running the cell again resumes. A checkpoint made with a different model shape or
    vocabulary size is ignored and later overwritten.
11. **Bigger model, renamed `ChessGPT`.** The class was called `BigramLanguageModel` even though
    it had long stopped being one.

## What was measured

Everything below ran on a 2-core CPU with a deliberately small model (4 layers, 96 wide,
1.2 M parameters), trained for 2,600 steps on one month of games that include a grandmaster
(14,035 games). These numbers describe that placeholder, not the Colab-sized model.

| Check | Result |
| --- | --- |
| Notebook, first cell to last, including the export | 39 code cells, 0 errors |
| Move spelling: data vs `python-chess` | 0 mismatches in 12,778 positions |
| Move spelling: data vs `chess.js` (the web page) | 0 mismatches in 250,233 moves |
| JavaScript forward pass vs PyTorch | top 10 moves identical in 3 positions, largest logit difference 0.003 |
| Checkpoint: stop at step 40, resume | resumed at 40, loss continued from where it was |
| Web page in headless Chromium | 14 of 14 checks: load, select, move, take back, play Black, promotion, phone width, and complete games clicked through to the end |
| Speed of one model move in JavaScript | 3-8 ms typical, 67 ms at the full 160-move context |

How well the placeholder plays, on 150 held-out games:

| Part of the game | Its unfiltered top choice is a legal move | With the legality filter, its top choice is the move actually played |
| --- | --- | --- |
| Plies 1-20 | 94% | 46% |
| Plies 21-40 | 57% | 20% |
| Plies 41-60 | 40% | 16% |
| Plies 61-80 | 31% | 15% |
| Plies 81+ | 27% | 17% |
| Whole game | 53% | 24% |

It knows openings and loses the thread afterwards. In six test games on the web page against a
player making random moves it won none: three stalemates, one 50-move draw, and it was
checkmated twice. It predicts likely moves; it does not look for mate or notice it coming.

## v2: `Chess_GPT_v2.ipynb`

A separate notebook that keeps the tokens, data, legality filter, checkpointing and export of v1
and changes what the model is given and how it is trained.

| Change | What it is | Why |
| --- | --- | --- |
| Board input | Before every move the model receives 66 numbers: the piece on each square, the side to move, the castling rights. Each (square, piece) pair has a learned vector; the 66 that apply are summed and added to the move and position embeddings. | v1 had to reconstruct the position from the move list and lost track in long games. |
| Board file | Positions are computed once with `python-chess` (about 170,000 a second, in parallel) into `boards.u8` and read from disk with `np.memmap`. | Three months is 5 GB of positions; this keeps them out of RAM. |
| Batched attention | One `qkv` matrix and `F.scaled_dot_product_attention` instead of a Python loop over `Head` modules. | Same maths, less overhead. |
| GELU | Replaces ReLU in the MLP. | Standard in GPTs. |
| Weight tying | The output layer shares its weights with the move embedding. | Fewer parameters (0.95 M against 1.23 M at test size), usually better. |
| Learning rate | 300 steps of warm-up, then cosine decay to 10%. | v1 used a constant rate. |
| Gradient clipping, weight decay | Norm clipped at 1.0; decay 0.01. | Stability. |
| Mixed precision | 16-bit arithmetic on GPU. | Speed. Not exercised yet: the tests ran on CPU. |
| Web page | `features.js` computes the same 66 numbers in the browser; `gpt.js` runs either kind of model. | So a v2 model can be played on the site. |

There is no free-running `generate()` in v2: the model needs a board at every step, so sampling
goes through `predict_next_move()` and `play()`.

### v1 against v2, like for like

Same 14,035 games, same split, same size (4 layers, 96 wide, 4 heads), same 2,600 steps, same 150
held-out games (12,778 positions). One run each, one seed. All the v2 changes were applied
together, so this does not say how much each one contributes.

| | v1 | v2 |
| --- | --- | --- |
| Validation loss | 4.54 | 3.65 |
| Top choice is the move actually played, unfiltered | 17.0% | 23.3% |
| Top choice is the move actually played, legal moves only | 23.9% | 27.7% |
| The move actually played is in its top 3, legal moves only | 41.3% | 48.5% |
| Unfiltered top choice is a legal move, whole game | 52.7% | 75.6% |
| ... plies 1-20 | 93.8% | 97.6% |
| ... plies 21-40 | 56.7% | 82.1% |
| ... plies 41-60 | 40.2% | 67.9% |
| ... plies 61-80 | 30.8% | 61.8% |
| ... plies 81+ | 26.9% | 59.1% |
| Parameters | 1.23 M | 0.95 M |
| Training time on 2 CPU cores | 1,203 s | 1,074 s |

Other v2 checks: the notebook ran first cell to last with 0 errors; the browser's board numbers are
byte-identical to Python's over 52,859 positions; the JavaScript forward pass gives the same top
10 moves as PyTorch in 3 positions; the web page passed the same 14 browser checks with a v2 model
and with a v1 model.

What v2 did not fix: it still cannot convert a won game. In three browser games against random
moves it drew two and was checkmated once. It has a better idea of where the pieces are, but it
still predicts likely moves without looking ahead.

## Full-size model, trained on local GPU (2026-12-21)

The v2 model shipped on the web page was retrained at full size on a local RTX 3090 (replacing the
earlier 15,000-step export). This is the model now in `model/model.bin` and served by the page.

| | earlier export | current export |
| --- | --- | --- |
| Training steps | 15,000 | 40,000 |
| Validation loss | 2.0378 | **1.8533** |
| Next-move accuracy (legal moves, val set) | 42.6% | **45.6%** |
| Parameters | 7.73 M | 7.73 M |
| Config | n_embd 256, 6 layers, 8 heads, block_size 160 | unchanged |

Architecture, vocabulary and the `model.json` manifest are byte-identical to the earlier export;
only the weights changed. The export passed the usual checks: `model.bin` is exactly
20,795,778 bytes (10,397,889 fp16 values, offsets contiguous), and the JavaScript forward pass
loads it and returns a sane opening distribution (e4 45%, d4 31%, Nf3 12%, c4 7%) with no NaNs.

## v3: reinforcement learning with GRPO — `Chess_GPT_RL.ipynb` (2026-12-21)

A new, self-contained notebook that improves the trained v2 model with reinforcement learning,
rather than more imitation. It uses **GRPO** (Group Relative Policy Optimization, the method
DeepSeek used): in a position it samples a group of candidate moves from the model, has **Stockfish**
score them, and nudges the model towards the moves that beat the group's average. No value/critic
network — that is the point of GRPO over PPO.

Kept deliberately small and explainable, in the style of the other notebooks:

- Loads `chess_gpt_v2.pt` as the policy (vocab and config read from `model/model.json`, so the
  317 MB dataset is not re-read) and keeps a frozen copy as the KL reference.
- Reward is **per-move**: one Stockfish search of the parent position (`analyse(..., multipv,
  root_moves)`), scored in centipawns from the mover's point of view.
- Loss is GRPO at its honest minimum: because we take one gradient step per fresh batch, the PPO
  ratio is always 1, so the clip and the "old policy" copy are dropped. What remains is
  `-(advantage · log p(move)).mean() + beta · KL(policy ‖ frozen start)`, with the KL computed
  **exactly** over the ~30 legal moves and the advantage divided by a floored group spread.
- Trains on real positions sampled from `games.txt`; measures progress by mean centipawn-loss
  against Stockfish on a held-out set, and plays a few games against a weak Stockfish.
- Saves the result as `chess_gpt_rl.pt`; it does not touch the v1/v2 notebooks or the web model.

Verified: the policy loads and reproduces the web page's move distribution to 0.1% (e4 45.4%,
d4 30.9%, Nf3 11.8%, c4 6.8%); the GRPO step runs with the right gradient direction (a stub reward
of "+1 for d4" drives p(d4) up from 30.9%); batching over mixed-length positions and the games.txt
sampler run clean. The notebook also runs end to end with Stockfish 12 (0 errors): 300 GRPO steps
in ~160s with the KL leash bounded (0 → ~0.05).

> **Correction (2026-12-21):** an earlier version of this note reported the 300-step run dropping
> held-out centipawn-loss from "277.9 to 264.1, a small but real improvement". That claim does not
> hold up and is withdrawn. It used an *unclamped* cp-loss (a single missed mate, ~10000cp, swamps a
> 200-position mean), was *not* a paired comparison, and ran with the KL leash broken (see the fix
> below). A corrected, paired evaluation of a much longer run (below) shows **no improvement.**

**Fix (2026-12-21): the KL leash now actually trains.** In the first version `probs` was computed
inside a `torch.no_grad()` block, so the KL term `Σ pᵢ·(log pᵢ − log pᵢ_ref)` had gradient
`Σ pᵢ·∇log pᵢ = ∇(Σ pᵢ) = ∇1 = 0` — the `beta·KL` leash contributed nothing to the update. It did
not show in the 300-step run (tiny lr, few steps) but matters over a long run, where the leash is
what stops reward-hacking. `probs = logp.exp()` is now kept outside `no_grad` so it carries the
gradient; a startup check backprops the KL term alone and asserts the gradient norm is non-zero
(measured 0.115). The move sampler still uses a detached copy.

### Longer run, honestly evaluated: 3000 GRPO steps gave no gain (2026-12-21)

Ran a proper long GRPO run from the v2 model (3000 steps, batch 16, lr 1e-5, beta 0.02, judge
Stockfish depth 10) on the GPU, with the KL fix above and a rebuilt evaluation. The evaluation now:
clamps each position's cp-loss to 1000; reports median and blunder-rate (chosen move loses >200cp),
not just the mean; grades at depth 12 (different from the depth-10 training judge); keeps separate
val (for picking the checkpoint) and test (for the reported number) sets; and — the decisive
measure — a **paired, deterministic** comparison of the pre-RL model against the RL model on the
same 1000 positions, with Stockfish's hash cleared on every call so the number carries no noise
(verified: a model against itself scores 1000/1000 identical, 0.0cp).

**Result: no improvement.** On that paired test the RL model leaves the move unchanged in 721/1000
positions; of the 279 it changes, 119 are better and 155 worse, a net **−7.6cp (slightly worse)**.
A 40-game match vs Skill-0 Stockfish was 10.0 (pre-RL) vs 9.5 (RL) — a difference far inside the
noise. Across the run, KL drifted to ~0.3 while held-out cp-loss never moved: a near-random walk,
not learning.

**Why:** the model already plays Stockfish's top move in most positions (median cp-loss 0), so most
randomly-drawn training positions carry almost no signal while still nudging the weights around.
Per-move Stockfish GRPO on *human-game* positions therefore mostly wanders. The fix is not to turn
lr/beta knobs (that only rescales the noise) but to **train on positions that actually discriminate**
— a pool of positions where the model blunders, including positions from its own games against
Stockfish. That is the next run, still plain GRPO. The pre-RL v2 model remains the one served on the
page; the RL checkpoints (`chess_gpt_rl.pt`, `chess_gpt_rl_best.pt`) are kept for comparison but not
shipped.

### Second run on a hard-position pool: still no gain (2026-12-21)

Followed the plan above. Built a 5000-position **hard pool** — 3500 positions from human games
where the v2 model's top move loses >50cp to Stockfish, plus 1500 positions from the model's *own*
games against Stockfish (the distribution it meets in play; median loss 217cp). Re-ran the exact
same GRPO loop and hyperparameters, changing only the training diet: 80% pool, 20% random. Fresh
from v2; held-out eval and the paired test stayed on random positions.

**Result: still no gain.** Paired (800 random positions): unchanged 594, better 98, worse 106, net
**−3.0cp** (run 1 was −7.6cp — less bad, still negative and inside the noise). 40-game match 11.5
(v2) vs 10.5 (pool-RL). KL drifted even further, to ~0.66 (run 1 peaked ~0.3): the harder positions
give bigger gradients and so *more* drift, not more learning.

A diagnostic explains why plain on-policy GRPO struggles here: in the hard positions, the policy's
argmax equals Stockfish's best in only 6% of cases, and it puts a median 6.3% probability on the
best move, so a 12-sample group contains that best move only ~52% of the time. Even when it is
sampled, one weak sample competes with eleven others, so the push toward it is faint and does not
transfer to held-out positions — the net effect is a drift-dominated random walk. The lever is not
lr/beta tuning but a more direct teacher signal (supervised distillation of Stockfish's best move),
which is the step being considered next.

### Distillation attempt 1 overfit (2026-12-21)

Switched approach: distill Stockfish into the model by plain cross-entropy — label 10,000 positions
(the 5000 hard pool + 5000 random) with Stockfish's best move at depth 12, then fine-tune v2 to
predict them. First attempt (lr 1e-4, full-vocabulary cross-entropy, early-stopping on a
150-position held-out cp-loss) **overfit** and came out weaker: train loss fell 2.6 → 0.04 (it was
memorising the 10k game-prefixes), the selected checkpoint changed 41% of held-out moves, and the
decisive measures were negative — paired −18.4cp on 800 positions (146 better, 170 worse) and a
40-game match of 4.0 vs v2's 12.5. The held-out cp-loss *looked* better (100 vs 113), but that was
selection on a noisy set (±8cp over 12 looks reliably picks the luckiest checkpoint). Lessons for
attempt 2: much lower lr, cross-entropy over the ~30 *legal* moves only (full-vocab CE drags on all
10,433 rows of the tied embedding, perturbing how the model reads every history), a KL anchor to v2
on untouched positions, and checkpoint selection on the paired metric rather than the small cp-loss
set. The pre-RL v2 model remains the one served on the page.

### Distillation attempt 2 (anchored): no change, no harm (2026-12-21)

Applied every lesson: cross-entropy over the ~30 legal moves only, lr 1e-5, a KL anchor to a frozen
v2 on random positions (beta 1.0), and checkpoint selection on the paired metric (400-position set)
instead of the cp-loss mean. This behaved: the anchor held KL near 0.01–0.03 and the model changed
only ~10% of held-out moves (attempt 1 changed 41%). But it did not improve either — the best
checkpoint scores paired −3.2cp on 800 positions (39 better, 42 worse) and a 40-game match **tied
8.0 vs 8.0**. The ship rule (better−worse > 2·√changed *and* match ≥ v2) returned **False**, so
nothing was shipped. The selection curve tells the whole story: lightly trained it matches v2,
trained more it drifts net-negative — every point on the trade-off is ≤ v2.

### Conclusion: per-move supervision does not lift this model

Four rigorous runs — GRPO on random positions, GRPO on a hard-position pool, plain distillation,
anchored distillation — all land at or below the supervised v2 model on a zero-noise paired metric
and a 40-game match. The measured reason: v2 already plays Stockfish's top move in most positions
(median cp-loss 0), the mistakes that remain are scattered and hard, and nudging the policy toward
single best moves (whether by sampling or by label) either does nothing (when anchored) or degrades
general play (when not). The remaining lever to make it genuinely stronger is **look-ahead** — an
AlphaZero-style search that uses this network as its move prior — which is a larger project and
outside the "simple, explainable" scope of these notebooks. **v2 stays the engine served on the
page.** The RL/distillation work, its honest negative result, and the evaluation harness (paired,
deterministic, clamped) are kept as a documented experiment.

## Home page: a to-scale parameter map — `index.html` (2026-12-23)

Added the model's dimensions to the hero and a "Where the 7.7 million parameters live" section, in
the spirit of bbycroft.net/llm — a flat, to-scale map rather than a 3D walkthrough, to match the
page's hand-built feel.

- **Hero read-out.** A monospace, nanoGPT-style config line — `n_layer 6 · n_head 8 · n_embd 256 ·
  vocab 10,433 · context 160 · 7,727,041 parameters` — followed by a thin, full-width stacked bar
  (drawn to scale) that links down to the full map. "context 160" is deliberately in tokens (plies),
  not moves.
- **Proportional band + legend.** One full-width bar whose segment widths are each group's true
  share of the 7,727,041 parameters: token embedding 34.6%, six transformer blocks 61.3% (shown with
  six internal dividers), board features 3.5%, and positions + final norm + head bias 0.7%. The
  legend gives the exact count and a plain description for each.
- **"Inside one block" schematic.** The single 788,992-parameter block that repeats six times, drawn
  to scale: Q/K/V and the output projection as four 256×256 squares, the MLP as a tall `ff1`
  (256→1024) and a wide `ff2` (1024→256) at the same scale — so the eye sees that two-thirds of every
  block is the MLP — with the two LayerNorms shown deliberately oversized and labelled as such.
- **Weight-tying is stated honestly.** `tok_emb` and `head.w` are byte-identical in the export
  (verified), so the embedding matrix is drawn once and the read-out is described as that same matrix
  "turned around"; the 7.7M total counts those 2.67M weights once. `head.b` (10,433) is its own item.
- **Verification.** A node check re-derives every figure from `model.json` and confirms the page's
  hardcoded numbers match the model exactly (per-group and total = 7,727,041), that the four bar
  widths sum to 100%, and that `tok_emb == head.w`. Rendered headless at 1040px and 700px to confirm
  the layout and the sub-860px reflow. The section is static markup, so it paints before the model
  loads.

## Home page: tokens-are-moves, made explicit — `index.html` (2026-12-22)

Reworked the play page to make unmistakable that this model's tokens are **chess moves in
notation, not text**, and to read as a hand-built project rather than a generated page.

- **Hero** now leads with the point: a language model splits words into word-pieces; this one's
  vocabulary is 10,433 tokens and nearly every one is a whole chess move — one move in notation
  (`e4`, `Nf3`, `O-O`) is one token.
- **New "What the model actually reads" section** — a live, chat-style token window below the board.
  It shows the exact input tape for the game in progress: the `<s>` start token (a centred, dashed
  "system" bubble) followed by one bubble per move — your moves right-aligned, the model's
  left-aligned — each showing the SAN, its **index in the vocabulary** (e.g. `Nf3 #1829`), and a
  plain-English gloss (`White knight g1→f3`). Makes concrete that `Nf3` is one indivisible symbol,
  not the characters N/f/3. Built from `game.history({verbose})` + the model's `stoi`; `renderTape()`
  is called from the existing `render()`, so it updates every move. Verified in node that real
  openings resolve to true vocab ids (not `<unk>`) and that glosses read correctly, and rendered the
  populated window headless to confirm the layout.
- **Copy + footer** rewritten plainer and more specific (real figures: 7.7M params, 6 layers, 8
  heads, 256 dims), with a subtle, unobtrusive note that the browser forward pass is a few hundred
  lines of plain JavaScript with no libraries, written by hand after Karpathy's *Let's build GPT*.

## Live "look inside" subpage — `insight.html` (2026-12-22)

Ported the interpretability views from `Chess_GPT_Insight.ipynb` to a new browser page linked from
the play page ("Look inside the model →"). It runs on the same in-browser v2 model, with no engine
and no extra downloads. You step through a famous game (Morphy's 1858 Opera Game) and at every
position see three live views:

- **What it looks at** — the attention from the decision step (any of the 6 layers, a slider),
  shaded onto the destination square of each past move.
- **What it considers** — every legal move's probability painted onto the square it moves to, plus
  the ranked shortlist.
- **How the decision forms** — the logit lens: the probability the model puts on its eventual move
  after each of the 6 blocks, as a small bar chart, with the top move at each depth.

Implementation: one new exported function `nextLogitsFull()` in `gpt.js` — the same forward pass as
`nextLogits()` but it also returns each layer's decision-step attention and the output head applied
to the residual after every block (the logit lens). The play page's hot path (`nextLogits`) is
untouched. Verified in node against the live model: `nextLogitsFull`'s final logits match
`nextLogits` exactly (max diff 0.0), attention rows sum to 1, and all 33 plies of the game render
without error. The linear-probe "world model" view stays in the notebook for now (it needs trained
probe weights shipped alongside the model).

## Transformer-pipeline view on `insight.html` (2026-12-22)

Added a fourth, full-width section to the "look inside" page — a live, clickable architecture
diagram in the spirit of poloclub's *Transformer Explainer*, but for this model and this move.
Driven by the same game stepper, so one position feeds every view. Left to right it shows:

- **Input → Embed** — the three things summed into the move's input vector, as bars sized by their
  L2 norm: the move token, its board position, and (v2 only) the board. The board vector is a sum of
  66 learned square/side/castling vectors, so it is the largest by construction — captioned as such,
  since the bar measures size, not importance. This is the one view the GPT-2 explainer has no
  analogue for: our model is literally handed the board.
- **Six transformer blocks** — each shows how hard its attention sub-block (‖sa‖) and its MLP (‖ff‖)
  push the residual stream, on a shared scale, plus the logit-lens top move and confidence so far.
  Click a block to open its detail.
- **Block detail** — an 8-head × T attention heatmap at the decision step: each row a head, each
  column a past move (with the `⟨s⟩` start token shown as its own first column, because heads often
  "park" their attention there — a known sink, shown honestly rather than normalised away). Plus the
  MLP's activity (fraction of the 1024 hidden units with pre-activation above zero).
- **Read-out** — final LayerNorm + head → the softmax over legal moves.

Implementation: extended `nextLogitsFull()` **in place** (no third copy of the forward pass) to also
return, at the decision position: the per-head attention rows (`attnHeads`), the token/position/board
embedding norms (`emb`), each block's `‖sa‖`/`‖ff‖`/`‖x‖` and MLP activity (`blocks`). `insight.html`
now caches one forward pass per ply and reads the move ranking off those same logits, so the layer
slider, overlay toggle and block clicks redraw with no recompute (previously every tick ran two full
forward passes). Added an optional `#ply=N` deep-link. Verified: (1) node — final logits still match
`nextLogits` exactly, every per-head row sums to 1, the per-head mean equals the old `attnLast`, and
all plies incl. ply 0 (T=1) render without throwing; (2) PyTorch — `‖sa‖`, `‖ff‖` and the MLP active
fraction at the decision step match forward hooks on `chess_gpt_v2.pt` to two decimals (e.g. block 1
`sa=0.12 ff=4.92 act=24%`); (3) browser — rendered headless (Chrome), the in-browser trace reproduces
the same numbers and the heatmap/bars draw correctly. One observation the view makes visible: early
blocks move the stream mostly through the MLP (block 1 `‖ff‖≈5` vs `‖sa‖≈0.1`), and MLP activity
falls with depth (24% → 6%).

## Looking inside the model — `Chess_GPT_Insight.ipynb` (2026-12-21)

A new, self-contained interpretability notebook that opens up the trained v2 model (no retraining,
no chess engine). It runs top to bottom with 0 errors and renders its visuals as inline SVG boards.
Four views:

- **Attention** — which earlier moves the model consults when choosing its move, shaded onto the
  board (recomputed by hand because the fused attention op hides the weights).
- **Move-probability heatmap** — the model's whole shortlist painted onto the destination squares.
- **Logit lens** — the chosen move emerging block by block. On the sample Najdorf, the favourite
  move Be3 climbs 0.9% → 2.8% → 22.8% → 58.5% through the middle layers, i.e. the decision forms
  with depth.
- **World-model probes** — linear probes on the hidden state at the move-decision step, over 1,500
  real positions, testing what is *linearly* decodable:

  | concept (test accuracy) | best layer | majority baseline |
  | --- | --- | --- |
  | opponent's attack map (64 squares) | **86.6%** | 59.0% |
  | side to move in check | 100.0% | 97.0% |
  | ahead in material (control) | 89.3% | 89.3% |

  The attack map reads out far above chance, even though the model is only ever shown static piece
  placement, never what-attacks-what: it has built an internal representation of threats. Material,
  used as a control, sits at baseline — a reminder the probes measure what is linearly decodable, not
  everything the model "knows". The notebook also draws the model's internal "danger map" beside the
  true one for the sample position.

The move-probability heatmap and the attention overlay are the two views worth porting into the web
page later (both run in the forward pass the page already does).

## Not yet verified

- Whether GRPO trained on a *hard-position pool* (positions where the model blunders, plus positions
  from its own games vs Stockfish) lowers centipawn-loss — the next run. (A plain 3000-step run on
  random human-game positions did not; see above.)
- The Google Drive path (it only runs on Colab).
- Mixed precision in v2 (GPU only).
