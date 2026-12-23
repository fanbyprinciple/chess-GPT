# Chess GPT

A small GPT that learned chess by reading the move lists of elite Lichess games, and a web page
where you can play against it. The model runs entirely in the browser.

**Play it:** https://fanbyprinciple.github.io/little-chess-transformer/

It is Andrej Karpathy's [*Let's build GPT*](https://www.youtube.com/watch?v=kCc8FmEb1nY) notebook
with three things changed: the dataset (Shakespeare → Lichess games), the encoder (one token per
character → one token per move), and what you do with it at the end (generate text → predict the
next move of a game).

> **The weights in `model/` right now are a placeholder**: a 0.9 M parameter v2 model trained for
> 18 minutes on a laptop CPU, there so the page works. It plays real openings and then falls apart.
> Train the full-size model on Colab (below) and replace the two files.

There are two notebooks:

- **`Chess_GPT.ipynb` (v1)** follows the lecture step by step. The model sees only the list of moves.
- **`Chess_GPT_v2.ipynb` (v2)** is the one to train. The model is also shown the board before every
  move, and the training loop is modernised. Same data, same size, same number of steps: v2 picked
  the move actually played 28% of the time against v1's 24%, and its unfiltered top choice was a
  legal move 76% of the time against 53%. Details in [CHANGES.md](CHANGES.md).

## How it works

- **Data.** The [Lichess Elite Database](https://database.nikonoel.fr/): rated standard games where
  one player is 2400+ and the other 2200+, bullet excluded. About 290,000 games a month. The
  notebook can also keep grandmaster games only (`TITLES = 'either'` or `'both'`).
- **Tokens.** Every move in standard notation (`e4`, `Nf3`, `O-O`, `exd5`, `Qxf7#`) is one token.
  A game is `<s> e4 e5 Nf3 ...`.
- **Model.** The decoder-only transformer from the lecture. In v2 each step also receives the board:
  what is on each of the 64 squares, whose move it is, and the castling rights.
- **Playing.** The model outputs a probability for every move in its vocabulary. The page (and the
  notebook) keep only the moves that are legal in the current position and pick one. That
  legality filter is the only chess rule the model is given; everything else is learned from text.

The model predicts what strong players usually play next. It does not calculate, so expect good
openings and tactical blunders later on.

## Files

| File | What it is |
| --- | --- |
| `Chess_GPT_v2.ipynb` | The notebook to train with: download, board features, train, predict, play, export. Made for Google Colab. |
| `Chess_GPT.ipynb` | v1: the lecture notebook retargeted to chess, with all the step-by-step cells. |
| `index.html` | The page: board, controls, and the panels that show what the model was thinking. |
| `gpt.js` | The model's forward pass in plain JavaScript (no ML library). Runs v1 and v2 models. |
| `features.js` | The board description a v2 model is given, computed in the browser. |
| `model/model.json` | Hyperparameters, the move vocabulary, and an index of the weights. |
| `model/model.bin` | The weights as 16-bit floats. |
| `CHANGES.md` | Every change made to the original notebook, why, and what was measured. |
| `vendor/chess.js` | [chess.js](https://github.com/jhlywa/chess.js) 1.4.0 (BSD-2-Clause), for the rules of chess. |

## Train your own model and put it on the page

1. Open [`Chess_GPT_v2.ipynb` in Google Colab](https://colab.research.google.com/github/fanbyprinciple/little-chess-transformer/blob/main/Chess_GPT_v2.ipynb)
   (or [v1](https://colab.research.google.com/github/fanbyprinciple/little-chess-transformer/blob/main/Chess_GPT.ipynb)).
2. `Runtime → Change runtime type → T4 GPU`, then `Runtime → Run all`. Allow access to Google
   Drive when asked: training progress is saved there every 500 steps, so if the session
   disconnects you reconnect, `Run all` again, and it carries on from the last save.
3. The last cell writes `model.json` and `model.bin`, copies them to `MyDrive/chess_gpt/` and
   offers them as downloads.
4. Replace the two files in `model/` with them, commit, and push to `main` and `gh-pages`
   (`git push origin main main:gh-pages`). The page is served from `gh-pages` and works out by
   itself whether the model is v1 or v2.

To change how much data is used, edit `MONTHS` in the data cell. To change the size of the model,
edit the hyperparameters at the top of the training cell.

## Run the page locally

Browsers will not load the model from a `file://` URL, so serve the folder:

```
python3 -m http.server 8000
```

and open http://localhost:8000/.

## Credits

- Andrej Karpathy for the lecture and the original notebook.
- The Lichess Elite Database, built from the [Lichess open database](https://database.lichess.org/) (CC0).
- chess.js by Jeff Hlywa.
