# tiny-lichess (Elite 2200 and above)

Strong-player Lichess games as **one line of moves** each, in standard algebraic
notation (SAN) — then enriched with our own derived layer. **One move is one token.**

## Files

| File | Description |
| --- | --- |
| `games.txt` | Raw corpus: one game per line, moves space-separated (SAN), ~318 MB |
| `openings.csv` | **Our ECO classification**: `game_id, n_plies, eco, opening, opening_plies` |
| `move_vocab.json` | **Our tokenizer**: `stoi`/`itos` over 3 special tokens + every distinct move |
| `games_encoded.npy` | Every game pre-encoded as `<s> id id …` (flat `uint16`) |
| `game_offsets.npy` | `int32[n_games+1]`; game `g` = `games_encoded[offsets[g]:offsets[g+1]]` |
| `split.npy` | `uint8[n_games]`; fixed 95/5 train/val split (0=train, 1=val), seed 1337 |

## What's ours

The games are the public-domain **Lichess Elite** set (credited below). The derived
layer — opening labels, the move-level tokenizer, the pre-encoded integer corpus and the
reproducible split — is produced by `scripts/enrich_games.py` in the repo and regenerates
on every refresh. The opening labels are matched against the CC0
[Lichess chess-openings](https://github.com/lichess-org/chess-openings) book.

## Provenance

Built from the **Lichess Elite Database** (compiled by nikonoel from public
[lichess.org](https://lichess.org) games), using the three most recent published months
(one player 2400+, opponent 2200+, bullet removed).

## Updates

Refreshed **automatically every quarter** by a GitHub Actions workflow that rebuilds
`games.txt`, regenerates the derived layer, and publishes a new version. See
`scripts/` and `.github/workflows/refresh-tiny-lichess.yml` in the repo.

## Quick start

```python
import json, numpy as np
base = '/kaggle/input/tiny-lichess/'
enc  = np.load(base + 'games_encoded.npy')   # all games as <s> id id ...
off  = np.load(base + 'game_offsets.npy')    # game g = enc[off[g]:off[g+1]]
itos = json.load(open(base + 'move_vocab.json'))['itos']
g = enc[off[0]:off[1]]
print(' '.join(itos[i] for i in g[1:]))      # first game, back to SAN
```

## Links

- Code & notebooks: https://github.com/fanbyprinciple/little-chess-transformer
- Live demo: https://fanbyprinciple.github.io/little-chess-transformer/
- Source: https://database.nikonoel.fr

## License

CC0-1.0. The underlying Lichess games are public-domain (CC0); please credit lichess.org
and the Lichess Elite Database compilation.
