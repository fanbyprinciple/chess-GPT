# tiny-lichess (Elite 2200 and above)

A compact, training-ready chess corpus: strong-player Lichess games stored as
**one line of moves** each, in standard algebraic notation (SAN). No PGN headers, no
clocks, no engine evaluations — just the moves. **One move is one token.**

## File

| File | Size | Description |
| --- | --- | --- |
| `games.txt` | ~318 MB | One game per line; moves separated by single spaces |

Example line (a full game):

```
e4 e5 Nf3 Nc6 Bb5 g6 O-O Bg7 c3 a6 Ba4 d6 d3 Ne7 d4 O-O Re1 b5 ...
```

## Provenance

Built from the **Lichess Elite Database** (compiled by nikonoel from public
[lichess.org](https://lichess.org) games), using the three most recent published
months. The Elite Database keeps only games where one player is rated 2400+ and the
opponent 2200+, bullet removed.

## Updates

Refreshed **automatically every quarter** by a GitHub Actions workflow that rebuilds
this file from the latest Elite months and publishes a new version. See
`scripts/build_tiny_lichess.py` and `.github/workflows/refresh-tiny-lichess.yml` in the
repo.

## Quick start

```python
games = [line.split() for line in open('/kaggle/input/tiny-lichess/games.txt')]
vocab = sorted({mv for g in games for mv in g})   # ~10k distinct move-tokens
print(len(games), 'games;', len(vocab), 'move-tokens')
```

## Links

- Code & notebooks: https://github.com/fanbyprinciple/little-chess-transformer
- Live demo: https://fanbyprinciple.github.io/little-chess-transformer/
- Source: https://database.nikonoel.fr

## License

CC0-1.0. The underlying Lichess games are public-domain (CC0); please credit
lichess.org and the Lichess Elite Database compilation.
