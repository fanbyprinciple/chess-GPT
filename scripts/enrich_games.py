#!/usr/bin/env python3
"""Add our own derived layer on top of the raw tiny-lichess move-lists.

From `games.txt` (one SAN game per line) this produces, all computed by us:

  openings.csv        one row per game: game_id, n_plies, eco, opening, opening_plies
                      (ECO code + opening name, matched against the CC0 Lichess
                      chess-openings book in scripts/eco/*.tsv)
  move_vocab.json     the move -> integer-id tokenizer for this corpus
                      (3 special tokens + every distinct move, sorted)
  games_encoded.npy   every game encoded as <s> id id id ...  (uint16, one flat array)
  game_offsets.npy    int32[n_games+1]; game g is games_encoded[offsets[g]:offsets[g+1]]
  split.npy           uint8[n_games]; 0 = train, 1 = validation (seed 1337, 5% val)

These are a reproducible transform of the games — our processing contribution — while
the underlying games remain the public-domain Lichess Elite set (credited in the README).

Usage: python enrich_games.py [--games games.txt] [--eco scripts/eco] [--out kaggle_dataset]
"""
import argparse
import csv
import glob
import json
import os
import re

import numpy as np

SPECIAL = ["<pad>", "<s>", "<unk>"]
VAL_FRACTION = 0.05
SEED = 1337
_NUM = re.compile(r"\d+\.")


def load_eco(eco_dir):
    """move-sequence tuple -> (eco, name), plus the deepest sequence length."""
    book, max_depth = {}, 0
    for path in sorted(glob.glob(os.path.join(eco_dir, "*.tsv"))):
        with open(path, encoding="utf-8") as f:
            next(f, None)  # header
            for line in f:
                parts = line.rstrip("\n").split("\t")
                if len(parts) < 3:
                    continue
                eco, name, pgn = parts[0], parts[1], parts[2]
                sans = tuple(t for t in _NUM.sub("", pgn).split() if t and t != "...")
                if sans:
                    book[sans] = (eco, name)
                    max_depth = max(max_depth, len(sans))
    return book, max_depth


def classify(moves, book, max_depth):
    """Longest known opening prefix of this game -> (eco, name, depth)."""
    for length in range(min(len(moves), max_depth), 0, -1):
        hit = book.get(tuple(moves[:length]))
        if hit:
            return hit[0], hit[1], length
    return "", "", 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--games", default="kaggle_dataset/games.txt")
    ap.add_argument("--eco", default=os.path.join(os.path.dirname(__file__), "eco"))
    ap.add_argument("--out", default="kaggle_dataset")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    book, max_depth = load_eco(args.eco)
    print(f"loaded {len(book)} opening sequences (max depth {max_depth} plies)")

    # pass 1: vocabulary + sizes
    moves_seen = set()
    total_plies = n_games = 0
    with open(args.games, encoding="utf-8") as f:
        for line in f:
            mv = line.split()
            if not mv:
                continue
            moves_seen.update(mv)
            total_plies += len(mv)
            n_games += 1
    vocab = SPECIAL + sorted(moves_seen)
    stoi = {m: i for i, m in enumerate(vocab)}
    start_id = stoi["<s>"]
    if len(vocab) > 65535:
        raise SystemExit(f"vocab {len(vocab)} exceeds uint16 range")
    print(f"{n_games:,} games, {total_plies:,} moves, vocab {len(vocab):,}")

    # pass 2: encode, offsets, opening classification
    enc = np.empty(total_plies + n_games, dtype=np.uint16)  # +1 <s> per game
    offsets = np.zeros(n_games + 1, dtype=np.int32)
    pos = 0
    with open(args.games, encoding="utf-8") as f, \
         open(os.path.join(args.out, "openings.csv"), "w", newline="", encoding="utf-8") as oc:
        w = csv.writer(oc)
        w.writerow(["game_id", "n_plies", "eco", "opening", "opening_plies"])
        g = 0
        for line in f:
            mv = line.split()
            if not mv:
                continue
            enc[pos] = start_id
            pos += 1
            for m in mv:
                enc[pos] = stoi[m]
                pos += 1
            offsets[g + 1] = pos
            eco, name, depth = classify(mv, book, max_depth)
            w.writerow([g, len(mv), eco, name, depth])
            g += 1
            if g % 100000 == 0:
                print(f"  {g:,} games processed")

    # deterministic train/val split by whole game
    rng = np.random.default_rng(SEED)
    perm = rng.permutation(n_games)
    n_val = int(round(VAL_FRACTION * n_games))
    split = np.zeros(n_games, dtype=np.uint8)
    split[perm[:n_val]] = 1

    json.dump(
        {"pad": 0, "start": start_id, "unk": stoi["<unk>"],
         "size": len(vocab), "itos": vocab, "stoi": stoi},
        open(os.path.join(args.out, "move_vocab.json"), "w"),
    )
    np.save(os.path.join(args.out, "games_encoded.npy"), enc)
    np.save(os.path.join(args.out, "game_offsets.npy"), offsets)
    np.save(os.path.join(args.out, "split.npy"), split)

    import collections
    tagged = sum(1 for _ in open(os.path.join(args.out, "openings.csv"))) - 1
    print(f"wrote openings.csv ({tagged:,} rows), move_vocab.json, "
          f"games_encoded.npy ({enc.nbytes/1e6:.0f} MB), game_offsets.npy, split.npy "
          f"({n_val:,} val / {n_games - n_val:,} train)")


if __name__ == "__main__":
    main()
