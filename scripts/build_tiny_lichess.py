#!/usr/bin/env python3
"""Rebuild kaggle_dataset/games.txt from the most recent published months of the
Lichess Elite Database (https://database.nikonoel.fr). Pure standard library.

Run by .github/workflows/refresh-tiny-lichess.yml, which then publishes the folder
as a new version of the Kaggle dataset `fanbyprinciple/tiny-lichess`.

Output: one game per line, moves separated by single spaces, standard algebraic
notation (SAN) — exactly the format the training notebook expects.
"""
import io
import os
import re
import sys
import zipfile
import urllib.request
from datetime import date

N_MONTHS = 3          # keep the dataset to the 3 most recent published months
MIN_PLIES = 10        # drop games abandoned after a few moves
MIN_GAMES = 100_000   # refuse to publish a suspiciously small rebuild

HERE = os.path.dirname(os.path.abspath(__file__))
OUT_DIR = os.path.join(HERE, "..", "kaggle_dataset")
DATA_FILE = os.path.join(OUT_DIR, "games.txt")
URL = "https://database.nikonoel.fr/lichess_elite_{}.zip"

# everything in PGN movetext that is not a move: {comments} (variations) $NAGs move-numbers results
NOT_A_MOVE = re.compile(r"\{[^}]*\}|\([^)]*\)|\$\d+|\d+\.+|1-0|0-1|1/2-1/2|\*")
HEADER = re.compile(r'\[(\w+) "(.*)"\]')


def recent_months(n_try=8):
    """The last `n_try` calendar months (excluding the current one), newest first."""
    y, m = date.today().year, date.today().month
    out = []
    for _ in range(n_try):
        m -= 1
        if m == 0:
            y, m = y - 1, 12
        out.append(f"{y:04d}-{m:02d}")
    return out


def clean_moves(movetext):
    return [tok.rstrip("?!") for tok in NOT_A_MOVE.sub(" ", movetext).split()]


def read_pgn(lines):
    headers, movetext = {}, []
    for line in lines:
        line = line.strip()
        if line.startswith("["):
            if movetext:  # a header after movetext means a new game started
                yield headers, " ".join(movetext)
                headers, movetext = {}, []
            m = HEADER.match(line)
            if m:
                headers[m.group(1)] = m.group(2)
        elif line:
            movetext.append(line)
    if movetext:
        yield headers, " ".join(movetext)


def wanted(headers):
    # normal chess from the normal starting position only (matches the original build)
    return "FEN" not in headers and headers.get("Variant", "Standard") == "Standard"


def fetch_zip(month):
    """Download one month's zip to /tmp; raise if the month is not published."""
    tmp = f"/tmp/lichess_elite_{month}.zip"
    req = urllib.request.Request(URL.format(month), headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=180) as r, open(tmp, "wb") as f:
        while chunk := r.read(1 << 20):
            f.write(chunk)
    if not zipfile.is_zipfile(tmp):  # the site serves an HTML page for unknown months
        os.remove(tmp)
        raise ValueError("not published (response was not a zip)")
    return tmp


def main():
    os.makedirs(OUT_DIR, exist_ok=True)

    chosen = []
    for month in recent_months():
        if len(chosen) >= N_MONTHS:
            break
        try:
            chosen.append((month, fetch_zip(month)))
            print(f"downloaded {month}")
        except Exception as e:
            print(f"skip {month}: {e}")

    if not chosen:
        sys.exit("ERROR: could not download any Lichess Elite month")

    kept = 0
    with open(DATA_FILE + ".tmp", "w", encoding="utf-8") as out:
        for month, zip_path in chosen:
            with zipfile.ZipFile(zip_path) as z:
                for name in z.namelist():
                    if not name.endswith(".pgn"):
                        continue
                    with io.TextIOWrapper(z.open(name), encoding="utf-8", errors="replace") as pgn:
                        for headers, movetext in read_pgn(pgn):
                            if not wanted(headers):
                                continue
                            moves = clean_moves(movetext)
                            if len(moves) >= MIN_PLIES:
                                out.write(" ".join(moves) + "\n")
                                kept += 1
            print(f"{month}: {kept} games kept so far")

    if kept < MIN_GAMES:
        os.remove(DATA_FILE + ".tmp")
        sys.exit(f"ERROR: only {kept} games (< {MIN_GAMES}); refusing to publish")

    os.replace(DATA_FILE + ".tmp", DATA_FILE)
    months = ",".join(m for m, _ in chosen)
    print(f"wrote {kept} games from {months} to {DATA_FILE}")

    out_path = os.environ.get("GITHUB_OUTPUT")
    if out_path:
        with open(out_path, "a") as f:
            f.write(f"months={months}\n")
            f.write(f"games={kept}\n")


if __name__ == "__main__":
    main()
