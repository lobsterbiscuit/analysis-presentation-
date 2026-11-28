
import csv
import io
import random
from pathlib import Path

import chess.pgn
import requests
import zstandard as zstd

from lichess_collect import extract_game

YEAR = 2025
TARGET_GAMES = 1000

# Number of eligible games considered per month.
# Increase this for a broader random sample.
POOL_PER_MONTH = 3000

SEED = 42
OUTPUT_DIR = Path("lichess_results")


def collect_month(month, target, rng):
    url = (
        "https://database.lichess.org/standard/"
        f"lichess_db_standard_rated_{YEAR}-{month:02d}.pgn.zst"
    )

    reservoir = []
    eligible = 0
    scanned = 0

    print(f"\nCollecting {YEAR}-{month:02d}")

    with requests.get(
        url,
        stream=True,
        timeout=(30, 300),
        headers={"Accept-Encoding": "identity"}
    ) as response:

        response.raise_for_status()
        response.raw.decode_content = False

        with zstd.ZstdDecompressor().stream_reader(
            response.raw
        ) as reader:
            with io.TextIOWrapper(
                reader,
                encoding="utf-8",
                errors="replace"
            ) as stream:

                while eligible < POOL_PER_MONTH:
                    game = chess.pgn.read_game(stream)

                    if game is None:
                        break

                    scanned += 1
                    extracted = extract_game(game)

                    if extracted is None:
                        continue

                    group, rows = extracted
                    eligible += 1

                    item = (rows, game.accept(
                        chess.pgn.StringExporter(
                            headers=True,
                            variations=False,
                            comments=True
                        )
                    ))

                    if len(reservoir) < target:
                        reservoir.append(item)
                    else:
                        j = rng.randrange(eligible)

                        if j < target:
                            reservoir[j] = item

    print(
        f"Scanned {scanned:,}; "
        f"eligible {eligible:,}; "
        f"selected {len(reservoir)}"
    )

    return reservoir


def main():
    rng = random.Random(SEED)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    csv_path = OUTPUT_DIR / f"moves_{YEAR}_year.csv"
    pgn_path = OUTPUT_DIR / f"games_{YEAR}_year.pgn"

    base, extra = divmod(TARGET_GAMES, 12)
    allocation = [
        base + (1 if m < extra else 0)
        for m in range(12)
    ]

    selected = []

    for month in range(1, 13):
        games = collect_month(
            month,
            allocation[month - 1],
            rng
        )
        selected.extend(games)

    if not selected:
        raise RuntimeError("No eligible games collected.")

    with csv_path.open(
        "w", newline="", encoding="utf-8"
    ) as file:
        writer = csv.DictWriter(
            file, fieldnames=selected[0][0][0].keys()
        )
        writer.writeheader()

        for rows, _ in selected:
            writer.writerows(rows)

    with pgn_path.open("w", encoding="utf-8") as file:
        for _, pgn in selected:
            file.write(pgn + "\n\n")

    print(f"\nFinished: {len(selected)} games")
    print(f"Moves CSV: {csv_path}")
    print(f"Games PGN: {pgn_path}")


if __name__ == "__main__":
    main()
