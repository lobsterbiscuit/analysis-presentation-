"""Stream Lichess rated games and extract 10+0 games with move clocks.

Install: pip install requests zstandard python-chess
Run:     python lichess_collect.py
Edit TARGET_GAMES below to scale from 100 to 10000.
"""

import csv
import io
from collections import Counter
from pathlib import Path

import chess
import chess.pgn
import requests
import zstandard as zstd

# ----- SETTINGS -----
#MONTH = "2025-01"                   # A published Lichess archive month
TARGET_GAMES = 1000                # Change to 10_000 after testing
BALANCE_RATINGS = False              # True -> equal quotas across five groups
MIN_RATING = 800
OUTPUT_DIR = Path("lichess_results")

#URL = (
#    "https://database.lichess.org/standard/"
#    f"lichess_db_standard_rated_{MONTH}.pgn.zst"
#)

RATING_GROUPS = ("800-1199", "1200-1599", "1600-1999", "2000-2399", "2400+")


def rating_group(average):
    if average < 1200:
        return "800-1199"
    if average < 1600:
        return "1200-1599"
    if average < 2000:
        return "1600-1999"
    if average < 2400:
        return "2000-2399"
    return "2400+"


def extract_game(game):
    """Return (group, move_rows) for an eligible game, otherwise None."""
    h = game.headers

    if h.get("TimeControl") != "600+0":
        return None
    if "Rated Rapid" not in h.get("Event", ""):
        return None
    if h.get("Variant", "Standard") != "Standard":
        return None
    if game.errors:
        return None

    try:
        white_elo = int(h["WhiteElo"])
        black_elo = int(h["BlackElo"])
    except (KeyError, ValueError):
        return None

    if min(white_elo, black_elo) < MIN_RATING:
        return None

    group = rating_group((white_elo + black_elo) / 2)
    board = game.board()
    time_left = {chess.WHITE: 600.0, chess.BLACK: 600.0}
    rows = []

    for ply, node in enumerate(game.mainline(), start=1):
        color = board.turn
        after = node.clock()  # [%clk ...] gives seconds after this move
        if after is None:
            return None

        before = time_left[color]
        elapsed = before - after  # Valid because increment is zero
        if elapsed < -0.01 or after < 0:
            return None

        rows.append({
            "game_id": h.get("Site", ""),
            "date": h.get("UTCDate", h.get("Date", "")),
            "rating_group": group,
            "player_color": "White" if color else "Black",
            "player_rating": white_elo if color else black_elo,
            "opponent_rating": black_elo if color else white_elo,
            "ply": ply,
            "move_number": board.fullmove_number,
            "move_san": board.san(node.move),
            "move_uci": node.move.uci(),
            "fen_before": board.fen(),
            "time_before_s": round(before, 1),
            "time_after_s": round(after, 1),
            "thinking_time_s": round(elapsed, 1),
            "result": h.get("Result", ""),
        })
        time_left[color] = after
        board.push(node.move)

    if not rows:
        return None
    return group, rows


def main():
    if BALANCE_RATINGS and TARGET_GAMES % len(RATING_GROUPS) != 0:
        raise ValueError("For balanced sampling, TARGET_GAMES must be divisible by 5.")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    csv_path = OUTPUT_DIR / f"moves{MONTH}.csv"
    pgn_path = OUTPUT_DIR / f"games{MONTH}.pgn"
    counts = Counter()
    scanned = 0
    saved = 0
    per_group = TARGET_GAMES // len(RATING_GROUPS)

    print(f"Streaming {URL}")
    print(f"Target: {TARGET_GAMES:,} games | Balanced: {BALANCE_RATINGS}")

    with requests.get(URL, stream=True, timeout=(30, 300),
                      headers={"Accept-Encoding": "identity"}) as response:
        response.raise_for_status()
        response.raw.decode_content = False
        with zstd.ZstdDecompressor().stream_reader(response.raw) as reader:
            with io.TextIOWrapper(reader, encoding="utf-8", errors="replace") as text_stream:
                with csv_path.open("w", newline="", encoding="utf-8") as csv_file, \
                     pgn_path.open("w", encoding="utf-8") as pgn_file:
                    writer = None

                    while saved < TARGET_GAMES:
                        game = chess.pgn.read_game(text_stream)
                        if game is None:  # End of archive
                            break
                        scanned += 1
                        if scanned % 2000 == 0:
                            print(f"Scanned {scanned:,} | Saved {saved:,}")

                        extracted = extract_game(game)
                        if extracted is None:
                            continue
                        group, rows = extracted
                        if BALANCE_RATINGS and counts[group] >= per_group:
                            continue

                        if writer is None:
                            writer = csv.DictWriter(csv_file, fieldnames=rows[0].keys())
                            writer.writeheader()
                        writer.writerows(rows)
                        pgn_file.write(game.accept(chess.pgn.StringExporter(
                            headers=True, variations=False, comments=True)))
                        pgn_file.write("\n\n")
                        saved += 1
                        counts[group] += 1
                        if saved % 100 == 0:
                            print(f"Saved {saved:,} games")

    print(f"Finished: {saved:,} games from {scanned:,} scanned")
    print(f"Ratings by average game Elo: {dict(counts)}")
    print(f"PGN: {pgn_path.resolve()}")
    print(f"CSV: {csv_path.resolve()}")
    if saved < TARGET_GAMES:
        print("Target not reached; try another month or disable rating balancing.")


if __name__ == "__main__":
    for i in range(1,10):
        MONTH = f"2025-0{i}"  
        URL = (
            "https://database.lichess.org/standard/"
            f"lichess_db_standard_rated_{MONTH}.pgn.zst"
        )
        main()

    MONTH = "2025-10"  
    URL = (
        "https://database.lichess.org/standard/"
        f"lichess_db_standard_rated_{MONTH}.pgn.zst"
    )
    main()

    MONTH = "2025-11"  
    URL = (
        "https://database.lichess.org/standard/"
        f"lichess_db_standard_rated_{MONTH}.pgn.zst"
    )
    main()

    MONTH = "2025-12" 
    URL = (
        "https://database.lichess.org/standard/"
        f"lichess_db_standard_rated_{MONTH}.pgn.zst"
    )
    main()