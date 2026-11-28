"""Collect rated 10+0 Lichess games with clocks. Based on user's collector.

Examples:
 python lichess_collect.py --month 2025-01 --target-games 100
 python lichess_collect.py --pgn my_games.pgn --target-games 100
 python lichess_collect.py --pgn lichess_db_standard_rated_2025-01.pgn.zst --target-games 100
"""
import argparse
import csv
import io
from collections import Counter
from contextlib import contextmanager
from pathlib import Path

import chess
import chess.pgn

RATING_GROUPS = ('800-1199','1200-1599','1600-1999','2000-2399','2400+')
FIELDS = ['game_id','date','rating_group','player_color','player_rating','opponent_rating',
          'ply','move_number','move_san','move_uci','fen_before','time_before_s',
          'time_after_s','thinking_time_s','game_stage','result']

def rating_group(avg):
    if avg < 1200: return RATING_GROUPS[0]
    if avg < 1600: return RATING_GROUPS[1]
    if avg < 2000: return RATING_GROUPS[2]
    if avg < 2400: return RATING_GROUPS[3]
    return RATING_GROUPS[4]

def stage_from_move(move_number):
    """Explicit approximate move-number stages; not board-state phase detection."""
    if move_number <= 15: return 'Opening'
    if move_number <= 35: return 'Middlegame'
    return 'Endgame'

def extract_game(game, min_rating=800, max_rating=None):
    h = game.headers
    if (h.get('TimeControl') != '600+0' or 'Rated Rapid' not in h.get('Event','')
        or h.get('Variant','Standard') != 'Standard' or game.errors):
        return None
    try:
        we, be = int(h['WhiteElo']),int(h['BlackElo'])
    except (ValueError, KeyError):
        return None
    if min(we,be) < min_rating or (max_rating is not None and max(we,be)>max_rating):
        return None
    group = rating_group((we+be)/2)
    board = game.board()
    remaining = {chess.WHITE:600.0, chess.BLACK:600.0}
    rows = []
    for ply,node in enumerate(game.mainline(),start=1):
        color = board.turn
        after = node.clock()
        if after is None: return None
        before = remaining[color]
        elapsed = before - after
        # Some source clock annotations may be rounded or irregular: reject invalid games.
        if elapsed < -0.01 or after < 0 or after > 600: return None
        try:
            move_san = board.san(node.move)
        except ValueError:
            return None
        rows.append(dict(
            game_id=h.get('Site','') or f"{h.get('UTCDate','')}-{h.get('White','')}-{h.get('Black','')}",
            date=h.get('UTCDate',h.get('Date','')),
            rating_group=group,
            player_color='White' if color else 'Black',
            player_rating=we if color else be,
            opponent_rating=be if color else we,
            ply=ply,move_number=board.fullmove_number,move_san=move_san,
            move_uci=node.move.uci(),fen_before=board.fen(),
            time_before_s=round(before,2),time_after_s=round(after,2),
            thinking_time_s=round(elapsed,2),
            game_stage=stage_from_move(board.fullmove_number),result=h.get('Result','')
        ))
        remaining[color] = after
        board.push(node.move)
    return (group,rows) if rows else None

@contextmanager
def open_pgn(month, local):
    if local:
        path=Path(local)
        if not path.is_file(): raise FileNotFoundError(path)
        if path.name.endswith('.zst'):
            import zstandard as zstd
            with path.open('rb') as infile:
                with zstd.ZstdDecompressor().stream_reader(infile) as reader:
                    with io.TextIOWrapper(reader,encoding='utf-8',errors='replace') as stream:
                        yield stream
        else:
            with path.open('r',encoding='utf-8',errors='replace') as stream:
                yield stream
    else:
        import requests
        import zstandard as zstd
        url=f'https://database.lichess.org/standard/lichess_db_standard_rated_{month}.pgn.zst'
        print('Streaming:',url, flush=True)
        with requests.get(url,stream=True,timeout=(30,300),headers={'Accept-Encoding':'identity'}) as resp:
            resp.raise_for_status()
            resp.raw.decode_content=False
            with zstd.ZstdDecompressor().stream_reader(resp.raw) as reader:
                with io.TextIOWrapper(reader,encoding='utf-8',errors='replace') as stream:
                    yield stream

def collect(month, local, target_games, balanced, min_rating, max_rating, output_dir):
    if balanced and target_games%len(RATING_GROUPS):
        raise ValueError('Balanced target must be divisible by 5.')
    out=Path(output_dir);out.mkdir(parents=True,exist_ok=True)
    label=month if not local else Path(local).name.replace('.pgn.zst','').replace('.pgn','')
    csv_path=out/f'moves_{label}.csv'
    pgn_path=out/f'games_{label}.pgn'
    counts=Counter(); scanned=0;saved=0; quota=target_games//5
    with open_pgn(month,local) as stream:
        with csv_path.open('w',newline='',encoding='utf-8') as csvfile, pgn_path.open('w',encoding='utf-8') as pgnfile:
            writer=csv.DictWriter(csvfile,fieldnames=FIELDS);writer.writeheader()
            while saved<target_games:
                game=chess.pgn.read_game(stream)
                if game is None:break
                scanned+=1
                if scanned%2000==0: print(f'Scanned {scanned:,}, saved {saved:,}',flush=True)
                candidate=extract_game(game,min_rating,max_rating)
                if candidate is None:continue
                group,rows=candidate
                if balanced and counts[group]>=quota:continue
                writer.writerows(rows)
                pgnfile.write(game.accept(chess.pgn.StringExporter(headers=True,variations=False,comments=True)))
                pgnfile.write('\n\n')
                saved+=1;counts[group]+=1
                if saved%25==0: print(f'Saved {saved:,} games',flush=True)
    print(f'Finished {saved} games / {scanned} scanned; group counts: {dict(counts)}')
    print('Moves:',csv_path.resolve());print('PGN:',pgn_path.resolve())
    if saved<target_games:print('WARNING: archive ended before target was reached.')
    return csv_path

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--month',default='2025-01',help='YYYY-MM monthly public Lichess archive')
    p.add_argument('--pgn',help='Optional local PGN or PGN.ZST (no network required)')
    p.add_argument('--target-games',type=int,default=100)
    p.add_argument('--balanced',action='store_true',help='Equal games by average-game rating bin')
    p.add_argument('--min-rating',type=int,default=800)
    p.add_argument('--max-rating',type=int,default=None)
    p.add_argument('--output-dir',default='lichess_results')
    a=p.parse_args()
    if a.target_games<1:p.error('--target-games must be positive')
    collect(a.month,a.pgn,a.target_games,a.balanced,a.min_rating,a.max_rating,a.output_dir)

if __name__=='__main__':main()
