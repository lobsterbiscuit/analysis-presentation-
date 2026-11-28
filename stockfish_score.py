"""Evaluate selected Lichess moves with local Stockfish executable.

python stockfish_score.py --input lichess_results/moves_2025-01.csv --stockfish "C:/.../stockfish.exe"

Output has centipawn_loss and blunder (threshold default 200). Positions with mate
scores or no engine score are omitted (recorded as blanks in full CSV).
"""
import argparse
import csv
import shutil
from pathlib import Path

import chess
import chess.engine


def find_stockfish(value):
    if value:
        path=Path(value).expanduser()
        if path.is_file():return str(path.resolve())
        found=shutil.which(value)
        if found:return found
        raise FileNotFoundError(f'Stockfish executable not found: {value}')
    found=shutil.which('stockfish')
    if not found:raise FileNotFoundError('Provide --stockfish path to the downloaded Stockfish executable.')
    return found

def evaluate(engine,board,limit,game_token=None):
    info=engine.analyse(board,limit,game=game_token)
    score=info['score'].pov(board.turn)
    # Cp and Mate are fundamentally different score types; do not map mate to arbitrary cp.
    return score.score(mate_score=None)

def score_file(input_file,stockfish_path,output_file,depth,threshold,hash_mb=64):
    input_file=Path(input_file)
    output_file=Path(output_file)
    output_file.parent.mkdir(parents=True,exist_ok=True)
    with input_file.open(newline='',encoding='utf-8') as f:
        reader=csv.DictReader(f)
        cols=reader.fieldnames or []
        missing={'game_id','fen_before','move_uci'}-set(cols)
        if missing:raise ValueError(f'Missing required collector CSV columns: {missing}')
        fields=list(cols)+[s for s in ['eval_before_cp','eval_after_cp','centipawn_loss','blunder','analysis_status'] if s not in cols]
        with output_file.open('w',newline='',encoding='utf-8') as dest:
            writer=csv.DictWriter(dest,fieldnames=fields);writer.writeheader()
            path=find_stockfish(stockfish_path)
            with chess.engine.SimpleEngine.popen_uci(path) as engine:
                options={}
                if 'Threads' in engine.options:options['Threads']=1
                if 'Hash' in engine.options:options['Hash']=hash_mb
                if options:engine.configure(options)
                limit=chess.engine.Limit(depth=depth)
                last_game=None;last_after_fen=None;last_after_cp=None
                total=0;kept=0;skipped=0
                for row in reader:
                    total+=1
                    game_id=row['game_id']
                    try:
                        board=chess.Board(row['fen_before'])
                        move=chess.Move.from_uci(row['move_uci'])
                        if move not in board.legal_moves:raise ValueError('Illegal UCI move')
                        mover=board.turn
                        before= None
                        # Cache the previously evaluated post-move position. Scores are stored
                        # from previous mover POV, so reverse for alternate mover.
                        if game_id==last_game and last_after_fen==board.fen() and last_after_cp is not None:
                            before=-last_after_cp
                        else:
                            before=evaluate(engine,board,limit,game_token=game_id)
                        board.push(move)
                        after_from_next_pov=evaluate(engine,board,limit,game_token=game_id)
                        after=-after_from_next_pov if after_from_next_pov is not None else None
                        if before is None or after is None:
                            row.update(eval_before_cp='',eval_after_cp='',centipawn_loss='',blunder='',analysis_status='mate_score_skipped')
                            skipped+=1
                        else:
                            loss=max(0,before-after)
                            row.update(eval_before_cp=before,eval_after_cp=after,centipawn_loss=loss,
                                       blunder=int(loss>=threshold),analysis_status='ok')
                            kept+=1
                        last_game=game_id;last_after_fen=board.fen()
                        # after is score from mover POV; next player's POV is negative.
                        last_after_cp=after
                    except (ValueError,KeyError,chess.engine.EngineError) as exc:
                        row.update(eval_before_cp='',eval_after_cp='',centipawn_loss='',blunder='',analysis_status=f'error:{type(exc).__name__}')
                        last_game=None;last_after_fen=None;last_after_cp=None
                        skipped+=1
                    writer.writerow(row)
                    if total%1000==0:
                        dest.flush()
                        print(f'Scored {total:,} moves | usable {kept:,} | excluded {skipped:,}',flush=True)
    print(f'Done: {total:,} moves, {kept:,} usable, {skipped:,} excluded')
    print('Output:',output_file.resolve())

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--input',required=True,help='moves_YYYY-MM.csv from lichess_collect.py')
    p.add_argument('--stockfish',help='Path to stockfish executable; omit if on PATH')
    p.add_argument('--output',help='Output CSV; default adds _scored to filename')
    p.add_argument('--depth',type=int,default=10,help='Stockfish search depth (pilot default 10)')
    p.add_argument('--threshold',type=int,default=200,help='Blunder threshold in centipawns')
    p.add_argument('--hash-mb',type=int,default=64)
    a=p.parse_args()
    src=Path(a.input)
    dest=Path(a.output) if a.output else src.with_name(src.stem+'_scored.csv')
    if src.resolve()==dest.resolve():p.error('Output must not overwrite source CSV')
    score_file(src,a.stockfish,dest,a.depth,a.threshold,a.hash_mb)

if __name__=='__main__':main()
