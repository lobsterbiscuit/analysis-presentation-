# Lichess + Stockfish + four blunder models

This package integrates your uploaded `lichess_collect.py` with Stockfish and the previously supplied **four-model** logistic regression script. It provides three stages: download/extract → evaluate positions → fit/compare models.

## Requirements
- Windows/macOS/Linux, Python 3.10+.
- `python -m pip install -r requirements.txt`
- Download a Stockfish binary for your OS: https://stockfishchess.org/download/ and unzip it. **Stockfish is an executable, not a Python module.** You must supply its path to `--stockfish`. If already in PATH, omit that flag.
- Internet connection is needed for the public Lichess download; local `--pgn` works offline.

## 1. Collect games

For a *small pilot* from January 2025 (the month is configurable):

```powershell
python lichess_collect.py --month 2025-01 --target-games 100
```

Input is streamed from `https://database.lichess.org/standard/lichess_db_standard_rated_2025-01.pgn.zst`. You do not have to download the entire compressed file. This request may still consume substantial bandwidth while filtering 10+0 games.

Optional offline path (download a `.pgn.zst` beforehand or use your own PGN):

```powershell
python lichess_collect.py --pgn "C:\ChessProject\my_games.pgn.zst" --target-games 100
```

Collector preserves the original script's filtering: Rated Rapid, standard, exact 600+0, both ratings ≥800, clocks present on every move; `--balanced` collects equal game counts from five **average-game rating** buckets. Balancing may require scanning a large number of games, especially 2400+.

Produces:
- `lichess_results/moves_2025-01.csv`: move-level time, rating, moves, FEN, and approximate stage
- `lichess_results/games_2025-01.pgn`: collected games

Game stage is a simple reproducible proxy: moves 1–15 opening, 16–35 middlegame, 36+ endgame. For publication-quality analysis, consider board-based stage detection.

## 2. Score with Stockfish

Replace the EXE path below with the exact executable on your PC:

```powershell
python stockfish_score.py --input lichess_results/moves_2025-01.csv --stockfish "C:\ChessProject\stockfish\stockfish-windows-x64-avx2.exe" --depth 10 --threshold 200
```

Creates `lichess_results/moves_2025-01_scored.csv` with `eval_before_cp`, `eval_after_cp`, `centipawn_loss`, `blunder` and `analysis_status`.

- Both evaluations are from the **player who made the move**. Positive `centipawn_loss` means a worse evaluation after the move. Negative improvements are floored at zero.
- Mate evaluations are excluded from the binary classification in this baseline to avoid treating mate scores as ordinary centipawns. They are labeled `mate_score_skipped` and left blank, not assigned a zero/non-blunder.
- The engine runs at a fixed search depth 10 for a fast first experiment; use depth 14+ once the pilot works, recording engine version/depth/threshold in your final methods. Scoring many games can be slow.
- One engine process is used for all moves. It is automatically closed when completed.

## 3. Fit four models

```powershell
python four_blunder_models.py --csv lichess_results/moves_2025-01_scored.csv
```

Trains on the same split by **game_id** and estimates move-level blunder probability with:
1. `Time only`: logistic regression on `log(1 + time_before_s)`
2. `Rating only`: logistic regression on rating
3. `Game stage only`: categorical logistic regression on opening/middlegame/endgame
4. `All three combined`: logistic regression on rating + log(time) + stage

Outputs in `results_four_models/`:
- `four_model_graphs.png`
- `model_calibration.png`
- `model_comparison.csv` (ROC-AUC, average precision, log loss, Brier score)
- `test_predictions.csv`

Run each stage in sequence. **Do not** pass the collector's unscored CSV directly to the model: it does not contain blunders yet. When changing the blunder threshold, re-run Stockfish scoring or reclassify the existing `centipawn_loss` values before training: the model uses an existing `blunder` column as authoritative.

## Limitations to explain in your report
- Lichess ratings are platform-specific Glicko-2 ratings. Data are observational and associations are not proof of causation.
- Time is recorded after each move; pre-move time is reconstructed from the previous turn's clock (600 seconds for the first move). `thinking_time_s` is approximate because PGN clock values may be rounded.
- Some games or moves are excluded due to missing clocks, mate scores, or corrupted records. This can bias results.
- Source includes consecutive games from an archive, not random sampling over all games. `--balanced` balances **games** by average rating, not individual moves by each player's rating.
- Training and testing are separated by game, not necessarily by player. If you want an unseen-player generalization claim, group by player instead.
- The original user collector is preserved as `lichess_collect_original.py`.

## Troubleshooting
- `ModuleNotFoundError`: run `python -m pip install -r requirements.txt` in the same Python environment.
- `Stockfish executable not found`: point `--stockfish` at the actual executable (`.exe` on Windows) not the containing folder.
- `Only one class`: collect more games or reconsider the blunder threshold.
- Huge archive / slow extraction: start with 20 games, a downloaded smaller PGN, or interrupt the download after the pilot. Never leave the original script's automatic 12-month loop running unintentionally.
