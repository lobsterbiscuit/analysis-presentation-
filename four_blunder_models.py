"""Four logistic-regression comparisons for move-level Lichess/Stockfish data.

Usage: python four_blunder_models.py --csv chess_moves.csv
Optional: --threshold 200 (only used when CSV has centipawn_loss but no blunder)

Required columns (aliases accepted): rating, time_before_move, game_stage,
  game_id, and either blunder or centipawn_loss.

Output directory: results_four_models/
"""
from pathlib import Path
import argparse
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    roc_auc_score, average_precision_score, log_loss, brier_score_loss
)
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

STAGES = ["Opening", "Middlegame", "Endgame"]
COL_ALIASES = {
    "rating": ["rating", "player_rating", "elo", "player_elo"],
    "time_before_move": ["time_before_move", "time_before_s", "time_before", "remaining_time", "time_remaining", "time_remaining_sec", "seconds_remaining", "time_seconds"],
    "game_stage": ["game_stage", "stage", "phase"],
    "game_id": ["game_id", "gameid", "game"],
    "blunder": ["blunder", "is_blunder", "blunder_flag"],
    "centipawn_loss": ["centipawn_loss", "cp_loss", "cpl", "centipawns_lost"],
}

def load_moves(path, threshold):
    df = pd.read_csv(path)
    # Treat alternative header spelling as equivalent.
    lowercase = {c.lower().strip(): c for c in df.columns}
    rename = {}
    for canonical, aliases in COL_ALIASES.items():
        for a in aliases:
            if a in lowercase:
                rename[lowercase[a]] = canonical
                break
    df = df.rename(columns=rename)
    must = ["rating", "time_before_move", "game_stage", "game_id"]
    missing = [c for c in must if c not in df.columns]
    if missing:
        raise ValueError(f"Missing columns: {missing}. Current columns: {list(df.columns)}")
    if "blunder" not in df.columns:
        if "centipawn_loss" not in df.columns:
            raise ValueError("Need either 'blunder' (0/1) or 'centipawn_loss' column.")
        loss = pd.to_numeric(df["centipawn_loss"], errors="coerce")
        df["blunder"] = np.where(loss.notna(), (loss >= threshold).astype(float), np.nan)
    for c in ["rating", "time_before_move", "blunder"]:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    s = df["game_stage"].astype(str).str.strip().str.lower()
    mapping = {"opening": "Opening", "open": "Opening", "middle": "Middlegame", "middlegame": "Middlegame", "midgame": "Middlegame", "endgame": "Endgame", "end": "Endgame"}
    df["game_stage"] = s.map(mapping)
    df = df.dropna(subset=must + ["blunder"]).copy()
    df = df[(df.rating > 0) & (df.time_before_move >= 0) & (df.blunder.isin([0,1]))]
    df["blunder"] = df["blunder"].astype(int)
    df["log_time"] = np.log1p(df["time_before_move"])
    if df.empty:
        raise ValueError("No usable moves remain after cleaning.")
    if df.game_id.nunique() < 5:
        raise ValueError("At least five distinct game_id values are recommended for a grouped train/test split.")
    return df


def build_model(numerical, categorical):
    transforms = []
    if numerical:
        transforms.append(("numeric", StandardScaler(), numerical))
    if categorical:
        transforms.append(("stage", OneHotEncoder(
            categories=[STAGES], drop="first", handle_unknown="ignore", sparse_output=False
        ), categorical))
    pre = ColumnTransformer(transforms, remainder="drop")
    return Pipeline([("preprocess", pre), ("regression", LogisticRegression(max_iter=2000))])


def score_probabilities(y, p):
    output = {"Log loss": log_loss(y, p, labels=[0,1]),
              "Brier score": brier_score_loss(y, p)}
    output["ROC-AUC"] = roc_auc_score(y, p) if len(np.unique(y)) == 2 else np.nan
    output["Avg precision"] = average_precision_score(y, p) if len(np.unique(y)) == 2 else np.nan
    return output


def make_graphs(train, test, models, out):
    # Plot model curves for sensible baseline settings. They are not causal effects.
    base_rating = float(train.rating.median())
    base_time = float(train.time_before_move.median())
    base_stage = "Middlegame"
    fig, axes = plt.subplots(2, 2, figsize=(13, 9))
    setup = [
        ("Time only", axes[0,0]),
        ("Rating only", axes[0,1]),
        ("Game stage only", axes[1,0]),
        ("All three combined", axes[1,1]),
    ]
    for name, ax in setup:
        model = models[name]
        if name in ["Time only", "All three combined"]:
            times = np.linspace(max(0,train.time_before_move.quantile(.01)), train.time_before_move.quantile(.99), 200)
            grid = pd.DataFrame({"rating":base_rating, "time_before_move":times,
                                 "log_time":np.log1p(times), "game_stage":base_stage})
            p = model.predict_proba(grid)[:,1]
            ax.plot(times / 60, p, label="Fitted probability")
            ax.set_xlabel("Time remaining (minutes)")
            ax.set_title("Time only" if name == "Time only" else
                         f"Combined: time curve at rating {base_rating:.0f}, {base_stage}")
            ax.set_ylim(0, max(.05, min(1.0, float(p.max())*1.25)))
        elif name == "Rating only":
            ratings = np.linspace(train.rating.quantile(.01), train.rating.quantile(.99), 200)
            grid = pd.DataFrame({"rating":ratings, "time_before_move":base_time,
                                 "log_time":np.log1p(base_time), "game_stage":base_stage})
            p = model.predict_proba(grid)[:,1]
            ax.plot(ratings, p)
            ax.set_xlabel("Player rating")
            ax.set_title(name)
            ax.set_ylim(0, max(.05, min(1.0, float(p.max())*1.25)))
        else:
            grid = pd.DataFrame({"rating":[base_rating]*3, "time_before_move":[base_time]*3,
                                 "log_time":[np.log1p(base_time)]*3, "game_stage":STAGES})
            p = model.predict_proba(grid)[:,1]
            ax.bar(STAGES, p)
            ax.set_title(name)
            ax.set_xlabel("Game stage")
            ax.set_ylim(0, max(.05, min(1.0, float(p.max())*1.25)))
        ax.set_ylabel("Predicted probability of blunder")
        ax.grid(alpha=.2)
    fig.suptitle("Four logistic regression models (fitted on training games)")
    fig.tight_layout()
    fig.savefig(out / "four_model_graphs.png", dpi=180)
    plt.close(fig)

    # Fair comparison of four models using the *same* held-out test games.
    fig, ax = plt.subplots(figsize=(9, 5))
    for name, model in models.items():
        prob = model.predict_proba(test)[:,1]
        ordered = np.argsort(prob)
        chunks = np.array_split(ordered, 10)
        xs, ys = [], []
        for chunk in chunks:
            if len(chunk):
                xs.append(np.mean(prob[chunk]))
                ys.append(np.mean(test.blunder.to_numpy()[chunk]))
        ax.plot(xs, ys, marker="o", label=name)
    ax.plot([0,1], [0,1], "--", color="gray", label="Perfect calibration")
    ax.set(xlabel="Average predicted probability", ylabel="Observed fraction of blunders",
           title="Test-set calibration (10 equal-count bins)")
    ax.set_xlim(left=0)
    ax.set_ylim(bottom=0)
    ax.grid(alpha=.2)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out / "model_calibration.png", dpi=180)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", default="chess_moves.csv", help="Move-level labeled CSV")
    parser.add_argument("--threshold", type=float, default=200, help="Centipawn loss threshold for blunder")
    parser.add_argument("--out", default="results_four_models")
    args = parser.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    df = load_moves(args.csv, args.threshold)
    groups = df["game_id"].astype(str)
    split = GroupShuffleSplit(n_splits=1, test_size=.25, random_state=42)
    tr, te = next(split.split(df, df.blunder, groups=groups))
    train, test = df.iloc[tr].copy(), df.iloc[te].copy()
    if train.blunder.nunique() < 2:
        raise ValueError("Training data has only one class. Add more games or adjust the blunder threshold.")
    models = {
        "Time only": build_model(["log_time"], []),
        "Rating only": build_model(["rating"], []),
        "Game stage only": build_model([], ["game_stage"]),
        "All three combined": build_model(["rating", "log_time"], ["game_stage"]),
    }
    metrics = []
    pred = test[["game_id", "rating", "time_before_move", "game_stage", "blunder"]].copy()
    for name, model in models.items():
        model.fit(train, train.blunder)
        probs = model.predict_proba(test)[:,1]
        metrics.append({"Model": name, **score_probabilities(test.blunder, probs)})
        pred[name + " probability"] = probs
    results = pd.DataFrame(metrics).sort_values("Log loss")
    results.to_csv(out / "model_comparison.csv", index=False)
    pred.to_csv(out / "test_predictions.csv", index=False)
    make_graphs(train, test, models, out)
    print(f"Total moves: {len(df):,}; games: {df.game_id.nunique():,}; blunders: {df.blunder.sum():,} ({df.blunder.mean():.1%})")
    print(f"Training: {len(train):,} moves / {train.game_id.nunique()} games")
    print(f"Test:     {len(test):,} moves / {test.game_id.nunique()} games")
    print("\n" + results.to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    print(f"\nSaved charts and CSVs in: {out.resolve()}")

if __name__ == "__main__":
    main()
