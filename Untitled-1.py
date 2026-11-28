
import pandas as pd

df = pd.read_csv(
    "lichess_results/moves_2025-01_scored.csv"
)

print("Unique games:", df["game_id"].nunique())
print("Total usable moves:", len(df))

# Rating distribution
rating_bins = [800, 1200, 1600, 2000, 2400, float("inf")]
rating_labels = [
    "800-1199", "1200-1599", "1600-1999",
    "2000-2399", "2400+"
]

df["rating_range"] = pd.cut(
    df["player_rating"],
    bins=rating_bins,
    labels=rating_labels,
    right=False
)

print("\nRATING DISTRIBUTION (% of moves)")
print(df["rating_range"].value_counts(
    sort=False, normalize=True
).mul(100).round(2))

# Time distribution
time_bins = [-1, 30, 60, 120, 300, 600.01]
time_labels = [
    "0-30 sec", "30-60 sec", "1-2 min",
    "2-5 min", "5-10 min"
]

df["time_range"] = pd.cut(
    df["time_before_s"],
    bins=time_bins,
    labels=time_labels
)

print("\nTIME DISTRIBUTION (% of moves)")
print(df["time_range"].value_counts(
    sort=False, normalize=True
).mul(100).round(2))

# Blunder distribution for each group
df["blunder"] = (df["centipawn_loss"] >= 200).astype(int)

print("\nBLUNDER RATE BY RATING")
print(df.groupby("rating_range", observed=True)["blunder"]
      .agg(["count", "mean"]))

print("\nBLUNDER RATE BY TIME")
print(df.groupby("time_range", observed=True)["blunder"]
      .agg(["count", "mean"]))
