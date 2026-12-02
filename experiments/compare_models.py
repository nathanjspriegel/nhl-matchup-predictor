import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import TimeSeriesSplit, cross_validate

df = pd.read_csv("data/features.csv", parse_dates=["date"]).sort_values("date")
y = df["home_win"]

feature_sets = {
    "D: goal diff + rest": [
        "home_goal_diff_season", "away_goal_diff_season",
        "home_is_back_2_back", "away_is_back_2_back",
    ],
    "D2: D + win pct": [
        "home_goal_diff_season", "away_goal_diff_season",
        "home_win_pct_season", "away_win_pct_season",
        "home_is_back_2_back", "away_is_back_2_back",
    ],
    "F: all season stats": [
        "home_goals_for_season", "home_goals_ag_season", "home_win_pct_season", "home_goal_diff_season",
        "home_days_since_game", "home_is_back_2_back",
        "away_goals_for_season", "away_goals_ag_season", "away_win_pct_season", "away_goal_diff_season",
        "away_days_since_game", "away_is_back_2_back",
    ],
}

splitter = TimeSeriesSplit(n_splits=5)

for name, cols in feature_sets.items():
    results = cross_validate(
        LogisticRegression(max_iter=1000),
        df[cols], y,
        cv=splitter,
        scoring=["accuracy", "neg_log_loss"],
    )
    acc = results["test_accuracy"].mean()
    loss = -results["test_neg_log_loss"].mean()
    print(f"{name:22}  accuracy {acc:.3f}   log loss {loss:.3f}")

print("\n50/50 guess log loss:   0.693")

print()
cols_b = feature_sets["D: goal diff + rest"]
for C in [0.01, 0.03, 0.1, 0.3, 1.0]:
    results = cross_validate(
        LogisticRegression(C=0.1, max_iter=1000),
        df[cols_b], y,
        cv=splitter,
        scoring=["accuracy", "neg_log_loss"],
    )
    acc = results["test_accuracy"].mean()
    loss = -results["test_neg_log_loss"].mean()
    print(f"C={C:<5}  accuracy {acc:.3f}   log loss {loss:.3f}")