import pandas as pd
import numpy as np

games = pd.read_csv("data/game_history.csv", parse_dates=["date"])

home = pd.DataFrame({
    "id": games["id"],
    "season": games["season"],
    "date": games["date"],
    "team": games["home"],
    "opp": games["away"],
    "goals_for": games["home_score"],
    "goals_against": games["away_score"],
    "is_home": 1,
})

away = pd.DataFrame({
    "id": games["id"],
    "season": games["season"],
    "date": games["date"],
    "team": games["away"],
    "opp": games["home"],
    "goals_for": games["away_score"],
    "goals_against": games["home_score"],
    "is_home": 0,
})

team_games = pd.concat([home, away]).sort_values(["team", "season", "date"]).reset_index(drop=True)
team_games["win"] = (team_games["goals_for"] > team_games["goals_against"]).astype(int)

# avg of all games before this
def season_avg(s):
    return s.shift(1).expanding().mean()

team_games["goals_for_season"] = team_games.groupby(["team", "season"])["goals_for"].transform(season_avg)
team_games["goals_ag_season"] = team_games.groupby(["team", "season"])["goals_against"].transform(season_avg)
team_games["win_pct_season"] = team_games.groupby(["team", "season"])["win"].transform(season_avg)
team_games["goal_diff_season"] = team_games["goals_for_season"] - team_games["goals_ag_season"]

team_games["days_since_game"] = team_games.groupby(["team", "season"])["date"].diff().dt.days
team_games["is_back_2_back"] = (team_games["days_since_game"] == 1).astype(int)

metric_cols = ["goals_for_season", "goals_ag_season", "win_pct_season",
               "goal_diff_season", "days_since_game", "is_back_2_back"]

home_rows = team_games[team_games["is_home"] == 1]
away_rows = team_games[team_games["is_home"] == 0]

home_side = home_rows[["id", "date", "team", "win"] + metric_cols].add_prefix("home_")
away_side = away_rows[["id", "team"] + metric_cols].add_prefix("away_")

model_df = home_side.merge(away_side, left_on="home_id", right_on="away_id")
model_df = model_df.rename(columns={"home_id": "id", "home_date": "date"})
model_df = model_df.drop(columns=["away_id"])
model_df = model_df.dropna()

print(model_df.shape)
print(model_df.head())
model_df.to_csv("data/features.csv", index=False)