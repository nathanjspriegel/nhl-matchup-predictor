import pandas as pd
import joblib
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score


df = pd.read_csv("data/features.csv", parse_dates=["date"]).sort_values("date")

feature_cols = [
    "home_goals_for_r5g", "home_goals_ag_r5g", "home_win_pct_r5g", "home_goal_diff_r5g",
    "home_days_since_game", "home_is_back_2_back",
    "away_goals_for_r5g", "away_goals_ag_r5g", "away_win_pct_r5g", "away_goal_diff_r5g",
    "away_days_since_game", "away_is_back_2_back",
]
X = df[feature_cols]
y = df["home_win"] 

# Older games to study from (newest 20%)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, shuffle=False)


model = LogisticRegression(max_iter=1000)
model.fit(X_train, y_train)

preds = model.predict(X_test)
print("Baseline (always pick home):", round(y_test.mean(), 3))
print("Model accuracy:             ", round(accuracy_score(y_test, preds), 3))

weights = pd.Series(model.coef_[0], index=feature_cols).sort_values()
print(weights)

print(model.predict_proba(X_test)[:5]) # Sample probabilities

joblib.dump(model, "data/nhl_model.pkl")