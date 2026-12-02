import pandas as pd
import joblib
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, log_loss

df = pd.read_csv("data/features.csv", parse_dates=["date"]).sort_values("date")

feature_cols = [
    "home_goal_diff_season", "away_goal_diff_season",
    "home_is_back_2_back", "away_is_back_2_back",
]
X = df[feature_cols]
y = df["home_win"]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, shuffle=False)

model = LogisticRegression(C=0.1, max_iter=1000)
model.fit(X_train, y_train)

preds = model.predict(X_test)
probs = model.predict_proba(X_test)
print("Baseline (always pick home):", round(y_test.mean(), 3))
print("Model accuracy:             ", round(accuracy_score(y_test, preds), 3))
print("Model log loss:             ", round(log_loss(y_test, probs), 3))

weights = pd.Series(model.coef_[0], index=feature_cols).sort_values()
print(weights)

final_model = LogisticRegression(C=0.1, max_iter=1000)
final_model.fit(X, y)
joblib.dump(final_model, "data/nhl_model.pkl")