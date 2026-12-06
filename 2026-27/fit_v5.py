import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

from src.data import load_results
from src.models import add_rolling_features, net_rating_prob
from src.backtest import accuracy, log_loss, brier

MIN_GAMES = 5


def features(results_file):
    """One season's games with pre-game rating gaps, early-season games dropped."""
    df = add_rolling_features(load_results(results_file))
    df = df[(df.home_gp >= MIN_GAMES) & (df.away_gp >= MIN_GAMES)].copy()
    df["gap_season"] = df.home_net - df.away_net
    df["gap_recent"] = df.home_net_recent - df.away_net_recent
    df["home_flag"] = (~df.neutral).astype(float)   # 1 for normal games, 0 at neutral sites
    return df


train = pd.concat([features(f) for f in
                   ["results_2023-24.csv", "results_2024-25.csv", "results_2025-26.csv"]])
test = features("results.csv")
y_train = train.home_win.astype(int)

# V5a: same inputs as V1, but the constants are fitted instead of hand-picked
cols_a = ["gap_season", "home_flag"]
fit_a = LogisticRegression(C=np.inf, fit_intercept=False).fit(train[cols_a], y_train)
scale, home_coef = fit_a.coef_[0]
print(f"Fitted sigmoid scale: {scale:.3f}   (V1 used 0.150)")
print(f"Fitted home advantage: {home_coef / scale:.2f} points   (V1 used 3.00)")

# V5b: also let the data weight the last-10-games gap
cols_b = ["gap_season", "gap_recent", "home_flag"]
fit_b = LogisticRegression(C=np.inf, fit_intercept=False).fit(train[cols_b], y_train)
print(f"V5b coefficients (season gap, recent gap, home): {np.round(fit_b.coef_[0], 3)}")

# score everything on the held-out season
test["v1_prob"] = net_rating_prob(test.home_net, test.away_net, test.neutral)
test["v5a_prob"] = fit_a.predict_proba(test[cols_a])[:, 1]
test["v5b_prob"] = fit_b.predict_proba(test[cols_b])[:, 1]

print(f"\nTest set: {len(test)} games from 2026-27 (through {test.date.max():%Y-%m-%d})")
print(f"{'':<28}{'accuracy':>9}{'log loss':>10}{'brier':>8}")
for name, col in [("V1 (hand-picked constants)", "v1_prob"),
                  ("V5a fitted scale + home", "v5a_prob"),
                  ("V5b + recent form gap", "v5b_prob")]:
    print(f"{name:<28}{accuracy(test, col):>9.1%}{log_loss(test, col):>10.3f}{brier(test, col):>8.3f}")