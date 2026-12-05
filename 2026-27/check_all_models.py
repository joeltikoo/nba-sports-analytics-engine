import numpy as np
from src.data import load_results
from src.models import add_rolling_features, net_rating_prob, poisson_home_prob, elo_home_probs
from src.backtest import accuracy, log_loss, brier

df = add_rolling_features(load_results())
df["elo_prob"] = elo_home_probs(df)   # Elo must see every game before we filter
df = df[(df.home_gp >= 5) & (df.away_gp >= 5)].copy()

df["v1_prob"] = net_rating_prob(df.home_net, df.away_net, df.neutral)
df["v2_prob"] = net_rating_prob(df.home_net_recent, df.away_net_recent, df.neutral)
df["v3_prob"] = [poisson_home_prob(r) for r in df.itertuples()]

n = len(df)
print(f"Games evaluated: {n} (through {df.date.max():%Y-%m-%d})")
print(f"{'':<24}{'accuracy':>9}{'log loss':>10}{'brier':>8}")
for name, col in [("V1 season net rating", "v1_prob"), ("V2 recent form", "v2_prob"),
                  ("V3 Poisson (rolling)", "v3_prob"), ("V4 Elo", "elo_prob")]:
    print(f"{name:<24}{accuracy(df, col):>9.1%}{log_loss(df, col):>10.3f}{brier(df, col):>8.3f}")

home_rate = df.home_win.mean()
print(f"{'Always-home baseline':<24}{home_rate:>9.1%}")
print(f"{'Coin flip':<24}{'50.0%':>9}{0.693:>10.3f}{0.250:>8.3f}")
print(f"\nNoise on one accuracy figure at this sample size: about +/-{np.sqrt(0.66 * 0.34 / n):.1%}")