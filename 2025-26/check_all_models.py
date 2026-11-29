from src.data import load_results
from src.models import add_rolling_features, net_rating_prob, poisson_home_prob, elo_home_probs
from src.backtest import accuracy

# load the season and attach each team's pre-game stats to every game
df = add_rolling_features(load_results())

# Elo has to run over every game, in order, so it is computed before filtering
df["elo_prob"] = elo_home_probs(df)

# skip early games where a team has played fewer than 5 games (ratings are noise)
df = df[(df.home_gp >= 5) & (df.away_gp >= 5)].copy()

# each model turns the pre-game stats into a home win probability
df["v1_prob"] = net_rating_prob(df.home_net, df.away_net, df.neutral)
df["v2_prob"] = net_rating_prob(df.home_net_recent, df.away_net_recent, df.neutral)
df["v3_prob"] = [poisson_home_prob(r) for r in df.itertuples()]

print(f"Games evaluated: {len(df)}")
for name, col in [("V1 season net rating", "v1_prob"),
                  ("V2 recent form", "v2_prob"),
                  ("V3 Poisson (rolling)", "v3_prob"),
                  ("V4 Elo", "elo_prob")]:
    print(f"{name:<24} {accuracy(df, col):.1%}")
print(f"{'Baseline (always home)':<24} {df.home_win.mean():.1%}")