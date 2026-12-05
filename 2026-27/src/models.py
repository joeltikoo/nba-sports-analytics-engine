import numpy as np
import pandas as pd
from scipy.special import expit
from scipy.stats import poisson


def add_rolling_features(results, window=10):
    """
    Attach pre-game team stats to every game: season-to-date net rating,
    last-N net rating, points for/against, and the league average.
    Only past games are used, so there is no look-ahead bias.
    """
    margins, scored, allowed = {}, {}, {}
    league_pts, league_n = 0.0, 0
    rows = []
    for g in results.itertuples():
        feats = {"league_avg": league_pts / league_n if league_n else np.nan}
        for side, team in (("home", g.home_team), ("away", g.away_team)):
            m = margins.setdefault(team, [])
            s = scored.setdefault(team, [])
            a = allowed.setdefault(team, [])
            feats[f"{side}_gp"] = len(m)
            feats[f"{side}_net"] = np.mean(m) if m else 0.0
            feats[f"{side}_net_recent"] = np.mean(m[-window:]) if m else 0.0
            feats[f"{side}_pts_for"] = np.mean(s) if s else np.nan
            feats[f"{side}_pts_against"] = np.mean(a) if a else np.nan
        rows.append(feats)

        # update AFTER recording, so a game never sees its own result
        margins[g.home_team].append(g.margin)
        margins[g.away_team].append(-g.margin)
        scored[g.home_team].append(g.home_pts)
        allowed[g.home_team].append(g.away_pts)
        scored[g.away_team].append(g.away_pts)
        allowed[g.away_team].append(g.home_pts)
        league_pts += g.home_pts + g.away_pts
        league_n += 2
    return results.join(pd.DataFrame(rows))


def net_rating_prob(home_net, away_net, neutral, home_advantage=3.0, scale=0.15):
    """V1 / V2: sigmoid of the rating gap plus home court (none at neutral sites)."""
    ha = np.where(neutral, 0.0, home_advantage)
    return expit((home_net - away_net + ha) * scale)


def poisson_home_prob(row, home_factor=1.025, max_pts=200):
    """V3: expected points from rolling attack/defense, then P(home > away)."""
    lg = row.league_avg
    hf = 1.0 if row.neutral else home_factor
    home_exp = lg * (row.home_pts_for / lg) * (row.away_pts_against / lg) * hf
    away_exp = lg * (row.away_pts_for / lg) * (row.home_pts_against / lg)
    k = np.arange(max_pts)
    matrix = np.outer(poisson.pmf(k, home_exp), poisson.pmf(k, away_exp))
    return np.tril(matrix, -1).sum() + np.diag(matrix).sum() / 2


def elo_home_probs(results, k=15, home_adv=50):
    """V4: Elo expected home win probability before each game."""
    elo, out = {}, []
    for g in results.itertuples():
        h = elo.setdefault(g.home_team, 1500.0)
        a = elo.setdefault(g.away_team, 1500.0)
        ha = 0 if g.neutral else home_adv
        exp = 1 / (1 + 10 ** ((a - (h + ha)) / 400))
        out.append(exp)
        actual = 1.0 if g.home_win else 0.0
        elo[g.home_team] = h + k * (actual - exp)
        elo[g.away_team] = a - k * (actual - exp)
    return pd.Series(out, index=results.index)