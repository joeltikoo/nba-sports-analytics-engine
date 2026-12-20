"""NBA Analytics Engine: 2026-27 dashboard.

Reads the frozen CSVs in data/ (no NBA API calls, so it runs on Streamlit Cloud)
and uses The Odds API only for upcoming games and market odds.

Run from the repo root:  streamlit run 2026-27/app.py
"""
import sys
from datetime import datetime, timezone
from html import escape
from pathlib import Path

import numpy as np
import pandas as pd
import requests
import streamlit as st
from scipy.special import expit
from sklearn.linear_model import LogisticRegression

sys.path.insert(0, str(Path(__file__).resolve().parent))
from src.backtest import accuracy, brier, log_loss  # noqa: E402
from src.data import load_results  # noqa: E402
from src.models import (  # noqa: E402
    add_rolling_features,
    elo_home_probs,
    net_rating_prob,
    poisson_home_prob,
)

st.set_page_config(page_title="NBA Analytics Engine", layout="wide")

MIN_GAMES = 5
OLD_SEASONS = ["results_2023-24.csv", "results_2024-25.csv", "results_2025-26.csv"]
ODDS_URL = "https://api.the-odds-api.com/v4/sports/basketball_nba/odds"
REPO_URL = "https://github.com/joeltikoo/nba-sports-analytics-engine"
# The Odds API and the NBA stats feed spell a few team names differently
NAME_FIXES = {"Los Angeles Clippers": "LA Clippers"}

st.markdown(
    """
<style>
.card{background:#131a2a;border:1px solid #232d45;border-radius:14px;padding:18px 20px;margin-bottom:14px}
.meta{font-size:12px;color:#8a96b2;letter-spacing:.04em;text-transform:uppercase}
.match{font-size:21px;font-weight:650;margin:6px 0 14px}
.match span{color:#56627f;padding:0 8px}
.row{display:flex;justify-content:space-between;font-size:13px;color:#aab4cc;margin-top:8px}
.row b{color:#e6eaf2}
.bar{background:#1d2740;border-radius:6px;height:9px;overflow:hidden;margin-top:4px}
.fill{height:100%;border-radius:6px}
.foot{display:flex;justify-content:space-between;align-items:center;margin-top:14px;font-size:13px;color:#aab4cc}
.pill{display:inline-block;padding:4px 12px;border-radius:99px;font-size:12px;font-weight:600}
.neutral{background:#1d2740;color:#aab4cc}
.mild{background:#10304f;color:#7db8ff}
.warn{background:#3a2a0b;color:#ffcf6b}
</style>
""",
    unsafe_allow_html=True,
)


# ---------------------------------------------------------------- data + model
@st.cache_data
def fit_v5a():
    """Fit the win-probability model on the three finished seasons only."""
    frames = []
    for name in OLD_SEASONS:
        df = add_rolling_features(load_results(name))
        frames.append(df[(df.home_gp >= MIN_GAMES) & (df.away_gp >= MIN_GAMES)])
    train = pd.concat(frames)
    X = pd.DataFrame({
        "gap": train.home_net - train.away_net,
        "home": (~train.neutral).astype(float),
    })
    fit = LogisticRegression(C=np.inf, fit_intercept=False).fit(X, train.home_win.astype(int))
    scale, home_coef = fit.coef_[0]
    return float(scale), float(home_coef), len(train)


@st.cache_data(show_spinner="Scoring the season...")
def season_frame():
    """Every 2026-27 game with each model's pre-game home win probability."""
    results = load_results()
    scale, home_coef, _ = fit_v5a()
    df = add_rolling_features(results)
    df["elo_prob"] = elo_home_probs(df)  # Elo must see every game before we filter
    df = df[(df.home_gp >= MIN_GAMES) & (df.away_gp >= MIN_GAMES)].copy()
    df["v1"] = net_rating_prob(df.home_net, df.away_net, df.neutral)
    df["v2"] = net_rating_prob(df.home_net_recent, df.away_net_recent, df.neutral)
    df["v3"] = [poisson_home_prob(r) for r in df.itertuples()]
    df["v4"] = df["elo_prob"]
    gap = df.home_net - df.away_net
    df["v5a"] = expit(scale * gap + home_coef * (~df.neutral).astype(float))
    return results, df


def team_table(results):
    """Season-to-date record and average margin of victory for each team."""
    home = pd.DataFrame({"team": results.home_team, "margin": results.margin, "win": results.home_win})
    away = pd.DataFrame({"team": results.away_team, "margin": -results.margin, "win": ~results.home_win})
    t = pd.concat([home, away])
    out = t.groupby("team").agg(gp=("win", "size"), wins=("win", "sum"), net=("margin", "mean"))
    out["losses"] = out.gp - out.wins
    return out.sort_values("net", ascending=False)


# ----------------------------------------------------------------- market data
@st.cache_data(ttl=10800, show_spinner="Fetching odds...")
def fetch_odds(api_key):
    """Cached for 3 hours so the free tier (500 calls a month) is never used up."""
    r = requests.get(
        ODDS_URL,
        params={"apiKey": api_key, "regions": "us", "markets": "h2h", "oddsFormat": "decimal"},
        timeout=20,
    )
    if r.status_code != 200:
        raise RuntimeError(f"Odds API returned status {r.status_code}")
    return r.json()


def get_key():
    try:
        return st.secrets["ODDS_API_KEY"]
    except Exception:
        return st.sidebar.text_input("Odds API key", type="password")


def consensus(game):
    """Average home win probability across bookmakers, with each book's margin removed."""
    home, away = game["home_team"], game["away_team"]
    probs, vigs = [], []
    for book in game["bookmakers"]:
        market = next((m for m in book["markets"] if m["key"] == "h2h"), None)
        if not market:
            continue
        price = {o["name"]: o["price"] for o in market["outcomes"]}
        if home not in price or away not in price:
            continue
        raw_home, raw_away = 1 / price[home], 1 / price[away]
        total = raw_home + raw_away
        probs.append(raw_home / total)
        vigs.append((total - 1) * 100)
    if not probs:
        return None
    return float(np.mean(probs)), float(np.mean(vigs)), len(probs)


def signal(edge):
    size = abs(edge)
    if size < 0.03:
        return "In line with the market", "neutral"
    if size < 0.08:
        return "Mild disagreement", "mild"
    return "Large gap: check injuries and rest", "warn"


def bar(p, color):
    return f"<div class='bar'><div class='fill' style='width:{p * 100:.1f}%;background:{color}'></div></div>"


# ------------------------------------------------------------------------ page
results, scored = season_frame()
scale, home_coef, n_train = fit_v5a()
through = results.date.max()

with st.sidebar:
    st.header("NBA Analytics Engine")
    st.caption("Season-by-season models for NBA win probability.")
    st.markdown(f"[Source code on GitHub]({REPO_URL})")
    st.divider()
    api_key = get_key()

st.title("NBA Analytics Engine")
st.caption("Win probabilities from a model fitted on past seasons, compared with the betting market. 2026-27.")

c1, c2, c3, c4 = st.columns(4)
c1.metric("Games played", len(results))
c2.metric("Data through", f"{through:%b %d, %Y}")
c3.metric("Accuracy", f"{accuracy(scored, 'v5a'):.1%}", help="Share of games where the favored side won.")
c4.metric("Log loss", f"{log_loss(scored, 'v5a'):.3f}", help="Lower is better. A coin flip scores 0.693.")

tab_games, tab_models, tab_teams, tab_method = st.tabs(
    ["Upcoming games", "Model comparison", "Team ratings", "Method"]
)

with tab_games:
    if not api_key:
        st.info("Add an Odds API key (sidebar, or ODDS_API_KEY in the app secrets) to see upcoming games.")
    else:
        try:
            games = fetch_odds(api_key)
        except Exception:
            st.error("Could not reach the Odds API. Check the key or try again later.")
            games = []

        now = datetime.now(timezone.utc)
        upcoming = sorted(
            (g for g in games if pd.to_datetime(g["commence_time"]) > now),
            key=lambda g: g["commence_time"],
        )
        ratings = team_table(results)

        if not upcoming:
            st.write("No upcoming games listed right now.")

        for g in upcoming:
            home_name, away_name = g["home_team"], g["away_team"]
            home = NAME_FIXES.get(home_name, home_name)
            away = NAME_FIXES.get(away_name, away_name)
            if home not in ratings.index or away not in ratings.index:
                st.warning(f"Skipped {away_name} @ {home_name}: team not found in the results data.")
                continue
            market = consensus(g)
            if market is None:
                continue
            m_home, vig, n_books = market

            gap = ratings.loc[home, "net"] - ratings.loc[away, "net"]
            p_home = float(expit(scale * gap + home_coef))
            edge = p_home - m_home
            label, cls = signal(edge)
            pick, pick_p = (home_name, p_home) if p_home >= 0.5 else (away_name, 1 - p_home)
            when = pd.to_datetime(g["commence_time"])

            st.markdown(
                "".join([
                    "<div class='card'>",
                    f"<div class='meta'>{when:%a %b %d, %H:%M} UTC &middot; {n_books} books &middot; avg vig {vig:.1f}%</div>",
                    f"<div class='match'>{escape(away_name)}<span>@</span>{escape(home_name)}</div>",
                    f"<div class='row'><span>Model: {escape(home_name)} win</span><b>{p_home:.0%}</b></div>",
                    bar(p_home, "#4f8cff"),
                    f"<div class='row'><span>Market: {escape(home_name)} win</span><b>{m_home:.0%}</b></div>",
                    bar(m_home, "#7a8bb5"),
                    "<div class='foot'>",
                    f"<span class='pill {cls}'>{label} ({edge:+.1%})</span>",
                    f"<span>Model pick: <b>{escape(pick)}</b> ({pick_p:.0%})</span>",
                    "</div></div>",
                ]),
                unsafe_allow_html=True,
            )

        st.caption(
            "A gap between model and market is not betting advice. Large gaps usually mean the market "
            "knows something the model does not, such as injuries or rest."
        )

with tab_models:
    st.subheader("How each model is doing this season")
    models = {
        "V1 season net rating": "v1",
        "V2 recent form": "v2",
        "V3 Poisson": "v3",
        "V4 Elo": "v4",
        "V5a fitted logistic": "v5a",
    }
    table = pd.DataFrame([
        {"Model": name, "Accuracy": accuracy(scored, col), "Log loss": log_loss(scored, col), "Brier": brier(scored, col)}
        for name, col in models.items()
    ]).set_index("Model")
    st.dataframe(table.style.format({"Accuracy": "{:.1%}", "Log loss": "{:.3f}", "Brier": "{:.3f}"}))

    st.caption("Log-loss gain over a coin flip (0.693). Higher is better; below zero is worse than guessing 50/50.")
    st.bar_chart((0.693 - table["Log loss"]).rename("Gain over a coin flip"))

    st.subheader("Are the probabilities honest?")
    bins = pd.qcut(scored.v5a, 5, duplicates="drop")
    cal = scored.groupby(bins, observed=True).agg(
        predicted=("v5a", "mean"), actual=("home_win", "mean"), games=("home_win", "size")
    ).reset_index(drop=True)
    cal.index = cal.index + 1
    st.caption("Games grouped into five buckets by predicted home win probability. If the lines match, the model is well calibrated.")
    st.line_chart(cal[["predicted", "actual"]])

with tab_teams:
    st.subheader("Season so far")
    tbl = team_table(results)
    st.dataframe(pd.DataFrame({
        "W": tbl.wins.astype(int),
        "L": tbl.losses.astype(int),
        "Net rating": tbl.net.round(1),
    }))
    st.bar_chart(tbl.net.rename("Average margin of victory"))

with tab_method:
    st.subheader("How it works")
    st.markdown(
        f"""
- **Model (V5a):** a logistic regression on the gap between the two teams' season-to-date average margin of victory, plus home court. It was fitted on {n_train:,} games from 2023-24 to 2025-26 and has never seen 2026-27. The fitted scale is {scale:.3f} and home court is worth {home_coef / scale:.2f} points.
- **Scoring:** every 2026-27 game is scored using only the games played before it, so there is no look-ahead bias. Each team's first four games are skipped.
- **Market probability:** the average across US bookmakers after each bookmaker's built-in margin (the vig) is removed.
- **Data:** game results through {through:%B %d, %Y}, refreshed by hand from the NBA stats feed.

**Limits:** the model knows nothing about injuries, rest days or back-to-backs, and it has not been shown to beat the betting market. This is a modeling project, not betting advice.
"""
    )