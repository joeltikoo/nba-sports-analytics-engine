import os
import time
import pandas as pd
from nba_api.stats.endpoints import leaguegamelog


def fetch_season_results(season, retries=3, timeout=60):
    """Pull every regular season game and return one row per game."""
    for attempt in range(retries):
        try:
            gamelog = leaguegamelog.LeagueGameLog(
                season=season,
                season_type_all_star="Regular Season",
                player_or_team_abbreviation="T",
                timeout=timeout,
            )
            df = gamelog.get_data_frames()[0]
            break
        except Exception as e:
            print(f"  attempt {attempt + 1} failed: {e}")
            if attempt == retries - 1:
                raise
            time.sleep(5)

    df = df[["GAME_ID", "GAME_DATE", "TEAM_NAME", "MATCHUP", "PTS"]].copy()
    df["is_away"] = df["MATCHUP"].str.contains(" @ ")

    rows = []
    for _, g in df.groupby("GAME_ID"):
        if len(g) != 2:
            continue
        a, b = g.iloc[0], g.iloc[1]
        if a.is_away != b.is_away:
            home, away = (b, a) if a.is_away else (a, b)
            neutral = False
        else:
            # neutral site: the text doesn't say who is home, so pick one and flag it
            home, away = a, b
            neutral = True
        rows.append({
            "date": home.GAME_DATE,
            "home_team": home.TEAM_NAME,
            "away_team": away.TEAM_NAME,
            "home_pts": home.PTS,
            "away_pts": away.PTS,
            "neutral": neutral,
        })

    results = pd.DataFrame(rows)
    results["home_win"] = results["home_pts"] > results["away_pts"]
    results["margin"] = results["home_pts"] - results["away_pts"]
    return results.sort_values("date").reset_index(drop=True)


if __name__ == "__main__":
    for season in ["2025-26", "2026-27"]:
        print(f"Fetching {season}...")
        results = fetch_season_results(season)
        path = os.path.join(season, "data", "results.csv")
        results.to_csv(path, index=False)
        print(f"  saved {len(results)} games ({int(results.neutral.sum())} neutral-site) to {path}")
        time.sleep(3)