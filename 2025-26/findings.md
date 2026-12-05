# 2025-26: NBA win probability models

Four models that predict NBA game winners from past results, each backtested on three full seasons (2023-24, 2024-25, 2025-26) using only games played before each prediction. This folder is a finished snapshot: the code, data and findings here are frozen so the results stay reproducible. New work happens in `2026-27/`.

No real money is involved. This is a modeling exercise, and none of it shows the models can beat a bookmaker.

---

## Results

Accuracy on about 1,150 games per season (each team's first four games are skipped, because a rating built on one or two games means nothing).

| Season | Always-home baseline | V1 season net rating | V2 recent form | V3 Poisson | V4 Elo |
|--------|----------------------|----------------------|----------------|------------|--------|
| 2023-24 | 54.1% | 64.6% | 64.7% | 64.9% | 64.1% |
| 2024-25 | 54.9% | 66.0% | 65.6% | 66.1% | 66.1% |
| 2025-26 | 55.1% | 69.1% | 65.9% | 69.5% | 67.3% |
| **Average** | **54.7%** | **66.5%** | **65.4%** | **66.9%** | **65.8%** |

![results-graph](results-graph.png)

With about 1,150 games per season, one season's accuracy carries roughly 1.4 points of noise either way.

| Notebook | Model |
|----------|-------|
| `notebooks/01_v1_season_net_rating.ipynb` | Season-to-date average margin of victory, plus home court |
| `notebooks/02_v2_recent_form.ipynb` | Same idea over the last 10 games only |
| `notebooks/03_v3_poisson.ipynb` | Expected points from rolling attack and defense, then a Poisson score grid |
| `notebooks/04_v4_elo.ipynb` | Elo ratings updated after every game |

Each notebook follows the same five sections: setup, current-season backtest, historical backtests, conclusion, comparison chart. The chart reads `results/model_scores.csv`, which every notebook adds to, so it grows as models are added.

---

## Key findings

**1. Every model beats the baseline by about 11 to 12 points, and they are close to each other.**
All four land within about 1.5 points of each other on average. The differences between V1, V3 and V4 are inside the noise, so I can't say any of them is better. V2 has the lowest average, by a small margin.

**2. My original "the simplest model wins" claim did not hold up.**
In the first build, V1 scored 70.1% against 69.3% for Poisson, 66.4% for Elo and 65.4% for recent form, and I wrote that the simplest model won. Re-running everything on three seasons shows that gap was mostly noise from one season. 2025-26 was V1's best year, and in 2023-24 V1 was level with V2 and V3.

| Model | Original build (partial 2025-26) | Rebuilt, 2025-26 | Rebuilt, 3-season average |
|-------|----------------------------------|------------------|---------------------------|
| V1 | 70.1% | 69.1% | 66.5% |
| V2 | 65.4% | 65.9% | 65.4% |
| V3 | 69.3% | 69.5% | 66.9% |
| V4 | 66.4% (best of 30 tuned settings) | 67.3% | 65.8% |

A typical V1 season is about 65 to 66%. Quote 66.5%, not 70.1%.

**3. Recent form (10 games) was not a useful upgrade.**
V2 ended up level with V1 in two seasons, and V1 pulled ahead only in 2025-26. Ten games is a small sample, so one blowout swings a team's rating a long way.

**4. Elo scored below the rating-based models, but only clearly in one season.**
It trailed V1 and V3 by about two points in 2025-26 and by about half a point or less in the other two. Elo only sees wins and losses, so it ignores how big each win was. A margin-of-victory Elo is the obvious next test.

**5. Predicting scores did not improve predicting winners.**
V3 edged V1 by 0.1 to 0.4 points per season, well inside the noise. Its advantage is that it also gives expected scores, which V1 cannot.

---

## Bugs I found and what they taught me

**Look-ahead bias.** My first backtest used end-of-season standings to predict October games, so the model knew things nobody could have known at the time. I rebuilt it with rolling standings that only use past games. I also reintroduced the same leak in the Poisson model (ratings from the whole season) and caught it again in the rebuild.
Note: removing the leak barely moved accuracy (70.0% to 70.1%), so it was not what made my first simulated bankroll explode.

**The trillion-dollar bankroll.** My first Kelly-sized betting simulation ended with a bankroll in the trillions. The cause was Kelly staking compounding over about 900 bets on overconfident probabilities, against flat 1.91 odds on every bet. I switched to flat $10 stakes to get a readable result.

**Silently missing games.** My export produced 1,225 games instead of 1,230. Five neutral-site games have two "@" rows and no "vs." row, so my home/away merge dropped them without an error. The fix pairs rows by game ID and flags neutral games, which then get no home court advantage. Full write-up in [`neutral_site_bug.md`](neutral_site_bug.md).

---

## What I learned

- **Implied probability and the vig.** Decimal odds convert to a probability with 1 / odds, and a bookmaker's probabilities add to more than 100%. The excess is their margin, and dividing by the total removes it.
- **Check your totals.** 30 teams x 82 games / 2 = 1,230. That one check caught a bug that never raised an error.
- **Check one season, then another.** A single season's result can be luck. Running the same model on three seasons showed what was typical and what was the best case.
- **Do not trust a tuned number.** A setting chosen as the best of 30 tries, then scored on the same games, flatters the model.
- **Large model-versus-market gaps usually mean missing information.** When my model had Detroit at 90% against the market's 65%, the gap most likely came from injury news the market had priced in and my season-average model had not.
- **Simple models are strong baselines.** A margin-of-victory rating with a home bonus got about 11 points over the baseline, and the more complex models added little.

---

## What these results do not show

- **They do not show the models can beat the market.** I never compared them with real bookmaker odds for these seasons. Beating the always-home baseline is a much lower bar than beating a bookmaker.
- **Simulated ROI is illustrative only.** The simulation pays 1.91 on every bet, but the models mostly bet favorites, and real favorites pay far less. The ROI figures in the notebooks (roughly 250 to 370%) are not realistic and should not be quoted.
- **The models know nothing about injuries, rest days or back-to-backs.** Their picks cannot account for who is actually playing.
- **The hand-picked constants are unfitted.** The 3-point home bonus and the 0.15 sigmoid scale were chosen by eye. Elo's settings (K = 15, home bonus 50) came from an earlier tuning run on most of the 2025-26 season, so that season's Elo number is slightly flattering.

---

## Reproducing this

From the repo root, with the virtual environment active:

```powershell
pip install -r requirements.txt
python scripts/export_results.py      # refreshes the CSVs in data/
```

Then open the notebooks in `notebooks/` and run them top to bottom. They read from `data/` and never call the NBA API.

```
2025-26/
├── findings.md
├── neutral_site_bug.md
├── notes.txt
|── results-graph.png
├── data/        results.csv (2025-26), results_2023-24.csv, results_2024-25.csv
├── src/         data.py, models.py, backtest.py
├── notebooks/   01 to 04, one per model
└── results/     model_scores.csv
```

---

## Next: 2026-27

Planned for the new season: a margin-of-victory Elo, fitting the sigmoid scale instead of guessing it, injury and rest data, a comparison against real bookmaker odds, and a dashboard that works on Streamlit Cloud.