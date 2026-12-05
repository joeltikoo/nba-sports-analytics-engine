# NBA Analytics Engine

Models that estimate NBA game win probabilities from past results, backtested without look-ahead bias. Built season by season: each season folder is a self-contained snapshot with its own data, code and notebooks.

No real money is involved. This is a data science and modeling project.

---

## Results so far

Four models, each tested on three full NBA seasons (2023-24, 2024-25, 2025-26), using only games played before each prediction.

| Model | Average accuracy |
|-------|------------------|
| Always pick the home team (baseline) | 54.7% |
| V2 recent form (last 10 games) | 65.4% |
| V4 Elo | 65.8% |
| V1 season net rating | 66.5% |
| V3 Poisson | 66.9% |

Every model beats the baseline by about 11 to 12 points, and the four are within about 1.5 points of each other. With about 1,150 games per season, one season's accuracy carries roughly 1.4 points of noise, so the gaps between V1, V3 and V4 are not conclusive.

These results do not show that any model can beat a bookmaker. They have not been compared with real betting odds, and the simulated ROI in the notebooks is illustrative only. Full findings, bugs and caveats are in [`2025-26/findings.md`](2025-26/findings.md).

---

## Repository layout

```
nba-sports-analytics-engine/
├── 2025-26/             finished: four model notebooks, data, findings
├── 2026-27/             in progress: current season
├── archive/
│   └── original_build/  the first three-notebook build and old dashboard
├── scripts/
│   └── export_results.py   downloads season results to CSV
├── requirements.txt
└── LICENSE
```

### 2025-26 (complete)

| Notebook | Model |
|----------|-------|
| [`01_v1_season_net_rating`](2025-26/notebooks/01_v1_season_net_rating.ipynb) | Average margin of victory so far this season, plus home court |
| [`02_v2_recent_form`](2025-26/notebooks/02_v2_recent_form.ipynb) | The same idea over the last 10 games only |
| [`03_v3_poisson`](2025-26/notebooks/03_v3_poisson.ipynb) | Expected points from rolling attack and defense, then a Poisson score grid |
| [`04_v4_elo`](2025-26/notebooks/04_v4_elo.ipynb) | Elo ratings updated after every game |

Every notebook has the same five sections: setup, current-season backtest, historical backtests on two earlier seasons, a conclusion, and a model comparison chart. Each reads from frozen CSVs in `data/` and never calls an API.

Also in that folder:
- [`findings.md`](2025-26/findings.md): results, what held up, and what did not
- [`neutral_site_bug.md`](2025-26/neutral_site_bug.md): write-up of a bug that silently dropped five games

### 2026-27 (in progress)

The season's results are being downloaded to `2026-27/data/`, and the model work has not started yet. Planned: a margin-of-victory Elo, a fitted sigmoid scale instead of a hand-picked one, injury and rest data, a comparison against real bookmaker odds, and a dashboard that works on Streamlit Cloud.

### Original build

[`archive/original_build/`](archive/original_build/) holds the first version of the project: three notebooks built day by day, the first dashboard, and the earlier results. It is kept as a record of the process. Some of its numbers were later corrected (the 70.1% accuracy and the 305.9% ROI do not hold up), so quote the 2025-26 findings instead.

---

## Running it

Python 3.11 or 3.12 is recommended.

```bash
git clone https://github.com/joeltikoo/nba-sports-analytics-engine.git
cd nba-sports-analytics-engine
python -m venv .venv
.venv\Scripts\activate          # Windows; on Mac/Linux: source .venv/bin/activate
pip install -r requirements.txt
```

Then open any notebook in `2025-26/notebooks/` and run it top to bottom. To refresh the data:

```bash
python scripts/export_results.py
```

This downloads game results from the NBA stats API through `nba_api`. The NBA API can be slow or unreliable, so the script retries automatically.

---

## Data

Game results come from the NBA stats API through [`nba_api`](https://github.com/swar/nba_api). Neutral-site games are detected and flagged, and get no home court advantage. The CSVs are committed to the repo so everything runs without network access.

---

## Disclaimer

This project is for educational purposes only. Sports betting involves real financial risk. The models here are simple and should not be used as the basis for actual betting decisions.

---

## License

MIT License. See [`LICENSE`](LICENSE).