# Bug write-up: five games silently missing from the dataset

A short post-mortem of a data bug found while exporting the 2025-26 and 2026-27 results to CSV, and what it taught me about trusting data pipelines.

---

## Summary

My export script produced **1,225 games** for 2025-26, but a full NBA season has **1,230** (30 teams x 82 games / 2). Five games were silently dropped. No error was raised and every model still ran, so the problem only showed up because I checked the totals.

**Root cause:** my code assumed every game has exactly one "home" row (matchup text contains `vs.`) and one "away" row (matchup text contains `@`). Five games had two `@` rows and no `vs.` row, so the home/away merge never paired them and they vanished.

**Fix:** pair rows by `GAME_ID` instead, and handle the case where both rows say `@` by flagging the game as `neutral = True`.

---

## How I found it

1. Exported the season and saw `saved 1225 games`. A full season should be 1,230.
2. Counted games per team. Every team should have 82. Seven teams did not:

   | Team | Games found |
   |------|-------------|
   | Oklahoma City, New York, Dallas, Detroit, San Antonio | 81 each |
   | Memphis | 80 |
   | Orlando | 79 |

   That is 10 missing team-games, which is exactly 5 missing games.
3. First guess: the API was dropping games. I tested this by pulling the raw data directly. It returned **2,460 rows (1,230 games)** with every `GAME_ID` appearing exactly twice. The source was complete, so the bug was in my merge, not the API.
4. Listed the games where the number of `@` rows was not exactly one. Exactly the 5 missing games showed up, each with two `@` rows:

   | Date | Matchup rows |
   |------|--------------|
   | 2025-11-01 | DET @ DAL, DAL @ DET |
   | 2025-12-13 | ORL @ NYK, NYK @ ORL |
   | 2025-12-13 | OKC @ SAS, SAS @ OKC |
   | 2026-01-15 | MEM @ ORL, ORL @ MEM |
   | 2026-01-18 | MEM @ ORL, ORL @ MEM |

---

## Why it happened

The `MATCHUP` text is how I decided who was home. When a game has no true home team, the feed writes `@` for both teams, and my filter (`contains("vs[.]")` for home, `contains(" @ ")` for away) then found no home row to join to. `pd.merge` is an inner join by default, so unmatched rows are dropped without a warning.

The most likely explanation is neutral-site games (the NBA Cup and international games). I did not independently verify the venue for each of the five games. What I did verify is the data pattern: two `@` rows and no `vs.` row.

---

## The fix

Instead of splitting into home and away tables and merging, group the rows by `GAME_ID` and look at each pair:

```python
for _, g in df.groupby("GAME_ID"):
    a, b = g.iloc[0], g.iloc[1]
    if a.is_away != b.is_away:
        home, away = (b, a) if a.is_away else (a, b)
        neutral = False
    else:
        # both rows say "@": no true home team
        home, away = a, b
        neutral = True
```

Neutral games are kept and flagged in a `neutral` column. The model sets home court advantage to 0 for those games, so the arbitrary home/away choice does not affect predictions.

Result after the fix: **1,230 games, 5 flagged neutral, every team at 82 games.**

---

## What I learned

1. **Silent failures are the dangerous ones.** The bug never crashed anything. An inner join quietly dropped rows and every downstream number looked plausible.
2. **Validate row counts against something you know.** 30 teams x 82 games / 2 = 1,230 is a free sanity check. Checking per-team counts also pointed straight at the problem.
3. **Rule out the source before blaming it.** My first theory (the API drops games) was wrong. Pulling the raw data and counting rows took a minute and redirected the search to my own code.
4. **Do not assume a text field is clean.** I treated `vs.` and `@` as a reliable home/away signal. Real data has edge cases, and every assumption about format is a potential bug.
5. **A CSV is a snapshot.** After I fixed the script, the CSV still lacked the `neutral` column because I had not re-run the export. Changing the code does not change files it already produced.
6. **Edit the whole function, not a piece of it.** A half-applied edit left the old column selection in place and produced a confusing error. Replacing the entire function or file is safer.
7. **Domain knowledge matters.** Home court advantage does not apply at a neutral venue. A model that gave those games a home bonus would be slightly wrong in a way no accuracy number would reveal.

---

## Impact on earlier work

The archived notebooks (`archive/original_build/`) used the same home/away merge, so they also excluded these games when they were played. With about 0.4% of the season affected, the model comparisons and accuracy numbers would barely move. I have not re-run the old notebooks, so I do not know the exact change. The 2025-26 and 2026-27 pipelines use the fixed version.