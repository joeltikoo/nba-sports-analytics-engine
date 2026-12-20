import unittest
from unittest.mock import patch

import pandas as pd

from scripts import export_results


class FetchSeasonResultsTests(unittest.TestCase):
    def test_retries_with_exponential_backoff(self):
        frame = pd.DataFrame([
            {
                "GAME_ID": "1",
                "GAME_DATE": "2026-10-20",
                "TEAM_NAME": "Boston Celtics",
                "MATCHUP": "BOS vs. NYK",
                "PTS": 100,
            },
            {
                "GAME_ID": "1",
                "GAME_DATE": "2026-10-20",
                "TEAM_NAME": "New York Knicks",
                "MATCHUP": "NYK @ BOS",
                "PTS": 90,
            },
        ])
        response = type("Response", (), {"get_data_frames": lambda self: [frame]})()

        with (
            patch.object(
                export_results.leaguegamelog,
                "LeagueGameLog",
                side_effect=[TimeoutError("timeout"), TimeoutError("timeout"), response],
            ) as request,
            patch.object(export_results.time, "sleep") as sleep,
        ):
            results = export_results.fetch_season_results("2026-27")

        self.assertEqual(request.call_count, 3)
        self.assertEqual([call.args[0] for call in sleep.call_args_list], [5, 10])
        self.assertEqual(results.loc[0, "home_team"], "Boston Celtics")
        self.assertEqual(results.loc[0, "away_team"], "New York Knicks")
        self.assertEqual(results.loc[0, "margin"], 10)

    def test_raises_after_exhausting_retries(self):
        with (
            patch.object(
                export_results.leaguegamelog,
                "LeagueGameLog",
                side_effect=TimeoutError("timeout"),
            ) as request,
            patch.object(export_results.time, "sleep") as sleep,
        ):
            with self.assertRaisesRegex(TimeoutError, "timeout"):
                export_results.fetch_season_results("2026-27", retries=3)

        self.assertEqual(request.call_count, 3)
        self.assertEqual([call.args[0] for call in sleep.call_args_list], [5, 10])


if __name__ == "__main__":
    unittest.main()
