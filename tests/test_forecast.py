"""Regression tests for the clock boundary, missing hours and model handoff."""
import unittest

import numpy as np
import pandas as pd

from bikeshare.data import ROOT
from bikeshare.features import make_features
from bikeshare.predict import forecast
from bikeshare.train import CV_STARTS, VALID, training_mask


class ClockTests(unittest.TestCase):
    def setUp(self):
        self.hour = pd.Timestamp("2012-10-01 08:00")
        dates = pd.date_range(end=self.hour, periods=360, freq="h")
        self.counts = pd.Series(np.arange(len(dates)), index=dates)
        self.target = pd.Series([0], index=[self.hour])

    def test_open_and_future_hours_cannot_change_features(self):
        before = self.counts.index < self.hour - pd.Timedelta(days=1)
        expected = make_features(self.counts[before], self.target)
        changed = self.counts.copy()
        changed.loc[~before] = 99999
        pd.testing.assert_frame_equal(expected, make_features(changed, self.target))
        last_day = self.counts.loc[self.hour - pd.Timedelta(hours=48):self.hour - pd.Timedelta(hours=25)]
        self.assertEqual(expected.last_day_mean.iloc[0], last_day.mean())

    def test_missing_weekly_hour_is_unknown(self):
        counts = self.counts.drop(self.hour - pd.Timedelta(days=7))
        row = make_features(counts, self.target).iloc[0]
        self.assertTrue(pd.isna(row.lag_168h))
        self.assertEqual(row.lag_48h, counts[self.hour - pd.Timedelta(days=2)])

    def test_training_labels_finish_before_issue_time(self):
        for start in [*CV_STARTS, VALID]:
            dates = pd.date_range(start - pd.Timedelta(hours=26), start, freq="h")
            self.assertEqual(dates[training_mask(dates, start)].max(), start - pd.Timedelta(hours=25))

    def test_duplicate_hours_rejected(self):
        with self.assertRaisesRegex(ValueError, "one row"):
            make_features(pd.concat([self.counts, self.counts.iloc[-1:]]), self.target)


class HandoffTests(unittest.TestCase):
    def test_example_reproduces_recorded_holdout_predictions(self):
        folder = ROOT / "examples"
        history = pd.read_csv(folder / "history.csv", index_col="timestamp")["count"]
        targets = pd.read_csv(folder / "targets.csv", index_col="timestamp")["holiday"]
        predicted = forecast(history, targets)
        recorded = pd.read_csv(ROOT / "reports/test_predictions.csv", parse_dates=["timestamp"],
                               index_col="timestamp").loc[predicted.index]
        np.testing.assert_allclose(predicted.expected_rentals, recorded.expected_rentals, atol=1e-7)
        np.testing.assert_allclose(predicted.surge_score, recorded.surge_score, atol=1e-7)
        np.testing.assert_array_equal(predicted.alert, recorded.alert)


if __name__ == "__main__":
    unittest.main()
